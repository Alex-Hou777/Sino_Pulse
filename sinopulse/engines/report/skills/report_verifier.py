"""Report Verifier — 报告生成后自动校验器。

对 Section Writer 生成的每个章节执行五项确定性检查，
标记不通过的声明，由 Report Engine 决定是否修正或标注警告。

全部为确定性规则，不调用 LLM。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from sinopulse.engines.report.skills.claim_extractor import ExtractedClaim
from sinopulse.engines.report.skills.fact_compiler import SectionFacts

_UNSUPPORTED_METHOD_TERMS = (
    "krippendorff",
    "cohen",
    "κ",
    "α",
    "p值",
    "显著性检验",
    "t检验",
    "anova",
    "回归分析",
    "回归模型",
    "问卷",
    "访谈",
)
_SAMPLE_HINT_RE = re.compile(r"样本|文本|帖子|评论|条")
_TOTAL_SAMPLE_PATTERNS = (
    re.compile(r"样本总量|总样本量|样本量|样本数"),
    re.compile(r"在\s*\d+(?:,\d{3})*(?:\.\d+)?\s*条(?:相关)?(?:文本|帖子|样本)"),
    re.compile(r"共\s*\d+(?:,\d{3})*(?:\.\d+)?\s*条(?:相关)?(?:文本|帖子|样本)"),
)
_DATE_RE = re.compile(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{4}年\d{1,2}月\d{1,2}日|\d{4}年\d{1,2}月|\d{4}年")
_CN_PLATFORM_SET = {
    "weibo",
    "bilibili",
    "zhihu",
    "douyin",
    "xiaohongshu",
    "kuaishou",
    "tieba",
}
_OUT_OF_SCOPE_AUDIENCE_PATTERNS = (
    re.compile(r"美国公众|美国民众|美国网民|美国社会|美国国内舆论"),
    re.compile(r"全球公众|国际公众|世界公众"),
)


@dataclass
class VerificationIssue:
    """单个校验问题。"""

    check_name: str
    severity: str
    description: str
    claim_text: str
    suggestion: str


@dataclass
class VerificationResult:
    """单个章节的校验结果。"""

    section_id: str
    passed: bool
    issues: list[VerificationIssue] = field(default_factory=list)


class ReportVerifier:
    """报告校验器：五项确定性检查。"""

    def verify(
        self,
        claims: list[ExtractedClaim],
        section_facts: SectionFacts,
    ) -> VerificationResult:
        issues: list[VerificationIssue] = []
        issues.extend(self._check_numeric_consistency(claims, section_facts))
        issues.extend(self._check_platform_whitelist(claims, section_facts))
        issues.extend(self._check_audience_scope(claims, section_facts))
        issues.extend(self._check_methodology_fidelity(claims, section_facts))
        issues.extend(self._check_unsupported_claims(claims, section_facts))
        issues.extend(self._check_sample_count(claims, section_facts))
        return VerificationResult(
            section_id=section_facts.section_id,
            passed=all(issue.severity != "error" for issue in issues),
            issues=issues,
        )

    def _check_numeric_consistency(
        self,
        claims: list[ExtractedClaim],
        facts: SectionFacts,
    ) -> list[VerificationIssue]:
        """检查报告中的数字是否都出现在 section_facts 中。"""
        whitelist = _build_numeric_whitelist(facts)
        issues: list[VerificationIssue] = []
        for claim in claims:
            if claim.claim_type != "numeric" or not claim.numbers:
                continue
            # 有 post 引用的声明，数字来自证据原文而非 section_facts，跳过白名单检查
            if claim.cited_record_ids:
                continue

            for token in claim.numbers:
                normalized = _normalize_numeric_token(token)
                if not normalized:
                    continue
                if _is_date_like_number(token=token, claim_text=claim.text):
                    continue
                if normalized in whitelist:
                    continue
                issues.append(
                    VerificationIssue(
                        check_name="numeric",
                        severity="error",
                        description=f"检测到未在 section_facts 中出现的数字: {token}",
                        claim_text=claim.text,
                        suggestion="删除该数字或改为使用数据清单中的统计值。",
                    )
                )
        return issues

    def _check_platform_whitelist(
        self,
        claims: list[ExtractedClaim],
        facts: SectionFacts,
    ) -> list[VerificationIssue]:
        """检查报告中提及的平台名是否都在 facts.platforms_available 中。"""
        allowed = {_normalize_platform_name(name) for name in facts.platforms_available}
        issues: list[VerificationIssue] = []
        for claim in claims:
            for platform in claim.mentioned_platforms:
                normalized = _normalize_platform_name(platform)
                if normalized in allowed:
                    continue
                issues.append(
                    VerificationIssue(
                        check_name="platform",
                        severity="error",
                        description=f"提及了不在平台白名单中的平台: {platform}",
                        claim_text=claim.text,
                        suggestion="仅引用 data_manifest 中列出的平台。",
                    )
                )
        return issues

    def _check_methodology_fidelity(
        self,
        claims: list[ExtractedClaim],
        facts: SectionFacts,
    ) -> list[VerificationIssue]:
        """检查方法论声明是否与 facts.methodology_params 一致。"""
        methodology_claims = [claim for claim in claims if claim.claim_type == "methodology"]
        if not methodology_claims:
            return []

        params = facts.methodology_params or {}
        if not params:
            return [
                VerificationIssue(
                    check_name="methodology",
                    severity="warning",
                    description="存在方法论声明，但 section_facts 未提供 methodology_params。",
                    claim_text=claim.text,
                    suggestion="补充 methodology_params 或弱化具体方法论断言。",
                )
                for claim in methodology_claims
            ]

        params_text = json.dumps(params, ensure_ascii=False).lower()
        issues: list[VerificationIssue] = []
        for claim in methodology_claims:
            text_lower = claim.text.lower()
            for term in _UNSUPPORTED_METHOD_TERMS:
                if term not in text_lower:
                    continue
                if term in params_text:
                    continue
                issues.append(
                    VerificationIssue(
                        check_name="methodology",
                        severity="error",
                        description=f"方法论声明包含未在参数中记录的术语: {term}",
                        claim_text=claim.text,
                        suggestion="删除该术语或在 methodology_params 中补充对应事实。",
                    )
                )

            expected_seed = params.get("analysis_llm_seed")
            if expected_seed is not None and "seed" in text_lower:
                seed_numbers = _extract_plain_numbers(claim.numbers)
                if seed_numbers and int(expected_seed) not in seed_numbers:
                    issues.append(
                        VerificationIssue(
                            check_name="methodology",
                            severity="error",
                            description=f"seed 声明与 method 参数不一致（期望 {expected_seed}）。",
                            claim_text=claim.text,
                            suggestion=f"将 seed 改为 {expected_seed}，或删除该句。",
                        )
                    )

            expected_temp = params.get("analysis_temperature")
            if expected_temp is not None and "temperature" in text_lower:
                temp_tokens = [_normalize_numeric_token(item) for item in claim.numbers]
                expected_token = _normalize_numeric_token(str(expected_temp))
                if expected_token and temp_tokens and expected_token not in temp_tokens:
                    issues.append(
                        VerificationIssue(
                            check_name="methodology",
                            severity="error",
                            description=f"temperature 声明与 method 参数不一致（期望 {expected_temp}）。",
                            claim_text=claim.text,
                            suggestion=f"将 temperature 改为 {expected_temp}，或删除该句。",
                        )
                    )

        return issues

    def _check_audience_scope(
        self,
        claims: list[ExtractedClaim],
        facts: SectionFacts,
    ) -> list[VerificationIssue]:
        """检查是否把平台样本外推为未被数据定义的人群。"""
        allowed = {_normalize_platform_name(name) for name in facts.platforms_available}
        if not allowed or not allowed.issubset(_CN_PLATFORM_SET):
            return []

        issues: list[VerificationIssue] = []
        for claim in claims:
            for pattern in _OUT_OF_SCOPE_AUDIENCE_PATTERNS:
                if not pattern.search(claim.text):
                    continue
                issues.append(
                    VerificationIssue(
                        check_name="audience_scope",
                        severity="error",
                        description="将中文社交平台样本外推为未被数据定义的公众范围。",
                        claim_text=claim.text,
                        suggestion="改写为“微博用户/平台讨论/中国社交媒体讨论”等与数据来源一致的表述。",
                    )
                )
                break
        return issues

    def _check_unsupported_claims(
        self,
        claims: list[ExtractedClaim],
        facts: SectionFacts,
    ) -> list[VerificationIssue]:
        """检查定量声明是否有对应的 evidence record_id 引用或 section_facts 支撑。"""
        whitelist = _build_numeric_whitelist(facts)
        issues: list[VerificationIssue] = []
        for claim in claims:
            if claim.claim_type != "numeric":
                continue
            if claim.cited_record_ids:
                continue
            # 如果所有数字都在 section_facts 白名单中，则视为「事实支撑」
            normalized = [_normalize_numeric_token(n) for n in claim.numbers]
            normalized = [n for n in normalized if n]
            if normalized and all(n in whitelist for n in normalized):
                continue
            issues.append(
                VerificationIssue(
                    check_name="unsupported",
                    severity="warning",
                    description="定量声明缺少 [数据来源: post_xxx] 引用且数字不在事实白名单中。",
                    claim_text=claim.text,
                    suggestion="为该句补充可追溯的证据引用。",
                )
            )
        return issues

    def _check_sample_count(
        self,
        claims: list[ExtractedClaim],
        facts: SectionFacts,
    ) -> list[VerificationIssue]:
        """检查报告中提及的样本量是否与 facts.sample_count 一致。"""
        expected = int(facts.sample_count)
        if expected <= 0:
            return []

        issues: list[VerificationIssue] = []
        for claim in claims:
            if not claim.numbers:
                continue
            if not _SAMPLE_HINT_RE.search(claim.text):
                continue
            if not any(pattern.search(claim.text) for pattern in _TOTAL_SAMPLE_PATTERNS):
                continue

            numbers = _extract_plain_numbers(claim.numbers)
            if not numbers:
                continue
            mentioned = numbers[0]
            if mentioned == expected:
                continue
            issues.append(
                VerificationIssue(
                    check_name="sample_count",
                    severity="error",
                    description=f"样本量声明与事实不一致（声明 {mentioned}，事实 {expected}）。",
                    claim_text=claim.text,
                    suggestion=f"将样本量改为 {expected} 条或删除该断言。",
                )
            )
        return issues


def _build_numeric_whitelist(facts: SectionFacts) -> set[str]:
    values: set[str] = set()
    for obj in (facts.statistics, facts.sample_count, facts.methodology_params):
        _collect_numbers(obj, values)
    # 为 methodology_params 中的 rate 字段添加百分比等价值（0.0772 → 7.72）
    if facts.methodology_params:
        _collect_rate_percentages(facts.methodology_params, values)
    return values


def _collect_rate_percentages(params: dict[str, Any], sink: set[str]) -> None:
    """将 methodology_params 中 rate 字段的小数值转换为百分比并加入白名单。"""
    for key, value in params.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        if 0 < value < 1 and "rate" in key:
            pct = _normalize_numeric_token(str(round(value * 100, 6)))
            if pct:
                sink.add(pct)


def _collect_numbers(obj: Any, sink: set[str]) -> None:
    if obj is None:
        return
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        normalized = _normalize_numeric_token(str(obj))
        if normalized:
            sink.add(normalized)
        return
    if isinstance(obj, str):
        token = _normalize_numeric_token(obj)
        if token:
            sink.add(token)
        return
    if isinstance(obj, dict):
        for value in obj.values():
            _collect_numbers(value, sink)
        return
    if isinstance(obj, (list, tuple, set)):
        for item in obj:
            _collect_numbers(item, sink)


def _normalize_numeric_token(token: str) -> str:
    text = str(token or "").strip()
    if not text:
        return ""
    if text.endswith("%") or text.endswith("％"):
        text = text[:-1]
    text = text.replace(",", "")
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", text):
        return ""
    number = float(text)
    if number.is_integer():
        return str(int(number))
    normalized = f"{number:.6f}".rstrip("0").rstrip(".")
    return normalized


def _extract_plain_numbers(tokens: list[str]) -> list[int]:
    values: list[int] = []
    for token in tokens:
        normalized = _normalize_numeric_token(token)
        if not normalized:
            continue
        try:
            values.append(int(float(normalized)))
        except (TypeError, ValueError):
            continue
    return values


def _normalize_platform_name(platform: str) -> str:
    raw = str(platform or "").strip().lower()
    mapping = {
        "wb": "weibo",
        "微博": "weibo",
        "bili": "bilibili",
        "b站": "bilibili",
        "dy": "douyin",
        "抖音": "douyin",
        "xhs": "xiaohongshu",
        "小红书": "xiaohongshu",
        "ks": "kuaishou",
        "快手": "kuaishou",
        "贴吧": "tieba",
        "知乎": "zhihu",
    }
    return mapping.get(raw, raw)


def _is_date_like_number(token: str, claim_text: str) -> bool:
    clean = str(token).replace(",", "").replace("%", "").replace("％", "")
    if clean.isdigit() and len(clean) == 4:
        year = int(clean)
        if 1900 <= year <= 2100 and _DATE_RE.search(claim_text):
            return True
    return False


__all__ = ["VerificationIssue", "VerificationResult", "ReportVerifier"]
