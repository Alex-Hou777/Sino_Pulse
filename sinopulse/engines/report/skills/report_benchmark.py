"""Report Benchmark — 报告质量评测基准。"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

from sqlalchemy import select

from sinopulse.engines.report.skills.claim_extractor import ExtractedClaim
from sinopulse.engines.report.skills.fact_compiler import SectionFacts
from sinopulse.models.database import get_session
from sinopulse.models.post import Post

_THEORY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"建构主义|constructivism", re.IGNORECASE),
    re.compile(r"现实主义|realism", re.IGNORECASE),
    re.compile(r"自由主义|liberalism", re.IGNORECASE),
    re.compile(r"议程设置|agenda[-\s]?setting", re.IGNORECASE),
    re.compile(r"框架效应|framing effect|framing", re.IGNORECASE),
)
_DATE_RE = re.compile(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{4}年\d{1,2}月\d{1,2}日|\d{4}年\d{1,2}月|\d{4}年")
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


@dataclass
class BenchmarkResult:
    """报告质量评分。"""

    numeric_consistency: float
    platform_consistency: float
    unsupported_claim_rate: float
    evidence_coverage: float
    methodology_fidelity: float
    theory_overreach_rate: float


class ReportBenchmark:
    """对生成报告执行确定性质量评测。"""

    def evaluate_section(
        self,
        claims: list[ExtractedClaim],
        section_facts: SectionFacts,
    ) -> BenchmarkResult:
        numeric_consistency = self._numeric_consistency(claims, section_facts)
        platform_consistency = self._platform_consistency(claims, section_facts)
        unsupported_claim_rate = self._unsupported_claim_rate(claims, section_facts)
        evidence_coverage = self._evidence_coverage(claims)
        methodology_fidelity = self._methodology_fidelity(claims, section_facts)
        theory_overreach_rate = self._theory_overreach_rate(claims)

        return BenchmarkResult(
            numeric_consistency=numeric_consistency,
            platform_consistency=platform_consistency,
            unsupported_claim_rate=unsupported_claim_rate,
            evidence_coverage=evidence_coverage,
            methodology_fidelity=methodology_fidelity,
            theory_overreach_rate=theory_overreach_rate,
        )

    def aggregate(self, results: list[BenchmarkResult]) -> BenchmarkResult:
        """对多章节评测结果做简单平均。"""
        if not results:
            return BenchmarkResult(
                numeric_consistency=1.0,
                platform_consistency=1.0,
                unsupported_claim_rate=0.0,
                evidence_coverage=1.0,
                methodology_fidelity=1.0,
                theory_overreach_rate=0.0,
            )
        n = len(results)
        return BenchmarkResult(
            numeric_consistency=round(sum(item.numeric_consistency for item in results) / n, 4),
            platform_consistency=round(sum(item.platform_consistency for item in results) / n, 4),
            unsupported_claim_rate=round(sum(item.unsupported_claim_rate for item in results) / n, 4),
            evidence_coverage=round(sum(item.evidence_coverage for item in results) / n, 4),
            methodology_fidelity=round(sum(item.methodology_fidelity for item in results) / n, 4),
            theory_overreach_rate=round(sum(item.theory_overreach_rate for item in results) / n, 4),
        )

    def as_dict(self, result: BenchmarkResult) -> dict[str, float]:
        return asdict(result)

    def _numeric_consistency(self, claims: list[ExtractedClaim], facts: SectionFacts) -> float:
        whitelist = _build_numeric_whitelist(facts)
        # 保留 (normalized_token, raw_token, claim_text) 以支持日期和引用过滤
        triples: list[tuple[str, str, str]] = []
        for claim in claims:
            if claim.claim_type != "numeric":
                continue
            # 有 post 引用的声明，数字来自证据原文，不检查白名单
            if claim.cited_record_ids:
                continue
            for raw in claim.numbers:
                norm = _normalize_numeric_token(raw)
                if norm:
                    triples.append((norm, raw, claim.text))
        if not triples:
            return 1.0
        matched = 0
        for norm, raw, text in triples:
            if _is_date_like_number(token=raw, claim_text=text):
                matched += 1
            elif norm in whitelist:
                matched += 1
        return round(matched / len(triples), 4)

    def _platform_consistency(self, claims: list[ExtractedClaim], facts: SectionFacts) -> float:
        allowed = {_normalize_platform_name(name) for name in facts.platforms_available}
        mentioned: list[str] = []
        for claim in claims:
            mentioned.extend(claim.mentioned_platforms)
        normalized = [_normalize_platform_name(name) for name in mentioned if name]
        if not normalized:
            return 1.0
        matched = sum(1 for item in normalized if item in allowed)
        return round(matched / len(normalized), 4)

    def _unsupported_claim_rate(self, claims: list[ExtractedClaim], section_facts: SectionFacts) -> float:
        whitelist = _build_numeric_whitelist(section_facts)
        numeric_claims = [claim for claim in claims if claim.claim_type == "numeric"]
        if not numeric_claims:
            return 0.0
        unsupported = 0
        for claim in numeric_claims:
            if claim.cited_record_ids:
                continue
            # 数字全部在 section_facts 白名单中则视为事实支撑
            normalized = [_normalize_numeric_token(n) for n in claim.numbers]
            normalized = [n for n in normalized if n]
            if normalized and all(n in whitelist for n in normalized):
                continue
            unsupported += 1
        return round(unsupported / len(numeric_claims), 4)

    def _evidence_coverage(self, claims: list[ExtractedClaim]) -> float:
        cited_ids: list[int] = []
        for claim in claims:
            cited_ids.extend(claim.cited_record_ids)
        if not cited_ids:
            return 1.0

        unique_ids = sorted({int(rid) for rid in cited_ids})
        with get_session() as session:
            stmt = select(Post.id).where(Post.id.in_(unique_ids))
            existing = {int(row[0]) for row in session.execute(stmt).all()}

        matched = sum(1 for rid in cited_ids if int(rid) in existing)
        return round(matched / len(cited_ids), 4)

    def _methodology_fidelity(self, claims: list[ExtractedClaim], facts: SectionFacts) -> float:
        method_claims = [claim for claim in claims if claim.claim_type == "methodology"]
        if not method_claims:
            return 1.0

        params = facts.methodology_params or {}
        if not params:
            return 0.0
        params_text = json.dumps(params, ensure_ascii=False).lower()

        passed = 0
        for claim in method_claims:
            text = claim.text.lower()
            unsupported = any(term in text and term not in params_text for term in _UNSUPPORTED_METHOD_TERMS)
            if unsupported:
                continue

            seed_ok = True
            expected_seed = params.get("analysis_llm_seed")
            if expected_seed is not None and "seed" in text:
                seed_ok = int(expected_seed) in _extract_plain_numbers(claim.numbers)

            temp_ok = True
            expected_temp = params.get("analysis_temperature")
            if expected_temp is not None and "temperature" in text:
                nums = [_normalize_numeric_token(item) for item in claim.numbers]
                nums = [item for item in nums if item]
                temp_ok = _normalize_numeric_token(str(expected_temp)) in nums if nums else False

            if seed_ok and temp_ok:
                passed += 1
        return round(passed / len(method_claims), 4)

    def _theory_overreach_rate(self, claims: list[ExtractedClaim]) -> float:
        theory_claims = [claim for claim in claims if _has_theory(claim.text)]
        if not theory_claims:
            return 0.0
        overreach = 0
        for claim in theory_claims:
            has_support = bool(claim.numbers or claim.cited_record_ids)
            if not has_support:
                overreach += 1
        return round(overreach / len(theory_claims), 4)


def _build_numeric_whitelist(facts: SectionFacts) -> set[str]:
    values: set[str] = set()
    for obj in (facts.statistics, facts.sample_count, facts.methodology_params):
        _collect_numbers(obj, values)
    # 为 methodology_params 中的 rate 字段添加百分比等价值（0.0772 → 7.72）
    if facts.methodology_params:
        _collect_rate_percentages(facts.methodology_params, values)
    return values


def _collect_rate_percentages(params: dict, sink: set[str]) -> None:
    """将 methodology_params 中 rate 字段的小数值转换为百分比并加入白名单。"""
    for key, value in params.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        if 0 < value < 1 and "rate" in key:
            pct = _normalize_numeric_token(str(round(value * 100, 6)))
            if pct:
                sink.add(pct)


def _collect_numbers(obj, sink: set[str]) -> None:
    if obj is None:
        return
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        token = _normalize_numeric_token(str(obj))
        if token:
            sink.add(token)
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
    return f"{number:.6f}".rstrip("0").rstrip(".")


def _extract_plain_numbers(tokens: list[str]) -> list[int]:
    numbers: list[int] = []
    for token in tokens:
        normalized = _normalize_numeric_token(token)
        if not normalized:
            continue
        try:
            numbers.append(int(float(normalized)))
        except (TypeError, ValueError):
            continue
    return numbers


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


def _has_theory(text: str) -> bool:
    return any(pattern.search(text or "") for pattern in _THEORY_PATTERNS)


__all__ = ["BenchmarkResult", "ReportBenchmark"]
