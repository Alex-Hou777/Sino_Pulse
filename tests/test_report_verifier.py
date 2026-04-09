"""P2-A A-②：ClaimExtractor 与 ReportVerifier 单元测试。"""

from __future__ import annotations

from sinopulse.engines.report.engine import _apply_verification_policy
from sinopulse.engines.report.skills.claim_extractor import extract_claims
from sinopulse.engines.report.skills.fact_compiler import SectionFacts
from sinopulse.engines.report.skills.report_verifier import (
    ReportVerifier,
    VerificationIssue,
    VerificationResult,
)


def test_extract_claims_parses_numeric_platform_methodology() -> None:
    """应提取数字、引用、平台与方法论声明。"""
    markdown = """## 情感分析

在 200 条样本中，50%（n=100）为正面。[数据来源: post_12]
微博与知乎在负面表达上存在明显差异。
方法上使用 seed=42 且 temperature=0 执行批处理。
"""
    claims = extract_claims(report_text=markdown, section_id="sentiment_overview")

    assert len(claims) >= 3

    numeric = next(item for item in claims if item.claim_type == "numeric")
    assert "200" in numeric.numbers
    assert "50%" in numeric.numbers
    assert 12 in numeric.cited_record_ids
    assert numeric.section_id == "sentiment_overview"

    platform = next(item for item in claims if item.claim_type == "platform")
    assert set(platform.mentioned_platforms) == {"weibo", "zhihu"}

    methodology = next(item for item in claims if item.claim_type == "methodology")
    assert "42" in methodology.numbers
    assert "0" in methodology.numbers


def test_report_verifier_detects_core_issues() -> None:
    """应覆盖 numeric/platform/methodology/unsupported/sample_count 五项检查。"""
    claims = extract_claims(
        report_text=(
            "在 300 条样本中，50% 为正面。\n"
            "抖音平台负面占比更高。\n"
            "方法上采用 Krippendorff alpha，并设置 seed=7。\n"
        ),
        section_id="sentiment_overview",
    )
    facts = SectionFacts(
        section_id="sentiment_overview",
        statistics={"sentiment_overview": {"total_labeled": 200, "distribution": {"positive": 50.0}}},
        platforms_available=["weibo", "zhihu"],
        sample_count=200,
        methodology_params={"analysis_llm_seed": 42, "analysis_temperature": 0},
    )

    verifier = ReportVerifier()
    result = verifier.verify(claims=claims, section_facts=facts)

    assert result.passed is False
    check_names = {issue.check_name for issue in result.issues}
    assert "numeric" in check_names
    assert "platform" in check_names
    assert "methodology" in check_names
    assert "unsupported" in check_names
    assert "sample_count" in check_names
    assert any(issue.severity == "warning" for issue in result.issues)


def test_apply_verification_policy_rewrites_error_and_warning() -> None:
    """error 句应被替换，warning 句应追加未验证标记。"""
    markdown = "句子A。句子B。"
    verification = VerificationResult(
        section_id="s1",
        passed=False,
        issues=[
            VerificationIssue(
                check_name="numeric",
                severity="error",
                description="bad number",
                claim_text="句子A。",
                suggestion="fix",
            ),
            VerificationIssue(
                check_name="unsupported",
                severity="warning",
                description="missing cite",
                claim_text="句子B。",
                suggestion="cite",
            ),
        ],
    )

    updated = _apply_verification_policy(markdown, verification)

    assert "[数据不足，此处略]" in updated
    assert "句子B。[⚠ 未验证]" in updated
