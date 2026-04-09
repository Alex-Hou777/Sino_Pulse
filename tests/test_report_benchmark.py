"""P2-A A-③：ReportBenchmark 单元测试。"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from unittest.mock import patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from sinopulse.engines.report.prompts.templates import (
    REPORT_PROMPT_VERSION,
    SECTION_WRITER_SYSTEM_PROMPT,
)
from sinopulse.engines.report.skills.claim_extractor import ExtractedClaim
from sinopulse.engines.report.skills.fact_compiler import SectionFacts
from sinopulse.engines.report.skills.report_benchmark import ReportBenchmark
from sinopulse.models.database import Base
from sinopulse.models.event import Event
from sinopulse.models.post import Post


def _make_in_memory_session_factory():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine), engine


def _seed_event_and_post(SessionLocal):
    with SessionLocal() as session:
        event = Event(
            name="benchmark-test",
            description="test",
            status="active",
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
        )
        session.add(event)
        session.flush()
        post = Post(
            event_id=event.id,
            platform="weibo",
            original_id="benchmark_1",
            content="测试文本",
            clean_content="测试文本",
            is_duplicate=False,
            is_noise=False,
            is_sample=True,
        )
        session.add(post)
        session.flush()
        post_id = int(post.id)
        session.commit()
        return post_id


def test_report_benchmark_evaluate_section_scores() -> None:
    """应计算六项指标并返回 0-1 区间分值。"""
    SessionLocal, engine = _make_in_memory_session_factory()
    existing_post_id = _seed_event_and_post(SessionLocal)

    @contextmanager
    def _test_get_session():
        with SessionLocal() as session:
            try:
                yield session
                session.commit()
            except Exception:
                session.rollback()
                raise

    claims = [
        ExtractedClaim(
            text="在 200 条样本中，50% 为正面。[数据来源: post_1]",
            claim_type="numeric",
            numbers=["200", "50%"],
            cited_record_ids=[existing_post_id],
            section_id="sentiment_overview",
        ),
        ExtractedClaim(
            text="微博与知乎存在差异。",
            claim_type="platform",
            mentioned_platforms=["weibo", "zhihu"],
            section_id="sentiment_overview",
        ),
        ExtractedClaim(
            text="方法上使用 seed=42 且 temperature=0。",
            claim_type="methodology",
            numbers=["42", "0"],
            section_id="sentiment_overview",
        ),
        ExtractedClaim(
            text="现实主义视角可解释该现象。",
            claim_type="qualitative",
            section_id="sentiment_overview",
        ),
    ]
    facts = SectionFacts(
        section_id="sentiment_overview",
        statistics={"sentiment_overview": {"total_labeled": 200, "positive_pct": 50.0}},
        platforms_available=["weibo", "zhihu"],
        sample_count=200,
        methodology_params={"analysis_llm_seed": 42, "analysis_temperature": 0},
    )

    benchmarker = ReportBenchmark()
    with patch("sinopulse.engines.report.skills.report_benchmark.get_session", _test_get_session):
        result = benchmarker.evaluate_section(claims=claims, section_facts=facts)

    assert result.numeric_consistency == 1.0
    assert result.platform_consistency == 1.0
    assert result.unsupported_claim_rate == 0.0
    assert result.evidence_coverage == 1.0
    assert result.methodology_fidelity == 1.0
    assert result.theory_overreach_rate == 1.0

    Base.metadata.drop_all(engine)


def test_report_benchmark_bad_case_and_prompt_version() -> None:
    """异常输入应产生低分，prompt 版本应升级到 v0.3.0。"""
    SessionLocal, engine = _make_in_memory_session_factory()

    @contextmanager
    def _test_get_session():
        with SessionLocal() as session:
            try:
                yield session
                session.commit()
            except Exception:
                session.rollback()
                raise

    claims = [
        ExtractedClaim(
            text="在 300 条样本中，40% 为正面。",
            claim_type="numeric",
            numbers=["300", "40%"],
            cited_record_ids=[],
            section_id="sentiment_overview",
        ),
        ExtractedClaim(
            text="并引用记录 [数据来源: post_999]",
            claim_type="numeric",
            numbers=[],
            cited_record_ids=[999],
            section_id="sentiment_overview",
        ),
        ExtractedClaim(
            text="抖音平台负面更高。",
            claim_type="platform",
            mentioned_platforms=["douyin"],
            section_id="sentiment_overview",
        ),
        ExtractedClaim(
            text="使用 Krippendorff alpha，seed=7。",
            claim_type="methodology",
            numbers=["7"],
            section_id="sentiment_overview",
        ),
    ]
    facts = SectionFacts(
        section_id="sentiment_overview",
        statistics={"sentiment_overview": {"total_labeled": 200, "positive_pct": 50.0}},
        platforms_available=["weibo"],
        sample_count=200,
        methodology_params={"analysis_llm_seed": 42, "analysis_temperature": 0},
    )

    benchmarker = ReportBenchmark()
    with patch("sinopulse.engines.report.skills.report_benchmark.get_session", _test_get_session):
        result = benchmarker.evaluate_section(claims=claims, section_facts=facts)

    assert result.numeric_consistency == 0.0
    assert result.platform_consistency == 0.0
    assert result.unsupported_claim_rate == 0.5
    assert result.evidence_coverage == 0.0
    assert result.methodology_fidelity == 0.0
    assert result.theory_overreach_rate == 0.0

    assert REPORT_PROMPT_VERSION == "v0.3.1"
    assert "你将收到由系统预先计算的结构化事实数据（section_facts）" in SECTION_WRITER_SYSTEM_PROMPT
    assert "每个定量结论必须附带具体数字和百分比" not in SECTION_WRITER_SYSTEM_PROMPT

    Base.metadata.drop_all(engine)
