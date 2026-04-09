"""FactCompiler 单元测试。"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from sinopulse.engines.report.skills.fact_compiler import FactCompiler
from sinopulse.models.analysis_batch import AnalysisBatch
from sinopulse.models.analysis_result import AnalysisResult
from sinopulse.models.author import Author  # noqa: F401
from sinopulse.models.database import Base
from sinopulse.models.event import Event
from sinopulse.models.evidence import EvidenceLink
from sinopulse.models.pipeline_run import PipelineRun, PipelineState
from sinopulse.models.post import Post
from sinopulse.models.process_batch import ProcessBatchSummary


@pytest.fixture()
def db_session() -> Session:
    """内存 SQLite 会话。"""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSession = sessionmaker(bind=engine)
    Base.metadata.create_all(engine)
    session = TestingSession()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(engine)


def _create_event(session: Session) -> Event:
    event = Event(
        name="fact-compiler-test",
        description="单测事件",
        status="active",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    session.add(event)
    session.flush()
    return event


def _create_post(
    session: Session,
    *,
    event_id: int,
    platform: str,
    original_id: str,
    is_sample: bool,
    content: str,
) -> Post:
    post = Post(
        event_id=event_id,
        platform=platform,
        original_id=original_id,
        content=content,
        clean_content=content,
        is_duplicate=False,
        is_noise=False,
        is_sample=is_sample,
    )
    session.add(post)
    session.flush()
    return post


def _create_batch(session: Session, event_id: int) -> AnalysisBatch:
    batch = AnalysisBatch(
        event_id=event_id,
        mode="standard",
        model_name="test-model",
        prompt_version="v0.9.9",
        llm_seed=1234,
        total_analyzed=2,
    )
    session.add(batch)
    session.flush()
    return batch


def _create_result(
    session: Session,
    *,
    batch_id: int,
    record_id: int,
    label_type: str,
    label_value: str,
    target: str | None = None,
) -> AnalysisResult:
    row = AnalysisResult(
        record_type="post",
        record_id=record_id,
        label_type=label_type,
        label_value=label_value,
        target=target,
        confidence=0.9,
        model_name="test-model",
        prompt_version="v0.9.9",
        batch_id=batch_id,
        is_inferred=False,
    )
    session.add(row)
    session.flush()
    return row


def _create_evidence(session: Session, *, event_id: int, section: str, record_id: int) -> None:
    session.add(
        EvidenceLink(
            event_id=event_id,
            report_section=section,
            claim_text="测试 claim",
            record_type="post",
            record_id=record_id,
            link_type="top_k",
        )
    )
    session.flush()


def test_fact_compiler_compile_outputs_structured_facts(db_session: Session) -> None:
    """compile 应返回可直接喂给 SectionWriter 的结构化事实包。"""
    event = _create_event(db_session)
    p1 = _create_post(
        db_session,
        event_id=event.id,
        platform="weibo",
        original_id="w1",
        is_sample=True,
        content="支持观点样本",
    )
    p2 = _create_post(
        db_session,
        event_id=event.id,
        platform="zhihu",
        original_id="z1",
        is_sample=True,
        content="反对观点样本",
    )
    _create_post(
        db_session,
        event_id=event.id,
        platform="weibo",
        original_id="w2",
        is_sample=False,
        content="非样本帖子",
    )
    batch = _create_batch(db_session, event.id)

    _create_result(
        db_session,
        batch_id=batch.id,
        record_id=p1.id,
        label_type="sentiment",
        label_value="positive",
    )
    _create_result(
        db_session,
        batch_id=batch.id,
        record_id=p2.id,
        label_type="sentiment",
        label_value="negative",
    )
    _create_result(
        db_session,
        batch_id=batch.id,
        record_id=p1.id,
        label_type="stance",
        label_value="support",
        target="美国",
    )
    _create_result(
        db_session,
        batch_id=batch.id,
        record_id=p2.id,
        label_type="stance",
        label_value="oppose",
        target="美国",
    )
    _create_result(
        db_session,
        batch_id=batch.id,
        record_id=p1.id,
        label_type="frame",
        label_value="geopolitics",
    )
    _create_result(
        db_session,
        batch_id=batch.id,
        record_id=p2.id,
        label_type="frame",
        label_value="economic_interest",
    )

    _create_evidence(db_session, event_id=event.id, section="sentiment_overview", record_id=p1.id)
    _create_evidence(db_session, event_id=event.id, section="stance_美国", record_id=p2.id)
    _create_evidence(db_session, event_id=event.id, section="frame_overview", record_id=p1.id)

    db_session.add(
        ProcessBatchSummary(
            event_id=event.id,
            batch_type="full_process",
            total_input=100,
            total_after_dedup=80,
            total_after_filter=60,
            num_clusters=20,
            num_samples=2,
            dedup_rate=0.2,
            filter_rate=0.4,
            processing_time_seconds=12.5,
        )
    )
    db_session.add(
        PipelineRun(
            event_id=event.id,
            current_engine="report",
            state=PipelineState.COMPLETED,
            mode="standard",
        )
    )
    db_session.commit()

    SessionLocal = sessionmaker(bind=db_session.get_bind())

    @contextmanager
    def _test_get_session():
        with SessionLocal() as session:
            try:
                yield session
                session.commit()
            except Exception:
                session.rollback()
                raise

    sections = [
        {"section_id": "methodology", "data_sources": ["sentiment_overview"]},
        {"section_id": "sentiment_overview", "data_sources": ["sentiment_overview"]},
        {"section_id": "stance_美国", "data_sources": ["stance_美国"]},
        {"section_id": "frame_overview", "data_sources": ["frame_overview"]},
        {"section_id": "cross_platform_comparison", "data_sources": ["cross_platform_comparison"]},
    ]

    fake_top_k = {
        "sentiment_overview": [
            {"id": 11, "record_id": p1.id, "content": "支持观点样本", "claim_text": "正向情绪较多"}
        ],
        "stance_美国": [
            {"id": 22, "record_id": p2.id, "content": "反对观点样本", "claim_text": "反对观点明显"}
        ],
        "frame_overview": [
            {"id": 33, "record_id": p1.id, "content": "支持观点样本", "claim_text": "地缘政治框架明显"}
        ],
    }

    def _top_k(event_id: int, report_section: str) -> list[dict]:
        assert event_id == event.id
        return fake_top_k.get(report_section, [])

    compiler = FactCompiler()
    with (
        patch("sinopulse.engines.report.skills.fact_compiler.get_session", _test_get_session),
        patch("sinopulse.engines.report.skills.fact_compiler.get_top_k_for_section", side_effect=_top_k),
        patch(
            "sinopulse.engines.report.skills.fact_compiler.get_latest_human_review_metrics",
            return_value={
                "available": True,
                "human_batch_id": 88,
                "source_batch_id": batch.id,
                "reviewed_count": 20,
                "compared_count": 20,
                "matched_count": 17,
                "agreement_rate": 0.85,
                "by_label_type": {"sentiment": {"reviewed": 20, "compared": 20, "matched": 17, "agreement_rate": 0.85}},
            },
        ),
    ):
        facts_map = compiler.compile(event_id=event.id, sections=sections, batch_id=batch.id)

    assert "sentiment_overview" in facts_map
    assert "methodology" in facts_map
    assert "stance_美国" in facts_map
    assert "frame_overview" in facts_map

    sentiment_stats = facts_map["sentiment_overview"].statistics["sentiment_overview"]
    assert int(sentiment_stats["total_labeled"]) == 2
    assert int(sentiment_stats["distribution"]["positive"]["count"]) == 1
    assert float(sentiment_stats["distribution"]["positive"]["pct"]) == 50.0

    stance_stats = facts_map["stance_美国"].statistics["stance_美国"]
    assert stance_stats["target"] == "美国"
    assert int(stance_stats["distribution"]["support"]["count"]) == 1

    platform_stats = facts_map["cross_platform_comparison"].statistics["platform_overview"]
    assert int(platform_stats["sample_count_by_platform"]["weibo"]) == 1
    assert int(platform_stats["sample_count_by_platform"]["zhihu"]) == 1
    comparability_note = facts_map["cross_platform_comparison"].statistics.get("comparability_note")
    assert isinstance(comparability_note, str)
    assert "跨平台可比性声明" in comparability_note

    frame_stats = facts_map["frame_overview"].statistics["frame_overview"]
    assert int(frame_stats["total_labeled"]) == 2
    assert int(frame_stats["distribution"]["geopolitics"]["count"]) == 1
    assert int(frame_stats["distribution"]["economic_interest"]["count"]) == 1

    methodology_params = facts_map["methodology"].methodology_params or {}
    assert methodology_params["analysis_model_name"] == "test-model"
    assert int(methodology_params["analysis_llm_seed"]) == 1234
    assert int(methodology_params["processing_num_clusters"]) == 20
    assert bool(methodology_params["human_review_available"]) is True
    assert float(methodology_params["human_review_agreement_rate"]) == 0.85
    assert int(methodology_params["human_review_reviewed_count"]) == 20

    manifest = facts_map["sentiment_overview"].data_manifest
    assert any("不要编造清单之外的数据" in line for line in manifest)
    assert facts_map["sentiment_overview"].evidence_quotes[0]["record_id"] == p1.id


def test_fact_compiler_synthesis_section_fallbacks_to_all_evidence_sections(db_session: Session) -> None:
    """discussion 章节在无匹配 data_sources 时应回退到全部 evidence sections。"""
    event = _create_event(db_session)
    p1 = _create_post(
        db_session,
        event_id=event.id,
        platform="weibo",
        original_id="w1",
        is_sample=True,
        content="样本1",
    )
    p2 = _create_post(
        db_session,
        event_id=event.id,
        platform="zhihu",
        original_id="z1",
        is_sample=True,
        content="样本2",
    )
    batch = _create_batch(db_session, event.id)
    _create_result(
        db_session,
        batch_id=batch.id,
        record_id=p1.id,
        label_type="sentiment",
        label_value="positive",
    )
    _create_result(
        db_session,
        batch_id=batch.id,
        record_id=p2.id,
        label_type="sentiment",
        label_value="negative",
    )
    _create_evidence(db_session, event_id=event.id, section="sentiment_overview", record_id=p1.id)
    _create_evidence(db_session, event_id=event.id, section="stance_美国", record_id=p2.id)
    db_session.commit()

    SessionLocal = sessionmaker(bind=db_session.get_bind())

    @contextmanager
    def _test_get_session():
        with SessionLocal() as session:
            try:
                yield session
                session.commit()
            except Exception:
                session.rollback()
                raise

    top_k_map = {
        "sentiment_overview": [{"id": 1, "record_id": p1.id, "content": "样本1", "claim_text": "c1"}],
        "stance_美国": [{"id": 2, "record_id": p2.id, "content": "样本2", "claim_text": "c2"}],
    }

    def _top_k(event_id: int, report_section: str) -> list[dict]:
        assert event_id == event.id
        return top_k_map.get(report_section, [])

    compiler = FactCompiler()
    with (
        patch("sinopulse.engines.report.skills.fact_compiler.get_session", _test_get_session),
        patch("sinopulse.engines.report.skills.fact_compiler.get_top_k_for_section", side_effect=_top_k),
    ):
        facts_map = compiler.compile(
            event_id=event.id,
            batch_id=batch.id,
            sections=[{"section_id": "discussion", "data_sources": ["total_posts"]}],
        )

    quotes = facts_map["discussion"].evidence_quotes
    assert {int(item["id"]) for item in quotes} == {1, 2}
