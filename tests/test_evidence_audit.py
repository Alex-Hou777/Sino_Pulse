"""Engine 5 — Evidence Audit 单元测试。

测试策略：
- 内存 SQLite，完整 ORM 写入 / 读取
- 覆盖：结论聚合、Top-K 截断、claim 文本生成、coverage 计算、
  audit() 流程、get_top_k_for_section()
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from sinopulse.models.analysis_batch import AnalysisBatch
from sinopulse.models.analysis_result import AnalysisResult
from sinopulse.models.author import Author  # noqa: F401
from sinopulse.models.database import Base
from sinopulse.models.event import Event
from sinopulse.models.evidence import EvidenceLink
from sinopulse.models.post import Post

from sinopulse.engines.evidence_audit.linker import (
    ConclusionGroup,
    EvidencePackage,
    _aggregate_conclusions,
    _generate_claim_text,
    _select_top_k,
    _write_evidence_links,
)


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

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


def _create_event(session: Session, name: str = "test-event") -> Event:
    event = Event(
        name=name, description="unit-test", status="active",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    session.add(event)
    session.flush()
    return event


def _create_post(session: Session, event_id: int, content: str = "测试内容", **kwargs) -> Post:
    post = Post(
        event_id=event_id,
        platform="weibo",
        original_id=f"test_{id(content)}_{kwargs.get('cluster_id', '')}",
        content=content,
        clean_content=content,
        is_duplicate=False,
        is_noise=False,
        is_sample=True,
        **kwargs,
    )
    session.add(post)
    session.flush()
    return post


def _create_batch(session: Session, event_id: int) -> AnalysisBatch:
    batch = AnalysisBatch(
        event_id=event_id,
        mode="standard",
        model_name="test-model",
        prompt_version="v0.1.0",
        total_analyzed=0,
    )
    session.add(batch)
    session.flush()
    return batch


def _create_result(
    session: Session, batch_id: int, record_id: int,
    label_type: str, label_value: str, target: str | None = None,
    confidence: float = 0.8,
) -> AnalysisResult:
    result = AnalysisResult(
        record_type="post",
        record_id=record_id,
        label_type=label_type,
        label_value=label_value,
        target=target,
        confidence=confidence,
        model_name="test-model",
        prompt_version="v0.1.0",
        batch_id=batch_id,
        is_inferred=False,
    )
    session.add(result)
    session.flush()
    return result


# ------------------------------------------------------------------
# 测试 1 — _aggregate_conclusions：按 (label_type, label_value, target) 聚合
# ------------------------------------------------------------------

def test_aggregate_conclusions_groups_correctly(db_session: Session) -> None:
    """相同 label 组合应聚合为一个 ConclusionGroup。"""
    event = _create_event(db_session)
    batch = _create_batch(db_session, event.id)
    p1 = _create_post(db_session, event.id, "内容1")
    p2 = _create_post(db_session, event.id, "内容2")

    r1 = _create_result(db_session, batch.id, p1.id, "sentiment", "positive", confidence=0.9)
    r2 = _create_result(db_session, batch.id, p2.id, "sentiment", "positive", confidence=0.7)
    r3 = _create_result(db_session, batch.id, p1.id, "sentiment", "negative", confidence=0.6)

    posts_map = {p1.id: p1, p2.id: p2}
    conclusions = _aggregate_conclusions([r1, r2, r3], posts_map)

    # 2 个结论组：positive(2条) + negative(1条)
    assert len(conclusions) == 2
    positive_group = next(g for g in conclusions if g.label_value == "positive")
    assert positive_group.sample_count == 2
    assert set(positive_group.all_record_ids) == {p1.id, p2.id}


# ------------------------------------------------------------------
# 测试 2 — _select_top_k：样本 <= k 时全部入选
# ------------------------------------------------------------------

def test_select_top_k_all_when_small(db_session: Session) -> None:
    """样本数 <= k 时应全部入选。"""
    event = _create_event(db_session)
    batch = _create_batch(db_session, event.id)
    p1 = _create_post(db_session, event.id, "小样本1")
    p2 = _create_post(db_session, event.id, "小样本2")

    r1 = _create_result(db_session, batch.id, p1.id, "sentiment", "neutral", confidence=0.8)
    r2 = _create_result(db_session, batch.id, p2.id, "sentiment", "neutral", confidence=0.6)

    group = ConclusionGroup(
        label_type="sentiment", label_value="neutral", target=None,
        report_section="sentiment_overview", claim_text="", sample_count=2,
        all_record_ids=[p1.id, p2.id],
    )
    posts_map = {p1.id: p1, p2.id: p2}

    top_k = _select_top_k(group, [r1, r2], posts_map, k=5)
    assert set(top_k) == {p1.id, p2.id}


# ------------------------------------------------------------------
# 测试 3 — _select_top_k：样本 > k 时截断为 k
# ------------------------------------------------------------------

def test_select_top_k_truncates(db_session: Session) -> None:
    """样本数 > k 时应截断到 k 条。"""
    event = _create_event(db_session)
    batch = _create_batch(db_session, event.id)

    posts = []
    results = []
    for i in range(8):
        p = _create_post(db_session, event.id, f"样本{i}", cluster_id=f"c{i % 2}")
        posts.append(p)
        r = _create_result(db_session, batch.id, p.id, "sentiment", "positive",
                           confidence=0.5 + i * 0.05)
        results.append(r)

    posts_map = {p.id: p for p in posts}
    group = ConclusionGroup(
        label_type="sentiment", label_value="positive", target=None,
        report_section="sentiment_overview", claim_text="", sample_count=8,
        all_record_ids=[p.id for p in posts],
    )

    top_k = _select_top_k(group, results, posts_map, k=5)
    assert len(top_k) == 5


# ------------------------------------------------------------------
# 测试 4 — _generate_claim_text：sentiment 类型
# ------------------------------------------------------------------

def test_generate_claim_text_sentiment() -> None:
    """sentiment 结论应生成包含百分比的中文描述。"""
    group = ConclusionGroup(
        label_type="sentiment", label_value="positive", target=None,
        report_section="sentiment_overview", claim_text="",
        sample_count=3, all_record_ids=[1, 2, 3],
    )
    group.total_for_pct = 10

    text = _generate_claim_text(group)
    assert "正面" in text
    assert "30.0%" in text
    assert "10" in text


# ------------------------------------------------------------------
# 测试 5 — _generate_claim_text：stance 类型
# ------------------------------------------------------------------

def test_generate_claim_text_stance() -> None:
    """stance 结论应包含 target 名称和立场中文。"""
    group = ConclusionGroup(
        label_type="stance", label_value="support", target="中国",
        report_section="stance_中国", claim_text="",
        sample_count=5, all_record_ids=[1, 2, 3, 4, 5],
    )
    group.total_for_pct = 10

    text = _generate_claim_text(group)
    assert "中国" in text
    assert "支持" in text
    assert "50.0%" in text


# ------------------------------------------------------------------
# 测试 6 — audit() 全流程（mock get_session）
# ------------------------------------------------------------------

def test_audit_full_flow(db_session: Session) -> None:
    """audit() 应返回 EvidencePackage，且 EvidenceLink 写入数据库。"""
    event = _create_event(db_session)
    batch = _create_batch(db_session, event.id)
    p1 = _create_post(db_session, event.id, "正面评论")
    p2 = _create_post(db_session, event.id, "负面评论")

    _create_result(db_session, batch.id, p1.id, "sentiment", "positive", confidence=0.9)
    _create_result(db_session, batch.id, p2.id, "sentiment", "negative", confidence=0.8)
    db_session.commit()

    from contextlib import contextmanager

    @contextmanager
    def _mock_get_session():
        yield db_session

    with patch("sinopulse.engines.evidence_audit.linker.get_session", _mock_get_session), \
         patch("sinopulse.engines.evidence_audit.engine.get_session", _mock_get_session):
        from sinopulse.engines.evidence_audit.engine import audit
        package = audit(event_id=event.id, batch_id=batch.id)

    assert isinstance(package, EvidencePackage)
    assert package.event_id == event.id
    assert len(package.conclusions) == 2
    assert package.total_links > 0
    assert package.coverage == 1.0


# ------------------------------------------------------------------
# 测试 7 — audit() 无 AnalysisBatch 应抛 ValueError
# ------------------------------------------------------------------

def test_audit_no_batch_raises(db_session: Session) -> None:
    """event 无 AnalysisBatch 时应抛 ValueError。"""
    event = _create_event(db_session)
    db_session.commit()

    from contextlib import contextmanager

    @contextmanager
    def _mock_get_session():
        yield db_session

    with patch("sinopulse.engines.evidence_audit.linker.get_session", _mock_get_session), \
         patch("sinopulse.engines.evidence_audit.engine.get_session", _mock_get_session):
        from sinopulse.engines.evidence_audit.engine import audit
        with pytest.raises(ValueError, match="无可用 AnalysisBatch"):
            audit(event_id=event.id)


# ------------------------------------------------------------------
# 测试 8 — coverage 计算：无结果时 coverage=0
# ------------------------------------------------------------------

def test_audit_empty_results(db_session: Session) -> None:
    """batch 无 AnalysisResult 时 conclusions 为空，coverage=0。"""
    event = _create_event(db_session)
    batch = _create_batch(db_session, event.id)
    db_session.commit()

    from contextlib import contextmanager

    @contextmanager
    def _mock_get_session():
        yield db_session

    with patch("sinopulse.engines.evidence_audit.linker.get_session", _mock_get_session), \
         patch("sinopulse.engines.evidence_audit.engine.get_session", _mock_get_session):
        from sinopulse.engines.evidence_audit.engine import audit
        package = audit(event_id=event.id, batch_id=batch.id)

    assert package.conclusions == []
    assert package.total_links == 0
    assert package.coverage == 0.0


def test_write_evidence_links_adds_synthesis_sections(db_session: Session) -> None:
    """写库时应同步补齐 cross_platform_comparison / trend_analysis 证据链。"""
    event = _create_event(db_session)
    p1 = _create_post(db_session, event.id, "样本1")
    p2 = _create_post(db_session, event.id, "样本2")
    db_session.commit()

    group = ConclusionGroup(
        label_type="sentiment",
        label_value="positive",
        target=None,
        report_section="sentiment_overview",
        claim_text="正面情感占优",
        sample_count=2,
        top_k_ids=[p1.id],
        all_record_ids=[p1.id, p2.id],
    )

    from contextlib import contextmanager

    @contextmanager
    def _mock_get_session():
        yield db_session

    with patch("sinopulse.engines.evidence_audit.linker.get_session", _mock_get_session):
        written = _write_evidence_links(event_id=event.id, conclusions=[group])
    db_session.commit()

    rows = list(
        db_session.query(EvidenceLink)
        .filter(EvidenceLink.event_id == event.id)
        .all()
    )
    sections = {row.report_section for row in rows}
    assert written == 6
    assert "sentiment_overview" in sections
    assert "cross_platform_comparison" in sections
    assert "trend_analysis" in sections
