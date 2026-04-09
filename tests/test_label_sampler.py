"""Label Sampler 单元测试。"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from sinopulse.engines.political_analysis.skills.label_sampler import (
    build_review_sample,
    export_review_sample_csv,
    get_latest_human_review_metrics,
    import_human_review_rows,
    label_options,
)
from sinopulse.models.analysis_batch import AnalysisBatch
from sinopulse.models.analysis_result import AnalysisResult
from sinopulse.models.author import Author  # noqa: F401
from sinopulse.models.database import Base
from sinopulse.models.event import Event
from sinopulse.models.post import Post


def _make_session() -> Session:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    return SessionLocal()


def _create_event(session: Session) -> Event:
    event = Event(
        name="label-sampler-test",
        description="单测事件",
        status="active",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    session.add(event)
    session.flush()
    return event


def _create_post(session: Session, event_id: int, idx: int) -> Post:
    row = Post(
        event_id=event_id,
        platform="weibo" if idx % 2 == 0 else "zhihu",
        original_id=f"oid-{idx}",
        content=f"样本文本-{idx}",
        clean_content=f"清洗样本文本-{idx}",
        is_duplicate=False,
        is_noise=False,
        is_sample=True,
    )
    session.add(row)
    session.flush()
    return row


def _create_batch(session: Session, event_id: int, mode: str = "standard") -> AnalysisBatch:
    batch = AnalysisBatch(
        event_id=event_id,
        mode=mode,
        model_name="test-model",
        prompt_version="v0.3.0",
        llm_seed=42,
        total_analyzed=0,
    )
    session.add(batch)
    session.flush()
    return batch


def _create_sentiment_result(
    session: Session,
    batch_id: int,
    post_id: int,
    label: str,
    confidence: float,
) -> AnalysisResult:
    result = AnalysisResult(
        record_type="post",
        record_id=post_id,
        label_type="sentiment",
        label_value=label,
        target=None,
        confidence=confidence,
        model_name="test-model",
        prompt_version="v0.3.0",
        batch_id=batch_id,
        is_inferred=False,
    )
    session.add(result)
    session.flush()
    return result


def test_build_review_sample_and_export(tmp_path) -> None:
    session = _make_session()
    try:
        event = _create_event(session)
        batch = _create_batch(session, event.id)

        for idx in range(12):
            post = _create_post(session, event.id, idx)
            label = "positive" if idx % 3 else "negative"
            confidence = 0.6 if idx < 5 else 0.95
            _create_sentiment_result(session, batch.id, post.id, label=label, confidence=confidence)

        session.commit()

        SessionLocal = sessionmaker(bind=session.get_bind())

        @contextmanager
        def _test_get_session():
            with SessionLocal() as s:
                try:
                    yield s
                    s.commit()
                except Exception:
                    s.rollback()
                    raise

        from unittest.mock import patch

        with patch("sinopulse.engines.political_analysis.skills.label_sampler.get_session", _test_get_session):
            sampling = build_review_sample(
                event_id=event.id,
                label_type="sentiment",
                config={
                    "total_sample_size": 10,
                    "low_confidence_ratio": 0.4,
                    "stratified_ratio": 0.4,
                    "random_ratio": 0.2,
                    "confidence_threshold": 0.8,
                },
                seed=7,
            )

            assert sampling.sampled == 10
            assert sampling.total_candidates == 12
            assert sampling.low_confidence_sampled == 4
            assert len(sampling.records) == 10

            out = tmp_path / "label_sample.csv"
            export_path = export_review_sample_csv(sampling=sampling, output_path=out)
            assert export_path.exists()
            text = export_path.read_text(encoding="utf-8-sig")
            assert "id,record_id,content,llm_label,confidence" in text
    finally:
        bind = session.get_bind()
        session.close()
        Base.metadata.drop_all(bind)


def test_import_human_review_rows_and_metrics() -> None:
    session = _make_session()
    try:
        event = _create_event(session)
        llm_batch = _create_batch(session, event.id)

        source_results: list[AnalysisResult] = []
        labels = ["positive", "negative", "neutral", "positive"]
        for idx, label in enumerate(labels):
            post = _create_post(session, event.id, idx)
            source_results.append(
                _create_sentiment_result(
                    session,
                    llm_batch.id,
                    post.id,
                    label=label,
                    confidence=0.75,
                )
            )

        session.commit()

        rows = [
            {"id": source_results[0].id, "human_label": "positive"},
            {"id": source_results[1].id, "human_label": "negative"},
            {"id": source_results[2].id, "human_label": "positive"},
            {"id": source_results[3].id, "review_action": "confirm", "llm_label": "positive"},
        ]

        SessionLocal = sessionmaker(bind=session.get_bind())

        @contextmanager
        def _test_get_session():
            with SessionLocal() as s:
                try:
                    yield s
                    s.commit()
                except Exception:
                    s.rollback()
                    raise

        from unittest.mock import patch

        with patch("sinopulse.engines.political_analysis.skills.label_sampler.get_session", _test_get_session):
            imported = import_human_review_rows(event_id=event.id, rows=rows)
            assert imported.inserted_rows == 4
            assert imported.reviewed_rows == 4
            assert imported.agreement.agreement_rate == 0.75
            assert len(imported.human_batch_ids) == 1

            metrics = get_latest_human_review_metrics(event_id=event.id)
            assert metrics["available"] is True
            assert metrics["source_batch_id"] == llm_batch.id
            assert metrics["reviewed_count"] == 4
            assert metrics["compared_count"] == 4
            assert metrics["matched_count"] == 3
            assert metrics["agreement_rate"] == 0.75

        with SessionLocal() as verify_session:
            batches = list(
                verify_session.scalars(
                    select(AnalysisBatch).where(
                        AnalysisBatch.event_id == event.id,
                        AnalysisBatch.mode == "human_review",
                    )
                ).all()
            )
            assert len(batches) == 1
            human_batch_id = int(batches[0].id)

            human_results = list(
                verify_session.scalars(
                    select(AnalysisResult).where(
                        AnalysisResult.batch_id == human_batch_id,
                        AnalysisResult.model_name == "human_reviewer",
                    )
                ).all()
            )
            assert len(human_results) == 4
    finally:
        bind = session.get_bind()
        session.close()
        Base.metadata.drop_all(bind)


def test_label_options_supports_frame() -> None:
    assert "economic_interest" in label_options("frame")
    assert "other:其他框架" in label_options("frame")
