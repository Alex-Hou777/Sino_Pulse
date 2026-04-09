"""Platform comparability 与平台采集质量指标测试。"""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from sinopulse.engines.report.skills.platform_comparability import (
    compute_platform_crawl_metrics,
    generate_comparability_note,
    persist_platform_crawl_metrics,
    serialize_platform_metrics,
)
from sinopulse.models.comment import Comment
from sinopulse.models.crawl_log import CrawlLog
from sinopulse.models.database import Base
from sinopulse.models.event import Event
from sinopulse.models.post import Post


def _build_session() -> tuple[Session, sessionmaker]:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    return SessionLocal(), SessionLocal


def test_generate_comparability_note() -> None:
    note = generate_comparability_note(["wb", "zhihu", "douyin"])
    assert "跨平台可比性声明" in note
    assert "weibo" in note
    assert "zhihu" in note
    assert "douyin" in note
    assert "平台内分布比较" in note


def test_platform_metrics_compute_and_persist() -> None:
    session, SessionLocal = _build_session()

    @contextmanager
    def _test_get_session():
        with SessionLocal() as s:
            try:
                yield s
                s.commit()
            except Exception:
                s.rollback()
                raise

    try:
        event = Event(name="platform-metrics-test", description="test")
        session.add(event)
        session.flush()

        batch_id = "evt1_20260406_120000"
        now = datetime.now(timezone.utc)

        session.add_all(
            [
                CrawlLog(
                    batch_id=batch_id,
                    event_id=event.id,
                    platform="weibo",
                    keyword="关税",
                    start_time=now,
                    end_time=now + timedelta(seconds=10),
                    total_fetched=100,
                    total_stored=80,
                    error_count=0,
                ),
                CrawlLog(
                    batch_id=batch_id,
                    event_id=event.id,
                    platform="weibo",
                    keyword="贸易",
                    start_time=now + timedelta(seconds=20),
                    end_time=now + timedelta(seconds=40),
                    total_fetched=0,
                    total_stored=0,
                    error_count=1,
                    error_messages='["MediaCrawler 子进程超时（1800秒）"]',
                ),
                CrawlLog(
                    batch_id=batch_id,
                    event_id=event.id,
                    platform="douyin",
                    keyword="关税",
                    start_time=now,
                    end_time=now + timedelta(seconds=12),
                    total_fetched=20,
                    total_stored=15,
                    error_count=0,
                ),
                CrawlLog(
                    batch_id=batch_id,
                    event_id=event.id,
                    platform="douyin",
                    keyword="comments",
                    start_time=now + timedelta(seconds=20),
                    end_time=now + timedelta(seconds=28),
                    total_fetched=12,
                    total_stored=5,
                    error_count=0,
                ),
            ]
        )
        session.flush()

        w1 = Post(
            event_id=event.id,
            platform="weibo",
            original_id="w1",
            content="微博文本A",
            crawl_batch_id=batch_id,
            is_duplicate=False,
            is_noise=False,
            source_type="crawled",
        )
        w2 = Post(
            event_id=event.id,
            platform="weibo",
            original_id="w2",
            content="微博文本B更长一些",
            crawl_batch_id=batch_id,
            is_duplicate=True,
            is_noise=False,
            source_type="crawled",
        )
        w3 = Post(
            event_id=event.id,
            platform="weibo",
            original_id="w3",
            content="微博文本C",
            crawl_batch_id=batch_id,
            is_duplicate=False,
            is_noise=True,
            source_type="crawled",
        )
        d1 = Post(
            event_id=event.id,
            platform="douyin",
            original_id="d1",
            content="短视频文案A",
            crawl_batch_id=batch_id,
            is_duplicate=False,
            is_noise=False,
            source_type="crawled",
        )
        d2 = Post(
            event_id=event.id,
            platform="douyin",
            original_id="d2",
            content="短视频文案B更长",
            crawl_batch_id=batch_id,
            is_duplicate=False,
            is_noise=False,
            source_type="crawled",
        )
        session.add_all([w1, w2, w3, d1, d2])
        session.flush()

        session.add(Comment(post_id=w1.id, content="评论1", platform="weibo"))
        session.add(Comment(post_id=d1.id, content="抖音评论", platform="douyin"))
        session.commit()

        with patch(
            "sinopulse.engines.report.skills.platform_comparability.get_session",
            _test_get_session,
        ):
            metrics = compute_platform_crawl_metrics(
                event_id=event.id,
                crawl_batch_id=batch_id,
            )
            serialized = serialize_platform_metrics(metrics)

            assert set(serialized.keys()) == {"douyin", "weibo"}
            assert serialized["weibo"]["crawl_success_rate"] == 0.5
            assert serialized["weibo"]["effective_kept_rate"] == 0.8
            assert serialized["weibo"]["timeout_rate"] == 0.5
            assert serialized["weibo"]["dedup_rate"] == 0.3333
            assert serialized["weibo"]["noise_rate"] == 0.3333

            assert serialized["douyin"]["crawl_success_rate"] == 1.0
            assert serialized["douyin"]["effective_kept_rate"] == 0.75
            assert serialized["douyin"]["comment_availability_rate"] == 1.0

            persisted = persist_platform_crawl_metrics(
                event_id=event.id,
                crawl_batch_id=batch_id,
                metrics_map=metrics,
            )
            assert set(persisted.keys()) == {"douyin", "weibo"}

        with Session(session.bind) as verify_session:
            rows = list(
                verify_session.scalars(
                    select(CrawlLog).where(
                        CrawlLog.event_id == event.id,
                        CrawlLog.batch_id == batch_id,
                    )
                ).all()
            )
            assert len(rows) == 4
            assert all(row.metrics_json for row in rows)
            payload = json.loads(rows[0].metrics_json or "{}")
            assert "platform" in payload
            assert "effective_kept_rate" in payload
    finally:
        engine = session.get_bind()
        session.close()
        Base.metadata.drop_all(engine)
