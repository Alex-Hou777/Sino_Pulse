"""Citation formatter 单元测试。"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from unittest.mock import patch

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from sinopulse.engines.report.skills.citation_formatter import (
    build_citation_entries,
    format_social_media_citation,
    normalize_citation_style,
    render_citations_markdown,
)
from sinopulse.models.author import Author
from sinopulse.models.database import Base
from sinopulse.models.event import Event
from sinopulse.models.post import Post


def _build_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    return SessionLocal(), SessionLocal


def test_format_social_media_citation_styles() -> None:
    dt = datetime(2026, 4, 6, tzinfo=timezone.utc)
    apa = format_social_media_citation(
        style="apa7",
        author="张三",
        platform="weibo",
        publish_time=dt,
        content_excerpt="这是内容片段",
    )
    gbt = format_social_media_citation(
        style="gbt7714",
        author="张三",
        platform="weibo",
        publish_time=dt,
        content_excerpt="这是内容片段",
    )
    assert "[weibo]" in apa
    assert "[Social media post]" in apa
    assert "[EB/OL]" in gbt
    assert "2026-04-06" in gbt


def test_build_citation_entries_from_db() -> None:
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
        event = Event(name="citation-test")
        session.add(event)
        session.flush()

        author = Author(platform="weibo", platform_uid_hash="u1", nickname="测试作者")
        session.add(author)
        session.flush()

        post = Post(
            event_id=event.id,
            author_id=author.id,
            platform="weibo",
            original_id="p1",
            content="这是一个很长很长的文本内容用于测试引用格式生成是否正确",
            publish_time=datetime(2026, 4, 6, tzinfo=timezone.utc),
            url="https://example.com/post/1",
            source_type="crawled",
            likes=0,
            comments_count=0,
            reposts=0,
            views=0,
        )
        session.add(post)
        session.commit()

        with patch(
            "sinopulse.engines.report.skills.citation_formatter.get_session",
            _test_get_session,
        ):
            entries = build_citation_entries(
                event_id=event.id,
                record_ids=[post.id],
                style="apa",
            )

        assert len(entries) == 1
        assert entries[0].record_id == post.id
        assert entries[0].style == "apa7"
        assert "测试作者" in entries[0].text

        markdown = render_citations_markdown(entries, include_record_id=True)
        assert "1." in markdown
        assert f"record_id={post.id}" in markdown
    finally:
        engine = session.get_bind()
        session.close()
        Base.metadata.drop_all(engine)


def test_normalize_citation_style() -> None:
    assert normalize_citation_style("apa") == "apa7"
    assert normalize_citation_style("gb/t") == "gbt7714"
    assert normalize_citation_style("unknown") == "apa7"
