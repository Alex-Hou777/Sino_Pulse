"""B站适配器测试。

全部使用 mock，不依赖真实 MediaCrawler 或 B站 Cookie。
覆盖：parse_bilibili_item、sanitize_raw_json、ingest_results、duplicate_skip。
"""

from __future__ import annotations

import json
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from sinopulse.engines.data_acquisition.collectors.bilibili_adapter import (
    BilibiliAdapter,
)
from sinopulse.models.author import Author
from sinopulse.models.comment import Comment
from sinopulse.models.database import Base
from sinopulse.models.event import Event
from sinopulse.models.post import Post


# ── 通用工�� ──────────────────────────────────


def _make_bilibili_item(**overrides) -> dict:
    """构造标准的 B站视频 JSONL 条目。"""
    item = {
        "note_id": "BV1xx411c7mD",
        "title": "中美贸易战最新进展解读",
        "desc": "本期视频详细分析中美贸易摩擦对全球经济的影响...",
        "content": "",
        "create_time": 1710840000,
        "liked_count": "5200",
        "comments_count": "890",
        "shared_count": "320",
        "view_count": "158000",
        "note_url": "https://www.bilibili.com/video/BV1xx411c7mD",
        "user_id": "bili_12345",
        "nickname": "B站测试用户",
        "source_keyword": "中美贸易战",
    }
    item.update(overrides)
    return item


def _make_bilibili_comment_item(**overrides) -> dict:
    """构造标准的 B站评论 JSONL 条目。"""
    item = {
        "comment_id": "rpid_001",
        "note_id": "BV1xx411c7mD",
        "content": "分析得很到位",
        "create_time": 1710840200,
        "liked_count": "66",
        "user_id": "bili_c_user_1",
        "nickname": "评论用户A",
    }
    item.update(overrides)
    return item


def _make_mock_get_session(db_engine):
    @contextmanager
    def mock_get_session():
        with Session(db_engine) as session:
            try:
                yield session
                session.commit()
            except Exception:
                session.rollback()
                raise
    return mock_get_session


_ADAPTER_MODULE = (
    "sinopulse.engines.data_acquisition.collectors.mediacrawler_adapter"
)


@pytest.fixture
def in_memory_db():
    db_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(db_engine)
    with Session(db_engine) as session:
        session.add(Event(name="测试事件", description="用于单测"))
        session.commit()
    return db_engine


def _create_post(session, *, event_id, original_id, content="测试主贴", platform="bilibili"):
    post = Post(
        event_id=event_id, platform=platform, original_id=original_id,
        content=content, source_type="crawled", likes=0, comments_count=0,
        reposts=0, views=0,
    )
    session.add(post)
    session.flush()
    return post


# ── 1. platform 属性 ──────────────────────────────────


def test_bilibili_adapter_platform():
    """BilibiliAdapter.platform 应为 bilibili。"""
    adapter = BilibiliAdapter(event_id=1, batch_id="test")
    assert adapter.platform == "bilibili"


# ── 2. 视频内容解析：title + desc ───────────────────────���──────────


def test_parse_bilibili_video_item():
    """B站视频：content 由 title + desc 拼接。"""
    adapter = BilibiliAdapter(event_id=1, batch_id="test_batch")
    item = _make_bilibili_item()

    post_data, author_data = adapter._parse_bilibili_item(item)

    assert author_data["platform"] == "bilibili"
    assert len(author_data["platform_uid_hash"]) == 64
    assert author_data["nickname"] == "B站测试用户"

    assert post_data["platform"] == "bilibili"
    assert post_data["original_id"] == "BV1xx411c7mD"
    assert "中美贸易战最新进展解读" in post_data["content"]
    assert "本期视频详细分析" in post_data["content"]
    assert post_data["likes"] == 5200
    assert post_data["comments_count"] == 890
    assert post_data["views"] == 158000
    assert post_data["source_type"] == "crawled"


# ── 3. 专栏文章解析：content 字段优先 ──────────────────────────────────


def test_parse_bilibili_article_item():
    """B站专栏文章：直接使用 content 字段。"""
    adapter = BilibiliAdapter(event_id=1, batch_id="test_batch")
    item = _make_bilibili_item(
        title="简短标题",
        content="这是一篇很长的专栏文章，详细分析了中美贸易摩擦的深层原因和可能的发展趋势...",
    )

    post_data, _ = adapter._parse_bilibili_item(item)

    # content 比 title 更长时优先使用 content
    assert post_data["content"].startswith("这是一篇很长的")
    assert "简短标题" not in post_data["content"]


# ── 4. _parse_item 分派正确 ──────────────────────────────────


def test_parse_item_dispatches_to_bilibili():
    """_parse_item 应分派到 _parse_bilibili_item。"""
    adapter = BilibiliAdapter(event_id=1, batch_id="test_batch")
    item = _make_bilibili_item()

    post_data, author_data = adapter._parse_item(item)

    assert post_data["platform"] == "bilibili"
    assert author_data["platform"] == "bilibili"


# ── 5. JSONL 入库 ─��────────────────────────────────


def test_ingest_bilibili_results(in_memory_db):
    """B站 JSONL 应正确写入 Post 和 Author。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)
        jsonl_dir = output_dir / "bilibili" / "search"
        jsonl_dir.mkdir(parents=True)

        items = [
            _make_bilibili_item(note_id="BV001", user_id="u_a"),
            _make_bilibili_item(note_id="BV002", user_id="u_b"),
            _make_bilibili_item(note_id="BV003", user_id="u_a"),
        ]
        (jsonl_dir / "1_contents.jsonl").write_text(
            "\n".join(json.dumps(i, ensure_ascii=False) for i in items),
            encoding="utf-8",
        )

        adapter = BilibiliAdapter(event_id=1, batch_id="bili_batch")
        adapter._start_time = datetime.now(timezone.utc)

        with patch(
            f"{_ADAPTER_MODULE}.get_session",
            _make_mock_get_session(in_memory_db),
        ):
            fetched, stored, skipped, authors, errors = adapter._ingest_results(output_dir)

    assert fetched == 3
    assert stored == 3
    assert skipped == 0
    assert authors == 2
    assert len(errors) == 0

    with Session(in_memory_db) as session:
        posts = session.query(Post).all()
        assert len(posts) == 3
        assert all(p.platform == "bilibili" for p in posts)
        assert session.query(Author).count() == 2


# ��─ 6. 重复跳过 ──────────────────────────────────


def test_bilibili_duplicate_skip(in_memory_db):
    """重复 (platform, original_id) 应���过。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)
        jsonl_dir = output_dir / "bilibili" / "search"
        jsonl_dir.mkdir(parents=True)

        items = [
            _make_bilibili_item(note_id="BV_dup", user_id="u_x"),
            _make_bilibili_item(note_id="BV_dup", user_id="u_x"),
            _make_bilibili_item(note_id="BV_new", user_id="u_y"),
        ]
        (jsonl_dir / "1_contents.jsonl").write_text(
            "\n".join(json.dumps(i, ensure_ascii=False) for i in items),
            encoding="utf-8",
        )

        adapter = BilibiliAdapter(event_id=1, batch_id="bili_dup")
        adapter._start_time = datetime.now(timezone.utc)

        with patch(
            f"{_ADAPTER_MODULE}.get_session",
            _make_mock_get_session(in_memory_db),
        ):
            fetched, stored, skipped, authors, errors = adapter._ingest_results(output_dir)

    assert fetched == 3
    assert stored == 2
    assert skipped == 1


# ── 7. 评论入库 ──────────────────────────────────


def test_ingest_bilibili_comment_results(in_memory_db):
    """B站评论 JSONL 应正确写入 Comment 和 Author。"""
    with Session(in_memory_db) as session:
        event = session.query(Event).first()
        _create_post(session, event_id=event.id, original_id="BV1xx411c7mD")
        session.commit()

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)
        jsonl_dir = output_dir / "bilibili" / "comment"
        jsonl_dir.mkdir(parents=True)
        items = [
            _make_bilibili_comment_item(comment_id="c1", user_id="u1"),
            _make_bilibili_comment_item(comment_id="c2", user_id="u2"),
            _make_bilibili_comment_item(comment_id="c3", user_id="u1"),
        ]
        (jsonl_dir / "comments.jsonl").write_text(
            "\n".join(json.dumps(i, ensure_ascii=False) for i in items),
            encoding="utf-8",
        )

        adapter = BilibiliAdapter(event_id=1, batch_id="bili_cmt")

        with patch(
            f"{_ADAPTER_MODULE}.get_session",
            _make_mock_get_session(in_memory_db),
        ):
            fetched, stored, skipped, authors, errors = adapter._ingest_comment_results(
                output_dir=output_dir,
                post_id_map={"BV1xx411c7mD": 1},
            )

    assert fetched == 3
    assert stored == 3
    assert authors == 2

    with Session(in_memory_db) as session:
        assert session.query(Comment).count() == 3
