"""知乎适配器测试。

全部使用 mock，不依��真实 MediaCrawler 或知乎 Cookie。
覆盖：parse_zhihu_item、ingest_results、duplicate_skip、评论入库。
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

from sinopulse.engines.data_acquisition.collectors.zhihu_adapter import (
    ZhihuAdapter,
)
from sinopulse.models.author import Author
from sinopulse.models.comment import Comment
from sinopulse.models.database import Base
from sinopulse.models.event import Event
from sinopulse.models.post import Post


# ── 通用工具 ──────────────────────────────────


def _make_zhihu_item(**overrides) -> dict:
    """构造标准的知乎回答 JSONL 条目。"""
    item = {
        "note_id": "zhihu_ans_12345",
        "title": "如何看待中美贸易战的最新发展",
        "content": "从经济学角度分析，中美贸易摩擦本质上是两个大国在全球化进程中的结构性矛盾...",
        "create_time": 1710840000,
        "liked_count": "3800",
        "voteup_count": "3800",
        "comments_count": "456",
        "view_count": "89000",
        "note_url": "https://www.zhihu.com/question/123456/answer/12345",
        "user_id": "zhihu_user_001",
        "nickname": "知乎测试用户",
        "source_keyword": "中美贸易战",
    }
    item.update(overrides)
    return item


def _make_zhihu_comment_item(**overrides) -> dict:
    """构造标准的知乎评论 JSONL 条目。"""
    item = {
        "comment_id": "zh_cmt_001",
        "note_id": "zhihu_ans_12345",
        "content": "分析得非常透彻",
        "create_time": 1710840200,
        "liked_count": "42",
        "user_id": "zh_c_user_1",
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


def _create_post(session, *, event_id, original_id, content="测试主贴", platform="zhihu"):
    post = Post(
        event_id=event_id, platform=platform, original_id=original_id,
        content=content, source_type="crawled", likes=0, comments_count=0,
        reposts=0, views=0,
    )
    session.add(post)
    session.flush()
    return post


# ── 1. platform 属性 ──────────────────────────────────


def test_zhihu_adapter_platform():
    """ZhihuAdapter.platform 应为 zhihu。"""
    adapter = ZhihuAdapter(event_id=1, batch_id="test")
    assert adapter.platform == "zhihu"


# ── 2. 回答解析：question_title + content ──────────────────────────────────


def test_parse_zhihu_answer_item():
    """知乎回答：content 由 question_title + content 拼接。"""
    adapter = ZhihuAdapter(event_id=1, batch_id="test_batch")
    item = _make_zhihu_item()

    post_data, author_data = adapter._parse_zhihu_item(item)

    assert author_data["platform"] == "zhihu"
    assert len(author_data["platform_uid_hash"]) == 64
    assert author_data["nickname"] == "知乎测试用户"

    assert post_data["platform"] == "zhihu"
    assert post_data["original_id"] == "zhihu_ans_12345"
    # 回答格式：【问题标题】\n回答内容
    assert "如何看待中美贸易战" in post_data["content"]
    assert "从经济学角度分析" in post_data["content"]
    assert post_data["likes"] == 3800
    assert post_data["comments_count"] == 456
    assert post_data["reposts"] == 0  # 知乎无转发
    assert post_data["views"] == 89000


# ── 3. 文章解析：无 title 时直接用 content ──────────────────────────────────


def test_parse_zhihu_article_no_title():
    """知乎想法/文章无 title 时直接用 content。"""
    adapter = ZhihuAdapter(event_id=1, batch_id="test_batch")
    item = _make_zhihu_item(title="", content="这是一条知乎想法...")

    post_data, _ = adapter._parse_zhihu_item(item)

    assert post_data["content"] == "这是一条知乎想法..."
    assert "【" not in post_data["content"]


# ── 4. _parse_item 分派正确 ──────────────────────────────────


def test_parse_item_dispatches_to_zhihu():
    """_parse_item 应分派到 _parse_zhihu_item。"""
    adapter = ZhihuAdapter(event_id=1, batch_id="test_batch")
    item = _make_zhihu_item()

    post_data, author_data = adapter._parse_item(item)

    assert post_data["platform"] == "zhihu"
    assert author_data["platform"] == "zhihu"


# ── 5. JSONL 入库 ──────────────────────────────────


def test_ingest_zhihu_results(in_memory_db):
    """知乎 JSONL 应正确写入 Post 和 Author。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)
        jsonl_dir = output_dir / "zhihu" / "search"
        jsonl_dir.mkdir(parents=True)

        items = [
            _make_zhihu_item(note_id="ans_001", user_id="u_a"),
            _make_zhihu_item(note_id="ans_002", user_id="u_b"),
            _make_zhihu_item(note_id="ans_003", user_id="u_a"),
        ]
        (jsonl_dir / "1_contents.jsonl").write_text(
            "\n".join(json.dumps(i, ensure_ascii=False) for i in items),
            encoding="utf-8",
        )

        adapter = ZhihuAdapter(event_id=1, batch_id="zh_batch")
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
        assert all(p.platform == "zhihu" for p in posts)
        assert session.query(Author).count() == 2


# ── 6. 重复跳过 ──────────────────────────────────


def test_zhihu_duplicate_skip(in_memory_db):
    """重复 (platform, original_id) 应跳过。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)
        jsonl_dir = output_dir / "zhihu" / "search"
        jsonl_dir.mkdir(parents=True)

        items = [
            _make_zhihu_item(note_id="ans_dup", user_id="u_x"),
            _make_zhihu_item(note_id="ans_dup", user_id="u_x"),
            _make_zhihu_item(note_id="ans_new", user_id="u_y"),
        ]
        (jsonl_dir / "1_contents.jsonl").write_text(
            "\n".join(json.dumps(i, ensure_ascii=False) for i in items),
            encoding="utf-8",
        )

        adapter = ZhihuAdapter(event_id=1, batch_id="zh_dup")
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


def test_ingest_zhihu_comment_results(in_memory_db):
    """知乎评论 JSONL 应正确写入 Comment 和 Author。"""
    with Session(in_memory_db) as session:
        event = session.query(Event).first()
        _create_post(session, event_id=event.id, original_id="zhihu_ans_12345")
        session.commit()

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)
        jsonl_dir = output_dir / "zhihu" / "comment"
        jsonl_dir.mkdir(parents=True)
        items = [
            _make_zhihu_comment_item(comment_id="c1", user_id="u1"),
            _make_zhihu_comment_item(comment_id="c2", user_id="u2"),
            _make_zhihu_comment_item(comment_id="c3", user_id="u1"),
        ]
        (jsonl_dir / "comments.jsonl").write_text(
            "\n".join(json.dumps(i, ensure_ascii=False) for i in items),
            encoding="utf-8",
        )

        adapter = ZhihuAdapter(event_id=1, batch_id="zh_cmt")

        with patch(
            f"{_ADAPTER_MODULE}.get_session",
            _make_mock_get_session(in_memory_db),
        ):
            fetched, stored, skipped, authors, errors = adapter._ingest_comment_results(
                output_dir=output_dir,
                post_id_map={"zhihu_ans_12345": 1},
            )

    assert fetched == 3
    assert stored == 3
    assert authors == 2

    with Session(in_memory_db) as session:
        assert session.query(Comment).count() == 3


# ── 8. voteup_count 映射 ──────────────────────────────────


def test_zhihu_voteup_maps_to_likes():
    """知乎 voteup_count 应映射到 likes。"""
    adapter = ZhihuAdapter(event_id=1, batch_id="test")
    item = _make_zhihu_item(liked_count="0", voteup_count="2500")

    post_data, _ = adapter._parse_zhihu_item(item)

    # voteup_count 作为 fallback
    assert post_data["likes"] == 2500
