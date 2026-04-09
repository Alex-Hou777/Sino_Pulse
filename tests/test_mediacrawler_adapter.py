"""MediaCrawler 适配器测试。

全部使用 mock，不依赖真实 MediaCrawler 或微博 Cookie。
覆盖：preflight_check、build_command、parse_weibo_item、
sanitize_raw_json、ingest_results、duplicate_skip。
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

from sinopulse.engines.data_acquisition.collectors.mediacrawler_adapter import (
    MediaCrawlerAdapter,
)
from sinopulse.models.author import Author
from sinopulse.models.comment import Comment
from sinopulse.models.database import Base
from sinopulse.models.event import Event
from sinopulse.models.post import Post


# ── 通用工具 ──────────────────────────────────


def _make_weibo_item(**overrides) -> dict:
    """构造标准的微博 JSONL 条目。"""
    item = {
        "note_id": "5138135719926291",
        "content": "中美贸易战对全球供应链的影响...",
        "create_time": 1710840000,
        "create_date_time": "2026-03-19 14:00:00",
        "liked_count": "1523",
        "comments_count": "382",
        "shared_count": "156",
        "note_url": "https://weibo.com/detail/5138135719926291",
        "ip_location": "北京",
        "user_id": "1234567890",
        "nickname": "测试用户",
        "gender": "m",
        "profile_url": "https://weibo.com/u/1234567890",
        "avatar": "https://tvax1.sinaimg.cn/xxx.jpg",
        "source_keyword": "中美贸易战",
        "last_modify_ts": 1710840100,
    }
    item.update(overrides)
    return item


def _make_weibo_comment_item(**overrides) -> dict:
    """构造标准的微博评论 JSONL 条目。"""
    item = {
        "comment_id": "cmt_001",
        "note_id": "5138135719926291",
        "content": "这波操作确实有点离谱",
        "create_time": 1710840200,
        "liked_count": "88",
        "user_id": "c_user_1",
        "nickname": "评论用户A",
    }
    item.update(overrides)
    return item


def _make_mock_get_session(db_engine):
    """创建返回测试数据库会话的 mock get_session 上下文管理器。"""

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


# 用于 patch 的模块路径前缀
_ADAPTER_MODULE = (
    "sinopulse.engines.data_acquisition.collectors.mediacrawler_adapter"
)


@pytest.fixture
def in_memory_db():
    """创建内存 SQLite 数据库，含所有表，并预置一个测试事件。"""
    db_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(db_engine)

    # 预置测试事件（Post 的 event_id FK 需要）
    with Session(db_engine) as session:
        session.add(Event(name="测试事件", description="用于单测"))
        session.commit()

    return db_engine


def _create_post(
    session: Session,
    *,
    event_id: int,
    original_id: str,
    content: str = "测试主贴",
) -> Post:
    post = Post(
        event_id=event_id,
        platform="weibo",
        original_id=original_id,
        content=content,
        source_type="crawled",
        likes=0,
        comments_count=0,
        reposts=0,
        views=0,
    )
    session.add(post)
    session.flush()
    return post


# ── 1. preflight_check：目录不存在 ──────────────────────────────────


def test_preflight_check_missing_dir():
    """MediaCrawler 目录不存在时应返回 ready=False。"""
    with patch(f"{_ADAPTER_MODULE}.settings") as mock_s:
        mock_s.mediacrawler_path = "/nonexistent/path/MediaCrawler"
        adapter = MediaCrawlerAdapter(event_id=1)
        result = adapter.preflight_check()

    assert result["ready"] is False
    assert len(result["issues"]) >= 1
    assert "不存在" in result["issues"][0]


def test_preflight_check_all_ready():
    """所有前置条件满足时应返回 ready=True。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        mc_path = Path(tmpdir) / "MediaCrawler"
        mc_path.mkdir()
        (mc_path / "main.py").touch()
        (mc_path / "browser_data").mkdir()
        venv_bin = mc_path / ".venv" / "bin"
        venv_bin.mkdir(parents=True)
        (venv_bin / "python").touch()
        (venv_bin / "playwright").touch()

        with patch(f"{_ADAPTER_MODULE}.settings") as mock_s, patch.object(
            MediaCrawlerAdapter,
            "_has_playwright_browser_installation",
            return_value=True,
        ):
            mock_s.mediacrawler_path = str(mc_path)
            adapter = MediaCrawlerAdapter(event_id=1)
            result = adapter.preflight_check()

    assert result["ready"] is True
    assert len(result["issues"]) == 0


def test_preflight_check_missing_playwright_browser() -> None:
    """缺少 Playwright 浏览器驱动时应返回 ready=False。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        mc_path = Path(tmpdir) / "MediaCrawler"
        mc_path.mkdir()
        (mc_path / "main.py").touch()
        (mc_path / "browser_data").mkdir()
        venv_bin = mc_path / ".venv" / "bin"
        venv_bin.mkdir(parents=True)
        (venv_bin / "python").touch()
        (venv_bin / "playwright").touch()

        with patch(f"{_ADAPTER_MODULE}.settings") as mock_s, patch.object(
            MediaCrawlerAdapter,
            "_has_playwright_browser_installation",
            return_value=False,
        ):
            mock_s.mediacrawler_path = str(mc_path)
            adapter = MediaCrawlerAdapter(event_id=1)
            result = adapter.preflight_check()

    assert result["ready"] is False
    assert any("Playwright 浏览器驱动未安装" in issue for issue in result["issues"])


# ── 2. _build_command：参数正确 ──────────────────────────────────


def test_build_command():
    """验证组装的 CLI 参数包含所有必需参数。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        mc_path = Path(tmpdir) / "MediaCrawler"
        mc_path.mkdir()
        (mc_path / "main.py").touch()
        venv_bin = mc_path / ".venv" / "bin"
        venv_bin.mkdir(parents=True)
        (venv_bin / "python").touch()

        with patch(f"{_ADAPTER_MODULE}.settings") as mock_s:
            mock_s.mediacrawler_path = str(mc_path)
            adapter = MediaCrawlerAdapter(event_id=1)
            cmd = adapter._build_command(
                keyword="中美贸易战",
                max_count=100,
                search_type="real_time",
                headless=True,
                output_dir="/tmp/output",
            )

    # 验证关键参数
    assert cmd[cmd.index("--platform") + 1] == "wb"
    assert cmd[cmd.index("--type") + 1] == "search"
    assert cmd[cmd.index("--keywords") + 1] == "中美贸易战"
    assert cmd[cmd.index("--save_data_option") + 1] == "jsonl"
    assert cmd[cmd.index("--get_comment") + 1] == "false"
    assert cmd[cmd.index("--lt") + 1] == "cookie"
    assert cmd[cmd.index("--headless") + 1] == "true"
    assert cmd[cmd.index("--max_concurrency_num") + 1] == "1"
    assert cmd[cmd.index("--enable_cdp_mode") + 1] == "true"


# ── 3. _parse_weibo_item：字段映射正确 ──────────────────────────────────


def test_parse_weibo_item():
    """验证 JSONL 字段正确映射到 Post/Author 字典。"""
    adapter = MediaCrawlerAdapter(event_id=1, batch_id="test_batch")
    item = _make_weibo_item()

    post_data, author_data = adapter._parse_weibo_item(item)

    # Author 数据验证
    assert author_data["platform"] == "weibo"
    assert len(author_data["platform_uid_hash"]) == 64  # SHA-256 hex
    assert author_data["nickname"] == "测试用户"
    assert author_data["is_verified"] is False

    # Post 数据验证
    assert post_data["platform"] == "weibo"
    assert post_data["original_id"] == "5138135719926291"
    assert "中美贸易战" in post_data["content"]
    assert post_data["likes"] == 1523
    assert post_data["comments_count"] == 382
    assert post_data["reposts"] == 156
    assert post_data["views"] == 0
    assert post_data["source_type"] == "crawled"
    assert post_data["source_keyword"] == "中美贸易战"
    assert post_data["crawl_batch_id"] == "test_batch"
    assert post_data["publish_time"] is not None


# ── 4. _sanitize_raw_json：脱敏正确 ──────────────────────────────────


def test_sanitize_raw_json():
    """验证脱敏：user_id 被 hash，profile_url/avatar 被移除。"""
    adapter = MediaCrawlerAdapter(event_id=1)
    item = _make_weibo_item()

    sanitized = json.loads(adapter._sanitize_raw_json(item))

    # user_id 已替换为 SHA-256（不再是原始值）
    assert sanitized["user_id"] != "1234567890"
    assert len(sanitized["user_id"]) == 64

    # profile_url 和 avatar 已移除
    assert "profile_url" not in sanitized
    assert "avatar" not in sanitized

    # 认证字段已移除，is_verified 布尔值保留
    assert "verified_type" not in sanitized
    assert "verified_reason" not in sanitized
    assert sanitized["is_verified"] is False

    # 其他字段保留
    assert sanitized["note_id"] == "5138135719926291"
    assert sanitized["content"] == item["content"]


# ── 5. _ingest_results：正确写入内存 SQLite ──────────────────────────────────


def test_ingest_results(in_memory_db):
    """JSONL 文件应正确写入 Post 和 Author 到数据库。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)
        jsonl_dir = output_dir / "weibo" / "search"
        jsonl_dir.mkdir(parents=True)

        items = [
            _make_weibo_item(note_id="001", user_id="user_a"),
            _make_weibo_item(note_id="002", user_id="user_b"),
            _make_weibo_item(note_id="003", user_id="user_a"),  # 同一作者
        ]
        (jsonl_dir / "1_contents.jsonl").write_text(
            "\n".join(json.dumps(i, ensure_ascii=False) for i in items),
            encoding="utf-8",
        )

        adapter = MediaCrawlerAdapter(event_id=1, batch_id="test_batch")
        adapter._start_time = datetime.now(timezone.utc)

        with patch(
            f"{_ADAPTER_MODULE}.get_session",
            _make_mock_get_session(in_memory_db),
        ):
            fetched, stored, skipped, authors, errors = (
                adapter._ingest_results(output_dir)
            )

    assert fetched == 3
    assert stored == 3
    assert skipped == 0
    assert authors == 2  # user_a 和 user_b
    assert len(errors) == 0

    # 验证数据库记录
    with Session(in_memory_db) as session:
        assert session.query(Post).count() == 3
        assert session.query(Author).count() == 2


# ── 6. duplicate_skip：不中断整批入库 ──────────────────────────────────


def test_duplicate_skip(in_memory_db):
    """重复 (platform, original_id) 应跳过而非中断整批入库。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)
        jsonl_dir = output_dir / "weibo" / "search"
        jsonl_dir.mkdir(parents=True)

        # 第 2 条与第 1 条 note_id 相同（重复），第 3 条是新条目
        items = [
            _make_weibo_item(note_id="dup_001", user_id="user_x"),
            _make_weibo_item(note_id="dup_001", user_id="user_x"),  # 重复
            _make_weibo_item(note_id="dup_002", user_id="user_y"),  # 新条目
        ]
        (jsonl_dir / "1_contents.jsonl").write_text(
            "\n".join(json.dumps(i, ensure_ascii=False) for i in items),
            encoding="utf-8",
        )

        adapter = MediaCrawlerAdapter(event_id=1, batch_id="dup_batch")
        adapter._start_time = datetime.now(timezone.utc)

        with patch(
            f"{_ADAPTER_MODULE}.get_session",
            _make_mock_get_session(in_memory_db),
        ):
            fetched, stored, skipped, authors, errors = (
                adapter._ingest_results(output_dir)
            )

    # 3 条 JSONL，1 条重复跳过，2 条成功入库
    assert fetched == 3
    assert stored == 2
    assert skipped == 1
    assert len(errors) == 0

    # 数据库只有 2 条 Post，重复未破坏已入库数据
    with Session(in_memory_db) as session:
        assert session.query(Post).count() == 2
        assert session.query(Author).count() == 2


def test_ingest_comment_results(in_memory_db):
    """评论 JSONL 应正确写入 Comment 和 Author。"""
    with Session(in_memory_db) as session:
        event = session.query(Event).first()
        assert event is not None
        _create_post(session, event_id=event.id, original_id="5138135719926291")
        session.commit()

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)
        jsonl_dir = output_dir / "weibo" / "comment"
        jsonl_dir.mkdir(parents=True)
        items = [
            _make_weibo_comment_item(comment_id="c1", user_id="u1"),
            _make_weibo_comment_item(comment_id="c2", user_id="u2"),
            _make_weibo_comment_item(comment_id="c3", user_id="u1"),
        ]
        (jsonl_dir / "comments.jsonl").write_text(
            "\n".join(json.dumps(i, ensure_ascii=False) for i in items),
            encoding="utf-8",
        )

        adapter = MediaCrawlerAdapter(event_id=1, batch_id="comment_batch")

        with patch(
            f"{_ADAPTER_MODULE}.get_session",
            _make_mock_get_session(in_memory_db),
        ):
            fetched, stored, skipped, authors, errors = adapter._ingest_comment_results(
                output_dir=output_dir,
                post_id_map={"5138135719926291": 1},
            )

    assert fetched == 3
    assert stored == 3
    assert skipped == 0
    assert authors == 2
    assert errors == []

    with Session(in_memory_db) as session:
        assert session.query(Comment).count() == 3
        assert session.query(Author).count() == 2


def test_ingest_comment_results_duplicate_skip(in_memory_db):
    """重复 (post_id, platform, original_id) 评论应跳过。"""
    with Session(in_memory_db) as session:
        event = session.query(Event).first()
        assert event is not None
        _create_post(session, event_id=event.id, original_id="5138135719926291")
        session.commit()

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)
        jsonl_dir = output_dir / "weibo" / "comment"
        jsonl_dir.mkdir(parents=True)
        items = [
            _make_weibo_comment_item(comment_id="dup_1", user_id="u1"),
            _make_weibo_comment_item(comment_id="dup_1", user_id="u1"),
            _make_weibo_comment_item(comment_id="dup_2", user_id="u2"),
        ]
        (jsonl_dir / "comments.jsonl").write_text(
            "\n".join(json.dumps(i, ensure_ascii=False) for i in items),
            encoding="utf-8",
        )

        adapter = MediaCrawlerAdapter(event_id=1, batch_id="comment_batch")

        with patch(
            f"{_ADAPTER_MODULE}.get_session",
            _make_mock_get_session(in_memory_db),
        ):
            fetched, stored, skipped, authors, errors = adapter._ingest_comment_results(
                output_dir=output_dir,
                post_id_map={"5138135719926291": 1},
            )

    assert fetched == 3
    assert stored == 2
    assert skipped == 1
    assert authors == 2
    assert errors == []

    with Session(in_memory_db) as session:
        assert session.query(Comment).count() == 2
