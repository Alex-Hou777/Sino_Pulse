"""CSV 导入器测试。"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from sinopulse.engines.data_acquisition.engine import DataAcquisitionEngine
from sinopulse.engines.data_acquisition.importers import csv_importer
from sinopulse.models import Event, Post
from sinopulse.models.database import Base


@pytest.fixture
def db_session_ctx(tmp_path, monkeypatch):
    """为导入器注入临时数据库会话。"""
    db_path = tmp_path / "importers_test.db"
    temp_engine = create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(temp_engine)

    @contextmanager
    def _get_session():
        with Session(temp_engine) as session:
            try:
                yield session
                session.commit()
            except Exception:
                session.rollback()
                raise

    monkeypatch.setattr(csv_importer, "get_session", _get_session)

    with Session(temp_engine) as session:
        session.add(Event(name="test_event", description="test"))
        session.commit()

    return temp_engine


@pytest.fixture
def default_mapping():
    return {
        "original_id": "original_id",
        "platform": "platform",
        "content": "content",
        "publish_time": "publish_time",
        "likes": "likes",
        "comments_count": "comments_count",
        "reposts": "reposts",
        "views": "views",
        "url": "url",
    }


def _count_posts(engine) -> int:
    with Session(engine) as session:
        return session.execute(select(func.count(Post.id))).scalar_one()


def test_import_csv_success(db_session_ctx, default_mapping):
    file_path = Path("tests/fixtures/sample_weibo.csv")

    preview = csv_importer.preview_csv(file_path)
    assert len(preview["columns"]) >= 5
    assert len(preview["rows"]) == 10

    result = DataAcquisitionEngine.import_csv(
        file_path=file_path,
        event_id=1,
        field_mapping=default_mapping,
    )

    assert result.total_rows == 50
    assert result.success_count == 50
    assert result.skipped_count == 0
    assert result.error_count == 0
    assert _count_posts(db_session_ctx) == 50


def test_import_csv_duplicate_skip(db_session_ctx, default_mapping):
    file_path = Path("tests/fixtures/sample_weibo.csv")

    first = DataAcquisitionEngine.import_csv(file_path, event_id=1, field_mapping=default_mapping)
    second = DataAcquisitionEngine.import_csv(file_path, event_id=1, field_mapping=default_mapping)

    assert first.success_count == 50
    assert second.total_rows == 50
    assert second.success_count == 0
    assert second.skipped_count == 50
    assert second.error_count == 0
    assert _count_posts(db_session_ctx) == 50


def test_import_csv_missing_field(db_session_ctx, tmp_path):
    bad_file = tmp_path / "missing_content.csv"
    bad_file.write_text(
        "original_id,platform,publish_time\n"
        "id_1,weibo,2026-03-01 09:00:00\n",
        encoding="utf-8",
    )

    result = DataAcquisitionEngine.import_csv(
        file_path=bad_file,
        event_id=1,
        field_mapping=None,
    )

    assert result.total_rows == 1
    assert result.success_count == 0
    assert result.skipped_count == 0
    assert result.error_count == 1
    assert "content" in result.errors[0]


def test_import_csv_encoding_detect_gbk(db_session_ctx, tmp_path):
    gbk_file = tmp_path / "sample_weibo_gbk.csv"
    gbk_file.write_text(
        "post_id,平台,内容,发布时间,点赞数,评论数,转发数,浏览数\n"
        "gbk_001,weibo,这是GBK编码测试,2026-03-02 10:00:00,10,2,1,100\n",
        encoding="gbk",
    )

    preview = csv_importer.preview_csv(gbk_file)
    assert preview["encoding"] == "gbk"
    assert preview["rows"][0]["内容"] == "这是GBK编码测试"

    result = DataAcquisitionEngine.import_csv(
        file_path=gbk_file,
        event_id=1,
        field_mapping=None,
    )

    assert result.total_rows == 1
    assert result.success_count == 1
    assert result.error_count == 0
    assert _count_posts(db_session_ctx) == 1
