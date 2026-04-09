"""Export 导出层单元测试。

测试策略：
- 内存 SQLite + 真实 ORM 写入
- 覆盖：CSV 导出（数据 + codebook）、JSON 导出（含 evidence）、
  Report 导出（直接写入 + 文件复制）
"""

from __future__ import annotations

import csv
import json
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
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


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

@pytest.fixture()
def db_session() -> Session:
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


def _seed_data(session: Session) -> tuple[int, int]:
    """写入最小测试数据集，返回 (event_id, batch_id)。"""
    event = Event(
        name="export-test", description="测试", status="active",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    session.add(event)
    session.flush()

    post = Post(
        event_id=event.id, platform="weibo", original_id="exp_001",
        content="导出测试内容", clean_content="导出测试内容",
        is_duplicate=False, is_noise=False, is_sample=True,
        cluster_id="c0",
    )
    session.add(post)
    session.flush()

    batch = AnalysisBatch(
        event_id=event.id, mode="standard", model_name="test-model",
        prompt_version="v0.1.0", total_analyzed=1,
    )
    session.add(batch)
    session.flush()

    session.add(AnalysisResult(
        record_type="post", record_id=post.id,
        label_type="sentiment", label_value="positive", target=None,
        confidence=0.85, model_name="test-model",
        prompt_version="v0.1.0", batch_id=batch.id, is_inferred=False,
    ))
    session.add(AnalysisResult(
        record_type="post", record_id=post.id,
        label_type="stance", label_value="support", target="中国",
        confidence=0.75, model_name="test-model",
        prompt_version="v0.1.0", batch_id=batch.id, is_inferred=False,
    ))
    session.flush()
    session.commit()
    return event.id, batch.id


def _mock_get_session(session):
    @contextmanager
    def _inner():
        yield session
    return _inner


# ------------------------------------------------------------------
# 测试 1 — export_csv：数据文件 + codebook 生成
# ------------------------------------------------------------------

def test_export_csv_creates_files(db_session: Session) -> None:
    """export_csv 应生成 data + codebook 两个 CSV 文件。"""
    event_id, batch_id = _seed_data(db_session)

    with tempfile.TemporaryDirectory() as tmpdir:
        mock_session = _mock_get_session(db_session)
        with patch("sinopulse.export.csv_exporter.get_session", mock_session):
            from sinopulse.export.csv_exporter import export_csv
            result = export_csv(event_id=event_id, output_dir=tmpdir, batch_id=batch_id)

        data_file = Path(result["data_file"])
        codebook_file = Path(result["codebook_file"])
        assert data_file.exists()
        assert codebook_file.exists()
        assert result["row_count"] >= 1

        # 验证 CSV 内容
        with data_file.open(encoding="utf-8-sig") as fp:
            reader = csv.DictReader(fp)
            rows = list(reader)
        assert len(rows) >= 1
        assert rows[0]["sentiment"] == "positive"


# ------------------------------------------------------------------
# 测试 2 — export_csv：codebook 字段完整性
# ------------------------------------------------------------------

def test_export_csv_codebook_fields(db_session: Session) -> None:
    """codebook 应包含所有数据列的描述。"""
    event_id, batch_id = _seed_data(db_session)

    with tempfile.TemporaryDirectory() as tmpdir:
        mock_session = _mock_get_session(db_session)
        with patch("sinopulse.export.csv_exporter.get_session", mock_session):
            from sinopulse.export.csv_exporter import export_csv
            result = export_csv(event_id=event_id, output_dir=tmpdir, batch_id=batch_id)

        codebook_file = Path(result["codebook_file"])
        with codebook_file.open(encoding="utf-8-sig") as fp:
            reader = csv.DictReader(fp)
            codebook_rows = list(reader)

        field_names = {row["field_name"] for row in codebook_rows}
        assert "post_id" in field_names
        assert "sentiment" in field_names
        assert "stance" in field_names


# ------------------------------------------------------------------
# 测试 3 — export_json：结构化 JSON 输出
# ------------------------------------------------------------------

def test_export_json_structure(db_session: Session) -> None:
    """export_json 应生成包含 event + results 的 JSON 文件。"""
    event_id, batch_id = _seed_data(db_session)

    with tempfile.TemporaryDirectory() as tmpdir:
        mock_session = _mock_get_session(db_session)
        with patch("sinopulse.export.json_exporter.get_session", mock_session):
            from sinopulse.export.json_exporter import export_json
            result = export_json(event_id=event_id, output_dir=tmpdir, batch_id=batch_id)

        json_file = Path(result["file"])
        assert json_file.exists()

        data = json.loads(json_file.read_text(encoding="utf-8"))
        assert "event" in data
        assert data["event"]["name"] == "export-test"
        assert "results" in data
        assert len(data["results"]) >= 1

        first = data["results"][0]
        assert "analysis" in first
        assert first["analysis"]["sentiment"]["label"] == "positive"


# ------------------------------------------------------------------
# 测试 4 — export_json：无 batch 应抛 ValueError
# ------------------------------------------------------------------

def test_export_json_no_batch_raises(db_session: Session) -> None:
    """event 无 AnalysisBatch 时应抛 ValueError。"""
    event = Event(
        name="empty", description="", status="active",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    db_session.add(event)
    db_session.flush()
    db_session.commit()

    with tempfile.TemporaryDirectory() as tmpdir:
        mock_session = _mock_get_session(db_session)
        with patch("sinopulse.export.json_exporter.get_session", mock_session):
            from sinopulse.export.json_exporter import export_json
            with pytest.raises(ValueError, match="无可用 AnalysisBatch"):
                export_json(event_id=event.id, output_dir=tmpdir)


# ------------------------------------------------------------------
# 测试 5 — export_report：直接写入 markdown
# ------------------------------------------------------------------

def test_export_report_write_markdown() -> None:
    """传入 report_markdown 时应直接写入文件。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        from sinopulse.export.report_exporter import export_report
        result = export_report(
            event_id=1,
            output_dir=tmpdir,
            report_markdown="# 测试报告\n\n正文内容",
        )

        report_file = Path(result["file"])
        assert report_file.exists()
        content = report_file.read_text(encoding="utf-8")
        assert "# 测试报告" in content
        assert result["word_count"] > 0


# ------------------------------------------------------------------
# 测试 6 — export_report：无报告文件时抛 ValueError
# ------------------------------------------------------------------

def test_export_report_no_file_raises() -> None:
    """未传 markdown 且无历史文件时应抛 ValueError。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        from sinopulse.export.report_exporter import export_report
        with pytest.raises(ValueError, match="未找到"):
            export_report(event_id=99999, output_dir=tmpdir)
