"""Pipeline 编排器单元测试。

测试策略：
- 内存 SQLite + mock 所有 Engine 调用
- 覆盖：run_pipeline 正常流程、skip_crawl/skip_processing、
  Engine 失败时依赖跳过、get_pipeline_status、resume_pipeline
"""

from __future__ import annotations

import json
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from sinopulse.models.author import Author  # noqa: F401
from sinopulse.models.database import Base
from sinopulse.models.event import Event, Keyword
from sinopulse.models.event_group import EventGroup
from sinopulse.models.pipeline_run import PipelineRun, PipelineState
from sinopulse.models.post import Post
from sinopulse.orchestrator.pipeline import (
    DEFAULT_CRAWL_PLATFORMS,
    PipelineConfig,
    PipelineGroupResult,
    PipelineResult,
    _find_queue_blocker_run_id,
    get_pipeline_status,
    run_pipeline,
    run_pipeline_group,
    resume_pipeline,
)


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

_test_engine = create_engine(
    "sqlite://",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
_TestingSession = sessionmaker(bind=_test_engine)


@pytest.fixture(autouse=True)
def setup_db():
    """每个测试前重建表。"""
    Base.metadata.create_all(_test_engine)
    yield
    Base.metadata.drop_all(_test_engine)


@contextmanager
def _mock_get_session():
    session = _TestingSession()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _create_event_with_keyword() -> int:
    """创建测试 Event + Keyword，返回 event_id。"""
    with _mock_get_session() as session:
        event = Event(
            name="pipeline-test", description="测试", status="active",
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
        )
        session.add(event)
        session.flush()
        session.add(Keyword(
            event_id=event.id, keyword="测试关键词",
            is_primary=True,
        ))
        session.flush()
        return event.id


def _create_event_group_with_events(event_count: int = 2) -> tuple[int, list[int]]:
    """创建事件组及若干事件，返回 (group_id, event_ids)。"""
    with _mock_get_session() as session:
        group = EventGroup(group_name="group-test", description="批量测试")
        session.add(group)
        session.flush()

        event_ids: list[int] = []
        for idx in range(event_count):
            event = Event(
                group_id=group.id,
                name=f"group-event-{idx + 1}",
                description="测试",
                status="active",
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
            )
            session.add(event)
            session.flush()
            session.add(
                Keyword(
                    event_id=event.id,
                    keyword=f"关键词{idx + 1}",
                    is_primary=True,
                )
            )
            event_ids.append(int(event.id))
        session.flush()
        return int(group.id), event_ids


def _patch_get_session():
    """返回 mock get_session 的 patch 对象。"""
    return patch(
        "sinopulse.orchestrator.pipeline.get_session",
        _mock_get_session,
    )


def _make_engine_mocks():
    """创建所有 Engine 的 mock，返回 patches 列表。"""
    patches = []

    # Engine 1: 跳过（已有 keyword）
    # Engine 2: skip_crawl=True 跳过
    # Engine 3: mock process()
    mock_process = MagicMock()
    mock_process.return_value = MagicMock(
        total_input=100, total_after_dedup=95,
        total_after_filter=90, num_clusters=10, num_samples=30,
    )
    patches.append(patch(
        "sinopulse.orchestrator.pipeline._run_data_processing",
        return_value={
            "status": "completed", "total_input": 100,
            "total_after_dedup": 95, "total_after_filter": 90,
            "num_clusters": 10, "num_samples": 30,
        },
    ))

    # Engine 4: mock analyze()
    patches.append(patch(
        "sinopulse.orchestrator.pipeline._run_political_analysis",
        return_value={
            "status": "completed", "batch_id": 1,
            "total_samples": 30, "total_inferred": 60, "total_judged": 5,
        },
    ))

    # Engine 5: mock evidence audit
    patches.append(patch(
        "sinopulse.orchestrator.pipeline._run_evidence_audit",
        return_value={
            "status": "completed", "total_conclusions": 8,
            "total_links": 40, "coverage": 1.0,
        },
    ))

    # Engine 7: mock report
    patches.append(patch(
        "sinopulse.orchestrator.pipeline._run_report",
        return_value={
            "status": "completed", "report_path": "/tmp/report_1.md",
            "report_html_path": "/tmp/report_1.html",
            "report_pdf_path": "/tmp/report_1.pdf",
            "word_count": 5000, "section_count": 6,
        },
    ))

    # Export: mock export
    patches.append(patch(
        "sinopulse.orchestrator.pipeline._run_export",
        return_value={
            "status": "completed",
            "export_paths": {"csv": "/tmp/data.csv", "json": "/tmp/data.json"},
        },
    ))

    return patches


# ------------------------------------------------------------------
# 测试 1 — run_pipeline：正常全流程
# ------------------------------------------------------------------

def test_run_pipeline_success() -> None:
    """所有 Engine 成功时应返回 state=completed。"""
    event_id = _create_event_with_keyword()
    config = PipelineConfig(
        event_id=event_id,
        run_mode="standard",
        skip_crawl=True,
    )

    engine_patches = _make_engine_mocks()
    with ExitStack() as stack:
        stack.enter_context(_patch_get_session())
        for p in engine_patches:
            stack.enter_context(p)
        result = run_pipeline(config)

    assert isinstance(result, PipelineResult)
    assert result.state == "completed"
    assert result.event_id == event_id
    assert len(result.failed_engines) == 0
    assert result.duration_seconds > 0

    with _mock_get_session() as session:
        run = session.get(PipelineRun, int(result.pipeline_run_id))
        assert run is not None
        config_json = json.loads(run.config_json or "{}")
        result_json = json.loads(run.result_json or "{}")

    assert config_json["platforms"] == DEFAULT_CRAWL_PLATFORMS
    assert result_json["report_artifacts"]["markdown_path"] == "/tmp/report_1.md"
    assert result_json["report_artifacts"]["html_path"] == "/tmp/report_1.html"
    assert result_json["report_artifacts"]["pdf_path"] == "/tmp/report_1.pdf"
    assert result_json["export_paths"]["csv"] == "/tmp/data.csv"


# ------------------------------------------------------------------
# 测试 2 — run_pipeline：skip_crawl 跳过 Engine 2
# ------------------------------------------------------------------

def test_run_pipeline_skip_crawl() -> None:
    """skip_crawl=True 时 data_acquisition 应出现在 completed 而非失败。"""
    event_id = _create_event_with_keyword()
    config = PipelineConfig(event_id=event_id, skip_crawl=True)

    engine_patches = _make_engine_mocks()
    with ExitStack() as stack:
        stack.enter_context(_patch_get_session())
        for p in engine_patches:
            stack.enter_context(p)
        result = run_pipeline(config)

    assert "data_acquisition" in result.completed_engines
    assert "data_acquisition" not in result.failed_engines


# ------------------------------------------------------------------
# 测试 3 — run_pipeline：skip_processing 跳过 Engine 3
# ------------------------------------------------------------------

def test_run_pipeline_skip_processing() -> None:
    """skip_processing=True 时 data_processing 应在 completed 中。"""
    event_id = _create_event_with_keyword()
    config = PipelineConfig(event_id=event_id, skip_crawl=True, skip_processing=True)

    engine_patches = _make_engine_mocks()
    with ExitStack() as stack:
        stack.enter_context(_patch_get_session())
        for p in engine_patches:
            stack.enter_context(p)
        result = run_pipeline(config)

    assert "data_processing" in result.completed_engines


# ------------------------------------------------------------------
# 测试 4 — run_pipeline：Engine 失败时依赖 Engine 自动跳过
# ------------------------------------------------------------------

def test_run_pipeline_dependency_skip() -> None:
    """Engine 4 失败时，Engine 5/7/Export 应因依赖失败而跳过。"""
    event_id = _create_event_with_keyword()
    config = PipelineConfig(event_id=event_id, skip_crawl=True)

    # 让 Engine 4 失败
    patches = [
        patch(
            "sinopulse.orchestrator.pipeline._run_data_processing",
            return_value={"status": "completed", "total_input": 100,
                          "total_after_dedup": 95, "total_after_filter": 90,
                          "num_clusters": 10, "num_samples": 30},
        ),
        patch(
            "sinopulse.orchestrator.pipeline._run_political_analysis",
            side_effect=RuntimeError("LLM 调用失败"),
        ),
    ]

    with ExitStack() as stack:
        stack.enter_context(_patch_get_session())
        for p in patches:
            stack.enter_context(p)
        result = run_pipeline(config)

    assert result.state in ("partial_failed", "failed")
    assert "political_analysis" in result.failed_engines
    # 依赖 political_analysis 的 Engine 也应该失败
    assert "evidence_audit" in result.failed_engines
    assert "report" in result.failed_engines
    assert "export" in result.failed_engines


# ------------------------------------------------------------------
# 测试 5 — run_pipeline：无效 run_mode 应抛 ValueError
# ------------------------------------------------------------------

def test_run_pipeline_invalid_mode() -> None:
    """无效 run_mode 应立即抛 ValueError。"""
    with _patch_get_session():
        with pytest.raises(ValueError, match="run_mode"):
            run_pipeline(PipelineConfig(event_id=1, run_mode="invalid"))


# ------------------------------------------------------------------
# 测试 6 — run_pipeline：不存在的 event_id 应抛 ValueError
# ------------------------------------------------------------------

def test_run_pipeline_invalid_event() -> None:
    """不存在的 event_id 应抛 ValueError。"""
    with _patch_get_session():
        with pytest.raises(ValueError, match="不存在"):
            run_pipeline(PipelineConfig(event_id=99999))


# ------------------------------------------------------------------
# 测试 7 — get_pipeline_status：返回正确格式
# ------------------------------------------------------------------

def test_get_pipeline_status_format() -> None:
    """get_pipeline_status 应返回包含 state/progress/completed_engines 的 dict。"""
    event_id = _create_event_with_keyword()

    # 手动创建 PipelineRun
    with _mock_get_session() as session:
        run = PipelineRun(
            event_id=event_id,
            state=PipelineState.RUNNING,
            mode="standard",
            current_engine="political_analysis",
            config_json=json.dumps({
                "platforms": ["weibo", "douyin"],
            }),
            result_json=json.dumps({
                "completed_engines": ["event_understanding", "data_acquisition", "data_processing"],
                "failed_engines": [],
                "crawl_batch_id": "evt1_20260409_000000",
                "report_artifacts": {"markdown_path": "/tmp/report.md"},
                "platform_status": {
                    "ordered_platforms": ["weibo", "douyin"],
                    "current_platform": "douyin",
                    "completed_platforms": ["weibo"],
                    "failed_platforms": [],
                    "stats": {
                        "weibo": {"status": "completed", "total_stored": 12},
                        "douyin": {"status": "running", "total_stored": 3},
                    },
                },
            }),
        )
        session.add(run)
        session.flush()
        run_id = run.id

    with _patch_get_session():
        status = get_pipeline_status(run_id)

    assert status["state"] == "running"
    assert status["current_engine"] == "political_analysis"
    assert status["progress"] > 0
    assert "data_processing" in status["completed_engines"]
    assert status["platforms"] == ["weibo", "douyin"]
    assert status["crawl_batch_id"] == "evt1_20260409_000000"
    assert status["platform_status"]["current_platform"] == "douyin"
    assert status["report_artifacts"]["markdown_path"] == "/tmp/report.md"
    assert status["error_message"] is None


# ------------------------------------------------------------------
# 测试 8 — get_pipeline_status：completed 状态 progress=1.0
# ------------------------------------------------------------------

def test_get_pipeline_status_completed() -> None:
    """completed 状态时 progress 应为 1.0。"""
    event_id = _create_event_with_keyword()

    with _mock_get_session() as session:
        run = PipelineRun(
            event_id=event_id,
            state=PipelineState.COMPLETED,
            mode="standard",
            result_json=json.dumps({
                "completed_engines": ["event_understanding", "data_acquisition",
                                      "data_processing", "political_analysis",
                                      "evidence_audit", "report", "export"],
                "failed_engines": [],
            }),
        )
        session.add(run)
        session.flush()
        run_id = run.id

    with _patch_get_session():
        status = get_pipeline_status(run_id)

    assert status["state"] == "completed"
    assert status["progress"] == 1.0


# ------------------------------------------------------------------
# 测试 9 — get_pipeline_status：不存在的 run_id 应抛 ValueError
# ------------------------------------------------------------------

def test_get_pipeline_status_invalid_id() -> None:
    with _patch_get_session():
        with pytest.raises(ValueError, match="不存在"):
            get_pipeline_status(99999)


# ------------------------------------------------------------------
# 测试 10 — resume_pipeline：已完成的不能恢复
# ------------------------------------------------------------------

def test_resume_completed_raises() -> None:
    """已完成的 Pipeline 不应允许恢复。"""
    event_id = _create_event_with_keyword()

    with _mock_get_session() as session:
        run = PipelineRun(
            event_id=event_id,
            state=PipelineState.COMPLETED,
            mode="standard",
        )
        session.add(run)
        session.flush()
        run_id = run.id

    with _patch_get_session():
        with pytest.raises(ValueError, match="已完成"):
            resume_pipeline(run_id)


def test_queue_blocker_resolution_fifo() -> None:
    """队列应按 run_id FIFO 阻塞。"""
    event_id = _create_event_with_keyword()

    with _mock_get_session() as session:
        r1 = PipelineRun(event_id=event_id, state=PipelineState.RUNNING, mode="standard")
        r2 = PipelineRun(event_id=event_id, state=PipelineState.QUEUED, mode="standard")
        r3 = PipelineRun(event_id=event_id, state=PipelineState.QUEUED, mode="standard")
        session.add_all([r1, r2, r3])
        session.flush()
        run1_id, run2_id, run3_id = int(r1.id), int(r2.id), int(r3.id)

    with _patch_get_session():
        blocker = _find_queue_blocker_run_id(run3_id)
        assert blocker == run1_id

    with _mock_get_session() as session:
        run1 = session.get(PipelineRun, run1_id)
        assert run1 is not None
        run1.state = PipelineState.COMPLETED

    with _patch_get_session():
        blocker = _find_queue_blocker_run_id(run3_id)
        assert blocker == run2_id


def test_run_pipeline_group_success() -> None:
    """run_pipeline_group 应顺序执行事件组内所有事件。"""
    group_id, event_ids = _create_event_group_with_events(event_count=2)
    engine_patches = _make_engine_mocks()

    with ExitStack() as stack:
        stack.enter_context(_patch_get_session())
        for p in engine_patches:
            stack.enter_context(p)
        result = run_pipeline_group(
            group_id=group_id,
            run_mode="standard",
            skip_crawl=True,
            event_ids=event_ids,
        )

    assert isinstance(result, PipelineGroupResult)
    assert result.group_id == group_id
    assert result.total_events == 2
    assert result.succeeded_events == 2
    assert result.failed_events == 0
    assert len(result.run_ids) == 2
    assert result.failed_event_ids == []


def test_run_pipeline_queue_timeout() -> None:
    """前序任务阻塞且超时为 0 时应快速失败。"""
    event_id = _create_event_with_keyword()

    with _mock_get_session() as session:
        blocker = PipelineRun(
            event_id=event_id,
            state=PipelineState.RUNNING,
            mode="standard",
        )
        session.add(blocker)
        session.flush()

    with _patch_get_session():
        result = run_pipeline(
            PipelineConfig(
                event_id=event_id,
                run_mode="standard",
                skip_crawl=True,
                queue_timeout_seconds=0,
            )
        )

    assert result.state == PipelineState.FAILED.value
    assert result.error_message is not None
    assert "排队超时" in result.error_message
