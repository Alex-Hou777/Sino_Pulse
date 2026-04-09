"""流水线编排器（Pipeline Orchestrator）。

串联 Engine 1-7 + Export 的完整分析流程。
MVP 阶段使用函数调用编排，Pipeline 本身不调用 LLM，只编排 Engine。
状态持久化到 PipelineRun 表，支持 Streamlit 轮询和断点恢复。
"""

from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select

from sinopulse.models.database import get_session
from sinopulse.models.event import Event, Keyword
from sinopulse.models.event_group import EventGroup
from sinopulse.models.pipeline_run import PipelineRun, PipelineState
from sinopulse.models.post import Post
from sinopulse.orchestrator.state import TaskState
from sinopulse.utils.logger import logger


# ----------------------------------------------------------------------
# 公开数据结构
# ----------------------------------------------------------------------

DEFAULT_CRAWL_PLATFORMS: list[str] = [
    "weibo",
    "bilibili",
    "zhihu",
    "tieba",
    "xiaohongshu",
    "douyin",
    "kuaishou",
]

@dataclass
class PipelineConfig:
    """流水线配置。"""

    event_id: int
    run_mode: str = "standard"          # "economy" / "standard" / "research"
    skip_crawl: bool = True             # MVP 默认跳过爬虫，用已有数据
    skip_processing: bool = False       # 是否跳过 Engine 3（数据已处理时）
    crawl_max_count: int = 500          # 每个关键词最大采集条数
    platforms: list[str] | None = None  # 目标平台，None = DEFAULT_CRAWL_PLATFORMS
    parallel_crawl: bool = True
    max_platform_workers: int = 4
    auto_comment_for_short_video: bool = False
    short_video_comment_trigger_length: int = 20
    comment_max_per_post: int = 20
    export_formats: list[str] | None = None  # ["csv", "json", "report"]，None = 全部
    output_dir: str | None = None       # 导出目录
    queue_timeout_seconds: int = 21600  # 队列最大等待时间（秒）


@dataclass
class PipelineResult:
    """流水线执行结果。"""

    pipeline_run_id: int
    event_id: int
    state: str                          # 最终状态
    completed_engines: list[str] = field(default_factory=list)
    failed_engines: list[str] = field(default_factory=list)
    report_path: str | None = None
    export_paths: dict | None = None
    duration_seconds: float = 0.0
    error_message: str | None = None


@dataclass
class PipelineGroupResult:
    """批量事件流水线结果。"""

    group_id: int
    group_name: str
    total_events: int
    succeeded_events: int
    failed_events: int
    run_ids: list[int] = field(default_factory=list)
    failed_event_ids: list[int] = field(default_factory=list)


# ----------------------------------------------------------------------
# Engine 执行顺序定义
# ----------------------------------------------------------------------

# 有序列表：(engine_name, 依赖的前置 engine 列表)
ENGINE_SEQUENCE: list[tuple[str, list[str]]] = [
    ("event_understanding", []),
    ("data_acquisition", ["event_understanding"]),
    ("data_processing", ["data_acquisition"]),
    ("political_analysis", ["data_processing"]),
    ("evidence_audit", ["political_analysis"]),
    ("report", ["evidence_audit"]),
    ("export", ["political_analysis", "report"]),
]

# 总步骤数（用于进度计算）
_TOTAL_STEPS = len(ENGINE_SEQUENCE)
_QUEUE_POLL_INTERVAL_SECONDS = 1.0


# ----------------------------------------------------------------------
# 公开接口
# ----------------------------------------------------------------------

def run_pipeline(config: PipelineConfig) -> PipelineResult:
    """执行完整分析流水线。

    流程：
    1. 创建 PipelineRun 记录（state=queued）
    2. 若前序任务未结束，进入队列等待（FIFO）
    3. 按顺序执行各 Engine
    4. 每个 Engine 执行前后更新 PipelineRun 状态
    5. 任一 Engine 失败时记录错误，后续 Engine 按依赖关系决定跳过或继续
    6. 返回 PipelineResult
    """
    start_ts = time.perf_counter()

    # 校验 run_mode
    if config.run_mode not in ("economy", "standard", "research"):
        raise ValueError(f"run_mode 必须是 economy/standard/research，实际: {config.run_mode!r}")

    # 校验 event 存在
    with get_session() as session:
        event = session.get(Event, config.event_id)
        if event is None:
            raise ValueError(f"event_id={config.event_id} 不存在")

    # 创建 PipelineRun 记录（先入队）
    pipeline_run_id = _create_pipeline_run(config)
    logger.info(
        "Pipeline 入队: run_id={}, event_id={}, mode={}, skip_crawl={}, skip_processing={}",
        pipeline_run_id, config.event_id, config.run_mode,
        config.skip_crawl, config.skip_processing,
    )

    # FIFO 排队：等待轮到当前任务执行
    try:
        wait_seconds = _wait_for_queue_turn(
            pipeline_run_id=pipeline_run_id,
            timeout_seconds=max(0, int(config.queue_timeout_seconds)),
        )
        if wait_seconds > 0:
            logger.info(
                "Pipeline 排队结束: run_id={}, waited={:.1f}s",
                pipeline_run_id,
                wait_seconds,
            )
    except TimeoutError as exc:
        _mark_run_failed(pipeline_run_id=pipeline_run_id, error_message=str(exc))
        return PipelineResult(
            pipeline_run_id=pipeline_run_id,
            event_id=config.event_id,
            state=PipelineState.FAILED.value,
            completed_engines=[],
            failed_engines=[],
            report_path=None,
            export_paths=None,
            duration_seconds=round(time.perf_counter() - start_ts, 2),
            error_message=str(exc),
        )

    # 执行流水线
    result = _execute_pipeline(
        pipeline_run_id=pipeline_run_id,
        config=config,
        start_ts=start_ts,
        resume_from=None,
    )

    return result


def run_pipeline_group(
    *,
    group_id: int,
    run_mode: str = "standard",
    skip_crawl: bool = True,
    skip_processing: bool = False,
    crawl_max_count: int = 500,
    platforms: list[str] | None = None,
    parallel_crawl: bool = True,
    max_platform_workers: int = 4,
    auto_comment_for_short_video: bool = False,
    short_video_comment_trigger_length: int = 20,
    comment_max_per_post: int = 20,
    export_formats: list[str] | None = None,
    output_dir: str | None = None,
    event_ids: list[int] | None = None,
    queue_timeout_seconds: int = 21600,
) -> PipelineGroupResult:
    """按事件组批量执行 Pipeline（逐事件顺序入队）。"""
    with get_session() as session:
        group = session.get(EventGroup, int(group_id))
        if group is None:
            raise ValueError(f"group_id={group_id} 不存在")
        group_name = str(group.group_name)

        stmt = select(Event.id).where(Event.group_id == int(group_id)).order_by(Event.id.asc())
        if event_ids:
            stmt = stmt.where(Event.id.in_(event_ids))
        target_event_ids = [int(row[0]) for row in session.execute(stmt).all()]

    if not target_event_ids:
        raise ValueError(f"group_id={group_id} 无可执行事件")

    run_ids: list[int] = []
    failed_event_ids: list[int] = []
    succeeded = 0
    for event_id in target_event_ids:
        result = run_pipeline(
            PipelineConfig(
                event_id=event_id,
                run_mode=run_mode,
                skip_crawl=skip_crawl,
                skip_processing=skip_processing,
                crawl_max_count=crawl_max_count,
                platforms=platforms,
                parallel_crawl=parallel_crawl,
                max_platform_workers=max_platform_workers,
                auto_comment_for_short_video=auto_comment_for_short_video,
                short_video_comment_trigger_length=short_video_comment_trigger_length,
                comment_max_per_post=comment_max_per_post,
                export_formats=export_formats,
                output_dir=output_dir,
                queue_timeout_seconds=queue_timeout_seconds,
            )
        )
        run_ids.append(int(result.pipeline_run_id))
        if result.state == PipelineState.COMPLETED.value:
            succeeded += 1
        else:
            failed_event_ids.append(event_id)

    return PipelineGroupResult(
        group_id=int(group_id),
        group_name=group_name,
        total_events=len(target_event_ids),
        succeeded_events=succeeded,
        failed_events=len(target_event_ids) - succeeded,
        run_ids=run_ids,
        failed_event_ids=failed_event_ids,
    )


def resume_pipeline(pipeline_run_id: int) -> PipelineResult:
    """断点恢复：从上次失败的 Engine 继续执行。"""
    start_ts = time.perf_counter()

    with get_session() as session:
        run = session.get(PipelineRun, pipeline_run_id)
        if run is None:
            raise ValueError(f"pipeline_run_id={pipeline_run_id} 不存在")

        if run.state == PipelineState.COMPLETED:
            raise ValueError(f"pipeline_run_id={pipeline_run_id} 已完成，无需恢复")

        if run.state not in (PipelineState.FAILED, PipelineState.PARTIAL_FAILED):
            raise ValueError(
                f"pipeline_run_id={pipeline_run_id} 状态为 {run.state.value}，"
                "仅 failed/partial_failed 可恢复"
            )

        event_id = run.event_id
        run_mode = run.mode
        # current_engine 在 pipeline 结束时会被置为 None，
        # 此时从 result_json 中的 failed_engines 取第一个作为恢复点
        resume_from = run.current_engine
        if resume_from is None:
            result_data = json.loads(run.result_json) if run.result_json else {}
            failed_list = result_data.get("failed_engines", [])
            if failed_list:
                resume_from = failed_list[0]

        # 从 config_json 恢复配置
        saved_config = json.loads(run.config_json) if run.config_json else {}

        # 重置状态为 running
        run.state = PipelineState.RUNNING
        run.error_message = None

    logger.info(
        "Pipeline 恢复: run_id={}, event_id={}, resume_from={}",
        pipeline_run_id, event_id, resume_from,
    )

    config = PipelineConfig(
        event_id=event_id,
        run_mode=run_mode,
        skip_crawl=saved_config.get("skip_crawl", True),
        skip_processing=saved_config.get("skip_processing", False),
        crawl_max_count=saved_config.get("crawl_max_count", 500),
        platforms=saved_config.get("platforms"),
        parallel_crawl=saved_config.get("parallel_crawl", True),
        max_platform_workers=saved_config.get("max_platform_workers", 4),
        auto_comment_for_short_video=saved_config.get(
            "auto_comment_for_short_video",
            False,
        ),
        short_video_comment_trigger_length=saved_config.get(
            "short_video_comment_trigger_length",
            20,
        ),
        comment_max_per_post=saved_config.get("comment_max_per_post", 20),
        export_formats=saved_config.get("export_formats"),
        output_dir=saved_config.get("output_dir"),
        queue_timeout_seconds=saved_config.get("queue_timeout_seconds", 21600),
    )

    result = _execute_pipeline(
        pipeline_run_id=pipeline_run_id,
        config=config,
        start_ts=start_ts,
        resume_from=resume_from,
    )

    return result


def get_pipeline_status(pipeline_run_id: int) -> dict:
    """查询流水线当前状态（供 Streamlit 轮询）。

    Returns:
        {
            "state": str,
            "current_engine": str | None,
            "progress": float,  # 0.0 - 1.0
            "completed_engines": list[str],
            "error_message": str | None,
        }
    """
    with get_session() as session:
        run = session.get(PipelineRun, pipeline_run_id)
        if run is None:
            raise ValueError(f"pipeline_run_id={pipeline_run_id} 不存在")

        result_json = _load_json_dict(run.result_json)
        config_json = _load_json_dict(run.config_json)
        completed_engines = result_json.get("completed_engines", [])
        platform_status = result_json.get("platform_status")
        if platform_status is None:
            platform_status = _build_initial_platform_status(
                _resolve_target_platforms(config_json.get("platforms"))
            )

        # 计算进度
        progress = len(completed_engines) / _TOTAL_STEPS if _TOTAL_STEPS > 0 else 0.0
        if run.state == PipelineState.COMPLETED:
            progress = 1.0

        return {
            "state": run.state.value,
            "current_engine": run.current_engine,
            "progress": round(progress, 3),
            "completed_engines": completed_engines,
            "failed_engines": result_json.get("failed_engines", []),
            "platforms": _resolve_target_platforms(config_json.get("platforms")),
            "parallel_crawl": bool(config_json.get("parallel_crawl", True)),
            "max_platform_workers": int(config_json.get("max_platform_workers", 4) or 4),
            "platform_status": platform_status,
            "crawl_batch_id": result_json.get("crawl_batch_id"),
            "report_artifacts": result_json.get("report_artifacts", {}),
            "export_paths": result_json.get("export_paths", {}),
            "error_message": run.error_message,
        }


# ----------------------------------------------------------------------
# 内部实现
# ----------------------------------------------------------------------

def _create_pipeline_run(config: PipelineConfig) -> int:
    """创建 PipelineRun 记录，返回 run_id。"""
    resolved_platforms = _resolve_target_platforms(config.platforms)
    config_json = json.dumps({
        "skip_crawl": config.skip_crawl,
        "skip_processing": config.skip_processing,
        "crawl_max_count": config.crawl_max_count,
        "platforms": resolved_platforms,
        "parallel_crawl": config.parallel_crawl,
        "max_platform_workers": config.max_platform_workers,
        "auto_comment_for_short_video": config.auto_comment_for_short_video,
        "short_video_comment_trigger_length": config.short_video_comment_trigger_length,
        "comment_max_per_post": config.comment_max_per_post,
        "export_formats": config.export_formats,
        "output_dir": config.output_dir,
        "queue_timeout_seconds": config.queue_timeout_seconds,
    }, ensure_ascii=False)

    with get_session() as session:
        run = PipelineRun(
            event_id=config.event_id,
            state=PipelineState.QUEUED,
            mode=config.run_mode,
            config_json=config_json,
            result_json=json.dumps({
                "completed_engines": [],
                "failed_engines": [],
                "platform_status": _build_initial_platform_status(resolved_platforms),
                "report_artifacts": {},
                "export_paths": {},
            }),
        )
        session.add(run)
        session.flush()
        run_id = run.id

    return run_id


def _execute_pipeline(
    pipeline_run_id: int,
    config: PipelineConfig,
    start_ts: float,
    resume_from: str | None,
) -> PipelineResult:
    """执行（或恢复）流水线的核心逻辑。"""
    from sinopulse.llm.usage_tracker import flush_usage_queue

    completed_engines: list[str] = []
    failed_engines: list[str] = []
    engine_results: dict[str, dict | None] = {}
    report_path: str | None = None
    export_paths: dict = {}
    final_error: str | None = None

    # 如果是恢复模式，跳过已完成的 Engine
    skip_until_found = resume_from is not None
    resume_target = resume_from

    # 更新状态为 running
    _update_run_state(pipeline_run_id, PipelineState.RUNNING)

    for engine_name, dependencies in ENGINE_SEQUENCE:
        # --- 恢复模式：跳过已完成的 Engine ---
        if skip_until_found:
            if engine_name == resume_target:
                skip_until_found = False
                # 从失败的 Engine 开始重新执行
            else:
                completed_engines.append(engine_name)
                continue

        # --- 检查是否应跳过 ---
        if engine_name == "data_acquisition" and config.skip_crawl:
            logger.info("Pipeline 跳过 Engine: {} (skip_crawl=True)", engine_name)
            completed_engines.append(engine_name)
            _update_run_result(
                pipeline_run_id,
                completed_engines,
                failed_engines,
                extra={
                    "platform_status": _build_skipped_platform_status(
                        _resolve_target_platforms(config.platforms)
                    )
                },
            )
            continue

        if engine_name == "data_processing" and config.skip_processing:
            logger.info("Pipeline 跳过 Engine: {} (skip_processing=True)", engine_name)
            completed_engines.append(engine_name)
            continue

        # --- 检查依赖是否满足 ---
        dep_failed = [dep for dep in dependencies if dep in failed_engines]
        if dep_failed:
            logger.warning(
                "Pipeline 跳过 Engine: {} (依赖失败: {})",
                engine_name, dep_failed,
            )
            failed_engines.append(engine_name)
            continue

        # --- 执行 Engine ---
        result = _run_engine(
            pipeline_run_id=pipeline_run_id,
            engine_name=engine_name,
            config=config,
            engine_results=engine_results,
        )

        if result is not None:
            completed_engines.append(engine_name)
            engine_results[engine_name] = result
            result_extra: dict[str, Any] = {}

            # 提取报告路径
            if engine_name == "report" and isinstance(result, dict):
                rp = result.get("report_path")
                if rp:
                    report_path = str(rp)
                result_extra["report_artifacts"] = {
                    "markdown_path": result.get("report_path"),
                    "html_path": result.get("report_html_path"),
                    "pdf_path": result.get("report_pdf_path"),
                    "word_count": result.get("word_count"),
                    "section_count": result.get("section_count"),
                }

            # 提取导出路径
            if engine_name == "export" and isinstance(result, dict):
                export_paths = result.get("export_paths", {})
                result_extra["export_paths"] = export_paths

            if engine_name == "data_acquisition" and isinstance(result, dict):
                result_extra["crawl_batch_id"] = result.get("crawl_batch_id")
                result_extra["platform_status"] = result.get("platform_status")
        else:
            failed_engines.append(engine_name)
            result_extra = {}

        # 更新中间结果到数据库
        _update_run_result(
            pipeline_run_id,
            completed_engines,
            failed_engines,
            extra=result_extra,
        )

    # --- 确定最终状态 ---
    elapsed = time.perf_counter() - start_ts

    if not failed_engines:
        final_state = PipelineState.COMPLETED
    elif completed_engines:
        final_state = PipelineState.PARTIAL_FAILED
        final_error = f"失败的 Engine: {', '.join(failed_engines)}"
    else:
        final_state = PipelineState.FAILED
        final_error = f"全部 Engine 失败: {', '.join(failed_engines)}"

    # 更新最终状态
    with get_session() as session:
        run = session.get(PipelineRun, pipeline_run_id)
        if run:
            existing_result = _load_json_dict(run.result_json)
            run.state = final_state
            run.current_engine = None
            run.ended_at = datetime.now(timezone.utc)
            run.error_message = final_error
            run.result_json = json.dumps({
                **existing_result,
                "completed_engines": completed_engines,
                "failed_engines": failed_engines,
                "duration_seconds": round(elapsed, 2),
                "report_artifacts": existing_result.get("report_artifacts", {}),
                "export_paths": export_paths,
            }, ensure_ascii=False)

    logger.info(
        "Pipeline 完成: run_id={}, state={}, completed={}, failed={}, elapsed={:.1f}s",
        pipeline_run_id, final_state.value,
        completed_engines, failed_engines, elapsed,
    )
    flushed = flush_usage_queue()
    logger.info("LLM 用量队列已刷写: {} 条记录", flushed)

    return PipelineResult(
        pipeline_run_id=pipeline_run_id,
        event_id=config.event_id,
        state=final_state.value,
        completed_engines=completed_engines,
        failed_engines=failed_engines,
        report_path=report_path,
        export_paths=export_paths or None,
        duration_seconds=round(elapsed, 2),
        error_message=final_error,
    )


def _run_engine(
    pipeline_run_id: int,
    engine_name: str,
    config: PipelineConfig,
    engine_results: dict[str, dict | None],
) -> dict | None:
    """执行单个 Engine 并更新状态。

    1. 更新 PipelineRun: current_engine=engine_name, state=running
    2. 调用对应 Engine 函数
    3. 成功 → 返回结果 dict
    4. 失败 → 记录错误，更新 state=partial_failed，返回 None
    """
    logger.info("Engine 开始: {}", engine_name)
    _update_run_engine(pipeline_run_id, engine_name, PipelineState.RUNNING)

    try:
        result = _dispatch_engine(pipeline_run_id, engine_name, config, engine_results)
        logger.info("Engine 完成: {}", engine_name)
        return result

    except Exception as exc:
        error_msg = f"{engine_name}: {type(exc).__name__}: {exc}"
        tb = traceback.format_exc()
        logger.error("Engine 失败: {}\n{}", error_msg, tb)

        _update_run_engine(pipeline_run_id, engine_name, PipelineState.PARTIAL_FAILED)
        with get_session() as session:
            run = session.get(PipelineRun, pipeline_run_id)
            if run:
                existing_error = run.error_message or ""
                run.error_message = (
                    f"{existing_error}\n{error_msg}" if existing_error else error_msg
                ).strip()

        return None


def _dispatch_engine(
    pipeline_run_id: int,
    engine_name: str,
    config: PipelineConfig,
    engine_results: dict[str, dict | None],
) -> dict:
    """根据 engine_name 调度到具体的 Engine 函数。"""
    if engine_name == "event_understanding":
        return _run_event_understanding(config)

    if engine_name == "data_acquisition":
        return _run_data_acquisition(pipeline_run_id, config)

    if engine_name == "data_processing":
        return _run_data_processing(config)

    if engine_name == "political_analysis":
        return _run_political_analysis(config)

    if engine_name == "evidence_audit":
        return _run_evidence_audit(config, engine_results)

    if engine_name == "report":
        return _run_report(config, engine_results)

    if engine_name == "export":
        return _run_export(config, engine_results)

    raise ValueError(f"未知的 engine_name: {engine_name}")


# ----------------------------------------------------------------------
# 各 Engine 的具体调用逻辑
# ----------------------------------------------------------------------

def _run_event_understanding(config: PipelineConfig) -> dict:
    """Engine 1：事件理解。如果事件已有 Keyword 数据则跳过解析。"""
    from sinopulse.engines.event_understanding.engine import EventUnderstandingEngine

    with get_session() as session:
        event = session.get(Event, config.event_id)
        if event is None:
            raise ValueError(f"event_id={config.event_id} 不存在")

        # 检查是否已有 Keyword（已解析过的事件无需重复解析）
        existing_keywords = (
            session.scalars(
                select(Keyword.keyword)
                .where(Keyword.event_id == config.event_id)
                .limit(1)
            ).first()
        )
        if existing_keywords is not None:
            logger.info(
                "Engine 1 跳过: event_id={} 已有 Keyword 数据",
                config.event_id,
            )
            return {"status": "skipped", "reason": "event_already_parsed"}

        event_name = event.name

    engine = EventUnderstandingEngine(run_mode=config.run_mode)
    event_config = engine.parse_event(event_name)

    with get_session() as session:
        engine.save_event(session, event_config)

    return {"status": "completed", "event_config": event_config}


def _run_data_acquisition(pipeline_run_id: int, config: PipelineConfig) -> dict:
    """Engine 2：数据采集（爬虫）。"""
    from sinopulse.engines.data_acquisition.engine import crawl

    # 获取关键词
    with get_session() as session:
        keywords = list(
            session.scalars(
                select(Keyword.keyword)
                .where(Keyword.event_id == config.event_id)
                .order_by(Keyword.id.asc())
            ).all()
        )

    if not keywords:
        raise ValueError(f"event_id={config.event_id} 无可用关键词，请先执行 Engine 1")

    resolved_platforms = _resolve_target_platforms(config.platforms)
    if not resolved_platforms:
        raise ValueError("至少选择一个采集平台")

    def _on_crawl_status(payload: dict[str, Any]) -> None:
        _merge_run_result(
            pipeline_run_id,
            {
                "crawl_batch_id": payload.get("batch_id"),
                "platform_status": payload,
            },
        )

    result = crawl(
        event_id=config.event_id,
        keywords=keywords,
        max_count=config.crawl_max_count,
        platforms=resolved_platforms,
        parallel=config.parallel_crawl,
        max_platform_workers=config.max_platform_workers,
        auto_comment_for_short_video=config.auto_comment_for_short_video,
        short_video_comment_trigger_length=config.short_video_comment_trigger_length,
        comment_max_per_post=config.comment_max_per_post,
        status_callback=_on_crawl_status,
    )

    return {
        "status": "completed",
        "crawl_batch_id": result.get("batch_id"),
        "total_fetched": result.get("total_fetched", 0),
        "total_stored": result.get("total_stored", 0),
        "parallel": result.get("parallel", False),
        "max_platform_workers": result.get("max_platform_workers", 1),
        "platform_status": result.get("platform_status"),
        "platform_summary": result.get("platform_summary", {}),
        "comment_tasks": result.get("comment_tasks", 0),
        "comment_total_stored": result.get("comment_total_stored", 0),
    }


def _run_data_processing(config: PipelineConfig) -> dict:
    """Engine 3：数据处理。"""
    from sinopulse.engines.data_processing.engine import process

    result = process(event_id=config.event_id)

    return {
        "status": "completed",
        "total_input": result.total_input,
        "total_after_dedup": result.total_after_dedup,
        "total_after_filter": result.total_after_filter,
        "num_clusters": result.num_clusters,
        "num_samples": result.num_samples,
    }


def _run_political_analysis(config: PipelineConfig) -> dict:
    """Engine 4：政治分析。"""
    from sinopulse.engines.political_analysis.engine import analyze

    report = analyze(
        event_id=config.event_id,
        mode=config.run_mode,
    )

    return {
        "status": "completed",
        "batch_id": report.batch_id,
        "total_samples": report.total_samples,
        "total_inferred": report.total_inferred,
        "total_judged": report.total_judged,
    }


def _run_evidence_audit(
    config: PipelineConfig,
    engine_results: dict[str, dict | None],
) -> dict:
    """Engine 5：证据审计。"""
    from sinopulse.engines.evidence_audit.engine import audit

    batch_id = _get_analysis_batch_id(engine_results)

    package = audit(event_id=config.event_id, batch_id=batch_id)

    return {
        "status": "completed",
        "total_conclusions": len(package.conclusions),
        "total_links": package.total_links,
        "coverage": package.coverage,
    }


def _run_report(
    config: PipelineConfig,
    engine_results: dict[str, dict | None],
) -> dict:
    """Engine 7：报告生成。"""
    from sinopulse.engines.report.engine import generate_report

    batch_id = _get_analysis_batch_id(engine_results)

    output_dir = config.output_dir or str(Path(__file__).resolve().parents[2] / "reports")

    report_result = generate_report(
        event_id=config.event_id,
        batch_id=batch_id,
        run_mode=config.run_mode,
        output_dir=output_dir,
    )

    report_path = str(report_result.file_path) if report_result.file_path else None
    report_html_path = str(report_result.html_path) if report_result.html_path else None
    report_pdf_path = str(report_result.pdf_path) if report_result.pdf_path else None

    return {
        "status": "completed",
        "report_path": report_path,
        "report_html_path": report_html_path,
        "report_pdf_path": report_pdf_path,
        "word_count": report_result.word_count,
        "section_count": report_result.section_count,
    }


def _run_export(
    config: PipelineConfig,
    engine_results: dict[str, dict | None],
) -> dict:
    """Export：导出分析数据和报告。"""
    from sinopulse.export import export_csv, export_json, export_report

    output_dir = config.output_dir or str(Path(__file__).resolve().parents[2] / "exports")
    formats = (
        ["csv", "json", "report"]
        if config.export_formats is None
        else list(config.export_formats)
    )
    export_paths: dict[str, str] = {}

    batch_id = _get_analysis_batch_id(engine_results)

    if "csv" in formats:
        csv_result = export_csv(
            event_id=config.event_id,
            output_dir=output_dir,
            batch_id=batch_id,
        )
        export_paths["csv"] = str(csv_result.get("data_file", ""))

    if "json" in formats:
        json_result = export_json(
            event_id=config.event_id,
            output_dir=output_dir,
            batch_id=batch_id,
        )
        export_paths["json"] = str(json_result.get("file", ""))

    if "report" in formats:
        # 尝试从 Engine 7 结果获取报告 markdown
        report_result = engine_results.get("report")
        report_markdown = None
        if report_result and report_result.get("report_path"):
            report_file = Path(report_result["report_path"])
            if report_file.exists():
                report_markdown = report_file.read_text(encoding="utf-8")

        try:
            rpt_result = export_report(
                event_id=config.event_id,
                output_dir=output_dir,
                report_markdown=report_markdown,
            )
            export_paths["report"] = str(rpt_result.get("file", ""))
        except ValueError:
            # 无报告文件可导出（Engine 7 可能未生成）
            logger.warning("export_report 跳过: 无可用报告文件")

    return {
        "status": "completed",
        "export_paths": export_paths,
    }


# ----------------------------------------------------------------------
# 数据库状态更新辅助函数
# ----------------------------------------------------------------------

def _update_run_state(pipeline_run_id: int, state: PipelineState) -> None:
    """更新 PipelineRun 状态。"""
    with get_session() as session:
        run = session.get(PipelineRun, pipeline_run_id)
        if run:
            run.state = state


def _update_run_engine(
    pipeline_run_id: int,
    engine_name: str,
    state: PipelineState,
) -> None:
    """更新 PipelineRun 的 current_engine 和 state。"""
    with get_session() as session:
        run = session.get(PipelineRun, pipeline_run_id)
        if run:
            run.current_engine = engine_name
            run.state = state


def _update_run_result(
    pipeline_run_id: int,
    completed_engines: list[str],
    failed_engines: list[str],
    extra: dict[str, Any] | None = None,
) -> None:
    """更新 PipelineRun 的 result_json（中间进度）。"""
    with get_session() as session:
        run = session.get(PipelineRun, pipeline_run_id)
        if run:
            payload = {
                "completed_engines": completed_engines,
                "failed_engines": failed_engines,
            }
            payload = {
                **_load_json_dict(run.result_json),
                **payload,
            }
            if extra:
                payload.update(extra)
            run.result_json = json.dumps(payload, ensure_ascii=False)


def _merge_run_result(
    pipeline_run_id: int,
    updates: dict[str, Any],
) -> None:
    """增量合并 result_json。"""
    with get_session() as session:
        run = session.get(PipelineRun, pipeline_run_id)
        if run is None:
            return
        payload = _load_json_dict(run.result_json)
        payload.update(updates)
        run.result_json = json.dumps(payload, ensure_ascii=False)


def _wait_for_queue_turn(
    pipeline_run_id: int,
    timeout_seconds: int = 21600,
    poll_interval_seconds: float = _QUEUE_POLL_INTERVAL_SECONDS,
) -> float:
    """FIFO 队列等待，直到当前 run 轮到执行。"""
    start = time.perf_counter()
    while True:
        blocker_id = _find_queue_blocker_run_id(pipeline_run_id)
        if blocker_id is None:
            return round(time.perf_counter() - start, 2)

        elapsed = time.perf_counter() - start
        if timeout_seconds >= 0 and elapsed > float(timeout_seconds):
            raise TimeoutError(
                f"run_id={pipeline_run_id} 排队超时（>{timeout_seconds}s），"
                f"仍被 run_id={blocker_id} 阻塞"
            )

        time.sleep(max(0.1, float(poll_interval_seconds)))


def _find_queue_blocker_run_id(pipeline_run_id: int) -> int | None:
    """查找阻塞当前 run 的最早未完成任务。"""
    with get_session() as session:
        stmt = (
            select(PipelineRun.id)
            .where(
                PipelineRun.id < pipeline_run_id,
                PipelineRun.state.in_([PipelineState.RUNNING, PipelineState.QUEUED]),
            )
            .order_by(PipelineRun.id.asc())
            .limit(1)
        )
        blocker = session.scalar(stmt)
    return int(blocker) if blocker is not None else None


def _mark_run_failed(pipeline_run_id: int, error_message: str) -> None:
    """将指定 run 标记为失败。"""
    with get_session() as session:
        run = session.get(PipelineRun, pipeline_run_id)
        if run is None:
            return
        run.state = PipelineState.FAILED
        run.current_engine = None
        run.ended_at = datetime.now(timezone.utc)
        run.error_message = str(error_message or "")
        run.result_json = json.dumps(
            {
                "completed_engines": [],
                "failed_engines": [],
                "duration_seconds": 0.0,
                "error_message": run.error_message,
            },
            ensure_ascii=False,
        )


def _check_no_running_pipeline() -> None:
    """检查是否有正在运行的 Pipeline（兼容旧逻辑）。

    若存在 state=running 或 state=queued 的 Pipeline，抛出异常阻止启动新的。
    """
    with get_session() as session:
        running_ids = list(session.scalars(
            select(PipelineRun.id).where(
                PipelineRun.state.in_([PipelineState.RUNNING, PipelineState.QUEUED])
            )
        ).all())

    if running_ids:
        raise RuntimeError(
            f"存在正在运行的 Pipeline（run_id={running_ids}），"
            "请等待其完成或手动将其状态改为 failed 后再启动新 Pipeline"
        )


def _get_analysis_batch_id(engine_results: dict[str, dict | None]) -> int | None:
    """从 Engine 4 结果中提取 batch_id。"""
    analysis_result = engine_results.get("political_analysis")
    return analysis_result.get("batch_id") if analysis_result else None


def _resolve_target_platforms(platforms: list[str] | None) -> list[str]:
    """解析平台列表；None 表示默认七平台，空列表保持为空。"""
    if platforms is None:
        return list(DEFAULT_CRAWL_PLATFORMS)

    resolved: list[str] = []
    seen: set[str] = set()
    for item in platforms:
        platform = str(item or "").strip().lower()
        if not platform or platform in seen:
            continue
        seen.add(platform)
        resolved.append(platform)
    return resolved


def _build_initial_platform_status(platforms: list[str]) -> dict[str, Any]:
    stats = {
        platform: {
            "status": "pending",
            "total_keywords": 0,
            "completed_keywords": 0,
            "failed_keywords": 0,
            "total_fetched": 0,
            "total_stored": 0,
            "comment_total_stored": 0,
            "error_count": 0,
        }
        for platform in platforms
    }
    return {
        "ordered_platforms": list(platforms),
        "current_platform": None,
        "completed_platforms": [],
        "failed_platforms": [],
        "stats": stats,
    }


def _build_skipped_platform_status(platforms: list[str]) -> dict[str, Any]:
    payload = _build_initial_platform_status(platforms)
    for item in payload["stats"].values():
        item["status"] = "skipped"
    return payload


def _load_json_dict(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}
