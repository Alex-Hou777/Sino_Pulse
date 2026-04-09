"""
工作流编排层（Orchestrator）。

串联 Engine 1-7 与 Export，管理全流程状态。
Pipeline 通过函数调用编排各 Engine；
含爬虫的任务用 subprocess.Popen 进程隔离，
不含爬虫的任务用 threading.Thread。
运行状态持久化到 PipelineRun 表，支持 Streamlit 实时进度轮询。
"""

from sinopulse.orchestrator.pipeline import (
    PipelineConfig,
    PipelineGroupResult,
    PipelineResult,
    get_pipeline_status,
    resume_pipeline,
    run_pipeline,
    run_pipeline_group,
)
from sinopulse.orchestrator.state import TaskState

__all__ = [
    "PipelineConfig",
    "PipelineGroupResult",
    "PipelineResult",
    "TaskState",
    "get_pipeline_status",
    "resume_pipeline",
    "run_pipeline",
    "run_pipeline_group",
]
