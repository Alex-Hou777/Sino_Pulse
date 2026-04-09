"""PipelineRun 模型（流水线运行状态持久化）。

Pipeline 在后台线程/子进程运行，状态持久化到数据库，
Streamlit 通过轮询本表渲染实时进度，页面刷新或进程重启后状态不丢失。
"""

import enum
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import DateTime, Enum, ForeignKey, Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from sinopulse.models.database import Base


class PipelineState(str, enum.Enum):
    """流水线运行状态枚举。

    状态流转：
        queued → running → completed
                    ↓
               llm_calling → completed
                    ↓
               retrying → llm_calling（重试成功）
                    ↓
               degraded → completed（降级模型成功）
                    ↓
               partial_failed → completed（跳过失败部分继续）
                    ↓
                 failed（重试和降级均耗尽）
    """

    QUEUED = "queued"               # 等待执行
    RUNNING = "running"             # Engine 正在执行（确定性逻辑）
    LLM_CALLING = "llm_calling"     # 正在等待 LLM 响应
    RETRYING = "retrying"           # LLM 调用失败，正在重试
    DEGRADED = "degraded"           # 降级执行（fallback 模型或跳过可选步骤）
    PARTIAL_FAILED = "partial_failed"  # 部分子任务失败，但整体可继续
    COMPLETED = "completed"         # 成功完成
    FAILED = "failed"               # 不可恢复的失败


class PipelineRun(Base):
    """流水线单次运行记录。

    每次调用 pipeline.run_pipeline() 写入一行，实时更新 state 和 current_engine。
    包含 Engine 2（MediaCrawler）的任务通过 subprocess.Popen 子进程执行，
    不含爬虫的任务可用 threading.Thread，两者均通过本表与 Streamlit UI 同步状态。
    """

    __tablename__ = "pipeline_run"
    __table_args__ = (
        Index("ix_piperun_event", "event_id", "started_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(
        ForeignKey("event.id", ondelete="CASCADE"), nullable=False,
        comment="所属事件 ID"
    )
    current_engine: Mapped[Optional[str]] = mapped_column(
        String(100), nullable=True,
        comment="当前正在执行的 Engine 名称（如 data_processing / political_analysis）"
    )
    state: Mapped[PipelineState] = mapped_column(
        Enum(PipelineState), nullable=False, default=PipelineState.QUEUED,
        comment="流水线当前状态（见 PipelineState 枚举）"
    )
    mode: Mapped[str] = mapped_column(
        String(50), nullable=False, default="standard",
        comment="运行模式：economy / standard / research"
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False,
        default=lambda: datetime.now(timezone.utc),
        comment="流水线启动时间（UTC）"
    )
    ended_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime, nullable=True,
        comment="流水线结束时间（UTC，运行中为 None）"
    )
    config_json: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True,
        comment="流水线配置快照（JSON），用于断点恢复"
    )
    result_json: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True,
        comment="中间/最终结果（JSON），含 completed_engines / failed_engines"
    )
    error_message: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True,
        comment="失败时的错误信息（state=failed 或 partial_failed 时填充）"
    )
