"""ProcessBatchSummary 模型（批次级处理汇总）。

记录每次 Engine 3 运行的统计摘要，用于处理统计看板和质量监控。
与 CleanLog（记录级明细）共同构成双层日志体系。
"""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from sinopulse.models.database import Base


class ProcessBatchSummary(Base):
    """Engine 3 单次运行的批次级统计摘要。

    每次 Engine 3 的 process() 完成后写入一行，包含去重率、过滤率、
    聚类数、采样数等统计信息，支持处理质量看板和多次运行对比。

    与 CleanLog 的关系：
    - 本表：批次维度，一次 Engine 3 运行一行
    - CleanLog：记录维度，该批次内每条数据的每次操作一行
    """

    __tablename__ = "process_batch_summary"
    __table_args__ = (
        Index("ix_procbatch_event", "event_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(
        ForeignKey("event.id", ondelete="CASCADE"), nullable=False,
        comment="所属事件 ID"
    )
    batch_type: Mapped[str] = mapped_column(
        String(100), nullable=False,
        comment="处理类型，如 full_process / dedup_only / recluster"
    )

    # --- 数量统计 ---
    total_input: Mapped[int] = mapped_column(Integer, nullable=False, comment="输入记录总数")
    total_after_dedup: Mapped[int] = mapped_column(Integer, nullable=False, comment="去重后记录数")
    total_after_filter: Mapped[int] = mapped_column(Integer, nullable=False, comment="噪音过滤后记录数")
    num_clusters: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="聚类数量")
    num_samples: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="采样记录数")

    # --- 比率统计 ---
    dedup_rate: Mapped[Optional[float]] = mapped_column(
        Float, nullable=True, comment="去重率（去除比例，0.0～1.0）"
    )
    filter_rate: Mapped[Optional[float]] = mapped_column(
        Float, nullable=True, comment="过滤率（噪音比例，0.0～1.0）"
    )
    processing_time_seconds: Mapped[Optional[float]] = mapped_column(
        Float, nullable=True, comment="处理耗时（秒）"
    )

    # --- 规则记录 ---
    rules_applied: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True,
        comment="本次应用的清洗规则列表（JSON 序列化），便于回溯处理策略"
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False,
        default=lambda: datetime.now(timezone.utc)
    )
