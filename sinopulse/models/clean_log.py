"""CleanLog 模型（记录级清洗日志）。

记录 Engine 3 对单条数据执行的每次操作明细，支持追溯任意记录的完整处理历史。
与 ProcessBatchSummary（批次级汇总）共同构成双层日志体系。
"""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import DateTime, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from sinopulse.models.database import Base


class CleanLog(Base):
    """记录级清洗操作明细。

    每条数据的每次处理操作对应一行，完整记录操作类型、原因、
    原始值和修改值，支持单条数据处理历史的完整回溯。

    与 ProcessBatchSummary 的关系：
    - CleanLog：记录每条数据的每次操作（行粒度明细）
    - ProcessBatchSummary：记录每次 Engine 3 运行的统计摘要（批次粒度汇总）
    """

    __tablename__ = "clean_log"
    __table_args__ = (
        Index("ix_cleanlog_record", "record_type", "record_id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)

    # --- 多态关联（无 FK 约束，支持 post 和 comment）---
    record_type: Mapped[str] = mapped_column(
        String(50), nullable=False, comment="操作对象类型：post / comment"
    )
    record_id: Mapped[int] = mapped_column(
        Integer, nullable=False, comment="操作对象的 id"
    )

    # --- 操作信息 ---
    action: Mapped[str] = mapped_column(
        String(100), nullable=False,
        comment="操作类型，如 deduplicate / normalize / filter_noise / set_cluster / set_sample"
    )
    reason: Mapped[Optional[str]] = mapped_column(
        String(500), nullable=True, comment="执行该操作的原因说明"
    )
    original_value: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="操作前的字段值（JSON 序列化）"
    )
    modified_value: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="操作后的字段值（JSON 序列化）"
    )

    # --- 批次溯源 ---
    batch_id: Mapped[Optional[str]] = mapped_column(
        String(100), nullable=True,
        comment="所属处理批次的字符串标识（对应 ProcessBatchSummary 的业务 batch_id）"
    )

    cleaned_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False,
        default=lambda: datetime.now(timezone.utc),
        comment="操作执行时间（UTC）"
    )
