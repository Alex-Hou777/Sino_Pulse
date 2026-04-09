"""AnalysisResult 模型（窄表设计）。

一条标签一行，同一文本的情感标签和立场标签分别存为独立行。
通过 record_type + record_id 实现多态关联（P0 只指向 Post；Comment 分析为 P1）。
"""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from sinopulse.models.database import Base


class AnalysisResult(Base):
    """政治分析标签（窄表）。

    窄表设计：每条记录存储一个维度的标签（情感 OR 立场 OR 议题）。
    同一文本对同一 target 的情感和立场各存一行，对不同 target 各存独立行。

    字段说明：
    - record_type + record_id：多态关联，P0 固定 record_type="post"
    - label_type：sentiment / stance / topic / frame（P2）
    - target：立场分析的对象实体（如"美国关税政策"），情感分析可为 None
    - is_inferred：True 表示该行由聚类推断传播而来（非直接 LLM 分析）
    - batch_id：关联 AnalysisBatch，通过 batch 追溯 event_id 和分析参数
    """

    __tablename__ = "analysis_result"
    __table_args__ = (
        Index("ix_ar_record", "record_type", "record_id"),
        Index("ix_ar_batch_label", "batch_id", "label_type", "label_value"),
        Index("ix_ar_confidence", "label_type", "confidence"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)

    # --- 多态关联 ---
    record_type: Mapped[str] = mapped_column(
        String(50), nullable=False,
        comment="关联记录类型：post（P0）/ comment（P1）"
    )
    record_id: Mapped[int] = mapped_column(
        Integer, nullable=False, comment="关联记录的 id（Post.id 或 Comment.id）"
    )

    # --- 标签字段 ---
    label_type: Mapped[str] = mapped_column(
        String(50), nullable=False,
        comment="标签维度：sentiment / stance / topic / frame（P2）"
    )
    label_value: Mapped[str] = mapped_column(
        String(100), nullable=False,
        comment="标签值，如 positive / negative / neutral / support / oppose"
    )
    target: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True,
        comment="立场分析的目标实体（stance 时必填，sentiment 时可为 None）"
    )
    confidence: Mapped[float] = mapped_column(
        Float, nullable=False, comment="标签置信度（0.0～1.0）"
    )

    # --- 分析参数（冗余存储，便于快速查询，主要来源是 batch）---
    model_name: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True, comment="本条标签使用的模型（冗余于 AnalysisBatch）"
    )
    prompt_version: Mapped[Optional[str]] = mapped_column(
        String(100), nullable=True, comment="本条标签使用的 prompt 版本（冗余于 AnalysisBatch）"
    )

    # --- 批次关联 ---
    batch_id: Mapped[int] = mapped_column(
        ForeignKey("analysis_batch.id", ondelete="CASCADE"), nullable=False,
        comment="所属分析批次 ID（int FK，与 AnalysisBatch.id 类型对齐）"
    )

    # --- 推断标记 ---
    is_inferred: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False,
        comment="True=由聚类推断传播（同簇主样本标签传播而来），False=直接 LLM 分析"
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False,
        default=lambda: datetime.now(timezone.utc)
    )

    # --- 关联 ---
    batch: Mapped["AnalysisBatch"] = relationship("AnalysisBatch", back_populates="results")
