"""AnalysisBatch 模型。

记录一次 Political Analysis Engine 运行的元数据，包括分析模式、模型、
prompt 版本、LLM seed 等，支持分析结果的完整可复现性。
"""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import DateTime, ForeignKey, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from sinopulse.models.database import Base


class AnalysisBatch(Base):
    """分析批次元数据。

    每次调用 Engine 4 的 analyze() 写入一行，记录本次分析的全部执行参数。
    AnalysisResult 通过 batch_id 关联到本表，可追溯每条标签的分析上下文。

    可复现性保证：
    - model_name + prompt_version + llm_seed + temperature=0 四项组合
      可完全重现同一批次的分析结果
    """

    __tablename__ = "analysis_batch"
    __table_args__ = (
        Index("ix_batch_event", "event_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(
        ForeignKey("event.id", ondelete="CASCADE"), nullable=False,
        comment="所属事件 ID"
    )
    mode: Mapped[str] = mapped_column(
        String(50), nullable=False,
        comment="分析模式：economy / standard / research"
    )
    model_name: Mapped[str] = mapped_column(
        String(255), nullable=False,
        comment="使用的 LLM 模型名称（如 deepseek-ai/DeepSeek-V3）"
    )
    prompt_version: Mapped[str] = mapped_column(
        String(100), nullable=False,
        comment="Prompt 版本号字符串，用于多版本结果对比（MVP 阶段不建独立表）"
    )
    prompt_version_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("prompt_versions.id", ondelete="SET NULL"), nullable=True,
        comment="关联 PromptVersion.id（保留 prompt_version 字符串以兼容历史数据）"
    )
    llm_seed: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True,
        comment="传入 LLM 的 seed 值，结合 temperature=0 保证结果可复现"
    )
    total_analyzed: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0,
        comment="本批次实际分析的记录数"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False,
        default=lambda: datetime.now(timezone.utc)
    )

    # --- 关联 ---
    results: Mapped[list["AnalysisResult"]] = relationship(
        "AnalysisResult", back_populates="batch", cascade="all, delete-orphan"
    )
