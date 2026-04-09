"""BackgroundSource 模型。

用于存储事件背景信息来源（如 Tavily 新闻搜索结果），
供 Report Engine 生成“事件概述/背景”时引用。
"""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import DateTime, Float, ForeignKey, Index, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from sinopulse.models.database import Base


class BackgroundSource(Base):
    """事件背景来源。

    注意：
    - 不属于社交媒体舆论数据，不写入 Post 表；
    - 作为事件级辅助资料，供报告写作阶段补充背景上下文。
    """

    __tablename__ = "background_source"
    __table_args__ = (
        UniqueConstraint("event_id", "url", name="uq_bg_source_event_url"),
        Index("ix_bg_source_event", "event_id"),
        Index("ix_bg_source_event_type", "event_id", "source_type"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(
        ForeignKey("event.id", ondelete="CASCADE"),
        nullable=False,
        comment="所属事件 ID",
    )
    source_type: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        default="tavily",
        comment="来源类型：tavily / manual 等",
    )
    title: Mapped[str] = mapped_column(String(500), nullable=False, comment="新闻标题")
    url: Mapped[str] = mapped_column(String(1024), nullable=False, comment="原始链接")
    content: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="摘要/正文片段")
    published_date: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
        comment="发布时间（字符串，兼容不同来源格式）",
    )
    source: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        comment="媒体来源（如 Reuters）",
    )
    search_term: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        comment="触发检索的搜索词",
    )
    relevance_score: Mapped[Optional[float]] = mapped_column(
        Float,
        nullable=True,
        comment="检索相关度分数（可空）",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        comment="入库时间（UTC）",
    )

    event: Mapped["Event"] = relationship("Event", back_populates="background_sources")

