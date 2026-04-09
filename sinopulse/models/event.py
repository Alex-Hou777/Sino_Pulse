"""Event 和 Keyword 模型。

Event 代表一个国际政治事件，是系统中所有数据的顶层组织单元。
Keyword 是隶属于事件的搜索词条，用于驱动数据采集。
"""

from datetime import date, datetime, timezone
from typing import Optional

from sqlalchemy import Boolean, Date, DateTime, ForeignKey, Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from sinopulse.models.database import Base


class Event(Base):
    """国际政治事件。

    系统中所有数据（Post、Comment、AnalysisResult 等）均通过 event_id
    关联到具体事件，事件是分析、报告、导出的基本单位。
    删除事件时级联删除所有关联数据。
    """

    __tablename__ = "event"
    __table_args__ = (
        Index("ix_event_group_id", "group_id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    group_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("event_group.id", ondelete="SET NULL"),
        nullable=True,
        comment="所属事件组 ID（可为空）",
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False, comment="标准化事件名称")
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="一句话事件描述")
    stance_targets: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="立场分析对象列表（JSON 序列化）"
    )
    start_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True, comment="事件起始日期")
    end_date: Mapped[Optional[date]] = mapped_column(
        Date, nullable=True, comment="事件结束日期（None 表示持续中）"
    )
    status: Mapped[str] = mapped_column(
        String(50), nullable=False, default="active",
        comment="事件状态：active / archived"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False,
        default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc)
    )

    # --- 关联 ---
    keywords: Mapped[list["Keyword"]] = relationship(
        "Keyword", back_populates="event", cascade="all, delete-orphan"
    )
    background_sources: Mapped[list["BackgroundSource"]] = relationship(
        "BackgroundSource", back_populates="event", cascade="all, delete-orphan"
    )
    group: Mapped[Optional["EventGroup"]] = relationship("EventGroup", back_populates="events")


class Keyword(Base):
    """事件搜索词条。

    每个关键词对应一条采集任务的搜索词，支持按平台限定范围。
    is_primary 标记由 Event Parser Agent 生成的核心词，其余为 Query Expansion 扩展词。
    """

    __tablename__ = "keyword"
    __table_args__ = (
        Index("ix_keyword_event", "event_id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(
        ForeignKey("event.id", ondelete="CASCADE"), nullable=False,
        comment="所属事件 ID"
    )
    keyword: Mapped[str] = mapped_column(String(255), nullable=False, comment="搜索词条")
    is_primary: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False,
        comment="True=Event Parser 核心词，False=Query Expansion 扩展词"
    )
    platform_scope: Mapped[Optional[str]] = mapped_column(
        String(100), nullable=True,
        comment="适用平台（None=全平台，weibo/bilibili 等=限定平台）"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False,
        default=lambda: datetime.now(timezone.utc)
    )

    # --- 关联 ---
    event: Mapped["Event"] = relationship("Event", back_populates="keywords")
