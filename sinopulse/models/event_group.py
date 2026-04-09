"""EventGroup 模型。

用于批量事件管理：多个 Event 可归属同一事件组，
供 Pipeline 排队调度与跨事件管理使用。
"""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import DateTime, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from sinopulse.models.database import Base


class EventGroup(Base):
    """事件分组。"""

    __tablename__ = "event_group"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    group_name: Mapped[str] = mapped_column(
        String(255), nullable=False, unique=True,
        comment="事件组名称（唯一）",
    )
    description: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="事件组描述"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    events: Mapped[list["Event"]] = relationship("Event", back_populates="group")

