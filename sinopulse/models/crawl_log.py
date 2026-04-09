"""CrawlLog 模型（采集日志）。

记录每次 Engine 2 采集任务的执行情况，包括平台、关键词、
采集数量和错误信息，用于采集质量监控和问题排查。
"""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import DateTime, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from sinopulse.models.database import Base


class CrawlLog(Base):
    """采集任务执行日志。

    每次针对特定平台+关键词的采集任务对应一行记录。
    batch_id 是字符串标识（如时间戳+事件ID组合），
    同一批次的多个关键词各自记录一行。
    """

    __tablename__ = "crawl_log"
    __table_args__ = (
        Index("ix_crawllog_event", "event_id", "platform"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    batch_id: Mapped[str] = mapped_column(
        String(100), nullable=False,
        comment="本次采集批次的字符串标识（时间戳+事件ID 组合）"
    )
    event_id: Mapped[int] = mapped_column(
        ForeignKey("event.id", ondelete="CASCADE"), nullable=False,
        comment="所属事件 ID"
    )
    platform: Mapped[str] = mapped_column(
        String(50), nullable=False, comment="采集平台：weibo / bilibili 等"
    )
    keyword: Mapped[str] = mapped_column(
        String(255), nullable=False, comment="本次采集使用的搜索词条"
    )

    # --- 时间字段 ---
    start_time: Mapped[datetime] = mapped_column(
        DateTime, nullable=False,
        default=lambda: datetime.now(timezone.utc),
        comment="采集开始时间（UTC）"
    )
    end_time: Mapped[Optional[datetime]] = mapped_column(
        DateTime, nullable=True, comment="采集结束时间（UTC，失败时可为 None）"
    )

    # --- 统计字段 ---
    total_fetched: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, comment="从平台获取的原始条目数"
    )
    total_stored: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0,
        comment="实际写入数据库的条目数（去重后）"
    )
    error_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, comment="采集过程中的错误次数"
    )
    error_messages: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="错误信息汇总（JSON 序列化列表）"
    )
    metrics_json: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="平台采集质量指标快照（JSON）"
    )
