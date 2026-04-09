"""Post 模型（帖子/视频/笔记）。

Post 是系统中的核心数据单元，存储从各平台采集的原始内容及 Engine 3 清洗后的结果。
原始字段由 Engine 2 填充，清洗字段（clean_content、is_duplicate 等）由 Engine 3 填充。
"""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    Boolean, DateTime, ForeignKey, Index, Integer,
    String, Text, UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from sinopulse.models.database import Base


class Post(Base):
    """社交平台帖子/视频/笔记。

    设计要点：
    - content 存原始正文（NOT NULL，入库后不修改）
    - clean_content 存清洗后版本（由 Engine 3 填充，可 NULL）
    - (platform, original_id) 联合唯一约束防止重复入库
    - is_duplicate / is_noise / cluster_id / is_sample 由 Engine 3 填充
    - raw_json 入库前已由 Engine 2 脱敏（author_id→hash，移除 homepage_url）
    """

    __tablename__ = "post"
    __table_args__ = (
        UniqueConstraint("platform", "original_id", name="uq_post_platform_oid"),
        Index("ix_post_event_platform", "event_id", "platform"),
        Index("ix_post_publish_time", "publish_time"),
        Index("ix_post_cluster", "event_id", "cluster_id", "is_sample"),
        Index("ix_post_source", "source_keyword", "crawl_batch_id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(
        ForeignKey("event.id", ondelete="CASCADE"), nullable=False,
        comment="所属事件 ID"
    )
    platform: Mapped[str] = mapped_column(
        String(50), nullable=False,
        comment="平台标识：weibo / bilibili / douyin / zhihu / xiaohongshu / kuaishou / tieba"
    )
    original_id: Mapped[str] = mapped_column(
        String(255), nullable=False,
        comment="平台原始帖子 ID（与 platform 联合唯一）"
    )
    author_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("author.id", ondelete="SET NULL"), nullable=True,
        comment="关联作者 ID（脱敏存储）"
    )

    # --- 内容字段 ---
    content: Mapped[str] = mapped_column(Text, nullable=False, comment="原始正文（不可修改）")
    clean_content: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="清洗后正文（Engine 3 填充）"
    )

    # --- 时间字段 ---
    publish_time: Mapped[Optional[datetime]] = mapped_column(
        DateTime, nullable=True, comment="原始发布时间（UTC）"
    )
    crawl_time: Mapped[datetime] = mapped_column(
        DateTime, nullable=False,
        default=lambda: datetime.now(timezone.utc),
        comment="采集入库时间（UTC）"
    )

    # --- 元数据字段 ---
    url: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True, comment="帖子 URL")
    likes: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="点赞数")
    comments_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="评论数")
    reposts: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="转发数")
    views: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="浏览数")

    # --- 采集溯源字段 ---
    source_type: Mapped[str] = mapped_column(
        String(50), nullable=False, default="crawled",
        comment="数据来源：crawled（爬取）/ imported（CSV 导入）"
    )
    source_keyword: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True, comment="触发此帖子采集的搜索词条"
    )
    crawl_batch_id: Mapped[Optional[str]] = mapped_column(
        String(100), nullable=True, comment="采集批次 ID，对应 CrawlLog.batch_id"
    )

    # --- 原始 JSON（已脱敏）---
    raw_json: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True,
        comment="脱敏后的平台原始响应 JSON（author_id→hash，移除 homepage_url）"
    )

    # --- Engine 3 清洗字段 ---
    is_duplicate: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, comment="是否为重复帖子（Engine 3 标记）"
    )
    duplicate_of: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True,
        comment="指向原始帖子的 original_id（is_duplicate=True 时填充）"
    )
    is_noise: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, comment="是否为噪音（广告/机器人/短文本）"
    )
    noise_reason: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True, comment="判定为噪音的原因"
    )

    # --- Engine 3 聚类/采样字段 ---
    cluster_id: Mapped[Optional[str]] = mapped_column(
        String(100), nullable=True, comment="所属聚类 ID（Engine 3 聚类后填充）"
    )
    is_sample: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False,
        comment="是否为代表性样本（Engine 4 分析的输入集）"
    )

    # --- 关联 ---
    comments: Mapped[list["Comment"]] = relationship(
        "Comment", back_populates="post", cascade="all, delete-orphan"
    )
    author: Mapped[Optional["Author"]] = relationship("Author", back_populates="posts")
