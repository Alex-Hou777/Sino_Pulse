"""Comment 模型。

评论是对帖子的回复，P0 阶段只采集主贴（Post），评论采集和分析为 P1 阶段。
模型已提前定义以支持数据库完整性。
"""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import DateTime, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from sinopulse.models.database import Base


class Comment(Base):
    """社交平台评论。

    隶属于特定 Post，由平台用户发布。
    P0 阶段不采集评论（AnalysisResult.record_type 固定为 post）。
    P1 阶段接入评论采集后，record_type 扩展为 comment。
    """

    __tablename__ = "comment"
    __table_args__ = (
        Index("ix_comment_post", "post_id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    post_id: Mapped[int] = mapped_column(
        ForeignKey("post.id", ondelete="CASCADE"), nullable=False,
        comment="所属帖子 ID"
    )
    author_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("author.id", ondelete="SET NULL"), nullable=True,
        comment="关联作者 ID（脱敏存储）"
    )

    # --- 内容字段 ---
    content: Mapped[str] = mapped_column(Text, nullable=False, comment="评论原始正文")
    clean_content: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="清洗后正文（Engine 3 填充）"
    )

    # --- 时间字段 ---
    publish_time: Mapped[Optional[datetime]] = mapped_column(
        DateTime, nullable=True, comment="评论发布时间（UTC）"
    )

    # --- 互动数据 ---
    likes: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="点赞数")

    # --- 平台标识 ---
    platform: Mapped[str] = mapped_column(String(50), nullable=False, comment="所属平台")
    original_id: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True, comment="平台原始评论 ID"
    )

    crawl_time: Mapped[datetime] = mapped_column(
        DateTime, nullable=False,
        default=lambda: datetime.now(timezone.utc),
        comment="采集入库时间（UTC）"
    )

    # --- 关联 ---
    post: Mapped["Post"] = relationship("Post", back_populates="comments")
    author: Mapped[Optional["Author"]] = relationship("Author", back_populates="comments")
