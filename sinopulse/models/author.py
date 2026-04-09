"""Author 模型（脱敏存储）。

作者信息采用隐私保护设计：不存储平台原始 user_id，
只存储 SHA-256 单向哈希（platform_uid_hash），满足学术研究隐私保护要求。
"""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Boolean, DateTime, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from sinopulse.models.database import Base


class Author(Base):
    """社交平台用户（脱敏存储）。

    脱敏边界：
    - 采集阶段：Engine 2 临时持有平台原始 user_id，仅用于去重
    - 入库阶段：只存 platform_uid_hash（SHA-256），原始 ID 即时丢弃
    - nickname 保留用于研究上下文，不作为身份标识
    """

    __tablename__ = "author"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    platform: Mapped[str] = mapped_column(
        String(50), nullable=False,
        comment="所属平台：weibo / bilibili / douyin 等"
    )
    platform_uid_hash: Mapped[str] = mapped_column(
        String(64), nullable=False,
        comment="平台用户 ID 的 SHA-256 单向哈希（64 位十六进制字符串）"
    )
    nickname: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True,
        comment="用户昵称（保留用于研究上下文，不作为身份标识）"
    )
    follower_count: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True, comment="粉丝数（采集时快照，可能过时）"
    )
    is_verified: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False,
        comment="是否为认证账号（True=平台认证，False=普通用户）"
    )
    first_seen: Mapped[datetime] = mapped_column(
        DateTime, nullable=False,
        default=lambda: datetime.now(timezone.utc),
        comment="首次在系统中出现的时间（UTC）"
    )

    # --- 关联 ---
    posts: Mapped[list["Post"]] = relationship("Post", back_populates="author")
    comments: Mapped[list["Comment"]] = relationship("Comment", back_populates="author")
