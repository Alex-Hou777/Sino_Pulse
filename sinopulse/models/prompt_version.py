"""PromptVersion 模型与版本同步工具。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Boolean, DateTime, Index, String, Text, select
from sqlalchemy.orm import Mapped, mapped_column

from sinopulse.models.database import Base, get_session


@dataclass(slots=True)
class PromptVersionRef:
    """PromptVersion 的轻量引用，避免返回 detached ORM 对象。"""

    id: int
    agent_name: str
    version: str
    system_prompt_hash: str
    is_active: bool


class PromptVersion(Base):
    """Prompt 版本注册表。"""

    __tablename__ = "prompt_versions"
    __table_args__ = (
        Index("ix_prompt_versions_agent_active", "agent_name", "is_active"),
        Index("ix_prompt_versions_agent_version", "agent_name", "version"),
        Index("ix_prompt_versions_hash", "system_prompt_hash"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    agent_name: Mapped[str] = mapped_column(
        String(100), nullable=False, comment="agent 标识（如 sentiment_agent）"
    )
    version: Mapped[str] = mapped_column(
        String(50), nullable=False, comment="版本号（如 v0.3.1）"
    )
    system_prompt_hash: Mapped[str] = mapped_column(
        String(64), nullable=False, comment="system prompt 的 SHA-256"
    )
    description: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="版本说明"
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, comment="是否为当前激活版本"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=lambda: datetime.now(timezone.utc)
    )


def hash_system_prompt(system_prompt: str) -> str:
    """计算 system prompt 的 SHA-256。"""
    payload = str(system_prompt or "").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sync_prompt_version(
    agent_name: str,
    version: str,
    system_prompt: str,
    description: str | None = None,
) -> PromptVersionRef:
    """同步 PromptVersion 表并返回当前激活版本。

    规则：
    1. 若代码版本（agent+version+hash）不存在，则自动注册；
    2. 若该 agent 尚无激活版本，则将代码版本激活；
    3. 若已有激活版本，保持激活状态不变（Agent 启动读取激活版本）。
    """
    normalized_agent = str(agent_name or "").strip() or "unknown_agent"
    normalized_version = str(version or "").strip() or "v0.0.0"
    prompt_hash = hash_system_prompt(system_prompt)

    with get_session() as session:
        code_stmt = (
            select(PromptVersion)
            .where(
                PromptVersion.agent_name == normalized_agent,
                PromptVersion.version == normalized_version,
                PromptVersion.system_prompt_hash == prompt_hash,
            )
            .order_by(PromptVersion.id.desc())
            .limit(1)
        )
        code_row = session.scalar(code_stmt)
        if code_row is None:
            code_row = PromptVersion(
                agent_name=normalized_agent,
                version=normalized_version,
                system_prompt_hash=prompt_hash,
                description=description,
                is_active=False,
            )
            session.add(code_row)
            session.flush()

        active_stmt = (
            select(PromptVersion)
            .where(
                PromptVersion.agent_name == normalized_agent,
                PromptVersion.is_active == True,  # noqa: E712
            )
            .order_by(PromptVersion.id.desc())
            .limit(1)
        )
        active_row = session.scalar(active_stmt)
        if active_row is None:
            _deactivate_agent_rows(session, normalized_agent)
            code_row.is_active = True
            session.flush()
            active_row = code_row

        return PromptVersionRef(
            id=int(active_row.id),
            agent_name=str(active_row.agent_name),
            version=str(active_row.version),
            system_prompt_hash=str(active_row.system_prompt_hash),
            is_active=bool(active_row.is_active),
        )


def _deactivate_agent_rows(session, agent_name: str) -> None:
    stmt = (
        select(PromptVersion)
        .where(
            PromptVersion.agent_name == agent_name,
            PromptVersion.is_active == True,  # noqa: E712
        )
    )
    for row in session.scalars(stmt).all():
        row.is_active = False


__all__ = ["PromptVersion", "PromptVersionRef", "hash_system_prompt", "sync_prompt_version"]
