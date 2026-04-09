"""LLMUsageLog 模型（LLM Token 用量记录）。

每次 LLM 调用后自动写入，用于 Token 成本统计和各 Engine/Agent 用量分析。
由 LLMClient 的 invoke() 方法自动记录，无需 Engine 手动调用。
"""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import DateTime, Float, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from sinopulse.models.database import Base


class LLMUsageLog(Base):
    """LLM 调用 Token 用量日志。

    记录每次 LLM API 调用的 token 消耗和预估成本，
    支持按 Engine、Agent、模型维度进行成本归因分析。

    cost_usd 为预估值，按硅基流动定价计算，实际计费以平台账单为准。
    """

    __tablename__ = "llm_usage_log"
    __table_args__ = (
        Index("ix_llm_usage_engine", "engine_name", "created_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)

    # --- 调用来源 ---
    engine_name: Mapped[str] = mapped_column(
        String(100), nullable=False,
        comment="发起调用的 Engine 名称（如 event_understanding / political_analysis）"
    )
    agent_name: Mapped[Optional[str]] = mapped_column(
        String(100), nullable=True,
        comment="发起调用的 Agent 名称（如 sentiment_agent / judge_agent）"
    )
    model_name: Mapped[str] = mapped_column(
        String(255), nullable=False,
        comment="实际使用的模型名称（降级时可能与请求模型不同）"
    )

    # --- Token 统计 ---
    prompt_tokens: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, comment="输入 token 数"
    )
    completion_tokens: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, comment="输出 token 数"
    )
    total_tokens: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, comment="总 token 数（prompt + completion）"
    )
    cost_usd: Mapped[Optional[float]] = mapped_column(
        Float, nullable=True,
        comment="预估成本（USD，按硅基流动定价计算）"
    )

    # --- 调用上下文 ---
    run_mode: Mapped[Optional[str]] = mapped_column(
        String(50), nullable=True,
        comment="运行模式：economy / standard / research"
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False,
        default=lambda: datetime.now(timezone.utc)
    )
