"""EvidenceLink 模型（证据链）。

建立报告结论到原始数据的可追溯链路，满足学术研究证据要求。
由 Engine 5（Evidence Audit Engine）生成和维护。
"""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import DateTime, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from sinopulse.models.database import Base


class EvidenceLink(Base):
    """报告结论与原始数据的证据链接。

    每条证据链接将报告中的一个结论（claim）绑定到一条具体的原始数据记录。
    同一 claim 可能对应多条 EvidenceLink（多条帖子支撑同一结论）。

    Top-K 截断规则（Evidence Linker）：
    - 传给 LLM 的 prompt 中只包含 Top-5 代表样本
      （置信度最高 3 条 + 离簇中心最近 2 条）
    - 完整样本列表（全量 record_id）保留在本表，供导出和人工审计
    """

    __tablename__ = "evidence_link"
    __table_args__ = (
        Index("ix_evidence_event_section", "event_id", "report_section"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(
        ForeignKey("event.id", ondelete="CASCADE"), nullable=False,
        comment="所属事件 ID"
    )
    report_section: Mapped[str] = mapped_column(
        String(255), nullable=False,
        comment="报告章节标识（如 sentiment_overview / stance_analysis）"
    )
    claim_text: Mapped[str] = mapped_column(
        Text, nullable=False, comment="报告中的具体结论文本"
    )

    # --- 多态关联到原始数据 ---
    record_type: Mapped[str] = mapped_column(
        String(50), nullable=False,
        comment="证据数据类型：post / comment"
    )
    record_id: Mapped[int] = mapped_column(
        Integer, nullable=False, comment="证据数据的 id（Post.id 或 Comment.id）"
    )

    link_type: Mapped[str] = mapped_column(
        String(100), nullable=False, default="support",
        comment="证据关系类型：support（支撑）/ top_k（Top-K 代表样本）/ counter（反例）"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False,
        default=lambda: datetime.now(timezone.utc)
    )
