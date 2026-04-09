"""Engine 5 入口：Evidence Audit Engine。

对外封装 Evidence Linker，提供：
- audit(): 构建并写入证据链
- get_top_k_for_section(): 查询报告章节 Top-K 证据样本
"""

from __future__ import annotations

from sqlalchemy import select

from sinopulse.engines.evidence_audit.linker import EvidencePackage, build_evidence
from sinopulse.models.analysis_batch import AnalysisBatch
from sinopulse.models.database import get_session
from sinopulse.models.evidence import EvidenceLink
from sinopulse.models.post import Post
from sinopulse.utils.logger import logger


def audit(event_id: int, batch_id: int | None = None) -> EvidencePackage:
    """执行证据审计。

    流程：
    1. 若 batch_id 为 None，查询该 event_id 最新的 AnalysisBatch
    2. 调用 linker.build_evidence(event_id, batch_id)
    3. 日志记录：结论组数量、总证据链数、覆盖率
    4. 返回 EvidencePackage

    Args:
        event_id: 事件 ID。
        batch_id: 可选分析批次 ID。

    Returns:
        EvidencePackage。

    Raises:
        ValueError: 找不到事件分析批次，或 batch_id 不属于该事件。
    """
    logger.info("EvidenceAudit.audit 开始: event_id={}, batch_id={}", event_id, batch_id)
    resolved_batch_id = _resolve_batch_id(event_id, batch_id)

    package = build_evidence(event_id=event_id, batch_id=resolved_batch_id)

    logger.info(
        "EvidenceAudit.audit 完成: event_id={}, batch_id={}, conclusions={}, total_links={}, coverage={:.1%}",
        event_id,
        resolved_batch_id,
        len(package.conclusions),
        package.total_links,
        package.coverage,
    )
    return package


def get_top_k_for_section(event_id: int, report_section: str) -> list[dict]:
    """获取某个报告章节的 Top-K 证据样本。

    供 Report Engine 调用，返回 Top-K 样本的完整信息。

    Returns:
        [{"id": int, "record_id": int, "content": str, "link_type": str, "claim_text": str}, ...]
    """
    logger.info(
        "EvidenceAudit.get_top_k_for_section 开始: event_id={}, report_section={}",
        event_id,
        report_section,
    )

    with get_session() as session:
        stmt = (
            select(
                EvidenceLink.id,
                EvidenceLink.record_id,
                EvidenceLink.link_type,
                EvidenceLink.claim_text,
                Post.clean_content,
                Post.content,
            )
            .join(Post, Post.id == EvidenceLink.record_id)
            .where(
                EvidenceLink.event_id == event_id,
                EvidenceLink.report_section == report_section,
                EvidenceLink.record_type == "post",
                EvidenceLink.link_type == "top_k",
                Post.event_id == event_id,
            )
            .order_by(EvidenceLink.id.asc())
        )
        rows = session.execute(stmt).all()

    payload = [
        {
            "id": int(link_id),
            "record_id": int(record_id),
            "content": ((clean_content or content or "").strip()),
            "link_type": str(link_type),
            "claim_text": str(claim_text),
        }
        for link_id, record_id, link_type, claim_text, clean_content, content in rows
    ]

    logger.info(
        "EvidenceAudit.get_top_k_for_section 完成: event_id={}, report_section={}, rows={}",
        event_id,
        report_section,
        len(payload),
    )
    return payload


def _resolve_batch_id(event_id: int, batch_id: int | None) -> int:
    """解析并校验 batch_id。"""
    with get_session() as session:
        if batch_id is not None:
            batch = session.get(AnalysisBatch, int(batch_id))
            if batch is None:
                raise ValueError(f"batch_id={batch_id} 不存在")
            if int(batch.event_id) != int(event_id):
                raise ValueError(
                    f"batch_id={batch_id} 不属于 event_id={event_id}（实际 event_id={batch.event_id}）"
                )
            return int(batch.id)

        stmt = (
            select(AnalysisBatch.id)
            .where(AnalysisBatch.event_id == event_id)
            .order_by(AnalysisBatch.id.desc())
            .limit(1)
        )
        latest_batch_id = session.scalar(stmt)
        if latest_batch_id is None:
            raise ValueError(f"event_id={event_id} 无可用 AnalysisBatch")
        return int(latest_batch_id)


__all__ = [
    "audit",
    "get_top_k_for_section",
]
