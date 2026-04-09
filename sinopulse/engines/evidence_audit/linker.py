"""Evidence Linker（Engine 5）。

纯确定性证据链接模块：
1. 聚合 AnalysisResult 为结论组
2. 为每个结论组选择 Top-K 代表样本
3. 写入 EvidenceLink，形成可审计证据链
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from sqlalchemy import delete, select

from sinopulse.models.analysis_batch import AnalysisBatch
from sinopulse.models.analysis_result import AnalysisResult
from sinopulse.models.database import get_session
from sinopulse.models.evidence import EvidenceLink
from sinopulse.models.post import Post
from sinopulse.utils.logger import logger


@dataclass
class ConclusionGroup:
    """一个聚合结论及其证据。"""

    label_type: str
    label_value: str
    target: str | None
    report_section: str
    claim_text: str
    sample_count: int
    total_for_pct: int = 0
    top_k_ids: list[int] = field(default_factory=list)
    all_record_ids: list[int] = field(default_factory=list)


@dataclass
class EvidencePackage:
    """build_evidence() 的返回值。"""

    event_id: int
    conclusions: list[ConclusionGroup]
    total_links: int
    coverage: float


_LABEL_CN_MAP = {
    # sentiment
    "strong_positive": "强烈正面",
    "positive": "正面",
    "neutral": "中立",
    "negative": "负面",
    "strong_negative": "强烈负面",
    # stance
    "support": "支持",
    "lean_support": "倾向支持",
    "lean_oppose": "倾向反对",
    "oppose": "反对",
}


def build_evidence(event_id: int, batch_id: int | None = None) -> EvidencePackage:
    """构建证据链并写入 EvidenceLink。

    Args:
        event_id: 事件 ID。
        batch_id: 可选，限定某个分析批次；None 则取该事件最新批次。

    Returns:
        EvidencePackage：聚合结论、写库总行数、覆盖率。
    """
    with get_session() as session:
        resolved_batch_id = _resolve_batch_id(session, event_id, batch_id)
        stmt = (
            select(AnalysisResult)
            .where(
                AnalysisResult.batch_id == resolved_batch_id,
                AnalysisResult.record_type == "post",
            )
            .order_by(AnalysisResult.id.asc())
        )
        results = list(session.scalars(stmt).all())

        record_ids = sorted({r.record_id for r in results})
        posts_map = _load_posts_map(session, event_id, record_ids)

        # 必须在 session 内聚合：ORM 对象 session 关闭后会 expire，
        # 访问属性（record_id/confidence 等）会触发 DetachedInstanceError
        conclusions = _aggregate_conclusions(results, posts_map)

    total_links = _write_evidence_links(event_id, conclusions)

    total_conclusions = len(conclusions)
    supported_conclusions = sum(1 for group in conclusions if group.all_record_ids)
    coverage = (supported_conclusions / total_conclusions) if total_conclusions else 0.0

    logger.info(
        "build_evidence 完成: event_id={}, batch_id={}, conclusions={}, total_links={}, coverage={:.1%}",
        event_id,
        resolved_batch_id,
        total_conclusions,
        total_links,
        coverage,
    )

    return EvidencePackage(
        event_id=event_id,
        conclusions=conclusions,
        total_links=total_links,
        coverage=coverage,
    )


def _aggregate_conclusions(
    results: list[AnalysisResult],
    posts_map: dict[int, Post],
) -> list[ConclusionGroup]:
    """按 (label_type, label_value, target) 聚合，生成结论组。"""
    grouped: dict[tuple[str, str, str | None], dict[int, AnalysisResult]] = defaultdict(dict)

    for result in results:
        if result.record_id not in posts_map:
            continue

        key = (result.label_type, result.label_value, result.target)
        existing = grouped[key].get(result.record_id)
        if existing is None:
            grouped[key][result.record_id] = result
            continue

        # 同一结论同一 record_id 重复时，保留置信度更高的一条
        if float(result.confidence) > float(existing.confidence):
            grouped[key][result.record_id] = result

    # 计算 claim 百分比分母：sentiment/intensity 用同 label_type 总量；
    # stance 用 (label_type, target) 总量。
    denominator_map: dict[tuple[str, str | None], int] = defaultdict(int)
    for (label_type, _, target), result_by_record in grouped.items():
        base_key = _base_key(label_type, target)
        denominator_map[base_key] += len(result_by_record)

    conclusions: list[ConclusionGroup] = []
    for (label_type, label_value, target), result_by_record in grouped.items():
        all_record_ids = sorted(result_by_record.keys())
        if not all_record_ids:
            continue

        group = ConclusionGroup(
            label_type=label_type,
            label_value=label_value,
            target=target,
            report_section=_build_report_section(label_type, target),
            claim_text="",
            sample_count=len(all_record_ids),
            top_k_ids=[],
            all_record_ids=all_record_ids,
        )
        group.total_for_pct = denominator_map[_base_key(label_type, target)]

        result_rows = list(result_by_record.values())
        group.top_k_ids = _select_top_k(group, result_rows, posts_map, k=5)
        group.claim_text = _generate_claim_text(group)
        conclusions.append(group)

    # 稳定排序：先按样本量降序，再按标签键排序
    conclusions.sort(
        key=lambda g: (
            -g.sample_count,
            g.label_type,
            g.target or "",
            g.label_value,
        )
    )
    return conclusions


def _select_top_k(
    group: ConclusionGroup,
    results: list[AnalysisResult],
    posts_map: dict[int, Post],
    k: int = 5,
) -> list[int]:
    """Top-K 截断选择。

    规则：
    - 置信度最高 3 条
    - 离簇中心最近 2 条（排除已入选）
    - 总样本 <= k 时全部入选
    """
    if k <= 0:
        return []

    best_by_record: dict[int, AnalysisResult] = {}
    for row in results:
        existing = best_by_record.get(row.record_id)
        if existing is None or float(row.confidence) > float(existing.confidence):
            best_by_record[row.record_id] = row

    if not best_by_record:
        return []

    unique_ids = sorted(best_by_record.keys())
    if len(unique_ids) <= k:
        return unique_ids

    confidence_ranked = sorted(
        best_by_record.values(),
        key=lambda row: (-float(row.confidence), row.record_id),
    )
    selected_ids: list[int] = [row.record_id for row in confidence_ranked[:3]]

    remaining = [row for row in best_by_record.values() if row.record_id not in set(selected_ids)]
    distance_ranked = sorted(
        remaining,
        key=lambda row: (
            _distance(posts_map.get(row.record_id)),
            -float(row.confidence),
            row.record_id,
        ),
    )
    center_slots = min(2, max(0, k - len(selected_ids)))
    selected_ids.extend(row.record_id for row in distance_ranked[:center_slots])

    # 兜底补齐（极端情况下 distance 值异常导致不足）
    if len(selected_ids) < k:
        selected_set = set(selected_ids)
        for row in confidence_ranked:
            if row.record_id in selected_set:
                continue
            selected_ids.append(row.record_id)
            selected_set.add(row.record_id)
            if len(selected_ids) >= k:
                break

    return selected_ids[:k]


def _generate_claim_text(group: ConclusionGroup) -> str:
    """自动生成结论描述文本。"""
    count = group.sample_count
    total = group.total_for_pct or count
    pct = (count / total * 100.0) if total else 0.0
    label_cn = _label_cn(group.label_value)

    if group.label_type == "sentiment":
        return f"在 {total} 条样本中，{count} 条({pct:.1f}%)表达{label_cn}情感"

    if group.label_type == "stance":
        target = group.target or "未知对象"
        return f"对'{target}'，{count} 条({pct:.1f}%)持{label_cn}立场"

    if group.label_type in {"intensity", "sentiment_intensity"}:
        return f"在 {total} 条样本中，{count} 条({pct:.1f}%)情绪强度为{group.label_value}"

    return f"在 {total} 条样本中，{count} 条({pct:.1f}%)属于{group.label_type}={group.label_value}"


def _write_evidence_links(event_id: int, conclusions: list[ConclusionGroup]) -> int:
    """批量写入 EvidenceLink 表，返回写入行数。"""
    rows: list[EvidenceLink] = []
    dedup_keys: set[tuple[str, int, str, str]] = set()
    for group in conclusions:
        top_k_set = set(group.top_k_ids)
        for record_id in group.all_record_ids:
            link_type = "top_k" if record_id in top_k_set else "support"
            _append_evidence_row(
                rows=rows,
                dedup_keys=dedup_keys,
                event_id=event_id,
                report_section=group.report_section,
                claim_text=group.claim_text,
                record_id=record_id,
                link_type=link_type,
            )
            for synthesis_section in _linked_synthesis_sections(group.report_section):
                _append_evidence_row(
                    rows=rows,
                    dedup_keys=dedup_keys,
                    event_id=event_id,
                    report_section=synthesis_section,
                    claim_text=group.claim_text,
                    record_id=record_id,
                    link_type=link_type,
                )

    with get_session() as session:
        # 幂等：先删除该事件旧证据，再写入新证据
        session.execute(delete(EvidenceLink).where(EvidenceLink.event_id == event_id))
        if rows:
            session.add_all(rows)

    return len(rows)


def _append_evidence_row(
    rows: list[EvidenceLink],
    dedup_keys: set[tuple[str, int, str, str]],
    event_id: int,
    report_section: str,
    claim_text: str,
    record_id: int,
    link_type: str,
) -> None:
    """按 (section, record, link_type, claim_text) 去重写入。"""
    key = (str(report_section), int(record_id), str(link_type), str(claim_text))
    if key in dedup_keys:
        return
    dedup_keys.add(key)
    rows.append(
        EvidenceLink(
            event_id=event_id,
            report_section=str(report_section),
            claim_text=str(claim_text),
            record_type="post",
            record_id=int(record_id),
            link_type=str(link_type),
        )
    )


def _linked_synthesis_sections(report_section: str) -> tuple[str, ...]:
    """将基础分析章节映射到综合分析章节证据链。"""
    if report_section == "sentiment_overview":
        return ("cross_platform_comparison", "trend_analysis")
    if report_section.startswith("stance_"):
        return ("cross_platform_comparison", "trend_analysis")
    if report_section == "frame_overview":
        return ("cross_platform_comparison", "trend_analysis")
    if report_section == "topic_overview":
        return ("cross_platform_comparison",)
    if report_section == "intensity_overview":
        return ("trend_analysis",)
    return ()


def _resolve_batch_id(
    session,
    event_id: int,
    batch_id: int | None,
) -> int:
    """解析实际使用的 batch_id。"""
    if batch_id is not None:
        batch = session.get(AnalysisBatch, int(batch_id))
        if batch is None:
            raise ValueError(f"batch_id={batch_id} 不存在")
        if batch.event_id != event_id:
            raise ValueError(
                f"batch_id={batch_id} 不属于 event_id={event_id}（实际 event_id={batch.event_id}）"
            )
        return int(batch.id)

    latest_stmt = (
        select(AnalysisBatch.id)
        .where(AnalysisBatch.event_id == event_id)
        .order_by(AnalysisBatch.id.desc())
        .limit(1)
    )
    latest_batch_id = session.scalar(latest_stmt)
    if latest_batch_id is None:
        raise ValueError(f"event_id={event_id} 暂无 AnalysisBatch，无法构建证据链")
    return int(latest_batch_id)


def _load_posts_map(session, event_id: int, record_ids: list[int]) -> dict[int, Post]:
    """批量加载 Post 映射。"""
    if not record_ids:
        return {}

    stmt = (
        select(Post)
        .where(
            Post.event_id == event_id,
            Post.id.in_(record_ids),
        )
    )
    rows = list(session.scalars(stmt).all())
    return {post.id: post for post in rows}


def _base_key(label_type: str, target: str | None) -> tuple[str, str | None]:
    """claim 百分比计算分母键。"""
    if label_type == "stance":
        return label_type, target
    if label_type in {"intensity", "sentiment_intensity"}:
        return "intensity", None
    return label_type, None


def _build_report_section(label_type: str, target: str | None) -> str:
    """生成 report_section。"""
    if label_type == "sentiment":
        return "sentiment_overview"

    if label_type == "stance":
        safe_target = re.sub(r"\s+", "_", (target or "unknown_target").strip())
        return f"stance_{safe_target}"

    if label_type in {"intensity", "sentiment_intensity"}:
        return "intensity_overview"

    return f"{label_type}_overview"


def _label_cn(label_value: str) -> str:
    """标签中文映射。"""
    return _LABEL_CN_MAP.get(label_value, label_value)


def _distance(post: Optional[Post]) -> float:
    """安全获取与簇中心距离；无值时返回 +inf。"""
    if post is None:
        return float("inf")

    raw = getattr(post, "distance_to_centroid", None)
    if raw is None:
        return float("inf")

    try:
        return float(raw)
    except (TypeError, ValueError):
        return float("inf")


__all__ = [
    "ConclusionGroup",
    "EvidencePackage",
    "build_evidence",
    "_aggregate_conclusions",
    "_select_top_k",
    "_generate_claim_text",
    "_write_evidence_links",
]
