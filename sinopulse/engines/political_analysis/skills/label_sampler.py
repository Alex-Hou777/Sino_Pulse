"""Label Sampler — 人工校验抽样与一致率计算。

用于在标签/平台扩展前建立人工校验基线：
1. 从 AnalysisResult 按配置抽样
2. 导出 CSV 供人工校验
3. 导入人工校验结果并写回 AnalysisResult（model_name="human_reviewer"）
4. 计算 LLM vs 人工一致率
"""

from __future__ import annotations

import csv
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import desc, or_, select

from sinopulse.models.analysis_batch import AnalysisBatch
from sinopulse.models.analysis_result import AnalysisResult
from sinopulse.models.database import get_session
from sinopulse.models.post import Post
from sinopulse.utils.logger import logger

SAMPLING_CONFIG = {
    "total_sample_size": 100,
    "low_confidence_ratio": 0.4,
    "stratified_ratio": 0.4,
    "random_ratio": 0.2,
    "confidence_threshold": 0.8,
}

_HUMAN_REVIEWER_MODEL = "human_reviewer"
_HUMAN_REVIEWER_PROMPT_VERSION = "human_review_v1"
_HUMAN_REVIEW_MODE = "human_review"
_SOURCE_BATCH_PATTERN = re.compile(r"source_batch_(\d+)")

_LABEL_OPTIONS: dict[str, list[str]] = {
    "sentiment": ["strong_positive", "positive", "neutral", "negative", "strong_negative"],
    "stance": ["support", "lean_support", "neutral", "lean_oppose", "oppose"],
    "topic": ["policy", "economy", "security", "technology", "diplomacy", "public_opinion"],
    "frame": [
        "economic_interest",
        "nationalism",
        "peace_stability",
        "human_rights",
        "geopolitics",
        "historical_memory",
        "other:其他框架",
    ],
}


@dataclass(slots=True)
class SampleRecord:
    """单条人工校验样本。"""

    id: int
    record_id: int
    content: str
    llm_label: str
    confidence: float
    label_type: str
    target: str | None
    source_batch_id: int
    platform: str
    llm_model: str
    llm_prompt_version: str


@dataclass(slots=True)
class SamplingResult:
    """抽样结果。"""

    event_id: int
    label_type: str
    source_batch_id: int
    total_candidates: int
    sampled: int
    low_confidence_sampled: int
    stratified_sampled: int
    random_sampled: int
    records: list[SampleRecord] = field(default_factory=list)


@dataclass(slots=True)
class AgreementMetrics:
    """LLM vs 人工一致率。"""

    reviewed_count: int
    compared_count: int
    matched_count: int
    agreement_rate: float
    by_label_type: dict[str, dict[str, float | int]] = field(default_factory=dict)


@dataclass(slots=True)
class HumanReviewImportResult:
    """人工校验导入结果。"""

    total_rows: int
    reviewed_rows: int
    inserted_rows: int
    skipped_rows: int
    human_batch_ids: list[int]
    agreement: AgreementMetrics


def label_options(label_type: str) -> list[str]:
    """返回 label_type 的可选标签。"""
    values = _LABEL_OPTIONS.get(str(label_type or "").strip().lower())
    if values:
        return list(values)
    return []


def build_review_sample(
    event_id: int,
    label_type: str = "sentiment",
    config: dict[str, Any] | None = None,
    seed: int = 42,
    source_batch_id: int | None = None,
) -> SamplingResult:
    """按配置构建人工校验抽样样本。"""
    merged = _normalize_config(config)
    normalized_label_type = str(label_type or "sentiment").strip().lower()

    with get_session() as session:
        resolved_batch_id = _resolve_source_batch_id(
            session=session,
            event_id=event_id,
            source_batch_id=source_batch_id,
        )

        stmt = (
            select(
                AnalysisResult.id,
                AnalysisResult.record_id,
                AnalysisResult.label_value,
                AnalysisResult.confidence,
                AnalysisResult.label_type,
                AnalysisResult.target,
                AnalysisResult.batch_id,
                AnalysisResult.model_name,
                AnalysisResult.prompt_version,
                Post.content,
                Post.clean_content,
                Post.platform,
            )
            .join(Post, Post.id == AnalysisResult.record_id)
            .where(
                AnalysisResult.batch_id == resolved_batch_id,
                AnalysisResult.record_type == "post",
                AnalysisResult.label_type == normalized_label_type,
                AnalysisResult.is_inferred == False,  # noqa: E712
                Post.event_id == event_id,
                or_(
                    AnalysisResult.model_name.is_(None),
                    AnalysisResult.model_name.not_in(["human", _HUMAN_REVIEWER_MODEL]),
                ),
            )
            .order_by(AnalysisResult.id.asc())
        )
        rows = session.execute(stmt).all()

    records = [
        SampleRecord(
            id=int(row.id),
            record_id=int(row.record_id),
            content=str(row.clean_content or row.content or "").strip(),
            llm_label=str(row.label_value or "").strip(),
            confidence=float(row.confidence or 0.0),
            label_type=str(row.label_type or normalized_label_type).strip(),
            target=str(row.target).strip() if row.target else None,
            source_batch_id=int(row.batch_id),
            platform=str(row.platform or "unknown").strip(),
            llm_model=str(row.model_name or "").strip(),
            llm_prompt_version=str(row.prompt_version or "").strip(),
        )
        for row in rows
    ]

    total_candidates = len(records)
    if total_candidates == 0:
        return SamplingResult(
            event_id=event_id,
            label_type=normalized_label_type,
            source_batch_id=resolved_batch_id,
            total_candidates=0,
            sampled=0,
            low_confidence_sampled=0,
            stratified_sampled=0,
            random_sampled=0,
            records=[],
        )

    total_sample_size = min(int(merged["total_sample_size"]), total_candidates)
    low_need, strat_need, random_need = _resolve_bucket_sizes(
        total=total_sample_size,
        low_ratio=float(merged["low_confidence_ratio"]),
        stratified_ratio=float(merged["stratified_ratio"]),
    )
    threshold = float(merged["confidence_threshold"])

    rng = random.Random(seed)
    low_pool = [item for item in records if float(item.confidence) < threshold]
    low_selected = _sample_without_replacement(rng, low_pool, low_need)

    selected_ids = {item.id for item in low_selected}
    remaining_after_low = [item for item in records if item.id not in selected_ids]

    strat_selected = _stratified_sample(
        rng=rng,
        records=remaining_after_low,
        sample_size=strat_need,
    )
    selected_ids.update(item.id for item in strat_selected)

    remaining_after_strat = [item for item in remaining_after_low if item.id not in selected_ids]
    random_selected = _sample_without_replacement(rng, remaining_after_strat, random_need)
    selected_ids.update(item.id for item in random_selected)

    chosen = low_selected + strat_selected + random_selected
    if len(chosen) < total_sample_size:
        top_up_pool = [item for item in records if item.id not in selected_ids]
        top_up = _sample_without_replacement(rng, top_up_pool, total_sample_size - len(chosen))
        chosen.extend(top_up)

    chosen = chosen[:total_sample_size]
    chosen.sort(key=lambda item: item.id)

    logger.info(
        "build_review_sample 完成: event_id={}, label_type={}, source_batch_id={}, candidates={}, sampled={}",
        event_id,
        normalized_label_type,
        resolved_batch_id,
        total_candidates,
        len(chosen),
    )

    return SamplingResult(
        event_id=event_id,
        label_type=normalized_label_type,
        source_batch_id=resolved_batch_id,
        total_candidates=total_candidates,
        sampled=len(chosen),
        low_confidence_sampled=len(low_selected),
        stratified_sampled=len(strat_selected),
        random_sampled=len(random_selected),
        records=chosen,
    )


def export_review_sample_csv(sampling: SamplingResult, output_path: str | Path) -> Path:
    """导出抽样结果到 CSV。"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=_csv_columns())
        writer.writeheader()
        for item in sampling.records:
            writer.writerow(
                {
                    "id": item.id,
                    "record_id": item.record_id,
                    "content": item.content,
                    "llm_label": item.llm_label,
                    "confidence": round(float(item.confidence), 4),
                    "label_type": item.label_type,
                    "target": item.target or "",
                    "source_batch_id": item.source_batch_id,
                    "platform": item.platform,
                    "llm_model": item.llm_model,
                    "llm_prompt_version": item.llm_prompt_version,
                    "human_label": "",
                    "review_action": "",
                    "review_note": "",
                }
            )

    logger.info(
        "export_review_sample_csv 完成: event_id={}, label_type={}, rows={}, path={}",
        sampling.event_id,
        sampling.label_type,
        len(sampling.records),
        str(path),
    )
    return path


def import_human_reviews_from_csv(event_id: int, csv_path: str | Path) -> HumanReviewImportResult:
    """从人工校验 CSV 导入修正标签并计算一致率。"""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV 文件不存在: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))

    return import_human_review_rows(event_id=event_id, rows=rows)


def import_human_review_rows(event_id: int, rows: list[dict[str, Any]]) -> HumanReviewImportResult:
    """从行数据导入人工校验结果并写回 AnalysisResult。"""
    total_rows = len(rows)
    source_ids: set[int] = set()

    for row in rows:
        source_id = _parse_int(row.get("id"))
        if source_id is not None:
            source_ids.add(source_id)

    if not source_ids:
        return HumanReviewImportResult(
            total_rows=total_rows,
            reviewed_rows=0,
            inserted_rows=0,
            skipped_rows=total_rows,
            human_batch_ids=[],
            agreement=AgreementMetrics(
                reviewed_count=0,
                compared_count=0,
                matched_count=0,
                agreement_rate=0.0,
                by_label_type={},
            ),
        )

    with get_session() as session:
        src_stmt = (
            select(AnalysisResult, Post.event_id)
            .join(Post, Post.id == AnalysisResult.record_id)
            .where(
                AnalysisResult.id.in_(source_ids),
                AnalysisResult.record_type == "post",
                Post.event_id == event_id,
            )
        )
        src_rows = session.execute(src_stmt).all()

        source_map: dict[int, AnalysisResult] = {
            int(ar.id): ar
            for ar, _ in src_rows
        }

        pending_by_source_batch: dict[int, list[AnalysisResult]] = {}
        reviewed_rows = 0
        inserted_rows = 0
        skipped_rows = 0
        compared_count = 0
        matched_count = 0
        by_label_type_counter: dict[str, dict[str, int]] = {}

        for row in rows:
            source_id = _parse_int(row.get("id"))
            if source_id is None:
                skipped_rows += 1
                continue

            source = source_map.get(source_id)
            if source is None:
                skipped_rows += 1
                continue

            reviewed_label = _resolve_human_label(row)
            if not reviewed_label:
                skipped_rows += 1
                continue

            reviewed_rows += 1
            inserted_rows += 1

            label_key = str(source.label_type or "unknown")
            stats = by_label_type_counter.setdefault(label_key, {"reviewed": 0, "matched": 0})
            stats["reviewed"] += 1

            compared_count += 1
            if _normalize_text(reviewed_label) == _normalize_text(str(source.label_value or "")):
                matched_count += 1
                stats["matched"] += 1

            pending = AnalysisResult(
                record_type=str(source.record_type),
                record_id=int(source.record_id),
                label_type=str(source.label_type),
                label_value=reviewed_label,
                target=str(source.target) if source.target else None,
                confidence=1.0,
                model_name=_HUMAN_REVIEWER_MODEL,
                prompt_version=_HUMAN_REVIEWER_PROMPT_VERSION,
                batch_id=0,
                is_inferred=False,
            )
            pending_by_source_batch.setdefault(int(source.batch_id), []).append(pending)

        if inserted_rows == 0:
            return HumanReviewImportResult(
                total_rows=total_rows,
                reviewed_rows=0,
                inserted_rows=0,
                skipped_rows=skipped_rows,
                human_batch_ids=[],
                agreement=AgreementMetrics(
                    reviewed_count=0,
                    compared_count=0,
                    matched_count=0,
                    agreement_rate=0.0,
                    by_label_type={},
                ),
            )

        human_batch_ids: list[int] = []
        for source_batch_id, pending_rows in pending_by_source_batch.items():
            human_batch = _create_human_review_batch(
                session=session,
                event_id=event_id,
                source_batch_id=source_batch_id,
            )
            session.flush()
            human_batch_ids.append(int(human_batch.id))

            for row in pending_rows:
                row.batch_id = int(human_batch.id)
                session.add(row)

            human_batch.total_analyzed = len(pending_rows)

    by_label_type: dict[str, dict[str, float | int]] = {}
    for label_type, counters in by_label_type_counter.items():
        reviewed = int(counters.get("reviewed", 0))
        matched = int(counters.get("matched", 0))
        by_label_type[label_type] = {
            "reviewed": reviewed,
            "matched": matched,
            "agreement_rate": _rate(matched, reviewed),
        }

    agreement = AgreementMetrics(
        reviewed_count=reviewed_rows,
        compared_count=compared_count,
        matched_count=matched_count,
        agreement_rate=_rate(matched_count, compared_count),
        by_label_type=by_label_type,
    )

    logger.info(
        "import_human_review_rows 完成: event_id={}, total_rows={}, reviewed={}, inserted={}, skipped={}, agreement={}",
        event_id,
        total_rows,
        reviewed_rows,
        inserted_rows,
        skipped_rows,
        agreement.agreement_rate,
    )

    return HumanReviewImportResult(
        total_rows=total_rows,
        reviewed_rows=reviewed_rows,
        inserted_rows=inserted_rows,
        skipped_rows=skipped_rows,
        human_batch_ids=sorted(human_batch_ids),
        agreement=agreement,
    )


def get_latest_human_review_metrics(event_id: int) -> dict[str, Any]:
    """返回事件最近一次人工校验的一致率指标。"""
    with get_session() as session:
        batch_stmt = (
            select(AnalysisBatch)
            .where(
                AnalysisBatch.event_id == event_id,
                AnalysisBatch.mode == _HUMAN_REVIEW_MODE,
                AnalysisBatch.model_name == _HUMAN_REVIEWER_MODEL,
            )
            .order_by(desc(AnalysisBatch.id))
            .limit(1)
        )
        human_batch = session.scalar(batch_stmt)
        if human_batch is None:
            return {
                "available": False,
                "human_batch_id": None,
                "source_batch_id": None,
                "reviewed_count": 0,
                "compared_count": 0,
                "matched_count": 0,
                "agreement_rate": 0.0,
                "by_label_type": {},
            }

        source_batch_id = _parse_source_batch_id(str(human_batch.prompt_version or ""))
        if source_batch_id is None:
            src_stmt = (
                select(AnalysisBatch.id)
                .where(
                    AnalysisBatch.event_id == event_id,
                    AnalysisBatch.mode != _HUMAN_REVIEW_MODE,
                )
                .order_by(desc(AnalysisBatch.id))
                .limit(1)
            )
            source_batch_id = session.scalar(src_stmt)

        human_stmt = (
            select(AnalysisResult)
            .where(
                AnalysisResult.batch_id == int(human_batch.id),
                AnalysisResult.model_name == _HUMAN_REVIEWER_MODEL,
            )
            .order_by(AnalysisResult.id.asc())
        )
        human_rows = list(session.scalars(human_stmt).all())
        if not human_rows:
            return {
                "available": True,
                "human_batch_id": int(human_batch.id),
                "source_batch_id": int(source_batch_id) if source_batch_id is not None else None,
                "reviewed_count": 0,
                "compared_count": 0,
                "matched_count": 0,
                "agreement_rate": 0.0,
                "by_label_type": {},
            }

        llm_map: dict[tuple[str, int, str, str | None], str] = {}
        if source_batch_id is not None:
            llm_stmt = (
                select(AnalysisResult)
                .where(
                    AnalysisResult.batch_id == int(source_batch_id),
                    AnalysisResult.record_type == "post",
                )
            )
            for row in session.scalars(llm_stmt).all():
                key = _claim_key(row)
                llm_map[key] = str(row.label_value or "")
        reviewed_count = len(human_rows)
        compared_count = 0
        matched_count = 0
        by_label_type_counter: dict[str, dict[str, int]] = {}

        for row in human_rows:
            key = _claim_key(row)
            llm_label = llm_map.get(key)
            label_type = str(row.label_type or "unknown")
            stats = by_label_type_counter.setdefault(
                label_type,
                {"reviewed": 0, "compared": 0, "matched": 0},
            )
            stats["reviewed"] += 1

            if llm_label is None:
                continue

            compared_count += 1
            stats["compared"] += 1
            if _normalize_text(llm_label) == _normalize_text(str(row.label_value or "")):
                matched_count += 1
                stats["matched"] += 1

        by_label_type: dict[str, dict[str, float | int]] = {}
        for label_type, counters in by_label_type_counter.items():
            reviewed = int(counters.get("reviewed", 0))
            compared = int(counters.get("compared", 0))
            matched = int(counters.get("matched", 0))
            by_label_type[label_type] = {
                "reviewed": reviewed,
                "compared": compared,
                "matched": matched,
                "agreement_rate": _rate(matched, compared),
            }

        return {
            "available": True,
            "human_batch_id": int(human_batch.id),
            "source_batch_id": int(source_batch_id) if source_batch_id is not None else None,
            "reviewed_count": reviewed_count,
            "compared_count": compared_count,
            "matched_count": matched_count,
            "agreement_rate": _rate(matched_count, compared_count),
            "by_label_type": by_label_type,
        }


def _resolve_source_batch_id(session, event_id: int, source_batch_id: int | None) -> int:
    if source_batch_id is not None:
        row = session.get(AnalysisBatch, int(source_batch_id))
        if row is None:
            raise ValueError(f"source_batch_id={source_batch_id} 不存在")
        if int(row.event_id) != int(event_id):
            raise ValueError(
                f"source_batch_id={source_batch_id} 不属于 event_id={event_id}"
            )
        return int(row.id)

    stmt = (
        select(AnalysisBatch.id)
        .where(
            AnalysisBatch.event_id == event_id,
            AnalysisBatch.mode != _HUMAN_REVIEW_MODE,
        )
        .order_by(desc(AnalysisBatch.id))
        .limit(1)
    )
    resolved = session.scalar(stmt)
    if resolved is None:
        raise ValueError(f"event_id={event_id} 无可用分析批次")
    return int(resolved)


def _resolve_bucket_sizes(total: int, low_ratio: float, stratified_ratio: float) -> tuple[int, int, int]:
    low = int(round(total * low_ratio))
    strat = int(round(total * stratified_ratio))
    low = max(0, min(total, low))
    strat = max(0, min(total - low, strat))
    random_count = max(0, total - low - strat)
    return low, strat, random_count


def _stratified_sample(
    rng: random.Random,
    records: list[SampleRecord],
    sample_size: int,
) -> list[SampleRecord]:
    if sample_size <= 0 or not records:
        return []

    grouped: dict[str, list[SampleRecord]] = {}
    for row in records:
        grouped.setdefault(row.llm_label, []).append(row)

    labels = sorted(grouped.keys())
    total = len(records)
    planned: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []

    assigned = 0
    for label in labels:
        group_size = len(grouped[label])
        exact = sample_size * (group_size / total)
        base = int(exact)
        planned[label] = min(base, group_size)
        assigned += planned[label]
        remainders.append((exact - base, label))

    remain = sample_size - assigned
    for _, label in sorted(remainders, reverse=True):
        if remain <= 0:
            break
        if planned[label] >= len(grouped[label]):
            continue
        planned[label] += 1
        remain -= 1

    selected: list[SampleRecord] = []
    for label in labels:
        chosen = _sample_without_replacement(rng, grouped[label], planned[label])
        selected.extend(chosen)

    if len(selected) < sample_size:
        chosen_ids = {item.id for item in selected}
        top_up_pool = [row for row in records if row.id not in chosen_ids]
        selected.extend(_sample_without_replacement(rng, top_up_pool, sample_size - len(selected)))

    return selected[:sample_size]


def _sample_without_replacement(
    rng: random.Random,
    source: list[SampleRecord],
    k: int,
) -> list[SampleRecord]:
    if k <= 0 or not source:
        return []
    if k >= len(source):
        copied = list(source)
        rng.shuffle(copied)
        return copied
    return rng.sample(source, k)


def _normalize_config(config: dict[str, Any] | None) -> dict[str, Any]:
    merged = dict(SAMPLING_CONFIG)
    if isinstance(config, dict):
        merged.update(config)

    total_sample_size = int(merged.get("total_sample_size", 100) or 100)
    if total_sample_size <= 0:
        raise ValueError("total_sample_size 必须大于 0")

    low_ratio = float(merged.get("low_confidence_ratio", 0.4) or 0.0)
    strat_ratio = float(merged.get("stratified_ratio", 0.4) or 0.0)
    random_ratio = float(merged.get("random_ratio", 0.2) or 0.0)
    ratio_sum = low_ratio + strat_ratio + random_ratio
    if ratio_sum <= 0:
        raise ValueError("采样比例之和必须大于 0")

    merged["total_sample_size"] = total_sample_size
    merged["low_confidence_ratio"] = low_ratio / ratio_sum
    merged["stratified_ratio"] = strat_ratio / ratio_sum
    merged["random_ratio"] = random_ratio / ratio_sum
    merged["confidence_threshold"] = float(merged.get("confidence_threshold", 0.8) or 0.8)
    return merged


def _csv_columns() -> list[str]:
    return [
        "id",
        "record_id",
        "content",
        "llm_label",
        "confidence",
        "label_type",
        "target",
        "source_batch_id",
        "platform",
        "llm_model",
        "llm_prompt_version",
        "human_label",
        "review_action",
        "review_note",
    ]


def _create_human_review_batch(session, event_id: int, source_batch_id: int) -> AnalysisBatch:
    batch = AnalysisBatch(
        event_id=event_id,
        mode=_HUMAN_REVIEW_MODE,
        model_name=_HUMAN_REVIEWER_MODEL,
        prompt_version=(
            f"{_HUMAN_REVIEWER_PROMPT_VERSION}:source_batch_{int(source_batch_id)}"
        ),
        llm_seed=None,
        total_analyzed=0,
        prompt_version_id=None,
    )
    session.add(batch)
    return batch


def _parse_source_batch_id(prompt_version: str) -> int | None:
    match = _SOURCE_BATCH_PATTERN.search(prompt_version)
    if not match:
        return None
    try:
        return int(match.group(1))
    except (TypeError, ValueError):
        return None


def _resolve_human_label(row: dict[str, Any]) -> str | None:
    for key in (
        "human_label",
        "reviewed_label",
        "corrected_label",
        "reviewer_label",
        "label",
    ):
        value = row.get(key)
        text = str(value or "").strip()
        if text:
            return text.lower()

    action = _normalize_text(str(row.get("review_action") or ""))
    if action in {"confirm", "confirmed", "确认"}:
        llm_label = str(row.get("llm_label") or "").strip()
        if llm_label:
            return llm_label.lower()
    return None


def _parse_int(value: Any) -> int | None:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _rate(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round(float(numerator) / float(denominator), 4)


def _claim_key(row: AnalysisResult) -> tuple[str, int, str, str | None]:
    target = str(row.target).strip() if row.target else None
    return (
        str(row.record_type),
        int(row.record_id),
        str(row.label_type),
        target,
    )


def _normalize_text(value: str) -> str:
    return str(value or "").strip().lower()


__all__ = [
    "SAMPLING_CONFIG",
    "SampleRecord",
    "SamplingResult",
    "AgreementMetrics",
    "HumanReviewImportResult",
    "label_options",
    "build_review_sample",
    "export_review_sample_csv",
    "import_human_reviews_from_csv",
    "import_human_review_rows",
    "get_latest_human_review_metrics",
]
