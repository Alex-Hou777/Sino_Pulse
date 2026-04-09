"""PoliPrompt Stage 1 标注样本池构建模块。"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from loguru import logger
from sqlalchemy import select

from sinopulse.models.analysis_result import AnalysisResult
from sinopulse.models.database import get_session
from sinopulse.models.post import Post
from sinopulse.utils.huggingface import resolve_local_hf_path


_EMBED_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
_EMBED_BATCH_SIZE = 8
_EMBED_MAX_SEQ_LENGTH = 512
_EMBED_MAX_CHARS = 1200


def _import_sentence_transformer():
    """延迟导入 SentenceTransformer，未安装时给出友好提示。"""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers 未安装。请执行: pip install sentence-transformers"
        ) from exc
    return SentenceTransformer


def _import_kmeans():
    """延迟导入 KMeans，未安装时给出友好提示。"""
    try:
        from sklearn.cluster import KMeans
    except ImportError as exc:
        raise ImportError(
            "scikit-learn 未安装。请执行: pip install scikit-learn"
        ) from exc
    return KMeans


_SENTIMENT_LABELS = {
    "strong_positive",
    "positive",
    "neutral",
    "negative",
    "strong_negative",
}
_STANCE_LABELS = {"support", "lean_support", "neutral", "lean_oppose", "oppose"}
_TEXT_TYPE_LABELS = {
    "official_media",
    "kol_commentary",
    "financial_analysis",
    "news_aggregation",
    "grassroots_opinion",
    "academic_expert",
}
_FRAME_LABELS = {
    "china_resilience",
    "us_decline",
    "mutual_loss",
    "confrontation",
    "cooperation",
    "security_threat",
    "tech_sovereignty",
    "economic_analysis",
    "moral_judgment",
    "other",
}


@dataclass(slots=True)
class ExemplarPoolResult:
    event_id: int
    total_candidates: int
    total_selected: int
    n_clusters: int
    exemplar_ids: list[int]


@dataclass(slots=True)
class ImportResult:
    total_rows: int
    sentiment_count: int
    sentiment_intensity_count: int
    stance_count: int
    text_type_count: int
    frame_count: int
    skipped: int


def build_exemplar_pool(event_id: int, target_count: int = 80) -> ExemplarPoolResult:
    """构建 PoliPrompt Stage 1 的 exemplar 标注池。"""

    if target_count <= 0:
        raise ValueError("target_count must be greater than 0")

    with get_session() as session:
        stmt = (
            select(Post)
            .where(Post.event_id == event_id, Post.is_sample.is_(True))
            .order_by(Post.id.asc())
        )
        candidates = list(session.scalars(stmt).all())
        # 在 session 内提取文本，避免 session 关闭后 DetachedInstanceError
        candidate_ids = [post.id for post in candidates]
        candidate_texts = [
            ((post.clean_content or post.content or "").strip() or "[EMPTY]")
            for post in candidates
        ]

    total_candidates = len(candidate_ids)
    if total_candidates == 0:
        logger.info("build_exemplar_pool: event_id={}, candidates=0, selected=0", event_id)
        return ExemplarPoolResult(
            event_id=event_id,
            total_candidates=0,
            total_selected=0,
            n_clusters=0,
            exemplar_ids=[],
        )

    if total_candidates <= target_count:
        exemplar_ids = candidate_ids
        logger.info(
            "build_exemplar_pool: event_id={}, candidates={}, selected={}, n_clusters={}",
            event_id,
            total_candidates,
            len(exemplar_ids),
            len(exemplar_ids),
        )
        return ExemplarPoolResult(
            event_id=event_id,
            total_candidates=total_candidates,
            total_selected=len(exemplar_ids),
            n_clusters=len(exemplar_ids),
            exemplar_ids=exemplar_ids,
        )

    texts = [_truncate_embedding_text(text) for text in candidate_texts]
    SentenceTransformer = _import_sentence_transformer()
    model = SentenceTransformer(resolve_local_hf_path(_EMBED_MODEL_NAME))
    if hasattr(model, "max_seq_length"):
        try:
            model.max_seq_length = min(
                int(getattr(model, "max_seq_length", _EMBED_MAX_SEQ_LENGTH) or _EMBED_MAX_SEQ_LENGTH),
                _EMBED_MAX_SEQ_LENGTH,
            )
        except (TypeError, ValueError):
            model.max_seq_length = _EMBED_MAX_SEQ_LENGTH
    embeddings = model.encode(
        texts,
        batch_size=_EMBED_BATCH_SIZE,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float64)

    n_clusters = min(target_count, total_candidates)
    KMeans = _import_kmeans()
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(embeddings)

    selected_indexes: list[int] = []
    for cluster_idx in range(n_clusters):
        member_indexes = np.where(labels == cluster_idx)[0]
        if member_indexes.size == 0:
            continue

        centroid = kmeans.cluster_centers_[cluster_idx]
        member_vectors = embeddings[member_indexes]
        distances = np.linalg.norm(member_vectors - centroid, axis=1)
        winner_pos = int(np.argmin(distances))
        selected_indexes.append(int(member_indexes[winner_pos]))

    # 兜底：若出现空簇导致样本不足，按到本簇质心距离全局补齐。
    if len(selected_indexes) < target_count:
        selected_set = set(selected_indexes)
        ranking_rows: list[tuple[float, int]] = []
        for idx in range(total_candidates):
            if idx in selected_set:
                continue
            label = int(labels[idx])
            centroid = kmeans.cluster_centers_[label]
            distance = float(np.linalg.norm(embeddings[idx] - centroid))
            ranking_rows.append((distance, idx))
        ranking_rows.sort(key=lambda item: item[0])
        for _, idx in ranking_rows:
            selected_indexes.append(idx)
            if len(selected_indexes) >= target_count:
                break

    selected_indexes = selected_indexes[:target_count]
    exemplar_ids = [candidate_ids[idx] for idx in selected_indexes]

    logger.info(
        "build_exemplar_pool: event_id={}, candidates={}, selected={}, n_clusters={}, inertia={:.6f}",
        event_id,
        total_candidates,
        len(exemplar_ids),
        n_clusters,
        float(kmeans.inertia_),
    )

    return ExemplarPoolResult(
        event_id=event_id,
        total_candidates=total_candidates,
        total_selected=len(exemplar_ids),
        n_clusters=n_clusters,
        exemplar_ids=exemplar_ids,
    )


def export_annotation_csv(event_id: int, exemplar_ids: Iterable[int], output_path: str | Path) -> Path:
    """导出待人工标注 CSV（UTF-8 BOM，Excel 兼容）。"""

    exemplar_id_list = list(dict.fromkeys(int(post_id) for post_id in exemplar_ids))
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not exemplar_id_list:
        with path.open("w", encoding="utf-8-sig", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=_csv_columns())
            writer.writeheader()
        logger.info("export_annotation_csv: event_id={}, rows=0, path={}", event_id, str(path))
        return path

    with get_session() as session:
        stmt = (
            select(Post)
            .where(Post.event_id == event_id, Post.id.in_(exemplar_id_list))
            .order_by(Post.id.asc())
        )
        rows = list(session.scalars(stmt).all())
        # 在 session 内提取所有字段，避免 session 关闭后 DetachedInstanceError
        id_to_row = {
            post.id: {
                "id": post.id,
                "content": post.content,
                "clean_content": post.clean_content or "",
                "platform": post.platform,
                "publish_time": post.publish_time.isoformat() if post.publish_time else "",
                "cluster_id": post.cluster_id or "",
                "likes": post.likes,
                "reposts": post.reposts,
                "comments_count": post.comments_count,
            }
            for post in rows
        }

    ordered_rows = [id_to_row[post_id] for post_id in exemplar_id_list if post_id in id_to_row]

    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=_csv_columns())
        writer.writeheader()
        for row in ordered_rows:
            writer.writerow(
                {
                    **row,
                    "human_sentiment": "",
                    "sentiment_intensity": "",
                    "human_stance_target": "",
                    "target_original_phrase": "",
                    "human_stance": "",
                    "text_type": "",
                    "dominant_frame": "",
                    "human_reasoning": "",
                }
            )

    logger.info(
        "export_annotation_csv: event_id={}, requested_ids={}, exported_rows={}, path={}",
        event_id,
        len(exemplar_id_list),
        len(ordered_rows),
        str(path),
    )
    return path


def _truncate_embedding_text(text: str, max_chars: int = _EMBED_MAX_CHARS) -> str:
    cleaned = str(text or "").strip() or "[EMPTY]"
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars]


def import_annotations(event_id: int, csv_path: str | Path, batch_id: int | str) -> ImportResult:
    """导入人工标注结果，写入 AnalysisResult。"""

    try:
        normalized_batch_id = int(batch_id)
    except (TypeError, ValueError) as exc:
        raise ValueError("batch_id must be an integer or integer-like string") from exc

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    sentiment_count = 0
    sentiment_intensity_count = 0
    stance_count = 0
    text_type_count = 0
    frame_count = 0
    skipped = 0
    total_rows = 0

    with get_session() as session:
        valid_post_ids = set(
            session.scalars(select(Post.id).where(Post.event_id == event_id)).all()
        )

        records: list[AnalysisResult] = []
        with path.open("r", encoding="utf-8-sig", newline="") as fp:
            reader = csv.DictReader(fp)
            for row in reader:
                total_rows += 1

                if _is_empty_row(row):
                    skipped += 1
                    continue

                post_id = _parse_post_id(row.get("id", ""))
                if post_id is None or post_id not in valid_post_ids:
                    skipped += 1
                    continue

                row_inserted = 0
                sentiment = (row.get("human_sentiment", "") or "").strip().lower()
                intensity = _parse_intensity(row.get("sentiment_intensity", ""))
                stance = (row.get("human_stance", "") or "").strip().lower()
                stance_target = (row.get("human_stance_target", "") or "").strip() or None
                text_type = (row.get("text_type", "") or "").strip().lower()
                dominant_frame = (row.get("dominant_frame", "") or "").strip().lower()

                if sentiment in _SENTIMENT_LABELS:
                    records.append(
                        AnalysisResult(
                            record_type="post",
                            record_id=post_id,
                            label_type="sentiment",
                            label_value=sentiment,
                            target=None,
                            confidence=1.0,
                            model_name="human",
                            prompt_version="human_v1",
                            batch_id=normalized_batch_id,
                            is_inferred=False,
                        )
                    )
                    sentiment_count += 1
                    row_inserted += 1

                if stance in _STANCE_LABELS:
                    records.append(
                        AnalysisResult(
                            record_type="post",
                            record_id=post_id,
                            label_type="stance",
                            label_value=stance,
                            target=stance_target,
                            confidence=1.0,
                            model_name="human",
                            prompt_version="human_v1",
                            batch_id=normalized_batch_id,
                            is_inferred=False,
                        )
                    )
                    stance_count += 1
                    row_inserted += 1

                if intensity is not None:
                    records.append(
                        AnalysisResult(
                            record_type="post",
                            record_id=post_id,
                            label_type="sentiment_intensity",
                            label_value=str(intensity),
                            target=None,
                            confidence=1.0,
                            model_name="human",
                            prompt_version="human_v1",
                            batch_id=normalized_batch_id,
                            is_inferred=False,
                        )
                    )
                    sentiment_intensity_count += 1
                    row_inserted += 1

                if text_type in _TEXT_TYPE_LABELS:
                    records.append(
                        AnalysisResult(
                            record_type="post",
                            record_id=post_id,
                            label_type="text_type",
                            label_value=text_type,
                            target=None,
                            confidence=1.0,
                            model_name="human",
                            prompt_version="human_v1",
                            batch_id=normalized_batch_id,
                            is_inferred=False,
                        )
                    )
                    text_type_count += 1
                    row_inserted += 1

                if dominant_frame in _FRAME_LABELS:
                    records.append(
                        AnalysisResult(
                            record_type="post",
                            record_id=post_id,
                            label_type="frame",
                            label_value=dominant_frame,
                            target=None,
                            confidence=1.0,
                            model_name="human",
                            prompt_version="human_v1",
                            batch_id=normalized_batch_id,
                            is_inferred=False,
                        )
                    )
                    frame_count += 1
                    row_inserted += 1

                if row_inserted == 0:
                    skipped += 1

        if records:
            session.add_all(records)

    logger.info(
        "import_annotations: event_id={}, rows={}, sentiment={}, intensity={}, "
        "stance={}, text_type={}, frame={}, skipped={}",
        event_id,
        total_rows,
        sentiment_count,
        sentiment_intensity_count,
        stance_count,
        text_type_count,
        frame_count,
        skipped,
    )

    return ImportResult(
        total_rows=total_rows,
        sentiment_count=sentiment_count,
        sentiment_intensity_count=sentiment_intensity_count,
        stance_count=stance_count,
        text_type_count=text_type_count,
        frame_count=frame_count,
        skipped=skipped,
    )


def _csv_columns() -> list[str]:
    return [
        "id",
        "content",
        "clean_content",
        "platform",
        "publish_time",
        "cluster_id",
        "likes",
        "reposts",
        "comments_count",
        # --- Codebook v3 主标注字段 ---
        "human_sentiment",
        "sentiment_intensity",
        "human_stance_target",
        "target_original_phrase",
        "human_stance",
        "text_type",
        "dominant_frame",
        "human_reasoning",
    ]


def _parse_post_id(value: str) -> int | None:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _parse_intensity(value: str | None) -> int | None:
    """解析 sentiment_intensity，合法区间 1-5。"""
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    if 1 <= parsed <= 5:
        return parsed
    return None


def _is_empty_row(row: dict[str, str | None]) -> bool:
    for value in row.values():
        if value is not None and str(value).strip():
            return False
    return True
