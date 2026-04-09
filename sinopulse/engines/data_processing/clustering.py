"""Engine 3 聚类模块。

本模块明确区分两类聚类用途：
1. corpus_clustering: 面向全量语料降噪采样，用于事件级帖子聚类与代表样本选取。
2. exemplar_clustering: 面向 PoliPrompt 标注池构建，P2 阶段预留接口。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from math import sqrt
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from sinopulse.utils.logger import logger
from sinopulse.utils.huggingface import resolve_local_hf_path

if TYPE_CHECKING:
    from sinopulse.models.post import Post


_DEFAULT_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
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
_EPSILON = 1e-8


@dataclass(slots=True)
class CorpusClusterResult:
    """语料聚类结果。"""

    n_clusters: int
    assignments: dict[int, str]
    samples: dict[int, bool]
    inertia: float


def corpus_clustering(
    posts: list[Post],
    n_clusters: int | None = None,
    sample_per_cluster: int = 3,
    model_name: str = _DEFAULT_MODEL_NAME,
    embeddings: np.ndarray | None = None,
) -> tuple[CorpusClusterResult, np.ndarray]:
    """对事件下全量帖子做语义聚类，并选出每簇代表样本。

    说明：
    - 会直接回填传入的 Post 对象：`cluster_id` 与 `is_sample`
    - 聚类文本优先使用 `clean_content`，若为空则回退到 `content`
    - 若传入 embeddings 则跳过模型加载，避免重复编码

    Returns:
        (CorpusClusterResult, embeddings) 元组，embeddings 可复用于 sampler
    """

    total_posts = len(posts)
    if total_posts == 0:
        logger.info("corpus_clustering completed: total_posts=0, n_clusters=0, sample_per_cluster=0, inertia=0.0")
        return CorpusClusterResult(
            n_clusters=0,
            assignments={},
            samples={},
            inertia=0.0,
        ), np.empty((0, 0))

    if sample_per_cluster <= 0:
        raise ValueError("sample_per_cluster must be greater than 0")

    resolved_n_clusters = _resolve_n_clusters(total_posts=total_posts, n_clusters=n_clusters)

    if embeddings is None:
        raw_texts = [_extract_post_text(post) for post in posts]
        texts = [_truncate_embedding_text(text) for text in raw_texts]
        truncated_count = sum(1 for raw, trimmed in zip(raw_texts, texts, strict=True) if raw != trimmed)
        resolved_model_name = resolve_local_hf_path(model_name)
        cache_key = _build_embedding_cache_key(model_name=model_name, texts=texts)
        embeddings = _load_cached_embeddings(cache_key=cache_key, expected_count=total_posts)

        if embeddings is None:
            SentenceTransformer = _import_sentence_transformer()
            model = SentenceTransformer(resolved_model_name)
            if hasattr(model, "max_seq_length"):
                try:
                    model.max_seq_length = min(
                        int(getattr(model, "max_seq_length", _EMBED_MAX_SEQ_LENGTH) or _EMBED_MAX_SEQ_LENGTH),
                        _EMBED_MAX_SEQ_LENGTH,
                    )
                except (TypeError, ValueError):
                    model.max_seq_length = _EMBED_MAX_SEQ_LENGTH
            logger.info(
                "corpus_clustering encoding start: total_posts={}, model={}, batch_size={}, max_seq_length={}, max_chars={}",
                total_posts,
                resolved_model_name,
                _EMBED_BATCH_SIZE,
                _EMBED_MAX_SEQ_LENGTH,
                _EMBED_MAX_CHARS,
            )
            embeddings = model.encode(
                texts,
                batch_size=_EMBED_BATCH_SIZE,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            _save_cached_embeddings(cache_key=cache_key, embeddings=embeddings)

        if truncated_count > 0:
            logger.info(
                "corpus_clustering embedding inputs truncated: total_posts={}, truncated={}, max_chars={}, max_seq_length={}",
                total_posts,
                truncated_count,
                _EMBED_MAX_CHARS,
                _EMBED_MAX_SEQ_LENGTH,
            )

    if total_posts == 1:
        assignments = {posts[0].id: "c0"}
        samples = {posts[0].id: True}
        posts[0].cluster_id = "c0"
        posts[0].is_sample = True
        logger.info("corpus_clustering completed: total_posts=1, n_clusters=1, sample_per_cluster=1, inertia=0.0")
        return CorpusClusterResult(
            n_clusters=1,
            assignments=assignments,
            samples=samples,
            inertia=0.0,
        ), embeddings

    KMeans = _import_kmeans()
    kmeans = KMeans(
        n_clusters=resolved_n_clusters,
        random_state=42,
        n_init=10,
    )
    labels = kmeans.fit_predict(embeddings)

    cluster_ids = [f"c{label}" for label in labels]
    assignments = {post.id: cluster_id for post, cluster_id in zip(posts, cluster_ids, strict=True)}
    sample_flags = {post.id: False for post in posts}

    engagements = np.array([_compute_engagement(post) for post in posts], dtype=np.float64)
    normalized_engagements = _normalize_min_max(engagements)

    for cluster_index in range(resolved_n_clusters):
        member_indexes = np.where(labels == cluster_index)[0]
        if len(member_indexes) == 0:
            continue

        centroid = kmeans.cluster_centers_[cluster_index]
        member_embeddings = embeddings[member_indexes]
        distances = np.linalg.norm(member_embeddings - centroid, axis=1)

        ranking_rows: list[tuple[int, float, float, float, int]] = []
        for local_pos, global_index in enumerate(member_indexes):
            distance = float(distances[local_pos])
            normalized_engagement = float(normalized_engagements[global_index])
            closeness_score = (1.0 / (distance + _EPSILON)) + _EPSILON
            score = 0.7 * closeness_score + 0.3 * normalized_engagement
            ranking_rows.append(
                (
                    int(global_index),
                    score,
                    distance,
                    normalized_engagement,
                    posts[int(global_index)].id,
                )
            )

        ranking_rows.sort(key=lambda item: (-item[1], item[2], -item[3], item[4]))
        sample_count = min(sample_per_cluster, len(ranking_rows))
        for global_index, _, _, _, _ in ranking_rows[:sample_count]:
            sample_flags[posts[global_index].id] = True

    for post in posts:
        post.cluster_id = assignments[post.id]
        post.is_sample = sample_flags[post.id]

    cluster_sample_counts = {
        f"c{cluster_index}": sum(
            1
            for post in posts
            if post.cluster_id == f"c{cluster_index}" and post.is_sample
        )
        for cluster_index in range(resolved_n_clusters)
    }

    logger.info(
        "corpus_clustering completed: total_posts={}, n_clusters={}, sample_per_cluster={}, inertia={:.6f}, sample_counts={}",
        total_posts,
        resolved_n_clusters,
        sample_per_cluster,
        float(kmeans.inertia_),
        cluster_sample_counts,
    )

    return CorpusClusterResult(
        n_clusters=resolved_n_clusters,
        assignments=assignments,
        samples=sample_flags,
        inertia=float(kmeans.inertia_),
    ), embeddings


def exemplar_clustering(
    candidates: list[dict],
    target_count: int = 80,
    model_name: str = _DEFAULT_MODEL_NAME,
) -> list[dict]:
    """PoliPrompt 标注池构建接口（P2 预留）。"""

    raise NotImplementedError("exemplar_clustering 在 P2 阶段实现")


def _resolve_n_clusters(total_posts: int, n_clusters: int | None) -> int:
    """解析聚类数，支持自动估算。"""

    if total_posts <= 0:
        return 0

    if n_clusters is None:
        estimated = max(2, min(int(sqrt(total_posts / 2)), 30))
        return min(estimated, total_posts)

    if n_clusters <= 0:
        raise ValueError("n_clusters must be greater than 0")

    return min(n_clusters, total_posts)


def _extract_post_text(post: Post) -> str:
    """提取聚类文本，优先 clean_content。"""

    text = (post.clean_content or post.content or "").strip()
    return text if text else "[EMPTY]"


def _truncate_embedding_text(text: str, max_chars: int = _EMBED_MAX_CHARS) -> str:
    """限制 embedding 输入长度，避免超长文本导致内存暴涨。"""
    cleaned = str(text or "").strip() or "[EMPTY]"
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars]


def _build_embedding_cache_key(*, model_name: str, texts: list[str]) -> str:
    """为当前语料生成稳定的 embedding 缓存键。"""
    payload = {
        "model_name": model_name,
        "max_seq_length": _EMBED_MAX_SEQ_LENGTH,
        "max_chars": _EMBED_MAX_CHARS,
        "count": len(texts),
    }
    hasher = hashlib.sha256()
    hasher.update(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    for text in texts:
        hasher.update(b"\0")
        hasher.update(text.encode("utf-8"))
    return hasher.hexdigest()


def _load_cached_embeddings(*, cache_key: str, expected_count: int) -> np.ndarray | None:
    """读取已缓存的 embedding，命中失败时返回 None。"""
    cache_path = _resolve_embedding_cache_dir() / f"{cache_key}.npy"
    if not cache_path.exists():
        return None

    try:
        with cache_path.open("rb") as f:
            embeddings = np.load(f, allow_pickle=False)
    except Exception as exc:
        logger.warning(
            "corpus_clustering embedding cache read failed: path={}, error={}",
            str(cache_path),
            str(exc),
        )
        return None

    if embeddings.ndim != 2 or embeddings.shape[0] != expected_count:
        logger.warning(
            "corpus_clustering embedding cache shape mismatch: path={}, shape={}, expected_count={}",
            str(cache_path),
            tuple(embeddings.shape),
            expected_count,
        )
        return None

    logger.info(
        "corpus_clustering embedding cache hit: path={}, rows={}",
        str(cache_path),
        int(embeddings.shape[0]),
    )
    return embeddings


def _save_cached_embeddings(*, cache_key: str, embeddings: np.ndarray) -> None:
    """将 embedding 写入磁盘缓存。"""
    cache_dir = _resolve_embedding_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{cache_key}.npy"
    tmp_path = cache_dir / f"{cache_key}.tmp.npy"

    try:
        with tmp_path.open("wb") as f:
            np.save(f, embeddings, allow_pickle=False)
        tmp_path.replace(cache_path)
    except Exception as exc:
        logger.warning(
            "corpus_clustering embedding cache write failed: path={}, error={}",
            str(cache_path),
            str(exc),
        )
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        return

    logger.info(
        "corpus_clustering embedding cache saved: path={}, rows={}",
        str(cache_path),
        int(embeddings.shape[0]),
    )


def _resolve_embedding_cache_dir() -> Path:
    """解析 embedding 缓存目录。"""
    data_dir = Path(os.environ.get("DATA_DIR", "data")).expanduser()
    if not data_dir.is_absolute():
        data_dir = _project_root() / data_dir
    return data_dir / "embedding_cache"


def _project_root() -> Path:
    """返回项目根目录。"""
    return Path(__file__).resolve().parents[3]


def _compute_engagement(post: Post) -> int:
    """计算互动量得分。"""

    likes = max(int(post.likes or 0), 0)
    reposts = max(int(post.reposts or 0), 0)
    comments_count = max(int(post.comments_count or 0), 0)
    return likes + reposts * 2 + comments_count


def _normalize_min_max(values: np.ndarray) -> np.ndarray:
    """对数组做 Min-Max 归一化。"""

    if values.size == 0:
        return values

    min_value = float(np.min(values))
    max_value = float(np.max(values))
    if abs(max_value - min_value) < _EPSILON:
        return np.zeros_like(values, dtype=np.float64)

    return (values - min_value) / (max_value - min_value)
