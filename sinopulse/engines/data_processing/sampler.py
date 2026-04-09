"""Engine 3 代表性样本采样模块。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from sinopulse.utils.logger import logger

from sinopulse.engines.data_processing.clustering import CorpusClusterResult

if TYPE_CHECKING:
    from sinopulse.models.post import Post


_EPSILON = 1e-6


@dataclass(slots=True)
class SampleResult:
    """采样结果。"""

    total_clusters: int
    total_samples: int
    samples_per_cluster: dict[str, int]


def select_samples(
    posts: list[Post],
    cluster_result: CorpusClusterResult,
    embeddings: np.ndarray,
    sample_per_cluster: int = 3,
) -> SampleResult:
    """按簇采样并回填 Post.is_sample。"""

    if sample_per_cluster <= 0:
        raise ValueError("sample_per_cluster must be greater than 0")
    if embeddings.ndim != 2:
        raise ValueError("embeddings must be 2D array")
    if embeddings.shape[0] != len(posts):
        raise ValueError("embeddings row count must match posts")

    for post in posts:
        post.is_sample = False

    cluster_to_indexes: dict[str, list[int]] = defaultdict(list)
    for idx, post in enumerate(posts):
        cluster_id = post.cluster_id or cluster_result.assignments.get(post.id)
        if cluster_id is None:
            continue
        cluster_to_indexes[cluster_id].append(idx)

    samples_per_cluster: dict[str, int] = {}

    for cluster_id, indexes in sorted(cluster_to_indexes.items()):
        if len(indexes) <= sample_per_cluster:
            for index in indexes:
                posts[index].is_sample = True
            samples_per_cluster[cluster_id] = len(indexes)
            logger.info("select_samples: cluster_id={}, selected={}", cluster_id, len(indexes))
            continue

        cluster_embeddings = embeddings[indexes]
        centroid = np.mean(cluster_embeddings, axis=0)
        distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)

        engagement_values = np.array([_engagement(posts[index]) for index in indexes], dtype=np.float64)
        norm_engagement = _min_max_normalize(engagement_values)

        ranking_rows: list[tuple[int, float, float, float, int]] = []
        for local_idx, global_idx in enumerate(indexes):
            distance = float(distances[local_idx])
            score = 0.7 * (1.0 / (distance + _EPSILON)) + 0.3 * float(norm_engagement[local_idx])
            ranking_rows.append(
                (
                    global_idx,
                    score,
                    distance,
                    float(norm_engagement[local_idx]),
                    posts[global_idx].id,
                )
            )

        ranking_rows.sort(key=lambda row: (-row[1], row[2], -row[3], row[4]))
        chosen = ranking_rows[:sample_per_cluster]
        for global_idx, *_ in chosen:
            posts[global_idx].is_sample = True

        samples_per_cluster[cluster_id] = len(chosen)
        logger.info("select_samples: cluster_id={}, selected={}", cluster_id, len(chosen))

    return SampleResult(
        total_clusters=len(cluster_to_indexes),
        total_samples=sum(samples_per_cluster.values()),
        samples_per_cluster=samples_per_cluster,
    )


def _engagement(post: Post) -> int:
    """互动量：likes + reposts * 2 + comments_count。"""

    likes = max(int(post.likes or 0), 0)
    reposts = max(int(post.reposts or 0), 0)
    comments = max(int(post.comments_count or 0), 0)
    return likes + reposts * 2 + comments


def _min_max_normalize(values: np.ndarray) -> np.ndarray:
    """Min-Max 归一化。"""

    if values.size == 0:
        return values.astype(np.float64)

    min_val = float(np.min(values))
    max_val = float(np.max(values))
    if abs(max_val - min_val) < _EPSILON:
        return np.zeros_like(values, dtype=np.float64)
    return (values - min_val) / (max_val - min_val)
