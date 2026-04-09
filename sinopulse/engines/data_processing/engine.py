"""Engine 3 数据处理入口。"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from sinopulse.utils.logger import logger
from sqlalchemy import or_, select

from sinopulse.engines.data_processing.cleaners.deduplicator import deduplicate
from sinopulse.engines.data_processing.cleaners.noise_filter import (
    FilterConfig,
    filter_noise,
)
from sinopulse.engines.data_processing.cleaners.normalizer import normalize
from sinopulse.engines.data_processing.clustering import corpus_clustering
from sinopulse.engines.data_processing.sampler import select_samples
from sinopulse.models.clean_log import CleanLog
from sinopulse.models.database import get_session
from sinopulse.models.post import Post
from sinopulse.models.process_batch import ProcessBatchSummary



@dataclass(slots=True)
class ProcessResult:
    """批次处理结果。"""

    event_id: int
    batch_id: str
    total_input: int
    total_after_dedup: int
    total_after_filter: int
    num_clusters: int
    num_samples: int
    processing_time_seconds: float


def process(
    event_id: int,
    sample_per_cluster: int = 3,
    n_clusters: int | None = None,
    filter_config: FilterConfig | None = None,
) -> ProcessResult:
    """按固定顺序执行 Engine 3 全流程。"""

    start_ts = time.perf_counter()
    batch_id = uuid4().hex
    cfg = filter_config or FilterConfig()

    with get_session() as session:
        posts = _load_posts(session=session, event_id=event_id)
        before_snapshot = {post.id: _snapshot(post) for post in posts}

        total_input = len(posts)
        if total_input == 0:
            result = ProcessResult(
                event_id=event_id,
                batch_id=batch_id,
                total_input=0,
                total_after_dedup=0,
                total_after_filter=0,
                num_clusters=0,
                num_samples=0,
                processing_time_seconds=float(time.perf_counter() - start_ts),
            )
            _insert_batch_summary(
                session=session,
                result=result,
                dedup_rate=0.0,
                filter_rate=0.0,
                rules_applied=_build_rules_applied(cfg, sample_per_cluster, n_clusters),
            )
            logger.info("process completed: event_id={}, batch_id={}, total_input=0", event_id, batch_id)
            return result

        normalize(posts)
        dedup_result = deduplicate(posts)
        filter_result = filter_noise(posts, cfg)

        clustered_posts = [post for post in posts if not post.is_duplicate and not post.is_noise]
        cluster_result, embeddings = corpus_clustering(
            clustered_posts,
            n_clusters=n_clusters,
            sample_per_cluster=sample_per_cluster,
        )

        if clustered_posts:
            select_samples(
                clustered_posts,
                cluster_result=cluster_result,
                embeddings=embeddings,
                sample_per_cluster=sample_per_cluster,
            )

        _insert_clean_logs(
            session=session,
            posts=posts,
            before_snapshot=before_snapshot,
            batch_id=batch_id,
        )

        total_after_dedup = sum(1 for post in posts if not post.is_duplicate)
        total_after_filter = sum(1 for post in posts if not post.is_duplicate and not post.is_noise)
        num_samples = sum(1 for post in clustered_posts if post.is_sample)

        result = ProcessResult(
            event_id=event_id,
            batch_id=batch_id,
            total_input=total_input,
            total_after_dedup=total_after_dedup,
            total_after_filter=total_after_filter,
            num_clusters=cluster_result.n_clusters,
            num_samples=num_samples,
            processing_time_seconds=float(time.perf_counter() - start_ts),
        )

        dedup_rate = dedup_result.total_duplicates / total_input if total_input else 0.0
        filter_rate = filter_result.total_noise / total_input if total_input else 0.0
        _insert_batch_summary(
            session=session,
            result=result,
            dedup_rate=dedup_rate,
            filter_rate=filter_rate,
            rules_applied=_build_rules_applied(cfg, sample_per_cluster, n_clusters),
        )

        logger.info(
            "process completed: event_id={}, batch_id={}, total_input={}, after_dedup={}, after_filter={}, clusters={}, samples={}",
            event_id,
            batch_id,
            total_input,
            total_after_dedup,
            total_after_filter,
            cluster_result.n_clusters,
            num_samples,
        )
        return result


def _load_posts(*, session, event_id: int) -> list[Post]:
    """查询 event 下待处理帖子。

    若存在历史处理痕迹，则仅处理当前仍是“非重复且非噪音”的记录；
    否则首次处理走全量。
    """

    has_processed = session.scalar(
        select(Post.id).where(
            Post.event_id == event_id,
            or_(
                Post.clean_content.is_not(None),
                Post.is_duplicate.is_(True),
                Post.is_noise.is_(True),
                Post.cluster_id.is_not(None),
                Post.is_sample.is_(True),
            ),
        ).limit(1)
    )

    stmt = select(Post).where(Post.event_id == event_id).order_by(Post.id.asc())
    if has_processed is not None:
        stmt = stmt.where(Post.is_duplicate.is_(False), Post.is_noise.is_(False))
    return list(session.scalars(stmt).all())



def _insert_clean_logs(*, session, posts: list[Post], before_snapshot: dict[int, dict[str, Any]], batch_id: str) -> None:
    """按记录变化写入 CleanLog。"""

    log_rows: list[CleanLog] = []
    for post in posts:
        before = before_snapshot.get(post.id, {})
        after = _snapshot(post)
        if before == after:
            continue

        action, reason = _resolve_action(before=before, after=after)
        log_rows.append(
            CleanLog(
                record_type="post",
                record_id=post.id,
                action=action,
                reason=reason,
                original_value=json.dumps(before, ensure_ascii=False),
                modified_value=json.dumps(after, ensure_ascii=False),
                batch_id=batch_id,
            )
        )

    if log_rows:
        session.add_all(log_rows)


def _insert_batch_summary(
    *,
    session,
    result: ProcessResult,
    dedup_rate: float,
    filter_rate: float,
    rules_applied: str,
) -> None:
    """写入批次级汇总。"""

    session.add(
        ProcessBatchSummary(
            event_id=result.event_id,
            batch_type="full_process",
            total_input=result.total_input,
            total_after_dedup=result.total_after_dedup,
            total_after_filter=result.total_after_filter,
            num_clusters=result.num_clusters,
            num_samples=result.num_samples,
            dedup_rate=dedup_rate,
            filter_rate=filter_rate,
            processing_time_seconds=result.processing_time_seconds,
            rules_applied=rules_applied,
        )
    )


def _resolve_action(*, before: dict[str, Any], after: dict[str, Any]) -> tuple[str, str | None]:
    """根据字段变化推断日志动作。"""

    if not before.get("clean_content") and after.get("clean_content"):
        return "normalize", "clean_content_updated"
    if after.get("is_duplicate") and not before.get("is_duplicate"):
        return "deduplicate", f"duplicate_of={after.get('duplicate_of')}"
    if after.get("is_noise") and not before.get("is_noise"):
        return "filter_noise", after.get("noise_reason")
    if after.get("cluster_id") != before.get("cluster_id"):
        return "set_cluster", f"cluster_id={after.get('cluster_id')}"
    if after.get("is_sample") and not before.get("is_sample"):
        return "set_sample", "selected_as_sample"
    return "process", "state_changed"


def _snapshot(post: Post) -> dict[str, Any]:
    """快照 Post 关键字段。"""

    return {
        "clean_content": post.clean_content,
        "is_duplicate": post.is_duplicate,
        "duplicate_of": post.duplicate_of,
        "is_noise": post.is_noise,
        "noise_reason": post.noise_reason,
        "cluster_id": post.cluster_id,
        "is_sample": post.is_sample,
    }


def _build_rules_applied(cfg: FilterConfig, sample_per_cluster: int, n_clusters: int | None) -> str:
    """序列化规则配置。"""

    payload = {
        "steps": ["normalize", "deduplicate", "filter_noise", "corpus_clustering", "select_samples"],
        "filter_config": {
            "min_length": cfg.min_length,
            "max_repeat_ratio": cfg.max_repeat_ratio,
            "ad_keywords": list(cfg.ad_keywords),
        },
        "sample_per_cluster": sample_per_cluster,
        "n_clusters": n_clusters,
    }
    return json.dumps(payload, ensure_ascii=False)
