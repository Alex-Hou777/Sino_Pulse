"""Platform Comparability — 平台可比性声明与采集质量指标 Skill。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from statistics import mean

from sqlalchemy import func, select

from sinopulse.models.comment import Comment
from sinopulse.models.crawl_log import CrawlLog
from sinopulse.models.database import get_session
from sinopulse.models.post import Post

PLATFORM_PROFILES: dict[str, dict[str, str]] = {
    "weibo": {
        "user_base": "泛人群，偏城市白领",
        "content_type": "文本+图片",
        "comment_visibility": "公开评论",
        "crawl_coverage": "搜索结果，非全量",
        "known_bias": "热搜机制可能放大头部内容",
    },
    "bilibili": {
        "user_base": "年轻群体（18-35），ACG文化",
        "content_type": "视频+弹幕+评论",
        "comment_visibility": "公开评论，弹幕另计",
        "crawl_coverage": "搜索结果",
        "known_bias": "视频类内容文案可能不完整",
    },
    "zhihu": {
        "user_base": "知识型用户，偏高学历",
        "content_type": "长文本问答",
        "comment_visibility": "评论公开但可能折叠",
        "crawl_coverage": "搜索结果",
        "known_bias": "长文本比例高，可能过度代表深度分析型观点",
    },
    "douyin": {
        "user_base": "泛人群，各年龄层",
        "content_type": "短视频+评论",
        "comment_visibility": "公开评论，热度排序",
        "crawl_coverage": "搜索结果",
        "known_bias": "文案极短，文本分析仅覆盖评论层",
    },
    "xiaohongshu": {
        "user_base": "年轻女性为主，消费/生活导向",
        "content_type": "图文笔记",
        "comment_visibility": "公开评论",
        "crawl_coverage": "搜索结果",
        "known_bias": "政治讨论比例低于其他平台",
    },
    "kuaishou": {
        "user_base": "下沉市场，偏三四线城市",
        "content_type": "短视频+评论",
        "comment_visibility": "公开评论",
        "crawl_coverage": "搜索结果",
        "known_bias": "文案极短，与抖音类似",
    },
    "tieba": {
        "user_base": "兴趣社区，年龄跨度大",
        "content_type": "论坛帖子+回帖",
        "comment_visibility": "楼层公开",
        "crawl_coverage": "搜索结果",
        "known_bias": "灌水率高，有效内容比例偏低",
    },
}

_PLATFORM_ALIASES: dict[str, str] = {
    "wb": "weibo",
    "weibo": "weibo",
    "bili": "bilibili",
    "bilibili": "bilibili",
    "zh": "zhihu",
    "zhihu": "zhihu",
    "dy": "douyin",
    "douyin": "douyin",
    "xhs": "xiaohongshu",
    "xiaohongshu": "xiaohongshu",
    "ks": "kuaishou",
    "kuaishou": "kuaishou",
    "tieba": "tieba",
}


@dataclass(slots=True)
class PlatformCrawlMetrics:
    """平台采集质量指标。"""

    platform: str
    crawl_success_rate: float
    effective_kept_rate: float
    comment_availability_rate: float
    mean_text_length: float
    timeout_rate: float
    dedup_rate: float
    noise_rate: float
    mean_crawl_duration: float


def generate_comparability_note(platforms: list[str]) -> str:
    """为跨平台对比章节生成偏差声明。"""
    normalized = _normalize_platforms(platforms)
    if not normalized:
        return "跨平台可比性声明：当前数据不足以构成跨平台比较。"

    lines = [
        "跨平台可比性声明：各平台用户结构、内容形态与可见性机制存在系统差异，以下差异可能影响结论外推。",
    ]
    for platform in normalized:
        profile = PLATFORM_PROFILES.get(platform, {})
        lines.append(
            "- "
            f"{platform}：用户基底={profile.get('user_base', '未知')}；"
            f"内容形态={profile.get('content_type', '未知')}；"
            f"评论可见性={profile.get('comment_visibility', '未知')}；"
            f"采集覆盖={profile.get('crawl_coverage', '未知')}；"
            f"已知偏差={profile.get('known_bias', '未知')}。"
        )
    lines.append("解释建议：跨平台结果应视为“平台内分布比较”，不应直接推断为总体舆论代表性。")
    return "\n".join(lines)


def compute_platform_crawl_metrics(
    event_id: int,
    crawl_batch_id: str | None = None,
) -> dict[str, PlatformCrawlMetrics]:
    """计算事件级平台采集质量指标。"""
    resolved_batch_id = crawl_batch_id or _resolve_latest_crawl_batch_id(event_id=event_id)
    if not resolved_batch_id:
        return {}

    with get_session() as session:
        logs = session.execute(
            select(
                CrawlLog.platform,
                CrawlLog.keyword,
                CrawlLog.start_time,
                CrawlLog.end_time,
                CrawlLog.total_fetched,
                CrawlLog.total_stored,
                CrawlLog.error_count,
                CrawlLog.error_messages,
            ).where(
                CrawlLog.event_id == event_id,
                CrawlLog.batch_id == resolved_batch_id,
            )
        ).all()

        post_rows = session.execute(
            select(
                Post.platform,
                Post.content,
                Post.is_duplicate,
                Post.is_noise,
            ).where(
                Post.event_id == event_id,
                Post.crawl_batch_id == resolved_batch_id,
            )
        ).all()

        comment_counts = session.execute(
            select(
                Post.platform,
                func.count(Comment.id),
            )
            .join(Comment, Comment.post_id == Post.id)
            .where(
                Post.event_id == event_id,
                Post.crawl_batch_id == resolved_batch_id,
            )
            .group_by(Post.platform)
        ).all()

    platform_logs: dict[str, list[dict[str, object]]] = {}
    for (
        platform_raw,
        keyword,
        start_time,
        end_time,
        total_fetched,
        total_stored,
        error_count,
        error_messages,
    ) in logs:
        platform = _normalize_platform(str(platform_raw or ""))
        platform_logs.setdefault(platform, []).append(
            {
                "keyword": keyword,
                "start_time": start_time,
                "end_time": end_time,
                "total_fetched": int(total_fetched or 0),
                "total_stored": int(total_stored or 0),
                "error_count": int(error_count or 0),
                "error_messages": str(error_messages or ""),
            }
        )

    post_map: dict[str, list[tuple[str, bool, bool]]] = {}
    for platform, content, is_duplicate, is_noise in post_rows:
        key = _normalize_platform(str(platform or ""))
        post_map.setdefault(key, []).append(
            (str(content or ""), bool(is_duplicate), bool(is_noise))
        )

    comment_count_map = {
        _normalize_platform(str(platform or "")): int(count or 0)
        for platform, count in comment_counts
    }

    metrics: dict[str, PlatformCrawlMetrics] = {}
    for platform in sorted(set(platform_logs) | set(post_map)):
        logs_for_platform = platform_logs.get(platform, [])
        main_logs = [item for item in logs_for_platform if str(item["keyword"]) != "comments"]
        comment_logs = [item for item in logs_for_platform if str(item["keyword"]) == "comments"]

        total_tasks = len(main_logs)
        success_tasks = sum(1 for item in main_logs if int(item["error_count"]) == 0)
        timeout_tasks = sum(
            1
            for item in main_logs
            if _contains_timeout(item["error_messages"])
        )
        fetched_sum = sum(int(item["total_fetched"]) for item in main_logs)
        stored_sum = sum(int(item["total_stored"]) for item in main_logs)
        durations = [
            (item["end_time"] - item["start_time"]).total_seconds()
            for item in logs_for_platform
            if item["start_time"] is not None and item["end_time"] is not None
        ]

        post_items = post_map.get(platform, [])
        post_total = len(post_items)
        dedup_count = sum(1 for _, is_dup, _ in post_items if is_dup)
        noise_count = sum(1 for _, _, is_noise in post_items if is_noise)
        text_lengths = [_effective_text_length(content) for content, _, _ in post_items]
        comment_rows = int(comment_count_map.get(platform, 0))

        metrics[platform] = PlatformCrawlMetrics(
            platform=platform,
            crawl_success_rate=_ratio(success_tasks, total_tasks),
            effective_kept_rate=_ratio(stored_sum, fetched_sum),
            comment_availability_rate=_ratio(
                sum(1 for item in comment_logs if int(item["total_stored"]) > 0),
                len(comment_logs),
            ) if comment_logs else _ratio(comment_rows, post_total),
            mean_text_length=round(mean(text_lengths), 2) if text_lengths else 0.0,
            timeout_rate=_ratio(timeout_tasks, total_tasks),
            dedup_rate=_ratio(dedup_count, post_total),
            noise_rate=_ratio(noise_count, post_total),
            mean_crawl_duration=round(mean(durations), 2) if durations else 0.0,
        )
    return metrics


def persist_platform_crawl_metrics(
    event_id: int,
    crawl_batch_id: str | None = None,
    metrics_map: dict[str, PlatformCrawlMetrics] | None = None,
) -> dict[str, PlatformCrawlMetrics]:
    """将平台采集质量指标写回 CrawlLog.metrics_json。"""
    resolved_batch_id = crawl_batch_id or _resolve_latest_crawl_batch_id(event_id=event_id)
    if not resolved_batch_id:
        return {}

    computed = metrics_map or compute_platform_crawl_metrics(
        event_id=event_id,
        crawl_batch_id=resolved_batch_id,
    )
    if not computed:
        return {}

    with get_session() as session:
        rows = list(
            session.scalars(
                select(CrawlLog).where(
                    CrawlLog.event_id == event_id,
                    CrawlLog.batch_id == resolved_batch_id,
                )
            ).all()
        )
        for row in rows:
            platform = _normalize_platform(str(row.platform or ""))
            metric = computed.get(platform)
            if metric is None:
                continue
            row.metrics_json = json.dumps(asdict(metric), ensure_ascii=False)
    return computed


def serialize_platform_metrics(
    metrics_map: dict[str, PlatformCrawlMetrics],
) -> dict[str, dict[str, float | str]]:
    """将平台指标转为可写入 section_facts 的 dict。"""
    return {platform: asdict(metrics) for platform, metrics in sorted(metrics_map.items())}


def _resolve_latest_crawl_batch_id(event_id: int) -> str | None:
    with get_session() as session:
        stmt = (
            select(CrawlLog.batch_id)
            .where(CrawlLog.event_id == event_id)
            .order_by(CrawlLog.id.desc())
            .limit(1)
        )
        value = session.scalar(stmt)
    return str(value) if value else None


def _normalize_platforms(platforms: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for platform in platforms:
        normalized = _normalize_platform(platform)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        out.append(normalized)
    return out


def _normalize_platform(platform: str) -> str:
    raw = str(platform or "").strip().lower()
    if not raw:
        return ""
    return _PLATFORM_ALIASES.get(raw, raw)


def _contains_timeout(error_messages: str) -> bool:
    text = str(error_messages or "").lower()
    return "超时" in text or "timeout" in text


def _effective_text_length(text: str) -> int:
    return len("".join(str(text or "").split()))


def _ratio(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round(float(numerator) / float(denominator), 4)


__all__ = [
    "PLATFORM_PROFILES",
    "PlatformCrawlMetrics",
    "generate_comparability_note",
    "compute_platform_crawl_metrics",
    "persist_platform_crawl_metrics",
    "serialize_platform_metrics",
]
