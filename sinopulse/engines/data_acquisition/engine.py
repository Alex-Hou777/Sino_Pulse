"""Engine 2：数据采集引擎入口。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Any, Callable

from sqlalchemy import select

from sinopulse.engines.data_acquisition.collectors.mediacrawler_adapter import (
    CrawlResult,
    MediaCrawlerAdapter,
)
from sinopulse.engines.data_acquisition.collectors.bilibili_adapter import BilibiliAdapter
from sinopulse.engines.data_acquisition.collectors.douyin_adapter import DouyinAdapter
from sinopulse.engines.data_acquisition.collectors.kuaishou_adapter import KuaishouAdapter
from sinopulse.engines.data_acquisition.collectors.tavily_adapter import TavilyAdapter
from sinopulse.engines.data_acquisition.collectors.tieba_adapter import TiebaAdapter
from sinopulse.engines.data_acquisition.collectors.xiaohongshu_adapter import (
    XiaohongshuAdapter,
)
from sinopulse.engines.data_acquisition.collectors.zhihu_adapter import ZhihuAdapter
from sinopulse.engines.data_acquisition.field_mapper import auto_detect_fields
from sinopulse.engines.data_acquisition.importers.csv_importer import (
    ImportResult,
    import_csv as importer_import_csv,
    preview_csv as importer_preview_csv,
)
from sinopulse.models.database import get_session
from sinopulse.models.post import Post
from sinopulse.utils.logger import logger

# 平台 → 适配器类映射
_PLATFORM_ADAPTERS: dict[str, type[MediaCrawlerAdapter]] = {
    "weibo": MediaCrawlerAdapter,
    "bilibili": BilibiliAdapter,
    "zhihu": ZhihuAdapter,
    "douyin": DouyinAdapter,
    "xiaohongshu": XiaohongshuAdapter,
    "kuaishou": KuaishouAdapter,
    "tieba": TiebaAdapter,
}

SUPPORTED_PLATFORMS = list(_PLATFORM_ADAPTERS.keys())

_PLATFORM_ALIASES: dict[str, str] = {
    "wb": "weibo",
    "bili": "bilibili",
    "dy": "douyin",
    "xhs": "xiaohongshu",
    "ks": "kuaishou",
}

_SHORT_VIDEO_PLATFORMS: set[str] = {"douyin", "kuaishou"}

PlatformStatusCallback = Callable[[str, dict[str, int | str]], None]


class DataAcquisitionEngine:
    """数据采集引擎。"""

    @staticmethod
    def import_csv(
        file_path: str | Path,
        event_id: int,
        field_mapping: dict[str, str] | None = None,
    ) -> ImportResult:
        """导入 CSV 文件到数据库。"""
        preview = importer_preview_csv(file_path)
        mapping = field_mapping or auto_detect_fields(preview["columns"])
        return importer_import_csv(
            file_path=file_path,
            event_id=event_id,
            field_mapping=mapping,
        )

    @staticmethod
    def crawl(
        event_id: int,
        keywords: list[str],
        max_count: int = 100,
        search_type: str = "real_time",
        headless: bool = True,
        platforms: list[str] | None = None,
        parallel: bool = True,
        max_platform_workers: int = 4,
        auto_comment_for_short_video: bool = True,
        short_video_comment_trigger_length: int = 20,
        comment_max_per_post: int = 50,
        status_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict:
        """执行社交平台采集（支持多平台）。

        适配单关键词版 MediaCrawlerAdapter：
        - Engine 层负责关键词去重（保序）、平台调度和结果聚合
        - Adapter 负责单关键词采集、入库和 CrawlLog

        Args:
            platforms: 目标平台列表，默认 ["weibo"]。
                       支持 "weibo" / "bilibili" / "zhihu" / "douyin"
                       / "xiaohongshu" / "kuaishou" / "tieba"。
        """
        if not isinstance(event_id, int) or event_id <= 0:
            raise ValueError("event_id 必须是正整数")

        normalized_keywords = _normalize_keywords(keywords)
        if not normalized_keywords:
            raise ValueError("keywords 不能为空")

        target_platforms = _normalize_platforms(platforms)

        batch_id = _generate_batch_id(event_id)
        progress_summary = _build_platform_summary(
            target_platforms,
            total_keywords=len(normalized_keywords),
        )
        status_lock = threading.Lock()

        def _publish_platform_status(platform: str, platform_stats: dict[str, int | str]) -> None:
            with status_lock:
                progress_summary[platform] = dict(platform_stats)
                snapshot = _build_platform_status_snapshot(
                    batch_id=batch_id,
                    ordered_platforms=target_platforms,
                    platform_summary=progress_summary,
                    current_platform=None,
                    comment_collection_enabled=auto_comment_for_short_video,
                )
            _emit_status_callback(status_callback, snapshot)

        _emit_status_callback(
            status_callback,
            _build_platform_status_snapshot(
                batch_id=batch_id,
                ordered_platforms=target_platforms,
                platform_summary=progress_summary,
                current_platform=None,
                comment_collection_enabled=auto_comment_for_short_video,
            ),
        )

        worker_count = _resolve_platform_worker_count(
            total_platforms=len(target_platforms),
            parallel=parallel,
            max_platform_workers=max_platform_workers,
        )

        worker_results: list[dict[str, Any]] = []
        if worker_count == 1:
            for platform in target_platforms:
                worker_results.append(
                    _crawl_single_platform(
                        event_id=event_id,
                        batch_id=batch_id,
                        platform=platform,
                        keywords=normalized_keywords,
                        max_count=max_count,
                        search_type=search_type,
                        headless=headless,
                        auto_comment_for_short_video=auto_comment_for_short_video,
                        short_video_comment_trigger_length=short_video_comment_trigger_length,
                        comment_max_per_post=comment_max_per_post,
                        status_callback=_publish_platform_status,
                    )
                )
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                future_map = {
                    executor.submit(
                        _crawl_single_platform,
                        event_id=event_id,
                        batch_id=batch_id,
                        platform=platform,
                        keywords=normalized_keywords,
                        max_count=max_count,
                        search_type=search_type,
                        headless=headless,
                        auto_comment_for_short_video=auto_comment_for_short_video,
                        short_video_comment_trigger_length=short_video_comment_trigger_length,
                        comment_max_per_post=comment_max_per_post,
                        status_callback=_publish_platform_status,
                    ): platform
                    for platform in target_platforms
                }
                for future in as_completed(future_map):
                    worker_results.append(future.result())

        order_map = {platform: idx for idx, platform in enumerate(target_platforms)}
        worker_results.sort(key=lambda item: order_map.get(str(item.get("platform")), 999))

        results: list[CrawlResult] = []
        errors: list[str] = []
        platform_summary = _build_platform_summary(
            target_platforms,
            total_keywords=len(normalized_keywords),
        )

        total_fetched = 0
        total_stored = 0
        total_skipped = 0
        total_authors = 0
        total_comment_fetched = 0
        total_comment_stored = 0
        total_comment_skipped = 0
        total_comment_authors = 0
        total_comment_tasks = 0
        total_comment_target_posts = 0

        for worker_result in worker_results:
            platform = str(worker_result["platform"])
            results.extend(worker_result["results"])
            errors.extend(worker_result["errors"])
            platform_summary[platform] = dict(worker_result["platform_stats"])
            total_fetched += int(worker_result["total_fetched"])
            total_stored += int(worker_result["total_stored"])
            total_skipped += int(worker_result["total_skipped"])
            total_authors += int(worker_result["total_authors"])
            total_comment_fetched += int(worker_result["comment_total_fetched"])
            total_comment_stored += int(worker_result["comment_total_stored"])
            total_comment_skipped += int(worker_result["comment_total_skipped"])
            total_comment_authors += int(worker_result["comment_total_authors"])
            total_comment_tasks += int(worker_result["comment_tasks"])
            total_comment_target_posts += int(worker_result["comment_target_posts"])

        succeeded_keywords = len(results)
        total_tasks = len(target_platforms) * len(normalized_keywords)
        failed_keywords = total_tasks - succeeded_keywords
        platform_status = _build_platform_status_snapshot(
            batch_id=batch_id,
            ordered_platforms=target_platforms,
            platform_summary=platform_summary,
            current_platform=None,
            comment_collection_enabled=auto_comment_for_short_video,
        )
        _emit_status_callback(status_callback, platform_status)

        if succeeded_keywords == 0:
            raise RuntimeError(
                "全部采集任务失败：" + "; ".join(errors[-5:] if errors else [])
            )

        return {
            "event_id": event_id,
            "batch_id": batch_id,
            "keywords": normalized_keywords,
            "platforms": target_platforms,
            "parallel": bool(worker_count > 1),
            "max_platform_workers": worker_count,
            "platform_summary": platform_summary,
            "platform_status": platform_status,
            "results": results,
            "total_keywords": len(normalized_keywords),
            "total_platforms": len(target_platforms),
            "succeeded_keywords": succeeded_keywords,
            "failed_keywords": failed_keywords,
            "total_fetched": total_fetched,
            "total_stored": total_stored,
            "total_skipped": total_skipped,
            "total_authors": total_authors,
            "comment_tasks": total_comment_tasks,
            "comment_target_posts": total_comment_target_posts,
            "comment_total_fetched": total_comment_fetched,
            "comment_total_stored": total_comment_stored,
            "comment_total_skipped": total_comment_skipped,
            "comment_total_authors": total_comment_authors,
            "error_count": len(errors),
            "errors": errors,
        }

    @staticmethod
    def crawl_comments(
        event_id: int,
        post_ids: list[str],
        max_per_post: int = 50,
        headless: bool = True,
    ) -> dict:
        """采集指定帖子的评论并写入 Comment 表。"""
        if not isinstance(event_id, int) or event_id <= 0:
            raise ValueError("event_id 必须是正整数")

        normalized_post_ids = _normalize_post_ids(post_ids)
        if not normalized_post_ids:
            raise ValueError("post_ids 不能为空")

        batch_id = _generate_batch_id(event_id)
        adapter = MediaCrawlerAdapter(event_id=event_id, batch_id=batch_id)
        result = adapter.crawl_comments(
            post_ids=normalized_post_ids,
            max_per_post=max_per_post,
            headless=headless,
        )

        return {
            "event_id": event_id,
            "batch_id": batch_id,
            "post_ids": normalized_post_ids,
            "total_posts": len(normalized_post_ids),
            "total_fetched": result.total_fetched,
            "total_stored": result.total_stored,
            "total_skipped": result.total_skipped,
            "total_authors": result.total_authors,
            "error_count": result.error_count,
            "errors": result.errors,
            "result": result,
        }

    @staticmethod
    def search_background(
        event_id: int,
        event_name: str,
        search_terms: list[str],
        max_results: int = 8,
        language: str = "zh",
    ) -> list[dict]:
        """使用 Tavily 搜索事件背景新闻。"""
        _ = event_id
        return TavilyAdapter().search_background(
            event_name=event_name,
            search_terms=search_terms,
            max_results=max_results,
            language=language,
        )


def import_csv(
    file_path: str | Path,
    event_id: int,
    field_mapping: dict[str, str] | None = None,
) -> ImportResult:
    """函数式包装：导入 CSV。"""
    return DataAcquisitionEngine.import_csv(
        file_path=file_path,
        event_id=event_id,
        field_mapping=field_mapping,
    )


def crawl(
    event_id: int,
    keywords: list[str],
    max_count: int = 100,
    search_type: str = "real_time",
    headless: bool = True,
    platforms: list[str] | None = None,
    parallel: bool = True,
    max_platform_workers: int = 4,
    auto_comment_for_short_video: bool = True,
    short_video_comment_trigger_length: int = 20,
    comment_max_per_post: int = 50,
    status_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict:
    """函数式包装：执行社交平台采集。"""
    return DataAcquisitionEngine.crawl(
        event_id=event_id,
        keywords=keywords,
        max_count=max_count,
        search_type=search_type,
        headless=headless,
        platforms=platforms,
        parallel=parallel,
        max_platform_workers=max_platform_workers,
        auto_comment_for_short_video=auto_comment_for_short_video,
        short_video_comment_trigger_length=short_video_comment_trigger_length,
        comment_max_per_post=comment_max_per_post,
        status_callback=status_callback,
    )


def crawl_comments(
    event_id: int,
    post_ids: list[str],
    max_per_post: int = 50,
    headless: bool = True,
) -> dict:
    """函数式包装：采集评论。"""
    return DataAcquisitionEngine.crawl_comments(
        event_id=event_id,
        post_ids=post_ids,
        max_per_post=max_per_post,
        headless=headless,
    )


def search_background(
    event_id: int,
    event_name: str,
    search_terms: list[str],
    max_results: int = 8,
    language: str = "zh",
) -> list[dict]:
    """函数式包装：Tavily 背景搜索。"""
    return DataAcquisitionEngine.search_background(
        event_id=event_id,
        event_name=event_name,
        search_terms=search_terms,
        max_results=max_results,
        language=language,
    )


def _resolve_platform_worker_count(
    *,
    total_platforms: int,
    parallel: bool,
    max_platform_workers: int,
) -> int:
    """解析跨平台并行 worker 数。"""
    if total_platforms <= 1 or not parallel:
        return 1
    resolved = max(1, int(max_platform_workers))
    return min(total_platforms, resolved)


def _crawl_single_platform(
    *,
    event_id: int,
    batch_id: str,
    platform: str,
    keywords: list[str],
    max_count: int,
    search_type: str,
    headless: bool,
    auto_comment_for_short_video: bool,
    short_video_comment_trigger_length: int,
    comment_max_per_post: int,
    status_callback: PlatformStatusCallback | None = None,
) -> dict[str, Any]:
    """单平台采集 worker：平台内关键词串行。"""
    adapter_cls = _PLATFORM_ADAPTERS.get(platform, MediaCrawlerAdapter)
    platform_stats = _build_platform_summary([platform], total_keywords=len(keywords))[platform]
    platform_stats["status"] = "running"
    _emit_platform_status_callback(status_callback, platform, platform_stats)

    results: list[CrawlResult] = []
    errors: list[str] = []
    comment_crawled_post_ids: set[str] = set()

    total_fetched = 0
    total_stored = 0
    total_skipped = 0
    total_authors = 0
    total_comment_fetched = 0
    total_comment_stored = 0
    total_comment_skipped = 0
    total_comment_authors = 0
    total_comment_tasks = 0
    total_comment_target_posts = 0

    for keyword in keywords:
        adapter = adapter_cls(event_id=event_id, batch_id=batch_id)
        try:
            result = adapter.crawl(
                keyword=keyword,
                max_count=max_count,
                search_type=search_type,
                headless=headless,
            )
            results.append(result)
            total_fetched += result.total_fetched
            total_stored += result.total_stored
            total_skipped += result.total_skipped
            total_authors += result.total_authors
            errors.extend(result.errors)
            platform_stats["completed_keywords"] += 1
            platform_stats["total_fetched"] += result.total_fetched
            platform_stats["total_stored"] += result.total_stored
            platform_stats["total_skipped"] += result.total_skipped
            platform_stats["total_authors"] += result.total_authors
            platform_stats["error_count"] += result.error_count

            if auto_comment_for_short_video and platform in _SHORT_VIDEO_PLATFORMS:
                post_ids_for_comments = _collect_short_video_post_ids(
                    event_id=event_id,
                    batch_id=batch_id,
                    platform=platform,
                    source_keyword=keyword,
                    trigger_length=short_video_comment_trigger_length,
                    exclude_post_ids=comment_crawled_post_ids,
                )
                if post_ids_for_comments:
                    total_comment_target_posts += len(post_ids_for_comments)
                    platform_stats["comment_target_posts"] += len(post_ids_for_comments)
                    try:
                        comment_result = adapter.crawl_comments(
                            post_ids=post_ids_for_comments,
                            max_per_post=comment_max_per_post,
                            headless=headless,
                        )
                        total_comment_tasks += 1
                        total_comment_fetched += comment_result.total_fetched
                        total_comment_stored += comment_result.total_stored
                        total_comment_skipped += comment_result.total_skipped
                        total_comment_authors += comment_result.total_authors
                        errors.extend(comment_result.errors)
                        platform_stats["comment_tasks"] += 1
                        platform_stats["comment_total_fetched"] += comment_result.total_fetched
                        platform_stats["comment_total_stored"] += comment_result.total_stored
                        platform_stats["comment_total_skipped"] += comment_result.total_skipped
                        platform_stats["comment_total_authors"] += comment_result.total_authors
                        platform_stats["error_count"] += comment_result.error_count
                        comment_crawled_post_ids.update(post_ids_for_comments)
                    except Exception as exc:  # pragma: no cover - 防御性兜底
                        errors.append(
                            f"[{platform}] comments:{keyword}: {type(exc).__name__}: {exc}"
                        )
                        platform_stats["error_count"] += 1
        except Exception as exc:
            errors.append(f"[{platform}] {keyword}: {type(exc).__name__}: {exc}")
            platform_stats["failed_keywords"] += 1
            platform_stats["error_count"] += 1

        _refresh_platform_status(platform_stats)
        _emit_platform_status_callback(status_callback, platform, platform_stats)

    _refresh_platform_status(platform_stats)
    _emit_platform_status_callback(status_callback, platform, platform_stats)

    return {
        "platform": platform,
        "results": results,
        "errors": errors,
        "platform_stats": dict(platform_stats),
        "total_fetched": total_fetched,
        "total_stored": total_stored,
        "total_skipped": total_skipped,
        "total_authors": total_authors,
        "comment_tasks": total_comment_tasks,
        "comment_target_posts": total_comment_target_posts,
        "comment_total_fetched": total_comment_fetched,
        "comment_total_stored": total_comment_stored,
        "comment_total_skipped": total_comment_skipped,
        "comment_total_authors": total_comment_authors,
    }


def _build_platform_summary(
    platforms: list[str],
    total_keywords: int,
) -> dict[str, dict[str, int | str]]:
    return {
        platform: {
            "status": "pending",
            "total_keywords": total_keywords,
            "completed_keywords": 0,
            "failed_keywords": 0,
            "total_fetched": 0,
            "total_stored": 0,
            "total_skipped": 0,
            "total_authors": 0,
            "comment_tasks": 0,
            "comment_target_posts": 0,
            "comment_total_fetched": 0,
            "comment_total_stored": 0,
            "comment_total_skipped": 0,
            "comment_total_authors": 0,
            "error_count": 0,
        }
        for platform in platforms
    }


def _refresh_platform_status(platform_stats: dict[str, int | str]) -> None:
    total_keywords = int(platform_stats.get("total_keywords", 0) or 0)
    completed_keywords = int(platform_stats.get("completed_keywords", 0) or 0)
    failed_keywords = int(platform_stats.get("failed_keywords", 0) or 0)
    error_count = int(platform_stats.get("error_count", 0) or 0)
    finished_keywords = completed_keywords + failed_keywords

    if finished_keywords <= 0:
        return

    if finished_keywords < total_keywords:
        platform_stats["status"] = "running"
        return

    if completed_keywords <= 0:
        platform_stats["status"] = "failed"
        return

    if failed_keywords > 0 or error_count > 0:
        platform_stats["status"] = "partial_failed"
        return

    platform_stats["status"] = "completed"


def _build_platform_status_snapshot(
    *,
    batch_id: str,
    ordered_platforms: list[str],
    platform_summary: dict[str, dict[str, int | str]],
    current_platform: str | None,
    comment_collection_enabled: bool,
) -> dict[str, Any]:
    stats = {
        platform: dict(platform_summary.get(platform, {}))
        for platform in ordered_platforms
    }
    completed_platforms = [
        platform
        for platform in ordered_platforms
        if stats.get(platform, {}).get("status") == "completed"
    ]
    failed_platforms = [
        platform
        for platform in ordered_platforms
        if stats.get(platform, {}).get("status") in {"failed", "partial_failed"}
    ]
    active_platforms = [
        platform
        for platform in ordered_platforms
        if stats.get(platform, {}).get("status") == "running"
    ]
    current_platform_value = current_platform
    if current_platform_value is None and active_platforms:
        current_platform_value = " / ".join(active_platforms)
    return {
        "batch_id": batch_id,
        "ordered_platforms": list(ordered_platforms),
        "current_platform": current_platform_value,
        "active_platforms": active_platforms,
        "completed_platforms": completed_platforms,
        "failed_platforms": failed_platforms,
        "stats": stats,
        "comment_collection_enabled": bool(comment_collection_enabled),
    }


def _emit_status_callback(
    callback: Callable[[dict[str, Any]], None] | None,
    payload: dict[str, Any],
) -> None:
    if callback is None:
        return
    try:
        callback(payload)
    except Exception as exc:  # pragma: no cover - 状态回传不应中断采集
        logger.warning("status_callback 回传失败: {}", exc)


def _emit_platform_status_callback(
    callback: PlatformStatusCallback | None,
    platform: str,
    platform_stats: dict[str, int | str],
) -> None:
    if callback is None:
        return
    try:
        callback(platform, dict(platform_stats))
    except Exception as exc:  # pragma: no cover - 状态回传不应中断采集
        logger.warning("platform status callback 回传失败: {}", exc)


def _normalize_platforms(platforms: list[str] | None) -> list[str]:
    """平台列表规范化，默认 ["weibo"]。"""
    if not platforms:
        return ["weibo"]

    normalized: list[str] = []
    seen: set[str] = set()
    for p in platforms:
        key = str(p).strip().lower()
        key = _PLATFORM_ALIASES.get(key, key)
        if not key or key in seen:
            continue
        if key not in _PLATFORM_ADAPTERS:
            raise ValueError(
                f"不支持的平台: {key}，支持的平台: {SUPPORTED_PLATFORMS}"
            )
        seen.add(key)
        normalized.append(key)
    return normalized or ["weibo"]


def _normalize_keywords(keywords: list[str]) -> list[str]:
    """关键词规范化与去重（保序）。"""
    if not isinstance(keywords, list):
        return []

    normalized: list[str] = []
    seen: set[str] = set()
    for keyword in keywords:
        text = str(keyword).strip()
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        normalized.append(text)
    return normalized


def _generate_batch_id(event_id: int) -> str:
    """生成共享批次 ID，便于多关键词聚合追踪。"""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"evt{event_id}_{timestamp}"


def _normalize_post_ids(post_ids: list[str]) -> list[str]:
    """帖子 ID 规范化与去重（保序）。"""
    if not isinstance(post_ids, list):
        return []

    normalized: list[str] = []
    seen: set[str] = set()
    for post_id in post_ids:
        text = str(post_id).strip()
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        normalized.append(text)
    return normalized


def _collect_short_video_post_ids(
    *,
    event_id: int,
    batch_id: str,
    platform: str,
    source_keyword: str,
    trigger_length: int,
    exclude_post_ids: set[str],
) -> list[str]:
    """收集需触发评论采集的短视频主贴 ID。"""
    with get_session() as session:
        base_stmt = (
            select(Post.original_id, Post.content)
            .where(
                Post.event_id == event_id,
                Post.crawl_batch_id == batch_id,
                Post.platform == platform,
            )
            .order_by(Post.id.asc())
        )
        rows = session.execute(
            base_stmt.where(Post.source_keyword == source_keyword)
        ).all()
        if not rows:
            rows = session.execute(base_stmt).all()

    selected_ids: list[str] = []
    threshold = max(1, int(trigger_length))
    for original_id, content in rows:
        oid = str(original_id or "").strip()
        if not oid or oid in exclude_post_ids:
            continue
        text_len = _effective_text_length(content)
        if text_len < threshold:
            selected_ids.append(oid)
    return selected_ids


def _effective_text_length(text: str | None) -> int:
    """计算去空白后的有效文本长度。"""
    return len("".join(str(text or "").split()))
