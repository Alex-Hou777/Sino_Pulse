"""抖音（Douyin）采集适配器。

继承 MediaCrawlerAdapter，覆盖 JSONL 解析逻辑以适配抖音字段格式。
短视频正文通常较短，优先抽取文案/标题，并保留互动指标。
"""

from __future__ import annotations

import hashlib

from sinopulse.engines.data_acquisition.collectors.mediacrawler_adapter import (
    MediaCrawlerAdapter,
    _parse_timestamp,
    _safe_int,
)


class DouyinAdapter(MediaCrawlerAdapter):
    """抖音采集适配器。"""

    platform: str = "douyin"

    def _parse_item(self, item: dict) -> tuple[dict, dict]:
        """解析抖音 JSONL 条目，返回 (post_data, author_data)。"""
        return self._parse_douyin_item(item)

    def _parse_comment_item(self, item: dict) -> tuple[dict, dict, str]:
        """解析抖音评论 JSONL 条目。"""
        return self._parse_douyin_comment_item(item)

    def _parse_douyin_item(self, item: dict) -> tuple[dict, dict]:
        """解析单条抖音 JSONL。"""
        raw_user_id = str(
            item.get("user_id")
            or item.get("uid")
            or item.get("author_id")
            or item.get("sec_uid")
            or ""
        )
        author_data = {
            "platform": "douyin",
            "platform_uid_hash": hashlib.sha256(f"douyin:{raw_user_id}".encode()).hexdigest(),
            "nickname": item.get("nickname") or item.get("author") or item.get("user_name"),
            "is_verified": bool(item.get("is_verified", False)),
        }

        title = str(item.get("title") or "").strip()
        desc = str(item.get("desc") or item.get("description") or "").strip()
        content_field = str(item.get("content") or item.get("text") or "").strip()
        if content_field and len(content_field) >= len(desc):
            content = content_field
        elif desc and title:
            content = f"{title}\n{desc}"
        else:
            content = desc or title

        post_data = {
            "platform": "douyin",
            "original_id": str(
                item.get("note_id")
                or item.get("aweme_id")
                or item.get("video_id")
                or item.get("id")
                or ""
            ),
            "content": content,
            "publish_time": _parse_timestamp(item.get("create_time")),
            "url": item.get("note_url") or item.get("share_url") or item.get("url"),
            "likes": _safe_int(item.get("liked_count") or item.get("digg_count") or item.get("like_count") or 0),
            "comments_count": _safe_int(item.get("comments_count") or item.get("comment_count") or 0),
            "reposts": _safe_int(item.get("shared_count") or item.get("share_count") or 0),
            "views": _safe_int(item.get("view_count") or item.get("play_count") or 0),
            "source_type": "crawled",
            "source_keyword": item.get("source_keyword"),
            "crawl_batch_id": self.batch_id,
            "raw_json": self._sanitize_raw_json(item),
        }
        return post_data, author_data

    def _parse_douyin_comment_item(self, item: dict) -> tuple[dict, dict, str]:
        """解析抖音评论 JSONL 条目。"""
        user_obj = item.get("user") if isinstance(item.get("user"), dict) else {}
        raw_user_id = str(
            item.get("user_id")
            or item.get("uid")
            or item.get("author_id")
            or user_obj.get("user_id")
            or user_obj.get("uid")
            or item.get("comment_id")
            or ""
        )
        nickname = item.get("nickname") or item.get("author") or user_obj.get("nickname")

        author_data = {
            "platform": "douyin",
            "platform_uid_hash": hashlib.sha256(f"douyin:{raw_user_id}".encode()).hexdigest(),
            "nickname": str(nickname).strip() if nickname else None,
            "is_verified": False,
        }

        post_original_id = str(
            item.get("note_id") or item.get("aweme_id") or item.get("video_id") or item.get("post_id") or ""
        ).strip()
        if not post_original_id:
            raise ValueError("缺少 note_id/aweme_id/video_id/post_id 字段")

        content = str(item.get("content") or item.get("text") or "").strip()
        if not content:
            raise ValueError("缺少评论 content 字段")

        comment_data = {
            "content": content,
            "publish_time": _parse_timestamp(item.get("create_time") or item.get("create_timestamp")),
            "likes": _safe_int(item.get("liked_count") or item.get("digg_count") or item.get("like_count") or 0),
            "platform": "douyin",
            "original_id": str(item.get("comment_id") or item.get("cid") or item.get("id") or "").strip() or None,
        }
        return comment_data, author_data, post_original_id

