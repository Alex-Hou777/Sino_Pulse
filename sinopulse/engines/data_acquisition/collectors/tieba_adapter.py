"""百度贴吧（Tieba）采集适配器。

继承 MediaCrawlerAdapter，覆盖 JSONL 解析逻辑以适配贴吧字段格式。
帖子正文优先使用 title + content 拼接，保留楼层互动指标。
"""

from __future__ import annotations

import hashlib

from sinopulse.engines.data_acquisition.collectors.mediacrawler_adapter import (
    MediaCrawlerAdapter,
    _parse_timestamp,
    _safe_int,
)


class TiebaAdapter(MediaCrawlerAdapter):
    """贴吧采集适配器。"""

    platform: str = "tieba"

    def _parse_item(self, item: dict) -> tuple[dict, dict]:
        """解析贴吧 JSONL 条目，返回 (post_data, author_data)。"""
        return self._parse_tieba_item(item)

    def _parse_comment_item(self, item: dict) -> tuple[dict, dict, str]:
        """解析贴吧评论 JSONL 条目。"""
        return self._parse_tieba_comment_item(item)

    def _parse_tieba_item(self, item: dict) -> tuple[dict, dict]:
        """解析单条贴吧 JSONL。"""
        raw_user_id = str(item.get("user_id") or item.get("uid") or item.get("author_id") or "")
        author_data = {
            "platform": "tieba",
            "platform_uid_hash": hashlib.sha256(f"tieba:{raw_user_id}".encode()).hexdigest(),
            "nickname": item.get("nickname") or item.get("author_name") or item.get("user_name"),
            "is_verified": bool(item.get("is_verified", False)),
        }

        title = str(item.get("title") or "").strip()
        content_field = str(item.get("content") or item.get("text") or "").strip()
        if title and content_field:
            content = f"{title}\n{content_field}".strip()
        else:
            content = content_field or title

        post_data = {
            "platform": "tieba",
            "original_id": str(item.get("note_id") or item.get("tid") or item.get("id") or ""),
            "content": content,
            "publish_time": _parse_timestamp(item.get("create_time")),
            "url": item.get("note_url") or item.get("post_url") or item.get("url"),
            "likes": _safe_int(item.get("liked_count") or item.get("up_num") or item.get("like_num") or 0),
            "comments_count": _safe_int(item.get("comments_count") or item.get("reply_count") or 0),
            "reposts": 0,
            "views": _safe_int(item.get("view_count") or item.get("read_num") or 0),
            "source_type": "crawled",
            "source_keyword": item.get("source_keyword"),
            "crawl_batch_id": self.batch_id,
            "raw_json": self._sanitize_raw_json(item),
        }
        return post_data, author_data

    def _parse_tieba_comment_item(self, item: dict) -> tuple[dict, dict, str]:
        """解析贴吧评论 JSONL 条目。"""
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
        nickname = item.get("nickname") or item.get("author_name") or user_obj.get("nickname")

        author_data = {
            "platform": "tieba",
            "platform_uid_hash": hashlib.sha256(f"tieba:{raw_user_id}".encode()).hexdigest(),
            "nickname": str(nickname).strip() if nickname else None,
            "is_verified": False,
        }

        post_original_id = str(item.get("note_id") or item.get("tid") or item.get("post_id") or "").strip()
        if not post_original_id:
            raise ValueError("缺少 note_id/tid/post_id 字段")

        content = str(item.get("content") or item.get("text") or "").strip()
        if not content:
            raise ValueError("缺少评论 content 字段")

        comment_data = {
            "content": content,
            "publish_time": _parse_timestamp(item.get("create_time") or item.get("create_timestamp")),
            "likes": _safe_int(item.get("liked_count") or item.get("up_num") or item.get("like_num") or 0),
            "platform": "tieba",
            "original_id": str(item.get("comment_id") or item.get("pid") or item.get("id") or "").strip() or None,
        }
        return comment_data, author_data, post_original_id

