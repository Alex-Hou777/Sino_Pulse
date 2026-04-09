"""B站（Bilibili）采集适配器。

继承 MediaCrawlerAdapter，覆盖 JSONL 解析逻辑以适配 B站字段格式。
视频内容 = title + desc 拼接；专栏文章 = content 字段。
弹幕不计入文本分析，仅保留 danmaku_count 作为互动指标。
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from sinopulse.engines.data_acquisition.collectors.mediacrawler_adapter import (
    MediaCrawlerAdapter,
    _parse_timestamp,
    _safe_int,
)


class BilibiliAdapter(MediaCrawlerAdapter):
    """B站采集适配器。"""

    platform: str = "bilibili"

    def _parse_item(self, item: dict) -> tuple[dict, dict]:
        """解析 B站 JSONL 条目，返回 (post_data, author_data)。"""
        return self._parse_bilibili_item(item)

    def _parse_comment_item(self, item: dict) -> tuple[dict, dict, str]:
        """解析 B站评论 JSONL 条目。"""
        return self._parse_bilibili_comment_item(item)

    def _parse_bilibili_item(self, item: dict) -> tuple[dict, dict]:
        """解析单条 B站 JSONL，返回 (post_data, author_data)。

        B站内容类型：
        - 视频：content 由 title + desc 拼接（desc 可能为空）
        - 专栏：直接使用 content 字段
        """
        # ── Author 数据（脱敏）──
        raw_user_id = str(item.get("user_id") or item.get("uid") or "")
        author_data = {
            "platform": "bilibili",
            "platform_uid_hash": hashlib.sha256(
                f"bilibili:{raw_user_id}".encode()
            ).hexdigest(),
            "nickname": item.get("nickname") or item.get("user_name"),
            "is_verified": bool(item.get("is_verified", False)),
        }

        # ── 内容拼接 ──
        title = str(item.get("title") or "").strip()
        desc = str(item.get("desc") or item.get("description") or "").strip()
        content_field = str(item.get("content") or "").strip()

        # 优先使用 content（专栏），否则 title + desc（视频）
        if content_field and len(content_field) > len(title):
            content = content_field
        elif title:
            content = f"{title}\n{desc}".strip() if desc else title
        else:
            content = content_field or desc

        # ── Post 数据 ──
        post_data = {
            "platform": "bilibili",
            "original_id": str(item.get("note_id") or item.get("bvid") or item.get("id") or ""),
            "content": content,
            "publish_time": _parse_timestamp(item.get("create_time")),
            "url": item.get("note_url") or item.get("url"),
            "likes": _safe_int(item.get("liked_count") or item.get("like_count") or 0),
            "comments_count": _safe_int(item.get("comments_count") or item.get("comment_count") or 0),
            "reposts": _safe_int(item.get("shared_count") or item.get("share_count") or 0),
            "views": _safe_int(item.get("view_count") or item.get("play_count") or 0),
            "source_type": "crawled",
            "source_keyword": item.get("source_keyword"),
            "crawl_batch_id": self.batch_id,
            "raw_json": self._sanitize_raw_json(item),
        }

        return post_data, author_data

    def _parse_bilibili_comment_item(self, item: dict) -> tuple[dict, dict, str]:
        """解析 B站评论 JSONL 条目。"""
        user_obj = item.get("user") if isinstance(item.get("user"), dict) else {}
        raw_user_id = str(
            item.get("user_id")
            or item.get("uid")
            or user_obj.get("user_id")
            or user_obj.get("uid")
            or item.get("comment_id")
            or ""
        )
        nickname = item.get("nickname") or user_obj.get("nickname")

        author_data = {
            "platform": "bilibili",
            "platform_uid_hash": hashlib.sha256(f"bilibili:{raw_user_id}".encode()).hexdigest(),
            "nickname": str(nickname).strip() if nickname else None,
            "is_verified": False,
        }

        post_original_id = str(
            item.get("note_id") or item.get("bvid") or item.get("post_id") or ""
        ).strip()
        if not post_original_id:
            raise ValueError("缺少 note_id/bvid 字段")

        content = str(item.get("content") or item.get("text") or "").strip()
        if not content:
            raise ValueError("缺少评论 content 字段")

        comment_data = {
            "content": content,
            "publish_time": _parse_timestamp(
                item.get("create_time") or item.get("create_timestamp")
            ),
            "likes": _safe_int(item.get("liked_count") or item.get("like_count") or 0),
            "platform": "bilibili",
            "original_id": str(
                item.get("comment_id") or item.get("rpid") or item.get("id") or ""
            ).strip() or None,
        }
        return comment_data, author_data, post_original_id
