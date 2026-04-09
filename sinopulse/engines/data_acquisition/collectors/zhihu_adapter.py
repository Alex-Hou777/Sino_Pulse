"""知乎（Zhihu）采集适配器。

继承 MediaCrawlerAdapter，覆盖 JSONL 解析逻辑以适配知乎字段格式。
回答内容 = question_title + content 拼接；文章/想法 = content 字段。
voteup_count 映射到 likes。
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from sinopulse.engines.data_acquisition.collectors.mediacrawler_adapter import (
    MediaCrawlerAdapter,
    _parse_timestamp,
    _safe_int,
)


class ZhihuAdapter(MediaCrawlerAdapter):
    """知乎采集适配器。"""

    platform: str = "zhihu"

    def _parse_item(self, item: dict) -> tuple[dict, dict]:
        """解析知乎 JSONL 条目，返回 (post_data, author_data)。"""
        return self._parse_zhihu_item(item)

    def _parse_comment_item(self, item: dict) -> tuple[dict, dict, str]:
        """解析知乎评论 JSONL 条目。"""
        return self._parse_zhihu_comment_item(item)

    def _parse_zhihu_item(self, item: dict) -> tuple[dict, dict]:
        """解析单条知乎 JSONL，返回 (post_data, author_data)。

        知乎内容类型：
        - 回答：content 由 question_title + content 拼接
        - 文章/想法：直接使用 content 字段
        """
        # ── Author 数据（脱敏）──
        raw_user_id = str(item.get("user_id") or item.get("uid") or "")
        author_data = {
            "platform": "zhihu",
            "platform_uid_hash": hashlib.sha256(
                f"zhihu:{raw_user_id}".encode()
            ).hexdigest(),
            "nickname": item.get("nickname") or item.get("user_name"),
            "is_verified": bool(item.get("is_verified", False)),
        }

        # ── 内容拼接 ──
        question_title = str(item.get("title") or item.get("question_title") or "").strip()
        content_field = str(item.get("content") or "").strip()

        # 回答类型：question_title + content
        if question_title and content_field:
            content = f"【{question_title}】\n{content_field}"
        else:
            content = content_field or question_title

        # ── Post 数据 ──
        post_data = {
            "platform": "zhihu",
            "original_id": str(item.get("note_id") or item.get("id") or ""),
            "content": content,
            "publish_time": _parse_timestamp(item.get("create_time")),
            "url": item.get("note_url") or item.get("url"),
            "likes": max(
                _safe_int(item.get("liked_count") or 0),
                _safe_int(item.get("voteup_count") or 0),
            ),
            "comments_count": _safe_int(item.get("comments_count") or item.get("comment_count") or 0),
            "reposts": 0,  # 知乎无转发概念
            "views": _safe_int(item.get("view_count") or 0),
            "source_type": "crawled",
            "source_keyword": item.get("source_keyword"),
            "crawl_batch_id": self.batch_id,
            "raw_json": self._sanitize_raw_json(item),
        }

        return post_data, author_data

    def _parse_zhihu_comment_item(self, item: dict) -> tuple[dict, dict, str]:
        """解析知乎评论 JSONL 条目。"""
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
            "platform": "zhihu",
            "platform_uid_hash": hashlib.sha256(f"zhihu:{raw_user_id}".encode()).hexdigest(),
            "nickname": str(nickname).strip() if nickname else None,
            "is_verified": False,
        }

        post_original_id = str(
            item.get("note_id") or item.get("post_id") or item.get("answer_id") or ""
        ).strip()
        if not post_original_id:
            raise ValueError("缺少 note_id/post_id/answer_id 字段")

        content = str(item.get("content") or item.get("text") or "").strip()
        if not content:
            raise ValueError("缺少评论 content 字段")

        comment_data = {
            "content": content,
            "publish_time": _parse_timestamp(
                item.get("create_time") or item.get("create_timestamp")
            ),
            "likes": max(
                _safe_int(item.get("liked_count") or 0),
                _safe_int(item.get("voteup_count") or 0),
            ),
            "platform": "zhihu",
            "original_id": str(
                item.get("comment_id") or item.get("id") or ""
            ).strip() or None,
        }
        return comment_data, author_data, post_original_id
