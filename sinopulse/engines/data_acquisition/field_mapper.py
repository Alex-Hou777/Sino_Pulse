"""CSV 字段映射工具。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sinopulse.models.post import Post

# 目标字段到候选列名的映射（按优先级排序，覆盖微博/B站/知乎）
_FIELD_ALIASES: dict[str, list[str]] = {
    "platform": ["platform", "平台"],
    "original_id": [
        "original_id", "post_id", "id", "微博id", "帖子id",
        "note_id", "bvid", "answer_id",  # B站/知乎
    ],
    "content": [
        "content", "text", "正文", "内容",
        "desc", "description",  # B站视频描述
    ],
    "publish_time": ["publish_time", "created_at", "time", "发布时间", "时间", "create_time"],
    "url": ["url", "link", "链接", "note_url"],
    "likes": [
        "likes", "like_count", "点赞", "点赞数",
        "liked_count", "voteup_count",  # 知乎赞同
    ],
    "comments_count": ["comments_count", "comment_count", "评论", "评论数"],
    "reposts": ["reposts", "repost_count", "转发", "转发数", "shared_count", "share_count"],
    "views": [
        "views", "view_count", "阅读", "阅读数", "浏览", "浏览数",
        "play_count",  # B站播放量
    ],
}



def auto_detect_fields(columns: list[str]) -> dict[str, str]:
    """根据 CSV 列名自动建议字段映射。"""
    normalized = {str(col).strip().lower(): col for col in columns}
    detected: dict[str, str] = {}

    for target_field, aliases in _FIELD_ALIASES.items():
        for alias in aliases:
            key = alias.strip().lower()
            if key in normalized:
                detected[target_field] = normalized[key]
                break

    return detected



def _get_value(row: dict[str, Any], source_field: str | None) -> Any:
    if not source_field:
        return None
    return row.get(source_field)



def _to_int(value: Any) -> int:
    if value in (None, ""):
        return 0
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    value_str = str(value).strip().replace(",", "")
    if value_str == "":
        return 0
    return int(float(value_str))



def _to_datetime(value: Any) -> datetime | None:
    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        return value

    value_str = str(value).strip()
    if value_str == "":
        return None

    # 兼容常见 ISO 格式与 `YYYY-MM-DD HH:MM:SS`
    if value_str.endswith("Z"):
        value_str = value_str.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(value_str)
    except ValueError:
        pass

    formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%d",
        "%Y/%m/%d",
    ]
    for fmt in formats:
        try:
            return datetime.strptime(value_str, fmt)
        except ValueError:
            continue
    return None



def apply_mapping(row: dict[str, Any], mapping: dict[str, str]) -> Post:
    """按 mapping 把一行原始数据转换为 Post 对象。"""
    platform = str(_get_value(row, mapping.get("platform")) or "weibo").strip()
    original_id_raw = _get_value(row, mapping.get("original_id"))
    content_raw = _get_value(row, mapping.get("content"))

    original_id = "" if original_id_raw is None else str(original_id_raw).strip()
    content = "" if content_raw is None else str(content_raw).strip()

    if not original_id:
        raise ValueError("missing required field: original_id")
    if not content:
        raise ValueError("missing required field: content")

    return Post(
        event_id=0,
        platform=platform,
        original_id=original_id,
        content=content,
        publish_time=_to_datetime(_get_value(row, mapping.get("publish_time"))),
        url=(
            None
            if _get_value(row, mapping.get("url")) in (None, "")
            else str(_get_value(row, mapping.get("url"))).strip()
        ),
        likes=_to_int(_get_value(row, mapping.get("likes"))),
        comments_count=_to_int(_get_value(row, mapping.get("comments_count"))),
        reposts=_to_int(_get_value(row, mapping.get("reposts"))),
        views=_to_int(_get_value(row, mapping.get("views"))),
        source_type="imported",
    )
