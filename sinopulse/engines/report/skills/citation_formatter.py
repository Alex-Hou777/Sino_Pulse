"""Citation Formatter — 社交媒体证据的学术引用格式化。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import select

from sinopulse.models.author import Author
from sinopulse.models.database import get_session
from sinopulse.models.post import Post

APA_SOCIAL_MEDIA = (
    "{author} [{platform}]. ({year}, {month_day}). "
    "{content_excerpt} [Social media post]."
)
GBT_SOCIAL_MEDIA = (
    "{author}. {content_excerpt}[EB/OL]. {platform}, {date}."
)


@dataclass(slots=True)
class CitationEntry:
    """单条格式化后的引用。"""

    record_id: int
    style: str
    platform: str
    author: str
    text: str
    source_url: str | None = None


def normalize_citation_style(style: str | None) -> str:
    raw = str(style or "").strip().lower()
    if raw in {"apa", "apa7", "apa_7th", "apa-7"}:
        return "apa7"
    if raw in {"gbt", "gb/t", "gbt7714", "gb/t 7714", "gb_t_7714"}:
        return "gbt7714"
    return "apa7"


def format_social_media_citation(
    *,
    style: str,
    author: str,
    platform: str,
    publish_time: datetime | None,
    content_excerpt: str,
) -> str:
    """按样式格式化一条社交媒体引用。"""
    normalized_style = normalize_citation_style(style)
    author_name = str(author or "匿名用户").strip() or "匿名用户"
    platform_name = str(platform or "social_media").strip() or "social_media"
    excerpt = _excerpt(content_excerpt)

    dt = publish_time if isinstance(publish_time, datetime) else None
    year = f"{dt.year}" if dt is not None else "n.d."
    month_day = dt.strftime("%m %d") if dt is not None else "n.d."
    date_text = dt.strftime("%Y-%m-%d") if dt is not None else "n.d."

    if normalized_style == "gbt7714":
        return GBT_SOCIAL_MEDIA.format(
            author=author_name,
            content_excerpt=excerpt,
            platform=platform_name,
            date=date_text,
        )

    return APA_SOCIAL_MEDIA.format(
        author=author_name,
        platform=platform_name,
        year=year,
        month_day=month_day,
        content_excerpt=excerpt,
    )


def build_citation_entries(
    *,
    event_id: int,
    record_ids: list[int],
    style: str = "apa7",
) -> list[CitationEntry]:
    """基于 Post/Author 元数据构建引用条目。"""
    ordered_record_ids = _unique_ints(record_ids)
    if not ordered_record_ids:
        return []

    with get_session() as session:
        stmt = (
            select(
                Post.id,
                Post.platform,
                Post.content,
                Post.publish_time,
                Post.url,
                Author.nickname,
            )
            .outerjoin(Author, Author.id == Post.author_id)
            .where(Post.event_id == event_id, Post.id.in_(ordered_record_ids))
            .order_by(Post.id.asc())
        )
        rows = session.execute(stmt).all()

    normalized_style = normalize_citation_style(style)
    entries: list[CitationEntry] = []
    for row in rows:
        record_id = int(row[0])
        platform = str(row[1] or "")
        content = str(row[2] or "")
        publish_time = row[3] if isinstance(row[3], datetime) else None
        source_url = str(row[4] or "").strip() or None
        author = str(row[5] or "匿名用户")
        text = format_social_media_citation(
            style=normalized_style,
            author=author,
            platform=platform,
            publish_time=publish_time,
            content_excerpt=content,
        )
        entries.append(
            CitationEntry(
                record_id=record_id,
                style=normalized_style,
                platform=platform,
                author=author,
                text=text,
                source_url=source_url,
            )
        )
    return entries


def render_citations_markdown(
    entries: list[CitationEntry],
    *,
    include_record_id: bool = False,
) -> str:
    """将引用条目渲染为 Markdown 列表。"""
    if not entries:
        return "（无可用引用）"
    lines: list[str] = []
    for idx, entry in enumerate(entries, start=1):
        body = entry.text
        if entry.source_url:
            body = f"{body} {entry.source_url}"
        if include_record_id:
            body = f"{body} [record_id={entry.record_id}]"
        lines.append(f"{idx}. {body}")
    return "\n".join(lines)


def render_citations_plain(entries: list[CitationEntry]) -> list[str]:
    """仅返回引用正文，用于 HTML 模板。"""
    lines: list[str] = []
    for entry in entries:
        text = entry.text
        if entry.source_url:
            text = f"{text} {entry.source_url}"
        lines.append(text)
    return lines


def _unique_ints(values: list[Any]) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for value in values:
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if number in seen:
            continue
        seen.add(number)
        out.append(number)
    return out


def _excerpt(text: str, max_len: int = 70) -> str:
    raw = " ".join(str(text or "").split())
    if not raw:
        return "（内容缺失）"
    if len(raw) <= max_len:
        return raw
    return raw[: max_len - 1].rstrip() + "…"


__all__ = [
    "APA_SOCIAL_MEDIA",
    "GBT_SOCIAL_MEDIA",
    "CitationEntry",
    "normalize_citation_style",
    "format_social_media_citation",
    "build_citation_entries",
    "render_citations_markdown",
    "render_citations_plain",
]
