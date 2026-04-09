"""Markdown 报告渲染器。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from sinopulse.utils.logger import logger


@dataclass
class ReportResult:
    """报告生成结果。"""

    title: str
    event_id: int
    markdown: str
    file_path: Path | None
    word_count: int
    section_count: int
    html_path: Path | None = None
    pdf_path: Path | None = None


def render(
    title: str,
    event_id: int,
    abstract: str,
    sections: list[dict],
    metadata: dict | None = None,
    output_dir: str | Path | None = None,
) -> ReportResult:
    """渲染完整 Markdown 报告。"""
    logger.info(
        "MarkdownRenderer.render 开始: event_id={}, sections={}, write_file={}",
        event_id,
        len(sections),
        output_dir is not None,
    )

    now = datetime.now()
    date_str = now.strftime("%Y%m%d")
    datetime_str = now.strftime("%Y-%m-%d %H:%M:%S")
    metadata = metadata or {}
    prompt_version = str(metadata.get("prompt_version", "-"))

    ordered_sections = [
        section for section in sections if isinstance(section, dict)
    ]
    ordered_sections.sort(key=_section_order)

    lines: list[str] = [
        f"# {title}",
        "",
        f"> 生成时间：{datetime_str} | 事件ID：{event_id} | Prompt版本：{prompt_version}",
        "",
        "## 摘要",
        _safe_text(abstract),
        "",
        "---",
        "",
    ]

    for idx, section in enumerate(ordered_sections):
        section_title = str(section.get("title", "")).strip() or f"章节 {idx + 1}"
        section_markdown = _safe_text(section.get("markdown", ""))
        section_markdown = _strip_leading_heading(section_markdown, section_title)

        lines.extend(
            [
                f"## {section_title}",
                section_markdown,
                "",
                "---",
                "",
            ]
        )

    lines.extend(
        [
            "## 附录：技术说明",
            _render_metadata(metadata),
            "",
        ]
    )

    markdown = "\n".join(lines).strip() + "\n"
    word_count = _count_words(markdown)
    file_path: Path | None = None

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        file_path = out_dir / f"report_{event_id}_{date_str}.md"
        file_path.write_text(markdown, encoding="utf-8")
        logger.info(
            "MarkdownRenderer.render 写入完成: path={}, words={}, sections={}",
            str(file_path),
            word_count,
            len(ordered_sections),
        )
    else:
        logger.info(
            "MarkdownRenderer.render 完成(未写文件): words={}, sections={}",
            word_count,
            len(ordered_sections),
        )

    return ReportResult(
        title=title,
        event_id=event_id,
        markdown=markdown,
        file_path=file_path,
        word_count=word_count,
        section_count=len(ordered_sections),
    )


def _render_metadata(metadata: dict[str, Any]) -> str:
    """将 metadata 渲染为 Markdown 列表。"""
    if not metadata:
        return "- 无"

    lines: list[str] = []
    for key in sorted(metadata.keys()):
        value = metadata[key]
        if isinstance(value, (dict, list)):
            value_text = json.dumps(value, ensure_ascii=False)
        else:
            value_text = str(value)
        lines.append(f"- {key}: {value_text}")
    return "\n".join(lines)


def _safe_text(value: Any) -> str:
    text = str(value or "").strip()
    return text if text else "（无内容）"


def _strip_leading_heading(markdown: str, title: str) -> str:
    """若章节正文首行已是同名标题，则去重。"""
    lines = markdown.splitlines()
    if not lines:
        return markdown

    first = lines[0].strip()
    pattern = rf"^##\s+{re.escape(title)}\s*$"
    if re.match(pattern, first):
        return "\n".join(lines[1:]).strip() or "（无内容）"
    return markdown


def _section_order(section: dict[str, Any]) -> int:
    try:
        return int(section.get("order", 0))
    except (TypeError, ValueError):
        return 0


def _count_words(markdown: str) -> int:
    return len(re.sub(r"\s+", "", markdown))


__all__ = [
    "ReportResult",
    "render",
]
