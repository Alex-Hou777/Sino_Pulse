"""HTML 报告渲染器。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader

from sinopulse.utils.logger import logger


@dataclass(slots=True)
class HtmlReportResult:
    """HTML 渲染结果。"""

    html: str
    file_path: Path | None


def render_html(
    title: str,
    event_id: int,
    abstract: str,
    sections: list[dict[str, Any]],
    metadata: dict[str, Any] | None = None,
    output_dir: str | Path | None = None,
    plotly_payload: dict[str, Any] | None = None,
    citation_entries: list[str] | None = None,
) -> HtmlReportResult:
    """渲染 HTML 报告。"""
    metadata = metadata or {}
    ordered_sections = [section for section in sections if isinstance(section, dict)]
    ordered_sections.sort(key=_section_order)

    section_payload: list[dict[str, Any]] = []
    toc_items: list[dict[str, str]] = []
    for idx, section in enumerate(ordered_sections, start=1):
        sec_title = str(section.get("title", "")).strip() or f"章节 {idx}"
        sec_anchor = _slugify(sec_title, idx)
        sec_markdown = str(section.get("markdown", "") or "")
        sec_html = _markdown_to_html(sec_markdown)
        section_payload.append(
            {
                "title": sec_title,
                "anchor": sec_anchor,
                "html": sec_html,
            }
        )
        toc_items.append({"title": sec_title, "anchor": sec_anchor})

    context = {
        "title": title,
        "event_id": event_id,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "abstract_html": _markdown_to_html(str(abstract or "")),
        "sections": section_payload,
        "toc_items": toc_items,
        "metadata_items": _metadata_items(metadata),
        "plotly_payload_json": json.dumps(plotly_payload or {}, ensure_ascii=False),
        "has_plotly": bool(plotly_payload),
        "citations": list(citation_entries or []),
    }

    template = _load_template()
    html = template.render(**context)
    file_path: Path | None = None
    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        date_str = datetime.now().strftime("%Y%m%d")
        file_path = out_dir / f"report_{event_id}_{date_str}.html"
        file_path.write_text(html, encoding="utf-8")
        logger.info("HtmlRenderer 写入完成: path={}", str(file_path))

    return HtmlReportResult(html=html, file_path=file_path)


def _load_template():
    template_dir = Path(__file__).resolve().parents[1] / "templates"
    env = Environment(
        loader=FileSystemLoader(str(template_dir)),
        autoescape=True,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return env.get_template("report_academic.html.j2")


def _section_order(section: dict[str, Any]) -> int:
    try:
        return int(section.get("order", 0))
    except (TypeError, ValueError):
        return 0


def _slugify(text: str, index: int) -> str:
    normalized = re.sub(r"[^\w\u4e00-\u9fff]+", "-", str(text).strip().lower()).strip("-")
    if not normalized:
        normalized = f"section-{index}"
    return normalized


def _metadata_items(metadata: dict[str, Any]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for key in sorted(metadata.keys()):
        value = metadata[key]
        if isinstance(value, (dict, list)):
            value_text = json.dumps(value, ensure_ascii=False)
        else:
            value_text = str(value)
        rows.append({"key": str(key), "value": value_text})
    return rows


def _markdown_to_html(markdown_text: str) -> str:
    """将常见 Markdown 子集转换为 HTML。"""
    lines = str(markdown_text or "").splitlines()
    out: list[str] = []
    in_ul = False
    in_ol = False
    in_code = False

    def close_lists() -> None:
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    for raw in lines:
        line = raw.rstrip("\n")
        stripped = line.strip()

        if stripped.startswith("```"):
            close_lists()
            if not in_code:
                in_code = True
                out.append("<pre><code>")
            else:
                in_code = False
                out.append("</code></pre>")
            continue

        if in_code:
            out.append(escape(line))
            continue

        if not stripped:
            close_lists()
            continue

        if stripped.startswith("### "):
            close_lists()
            out.append(f"<h3>{_inline_md(stripped[4:])}</h3>")
            continue
        if stripped.startswith("## "):
            close_lists()
            out.append(f"<h2>{_inline_md(stripped[3:])}</h2>")
            continue
        if stripped.startswith("# "):
            close_lists()
            out.append(f"<h1>{_inline_md(stripped[2:])}</h1>")
            continue
        if stripped.startswith(">"):
            close_lists()
            out.append(f"<blockquote>{_inline_md(stripped.lstrip('> ').strip())}</blockquote>")
            continue

        ordered_match = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if ordered_match:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            out.append(f"<li>{_inline_md(ordered_match.group(2))}</li>")
            continue

        if stripped.startswith("- "):
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{_inline_md(stripped[2:])}</li>")
            continue

        close_lists()
        out.append(f"<p>{_inline_md(stripped)}</p>")

    close_lists()
    if in_code:
        out.append("</code></pre>")
    return "\n".join(out)


def _inline_md(text: str) -> str:
    escaped = escape(str(text or ""))
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", escaped)
    escaped = re.sub(
        r"\[([^\]]+)\]\((https?://[^\s)]+)\)",
        r'<a href="\2" target="_blank" rel="noopener">\1</a>',
        escaped,
    )
    return escaped


__all__ = ["HtmlReportResult", "render_html"]
