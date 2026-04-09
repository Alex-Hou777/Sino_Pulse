"""摘要卡分块策略 — 按 ## 标题切分，超长段落二次分割。"""

from __future__ import annotations

import re


# 匹配卡片首行的作者年份格式：# Author (Year) — title
_AUTHOR_YEAR_RE = re.compile(r"^#\s+(.+?)\s*\((\d{4})\)")


def _extract_author_year(content: str) -> tuple[str, str]:
    """从卡片第一行 `# Author (Year) — title` 中提取作者和年份。"""
    for line in content.splitlines():
        line = line.strip()
        if line.startswith("# "):
            m = _AUTHOR_YEAR_RE.match(line)
            if m:
                return m.group(1).strip(), m.group(2)
            break
    return "Unknown", "n.d."


def _split_by_paragraphs(text: str, max_chunk_size: int) -> list[str]:
    """按双换行拆分超长段落，保证每块不超过 max_chunk_size。

    如果某个单独段落仍然超长，保留原样（不做硬截断，避免破坏语义）。
    """
    paragraphs = re.split(r"\n{2,}", text)
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        # 当前块为空，直接放入
        if not current:
            current = para
        # 合并后不超限，继续累积
        elif len(current) + len(para) + 2 <= max_chunk_size:
            current = current + "\n\n" + para
        else:
            # 当前块已满，保存并开启新块
            chunks.append(current)
            current = para

    if current:
        chunks.append(current)

    return chunks if chunks else [text]


def split_card_by_sections(
    content: str,
    max_chunk_size: int = 600,
) -> list[dict]:
    """将一张 Markdown 摘要卡按 `## ` 标题切分为多个文本块。

    参数:
        content: 完整的 Markdown 卡片文本
        max_chunk_size: 单块最大字符数，超过则按段落二次拆分

    返回:
        按 chunk_index 排序的 chunk 列表，每项包含:
        - text: 带上下文前缀的块文本
        - section: ## 标题名称
        - chunk_index: 从 0 开始的全局序号
    """
    author, year = _extract_author_year(content)

    # 按 ## 标题切分（保留标题行用于识别 section 名）
    sections: list[tuple[str, str]] = []  # (section_name, body_text)
    current_section: str | None = None
    current_lines: list[str] = []

    for line in content.splitlines():
        if line.startswith("## "):
            # 保存上一个 section
            if current_section is not None:
                sections.append((current_section, "\n".join(current_lines).strip()))
            current_section = line[3:].strip()
            current_lines = []
        elif current_section is not None:
            current_lines.append(line)

    # 保存最后一个 section
    if current_section is not None:
        sections.append((current_section, "\n".join(current_lines).strip()))

    # 构建 chunk 列表，跳过元数据 section
    chunks: list[dict] = []
    idx = 0

    for section_name, body in sections:
        # 跳过元数据段
        if section_name == "元数据":
            continue

        # 跳过空 body
        if not body.strip():
            continue

        # 判断是否需要二次拆分
        if len(body) <= max_chunk_size:
            sub_texts = [body]
        else:
            sub_texts = _split_by_paragraphs(body, max_chunk_size)

        for sub in sub_texts:
            prefix = f"[{author} {year} | Section: {section_name}] "
            chunks.append({
                "text": prefix + sub,
                "section": section_name,
                "chunk_index": idx,
            })
            idx += 1

    return chunks
