"""索引构建 — 解析摘要卡元数据，分块后写入 ChromaDB。"""

from __future__ import annotations

import re
from pathlib import Path

try:
    import chromadb
except ImportError:
    chromadb = None  # type: ignore[assignment]

from loguru import logger

from .chunkers import split_card_by_sections
from .embedder import get_embedding_function


# 匹配元数据行：`- **key**: value`
_META_LINE_RE = re.compile(r"^-\s+\*\*(.+?)\*\*\s*[:：]\s*(.+)$")

# 元数据字段名映射（中文 key → 英文 key）
_META_KEY_MAP = {
    "作者": "author",
    "author": "author",
    "年份": "year",
    "year": "year",
    "标题": "title",
    "title": "title",
    "期刊": "journal",
    "journal": "journal",
    "doi": "doi",
    "DOI": "doi",
    "学科": "discipline",
    "discipline": "discipline",
    "标签": "tags",
    "tags": "tags",
}


def parse_card_metadata(content: str) -> dict:
    """解析摘要卡中 `## 元数据` 段的结构化字段。

    在 `## 元数据` 与下一个 `## ` 标题之间，查找 `- **key**: value` 格式的行，
    提取 author、year、title、journal、doi、discipline、tags。

    参数:
        content: 完整的 Markdown 卡片文本

    返回:
        包含解析出的字段的字典，缺失字段不包含在内
    """
    # 定位 ## 元数据 段落
    in_meta = False
    meta_lines: list[str] = []

    for line in content.splitlines():
        if line.strip().startswith("## 元数据"):
            in_meta = True
            continue
        if in_meta:
            # 遇到下一个 ## 标题则结束
            if line.startswith("## "):
                break
            meta_lines.append(line)

    metadata: dict = {}
    for line in meta_lines:
        m = _META_LINE_RE.match(line.strip())
        if not m:
            continue
        raw_key = m.group(1).strip()
        value = m.group(2).strip()
        eng_key = _META_KEY_MAP.get(raw_key)
        if eng_key:
            metadata[eng_key] = value

    return metadata


def index_theory_card(
    card_path: Path,
    collection: chromadb.Collection,
) -> int:
    """将一张摘要卡分块后写入 ChromaDB collection。

    步骤:
        1. 读取卡片文本
        2. 解析元数据（作为 ChromaDB metadata 存储）
        3. 按 ## 标题分块
        4. 删除已有同名前缀文档（支持重建索引）
        5. 批量写入 collection

    参数:
        card_path: 卡片 .md 文件路径
        collection: 目标 ChromaDB Collection

    返回:
        本次写入的 chunk 数量
    """
    content = card_path.read_text(encoding="utf-8")
    stem = card_path.stem

    # 解析元数据
    metadata = parse_card_metadata(content)

    # 分块
    chunks = split_card_by_sections(content)
    if not chunks:
        logger.warning("卡片无有效分块: {}", card_path)
        return 0

    # 删除已有同名文档（支持重新索引）
    existing = collection.get(where={"source_card": stem})
    if existing["ids"]:
        logger.debug("删除旧索引 {} 条: {}", len(existing["ids"]), stem)
        collection.delete(ids=existing["ids"])

    # 构造批量写入数据
    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []

    for chunk in chunks:
        chunk_id = f"{stem}_chunk_{chunk['chunk_index']}"
        # 合并卡片级元数据与块级元数据
        chunk_meta = {
            "source_card": stem,
            "section": chunk["section"],
            "chunk_index": chunk["chunk_index"],
        }
        chunk_meta.update(metadata)
        ids.append(chunk_id)
        documents.append(chunk["text"])
        metadatas.append(chunk_meta)

    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    logger.info("索引卡片 {} — {} 块", stem, len(chunks))
    return len(chunks)


def build_theory_index(
    cards_dir: Path,
    chroma_path: Path,
    embedding_fn=None,
) -> dict:
    """遍历目录下所有 .md 摘要卡，构建 ChromaDB 索引。

    参数:
        cards_dir: 摘要卡所在目录（递归扫描 .md 文件）
        chroma_path: ChromaDB 持久化存储路径
        embedding_fn: 可选的 EmbeddingFunction；为 None 时不传给 collection
                      （ChromaDB 将使用默认嵌入）

    返回:
        统计字典:
        - total_cards: 成功索引的卡片数
        - total_chunks: 写入的总 chunk 数
        - errors: 出错的文件路径及原因列表
    """
    client = chromadb.PersistentClient(path=str(chroma_path))

    # 创建 / 获取 collection
    collection_kwargs: dict = {"name": "theory_literature"}
    if embedding_fn is not None:
        collection_kwargs["embedding_function"] = embedding_fn
    theory_col = client.get_or_create_collection(**collection_kwargs)

    # method_documentation collection（预留，当前仅创建）
    method_kwargs: dict = {"name": "method_documentation"}
    if embedding_fn is not None:
        method_kwargs["embedding_function"] = embedding_fn
    client.get_or_create_collection(**method_kwargs)

    # 扫描所有 .md 文件
    md_files = sorted(cards_dir.rglob("*.md"))
    logger.info("发现 {} 张摘要卡: {}", len(md_files), cards_dir)

    total_cards = 0
    total_chunks = 0
    errors: list[str] = []

    for md_path in md_files:
        try:
            n = index_theory_card(md_path, theory_col)
            total_cards += 1
            total_chunks += n
        except Exception as exc:
            msg = f"{md_path}: {exc}"
            logger.error("索引失败 — {}", msg)
            errors.append(msg)

    logger.info(
        "索引完成 — 卡片 {}, 分块 {}, 错误 {}",
        total_cards, total_chunks, len(errors),
    )
    return {
        "total_cards": total_cards,
        "total_chunks": total_chunks,
        "errors": errors,
    }
