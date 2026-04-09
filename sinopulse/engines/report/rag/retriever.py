"""RAG 检索器 — 根据章节类型检索学术文献片段，格式化为 prompt 上下文。"""

from __future__ import annotations

from pathlib import Path

try:
    import chromadb
except ImportError:
    chromadb = None  # type: ignore[assignment]

from loguru import logger

# 章节类型 → 集合名称的映射
_SECTION_COLLECTION_MAP: dict[str, str] = {
    "discussion": "theory_literature",
    "frame_analysis": "theory_literature",
    "methodology": "method_documentation",
    "limitations": "method_documentation",
}


class ReportRAGRetriever:
    """根据报告章节类型，从 ChromaDB 检索相关学术文献片段。"""

    def __init__(
        self,
        chroma_path: Path | str,
        embedding_fn=None,
    ) -> None:
        self._chroma_path = Path(chroma_path)
        self._client = chromadb.PersistentClient(path=str(self._chroma_path))

        # 构建 get_or_create 的共用关键字参数
        col_kwargs: dict = {}
        if embedding_fn is not None:
            col_kwargs["embedding_function"] = embedding_fn

        self._theory_col = self._client.get_or_create_collection(
            name="theory_literature", **col_kwargs
        )
        self._method_col = self._client.get_or_create_collection(
            name="method_documentation", **col_kwargs
        )
        logger.info(
            "RAG 检索器已初始化 | chroma_path={} | theory={} 条 | method={} 条",
            self._chroma_path,
            self._theory_col.count(),
            self._method_col.count(),
        )

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------

    def retrieve_for_section(
        self,
        section_type: str,
        query: str,
        top_k: int = 5,
        filter_tags: list[str] | None = None,
    ) -> list[dict]:
        """根据章节类型在对应集合中检索最相关的文献片段。

        Args:
            section_type: 章节类型，如 "discussion", "methodology" 等。
            query: 检索用的自然语言查询。
            top_k: 返回结果数。
            filter_tags: 可选的标签过滤列表。

        Returns:
            包含 id / text / metadata / distance 的字典列表。
        """
        collection_name = _SECTION_COLLECTION_MAP.get(section_type)
        if collection_name is None:
            logger.debug("未知章节类型 '{}', 跳过 RAG 检索", section_type)
            return []

        collection = (
            self._theory_col
            if collection_name == "theory_literature"
            else self._method_col
        )

        # 构建 where 过滤条件
        where: dict | None = None
        if filter_tags:
            if len(filter_tags) == 1:
                where = {"tags": {"$contains": filter_tags[0]}}
            else:
                where = {
                    "$or": [
                        {"tags": {"$contains": tag}} for tag in filter_tags
                    ]
                }

        # 多检索一些结果再按 source_card 去重，确保来源多样性
        fetch_k = top_k * 3

        # 执行查询；空集合会抛异常，需优雅处理
        try:
            query_kwargs: dict = {
                "query_texts": [query],
                "n_results": fetch_k,
            }
            if where is not None:
                query_kwargs["where"] = where

            raw = collection.query(**query_kwargs)
        except Exception as exc:
            logger.warning(
                "RAG 检索失败 | collection={} | error={}", collection_name, exc
            )
            return []

        # 解析 chromadb 返回结构 —— 各字段均为二维列表
        ids = raw.get("ids", [[]])[0]
        documents = raw.get("documents", [[]])[0]
        metadatas = raw.get("metadatas", [[]])[0]
        distances = raw.get("distances", [[]])[0]

        # 按 source_card 去重：每张卡片只保留最相关的一个 chunk
        seen_cards: set[str] = set()
        results: list[dict] = []
        for doc_id, text, meta, dist in zip(ids, documents, metadatas, distances):
            card = (meta or {}).get("source_card", doc_id)
            if card in seen_cards:
                continue
            seen_cards.add(card)
            results.append(
                {
                    "id": doc_id,
                    "text": text,
                    "metadata": meta if meta is not None else {},
                    "distance": dist,
                }
            )
            if len(results) >= top_k:
                break

        logger.debug(
            "RAG 检索完成 | section={} | collection={} | 返回 {} 条",
            section_type,
            collection_name,
            len(results),
        )
        return results

    # ------------------------------------------------------------------
    # 格式化
    # ------------------------------------------------------------------

    def format_as_prompt_context(self, results: list[dict]) -> str:
        """将检索结果格式化为可直接嵌入 prompt 的参考文献片段。

        Returns:
            格式化后的字符串；无结果时返回空字符串。
        """
        if not results:
            return ""

        lines: list[str] = ["【参考文献片段】", ""]

        for idx, item in enumerate(results, start=1):
            meta = item.get("metadata", {})
            author = meta.get("author", "未知作者")
            year = meta.get("year", "n.d.")
            section = meta.get("section", "")

            header_parts = [f"{author} ({year}"]
            if section:
                header_parts.append(f" | Section: {section}")
            header = "".join(header_parts) + "):"

            text = item.get("text", "").strip()
            lines.append(f"[{idx}] {header}")
            lines.append(text)
            lines.append("")  # 段落间空行

        return "\n".join(lines).rstrip("\n")


# ------------------------------------------------------------------
# 工厂函数
# ------------------------------------------------------------------


def create_retriever(
    chroma_path: Path | str,
    model_name: str = "BAAI/bge-m3",
) -> ReportRAGRetriever | None:
    """工厂函数 — 在 chroma_path 有效且集合非空时创建检索器，否则返回 None（优雅降级）。

    Args:
        chroma_path: ChromaDB 持久化目录路径。
        model_name: 嵌入模型名称，传递给 embedder 模块。

    Returns:
        ReportRAGRetriever 实例，或在路径不存在 / 集合为空时返回 None。
    """
    if chromadb is None:
        logger.info("chromadb 未安装，跳过 RAG 检索器创建")
        return None

    path = Path(chroma_path)
    if not path.exists():
        logger.info("ChromaDB 路径不存在，跳过 RAG 检索器创建: {}", path)
        return None

    try:
        from .embedder import get_embedding_function

        embedding_fn = get_embedding_function(model_name)
    except Exception as exc:
        logger.warning("加载嵌入函数失败，跳过 RAG 检索器创建: {}", exc)
        return None

    try:
        retriever = ReportRAGRetriever(
            chroma_path=path,
            embedding_fn=embedding_fn,
        )
    except Exception as exc:
        logger.warning("创建 RAG 检索器失败: {}", exc)
        return None

    # 两个集合都为空 → 无可用数据，返回 None
    theory_count = retriever._theory_col.count()
    method_count = retriever._method_col.count()
    if theory_count == 0 and method_count == 0:
        logger.info("ChromaDB 集合均为空，跳过 RAG 检索器创建")
        return None

    logger.info(
        "RAG 检索器就绪 | theory={} 条 | method={} 条",
        theory_count,
        method_count,
    )
    return retriever
