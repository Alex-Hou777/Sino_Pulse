"""一键构建 RAG 知识库索引。

用法:
    python scripts/build_knowledge_base.py
    python scripts/build_knowledge_base.py --cards-dir path/to/cards --chroma-dir path/to/db
    python scripts/build_knowledge_base.py --model BAAI/bge-small-zh-v1.5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 项目根目录（scripts/ 的父目录）
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from sinopulse.engines.report.rag.embedder import get_embedding_function  # noqa: E402
from sinopulse.engines.report.rag.indexer import build_theory_index  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 RAG 知识库索引")
    parser.add_argument(
        "--cards-dir",
        type=Path,
        default=PROJECT_ROOT / "knowledge_base" / "theory_cards",
        help="摘要卡目录（默认: knowledge_base/theory_cards）",
    )
    parser.add_argument(
        "--chroma-dir",
        type=Path,
        default=PROJECT_ROOT / "knowledge_base" / "chroma_db",
        help="ChromaDB 持久化目录（默认: knowledge_base/chroma_db）",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="BAAI/bge-m3",
        help="嵌入模型名称（默认: BAAI/bge-m3）",
    )
    args = parser.parse_args()

    print(f"卡片目录: {args.cards_dir}")
    print(f"ChromaDB: {args.chroma_dir}")
    print(f"嵌入模型: {args.model}")
    print()

    embedding_fn = get_embedding_function(args.model)
    stats = build_theory_index(
        cards_dir=args.cards_dir,
        chroma_path=args.chroma_dir,
        embedding_fn=embedding_fn,
    )

    print()
    print(f"索引完成 — 卡片: {stats['total_cards']}, "
          f"分块: {stats['total_chunks']}, "
          f"错误: {len(stats['errors'])}")

    if stats["errors"]:
        print("\n错误列表:")
        for err in stats["errors"]:
            print(f"  - {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
