"""RAG 模块单元测试。

测试策略：
- chunkers: 纯函数测试，验证分块逻辑、上下文前缀、元数据跳过
- indexer: parse_card_metadata 纯函数测试
- retriever: format_as_prompt_context 纯函数测试
- section_writer: 验证 literature_context 注入 prompt
"""

from __future__ import annotations

import sys
import types

import pytest

from sinopulse.engines.report.rag.chunkers import (
    split_card_by_sections,
    _extract_author_year,
)
from sinopulse.engines.report.rag.indexer import parse_card_metadata
from sinopulse.engines.report.rag.embedder import (
    BGEEmbeddingFunction,
    _resolve_local_path,
)


# ------------------------------------------------------------------
# 测试用摘要卡文本
# ------------------------------------------------------------------

SAMPLE_CARD = """# Waltz (1979) — 结构现实主义

## 元数据
- **作者**: Kenneth N. Waltz
- **年份**: 1979
- **标题**: Theory of International Politics
- **期刊**: Addison-Wesley Publishing Company
- **DOI**: N/A
- **学科**: international_relations
- **标签**: realism, methodology, trade_war

## 核心论点
Waltz提出了国际政治的系统理论（结构现实主义），其核心主张是：国际政治的结果必须引入体系层次的结构性因素。

## 关键概念
### 无政府状态
国际体系的排序原则。

### 均势理论
基于国家追求自身存续的假设。

## 经典引用
> "International systems are decentralized and anarchic."

## 在 Sino Pulse 中的适用场景
- **适用章节**: Discussion
- **适用标签**: realism, trade_war
"""


# ------------------------------------------------------------------
# chunkers 测试
# ------------------------------------------------------------------


class TestExtractAuthorYear:
    def test_standard_format(self):
        assert _extract_author_year("# Waltz (1979) — title\n") == ("Waltz", "1979")

    def test_multiple_authors(self):
        text = "# Roberts et al. (2014) — STM\n"
        assert _extract_author_year(text) == ("Roberts et al.", "2014")

    def test_no_match(self):
        assert _extract_author_year("No header here\n") == ("Unknown", "n.d.")

    def test_empty(self):
        assert _extract_author_year("") == ("Unknown", "n.d.")


class TestSplitCardBySections:
    def test_basic_split(self):
        chunks = split_card_by_sections(SAMPLE_CARD)
        assert len(chunks) > 0
        # chunk_index 从 0 连续递增
        for i, c in enumerate(chunks):
            assert c["chunk_index"] == i

    def test_metadata_skipped(self):
        chunks = split_card_by_sections(SAMPLE_CARD)
        sections = [c["section"] for c in chunks]
        assert "元数据" not in sections

    def test_context_prefix(self):
        chunks = split_card_by_sections(SAMPLE_CARD)
        for c in chunks:
            assert c["text"].startswith("[Waltz 1979 | Section:")

    def test_sections_present(self):
        chunks = split_card_by_sections(SAMPLE_CARD)
        sections = {c["section"] for c in chunks}
        assert "核心论点" in sections
        assert "关键概念" in sections
        assert "经典引用" in sections

    def test_secondary_split(self):
        """超长段落应被二次拆分。"""
        long_body = "长文本。\n\n" * 50  # 远超 600 字符
        card = f"# Test (2024) — Title\n\n## 超长段落\n{long_body}"
        chunks = split_card_by_sections(card, max_chunk_size=100)
        # 应产生多个 chunk
        assert len(chunks) > 1
        # 所有 chunk 共享同一 section 名
        assert all(c["section"] == "超长段落" for c in chunks)

    def test_empty_section_skipped(self):
        card = "# A (2000) — T\n\n## 空段落\n\n## 有内容\n内容"
        chunks = split_card_by_sections(card)
        sections = [c["section"] for c in chunks]
        assert "空段落" not in sections
        assert "有内容" in sections


# ------------------------------------------------------------------
# indexer 测试
# ------------------------------------------------------------------


class TestParseCardMetadata:
    def test_parse_full_metadata(self):
        meta = parse_card_metadata(SAMPLE_CARD)
        assert meta["author"] == "Kenneth N. Waltz"
        assert meta["year"] == "1979"
        assert meta["title"] == "Theory of International Politics"
        assert meta["discipline"] == "international_relations"
        assert "realism" in meta["tags"]

    def test_missing_section(self):
        card = "# A (2020) — T\n\n## 核心论点\n内容"
        meta = parse_card_metadata(card)
        assert meta == {}

    def test_partial_metadata(self):
        card = "# A (2020) — T\n\n## 元数据\n- **作者**: Test\n\n## 核心论点\n内容"
        meta = parse_card_metadata(card)
        assert meta["author"] == "Test"
        assert "year" not in meta


# ------------------------------------------------------------------
# retriever 测试 (format_as_prompt_context 不依赖 chromadb)
# ------------------------------------------------------------------


class TestFormatAsPromptContext:
    """测试 format_as_prompt_context 的纯格式化逻辑。"""

    def _make_results(self) -> list[dict]:
        return [
            {
                "id": "waltz_1979_chunk_0",
                "text": "核心论点内容",
                "metadata": {
                    "author": "Waltz",
                    "year": "1979",
                    "section": "核心论点",
                },
                "distance": 0.1,
            },
            {
                "id": "nye_2004_chunk_1",
                "text": "软实力概念",
                "metadata": {
                    "author": "Nye",
                    "year": "2004",
                    "section": "关键概念",
                },
                "distance": 0.3,
            },
        ]

    def test_empty_results(self):
        # 不依赖 chromadb 的 import — 直接测试类方法逻辑
        from sinopulse.engines.report.rag.retriever import ReportRAGRetriever

        # 使用 __new__ 绕过 __init__（它需要 chromadb）
        retriever = object.__new__(ReportRAGRetriever)
        assert retriever.format_as_prompt_context([]) == ""

    def test_formatted_output(self):
        from sinopulse.engines.report.rag.retriever import ReportRAGRetriever

        retriever = object.__new__(ReportRAGRetriever)
        result = retriever.format_as_prompt_context(self._make_results())
        assert "【参考文献片段】" in result
        assert "[1]" in result
        assert "[2]" in result
        assert "Waltz (1979" in result
        assert "Nye (2004" in result
        assert "核心论点内容" in result


class TestEmbedderLocalPathResolution:
    def test_resolve_local_path_prefers_cached_snapshot(self, tmp_path, monkeypatch):
        from sinopulse.utils import huggingface as huggingface_utils

        monkeypatch.setattr(huggingface_utils.Path, "home", lambda: tmp_path)
        snapshot_dir = (
            tmp_path
            / ".cache"
            / "huggingface"
            / "hub"
            / "models--BAAI--bge-m3"
            / "snapshots"
            / "abc123"
        )
        snapshot_dir.mkdir(parents=True)
        refs_main = snapshot_dir.parent.parent / "refs" / "main"
        refs_main.parent.mkdir(parents=True, exist_ok=True)
        refs_main.write_text("abc123", encoding="utf-8")

        assert _resolve_local_path("BAAI/bge-m3") == str(snapshot_dir)

    def test_resolve_local_path_falls_back_to_model_name(self, tmp_path, monkeypatch):
        from sinopulse.utils import huggingface as huggingface_utils

        monkeypatch.setattr(huggingface_utils.Path, "home", lambda: tmp_path)
        assert _resolve_local_path("BAAI/bge-m3") == "BAAI/bge-m3"

    def test_load_model_uses_local_snapshot(self, tmp_path, monkeypatch):
        from sinopulse.utils import huggingface as huggingface_utils

        monkeypatch.setattr(huggingface_utils.Path, "home", lambda: tmp_path)
        snapshot_dir = (
            tmp_path
            / ".cache"
            / "huggingface"
            / "hub"
            / "models--BAAI--bge-m3"
            / "snapshots"
            / "rev-local"
        )
        snapshot_dir.mkdir(parents=True)
        refs_main = snapshot_dir.parent.parent / "refs" / "main"
        refs_main.parent.mkdir(parents=True, exist_ok=True)
        refs_main.write_text("rev-local", encoding="utf-8")

        captured = {}

        class _StubSentenceTransformer:
            def __init__(self, model_name):
                captured["model_name"] = model_name

        stub_module = types.ModuleType("sentence_transformers")
        stub_module.SentenceTransformer = _StubSentenceTransformer
        monkeypatch.setitem(sys.modules, "sentence_transformers", stub_module)

        embedding_fn = BGEEmbeddingFunction(model_name="BAAI/bge-m3")
        embedding_fn._load_model()

        assert captured["model_name"] == str(snapshot_dir)


# ------------------------------------------------------------------
# section_writer 集成测试 (literature_context 注入)
# ------------------------------------------------------------------


class TestLiteratureContextInjection:
    """验证 literature_context 被注入到 section_writer prompt 中。"""

    def test_build_prompts_with_literature(self):
        from sinopulse.engines.report.agents.section_writer import _build_prompts

        _, user_prompt = _build_prompts(
            event_context="中美贸易战",
            section_title="综合讨论",
            section_description="讨论数据发现",
            section_data={"facts": {"section_id": "discussion"}},
            evidence_links=[],
            literature_context="【参考文献片段】\n[1] Waltz (1979): 结构现实主义",
        )
        assert "【参考文献片段】" in user_prompt
        assert "Waltz (1979)" in user_prompt

    def test_build_prompts_without_literature(self):
        from sinopulse.engines.report.agents.section_writer import _build_prompts

        _, user_prompt = _build_prompts(
            event_context="中美贸易战",
            section_title="综合讨论",
            section_description="讨论",
            section_data={"facts": {"section_id": "discussion"}},
            evidence_links=[],
        )
        assert "（无可用文献片段）" in user_prompt
