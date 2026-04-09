"""Section Writer Agent。

根据章节规划、章节数据切片和证据样本，生成学术风格 Markdown 章节。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from sinopulse.config import settings
from sinopulse.engines.report.prompts.templates import (
    SECTION_WRITER_SYSTEM_PROMPT,
    SECTION_WRITER_USER_TEMPLATE,
)
from sinopulse.llm.client import LLMClient
from sinopulse.utils.logger import logger


_CITE_PATTERN = re.compile(r"\[(?:数据)?来源:\s*post_(\d+)\]")
_LITERATURE_CITE_PATTERN = re.compile(r"[（(][A-Z][A-Za-z .,';-]+,\s*\d{4}[a-z]?[)）]")
_LITERATURE_LINE_PATTERN = re.compile(r"\[\d+\]\s+(.+?)\s+\((\d{4})")


@dataclass
class SectionContent:
    """一个章节的生成结果。"""

    section_id: str
    title: str
    markdown: str
    evidence_ids_cited: list[int] = field(default_factory=list)
    word_count: int = 0


class SectionWriterAgent:
    """章节撰写 Agent。"""

    MODEL_TIER = "heavy"

    def __init__(self, run_mode: str = "standard"):
        self.run_mode = run_mode
        self.model_name_override = settings.llm_model_report_heavy.strip() or None
        self.llm = LLMClient(
            engine_name="report",
            agent_name="writer",
            run_mode=run_mode,
        )

    def write(
        self,
        section_plan: dict[str, Any],
        section_data: dict[str, Any],
        evidence_links: list[dict[str, Any]],
        event_context: str,
        literature_context: str = "",
    ) -> SectionContent:
        """生成单个章节 Markdown。"""
        section_id = str(section_plan.get("section_id", "")).strip()
        title = str(section_plan.get("title", "")).strip()
        description = str(section_plan.get("description", "")).strip()
        if not section_id:
            raise ValueError("section_plan.section_id 不能为空")
        if not title:
            raise ValueError("section_plan.title 不能为空")

        system_prompt, user_prompt = _build_prompts(
            event_context=event_context,
            section_title=title,
            section_description=description,
            section_data=section_data,
            evidence_links=evidence_links,
            literature_context=literature_context,
        )

        logger.info(
            "SectionWriter.write 开始: section_id={}, model_tier={}, model_override={}, evidence_count={}",
            section_id,
            self.MODEL_TIER,
            getattr(self, "model_name_override", None),
            len(evidence_links),
        )
        start_ts = time.perf_counter()
        response = self.llm.invoke(
            model_tier=self.MODEL_TIER,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0,
            model_name_override=getattr(self, "model_name_override", None),
        )
        duration = float(time.perf_counter() - start_ts)

        markdown = (response.content or "").strip()
        markdown = _ensure_literature_fallback(
            section_id=section_id,
            markdown=markdown,
            literature_context=literature_context,
        )
        evidence_ids_cited = _extract_cited_evidence_ids(markdown, evidence_links)
        word_count = _count_words(markdown)
        if evidence_links and not evidence_ids_cited:
            logger.warning(
                "SectionWriter.write 章节缺少可映射证据引用: section_id={}, evidence_candidates={}",
                section_id,
                len(evidence_links),
            )

        logger.info(
            "SectionWriter.write 完成: section_id={}, duration={:.2f}s, words={}, cites={}, model={}, tokens={}, degraded={}",
            section_id,
            duration,
            word_count,
            len(evidence_ids_cited),
            response.model_name,
            response.total_tokens,
            response.is_degraded,
        )

        return SectionContent(
            section_id=section_id,
            title=title,
            markdown=markdown,
            evidence_ids_cited=evidence_ids_cited,
            word_count=word_count,
        )


def write_section(
    section_plan: dict,
    section_data: dict,
    evidence_links: list[dict],
    event_context: str,
    run_mode: str = "standard",
) -> SectionContent:
    """撰写单个章节。"""
    logger.info(
        "write_section 开始: section_id={}, run_mode={}",
        section_plan.get("section_id"),
        run_mode,
    )
    writer = SectionWriterAgent(run_mode=run_mode)
    content = writer.write(
        section_plan=section_plan,
        section_data=section_data,
        evidence_links=evidence_links,
        event_context=event_context,
    )
    logger.info(
        "write_section 完成: section_id={}, words={}",
        content.section_id,
        content.word_count,
    )
    return content


def write_all_sections(
    report_plan: dict,
    all_section_data: dict,
    all_evidence: dict,
    event_context: str,
    run_mode: str = "standard",
    retriever=None,
) -> list[SectionContent]:
    """按顺序串行撰写所有章节。

    Args:
        retriever: 可选的 ReportRAGRetriever 实例，为 discussion 等章节注入文献上下文。
    """
    sections_raw = report_plan.get("sections", [])
    if not isinstance(sections_raw, list):
        raise ValueError("report_plan.sections 必须是 list")

    sections: list[dict[str, Any]] = [
        section for section in sections_raw if isinstance(section, dict)
    ]
    sections.sort(key=lambda sec: _section_order(sec))

    logger.info(
        "write_all_sections 开始: sections={}, run_mode={}, rag={}",
        len(sections),
        run_mode,
        retriever is not None,
    )

    writer = SectionWriterAgent(run_mode=run_mode)
    outputs: list[SectionContent] = []
    for idx, section in enumerate(sections, start=1):
        section_id = str(section.get("section_id", "")).strip()
        section_data = all_section_data.get(section_id, {})
        evidence_links = all_evidence.get(section_id, [])
        if not isinstance(section_data, dict):
            section_data = {}
        if not isinstance(evidence_links, list):
            evidence_links = []

        # RAG 文献检索（仅对适用章节）
        literature_context = ""
        if retriever is not None:
            literature_context = _retrieve_literature(
                retriever, section_id, section, event_context,
            )

        logger.info(
            "write_all_sections 进度: {}/{}, section_id={}",
            idx,
            len(sections),
            section_id,
        )
        outputs.append(
            writer.write(
                section_plan=section,
                section_data=section_data,
                evidence_links=evidence_links,
                event_context=event_context,
                literature_context=literature_context,
            )
        )

    logger.info(
        "write_all_sections 完成: sections={}, total_words={}",
        len(outputs),
        sum(item.word_count for item in outputs),
    )
    return outputs


def _retrieve_literature(
    retriever,
    section_id: str,
    section_plan: dict,
    event_context: str,
) -> str:
    """为章节检索 RAG 文献上下文。返回格式化文本或空字符串。"""
    # 从 section_id 匹配已知章节类型关键词
    section_type = _infer_section_type(section_id)

    # 用章节描述 + 事件背景构造检索查询
    query = section_plan.get("description", "") or section_plan.get("title", "")
    if event_context:
        query = f"{event_context[:200]} {query}"

    results = retriever.retrieve_for_section(
        section_type=section_type,
        query=query,
        top_k=5,
    )
    return retriever.format_as_prompt_context(results)


# RAG 检索器支持的章节类型关键词
_RAG_SECTION_KEYWORDS = ["discussion", "frame_analysis", "methodology", "limitations"]


def _infer_section_type(section_id: str) -> str:
    """从 section_id 推断 RAG 检索的章节类型。

    例如 'synthesis_discussion' → 'discussion',
         'data_methodology' → 'methodology',
         'limitations_future_work' → 'limitations'。
    """
    for keyword in _RAG_SECTION_KEYWORDS:
        if keyword in section_id:
            return keyword
    return section_id


def _build_prompts(
    event_context: str,
    section_title: str,
    section_description: str,
    section_data: dict[str, Any],
    evidence_links: list[dict[str, Any]],
    literature_context: str = "",
) -> tuple[str, str]:
    """构建 Section Writer 的 prompts。"""
    facts_payload = _extract_section_facts(section_data)
    data_manifest = _extract_data_manifest(section_data, facts_payload)
    evidence_quotes = _extract_evidence_quotes(section_data, evidence_links)
    synthesis_summary = _extract_synthesis_summary(section_data)

    user_prompt = SECTION_WRITER_USER_TEMPLATE.format(
        event_context=event_context,
        section_title=section_title,
        section_description=section_description,
        data_manifest=_format_data_manifest(data_manifest),
        section_facts_json=json.dumps(facts_payload, ensure_ascii=False, indent=2),
        evidence_quotes_json=json.dumps(evidence_quotes, ensure_ascii=False, indent=2),
        synthesis_summary_json=json.dumps(synthesis_summary, ensure_ascii=False, indent=2),
        literature_context=literature_context or "（无可用文献片段）",
    )
    return SECTION_WRITER_SYSTEM_PROMPT, user_prompt


def _extract_section_facts(section_data: dict[str, Any]) -> dict[str, Any]:
    facts = section_data.get("facts")
    if isinstance(facts, dict) and facts:
        return facts
    return {
        "section_id": section_data.get("section_id"),
        "statistics": section_data,
    }


def _extract_data_manifest(
    section_data: dict[str, Any],
    facts_payload: dict[str, Any],
) -> list[str]:
    manifest = section_data.get("data_manifest")
    if isinstance(manifest, list):
        return [str(line).strip() for line in manifest if str(line).strip()]

    fact_manifest = facts_payload.get("data_manifest")
    if isinstance(fact_manifest, list):
        return [str(line).strip() for line in fact_manifest if str(line).strip()]

    return ["未提供数据清单；仅可使用 section_facts_json 中的字段。"]


def _extract_evidence_quotes(
    section_data: dict[str, Any],
    evidence_links: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    quotes = section_data.get("evidence_quotes")
    if isinstance(quotes, list):
        return [item for item in quotes if isinstance(item, dict)]
    return [item for item in evidence_links if isinstance(item, dict)]


def _extract_synthesis_summary(section_data: dict[str, Any]) -> dict[str, Any]:
    synthesis = section_data.get("synthesis_summary")
    if isinstance(synthesis, dict):
        return synthesis

    payload: dict[str, Any] = {}
    cross_platform = section_data.get("cross_platform")
    if isinstance(cross_platform, dict):
        payload["cross_platform"] = cross_platform

    trend = section_data.get("trend")
    if isinstance(trend, dict):
        payload["trend_summary"] = trend

    trend_meta = section_data.get("trend_meta")
    if isinstance(trend_meta, dict):
        payload["trend_meta"] = trend_meta

    return payload


def _format_data_manifest(data_manifest: list[str]) -> str:
    if not data_manifest:
        return "- 未提供数据清单"
    return "\n".join(f"- {line}" for line in data_manifest)


def _extract_cited_evidence_ids(markdown: str, evidence_links: list[dict[str, Any]]) -> list[int]:
    """从 Markdown 引用中提取 EvidenceLink.id 列表。"""
    cited_record_ids = {int(match.group(1)) for match in _CITE_PATTERN.finditer(markdown)}
    if not cited_record_ids:
        return []

    # record_id -> evidence_id（仅映射带 id 的证据）
    mapping: dict[int, int] = {}
    for item in evidence_links:
        if not isinstance(item, dict):
            continue
        evidence_id = item.get("id")
        record_id = item.get("record_id")
        try:
            if evidence_id is None or record_id is None:
                continue
            rid = int(record_id)
            eid = int(evidence_id)
        except (TypeError, ValueError):
            continue
        if rid not in mapping:
            mapping[rid] = eid

    cited_evidence_ids = sorted(
        {mapping[rid] for rid in cited_record_ids if rid in mapping}
    )
    return cited_evidence_ids


def _count_words(markdown: str) -> int:
    """统计章节字数（按非空白字符计）。"""
    return len(re.sub(r"\s+", "", markdown))


def _ensure_literature_fallback(
    section_id: str,
    markdown: str,
    literature_context: str,
) -> str:
    """在 discussion 章节缺少作者-年份引文时，补充最小理论参照。"""
    if "discussion" not in str(section_id):
        return markdown

    text = str(markdown or "").strip()
    context = str(literature_context or "").strip()
    if not text or not context:
        return text
    if _LITERATURE_CITE_PATTERN.search(text):
        return text

    citations = _extract_literature_citations(context, max_items=3)
    if not citations:
        return text

    cite_text = "、".join(f"（{author}, {year}）" for author, year in citations)
    fallback = (
        "### 理论参照\n\n"
        f"以下解释性参照可与上述平台样本发现对照阅读：{cite_text}。"
        "这些文献用于提供理论视角，不替代本研究基于微博样本的经验结论。"
    )
    return f"{text.rstrip()}\n\n{fallback}"


def _extract_literature_citations(
    literature_context: str,
    max_items: int = 3,
) -> list[tuple[str, str]]:
    citations: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for match in _LITERATURE_LINE_PATTERN.finditer(str(literature_context or "")):
        author_raw = str(match.group(1)).strip()
        year = str(match.group(2)).strip()
        author = _short_author_label(author_raw)
        item = (author, year)
        if item in seen:
            continue
        seen.add(item)
        citations.append(item)
        if len(citations) >= max_items:
            break
    return citations


def _short_author_label(author_raw: str) -> str:
    primary = str(author_raw or "").split(";")[0].strip()
    if "," in primary:
        return primary.split(",", 1)[0].strip() or primary
    return primary


def _section_order(section: dict[str, Any]) -> int:
    """安全解析章节顺序。"""
    try:
        return int(section.get("order", 0))
    except (TypeError, ValueError):
        return 0


__all__ = [
    "SectionContent",
    "SectionWriterAgent",
    "write_section",
    "write_all_sections",
]
