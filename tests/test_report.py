"""Engine 7 — Report Engine 单元测试。

测试策略：
- ReportPlanner：mock LLM，测试 parse_output 规范化和必需章节补齐
- SectionWriter：mock LLM，测试 markdown 生成和证据引用提取
- MarkdownRenderer：纯函数测试，验证输出格式
- generate_report()：mock 所有依赖，测试全流程串联
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from sinopulse.engines.evidence_audit.linker import ConclusionGroup, EvidencePackage
from sinopulse.engines.report.engine import (
    _build_event_context,
    _load_background_sources,
    _prepare_section_data,
)
from sinopulse.engines.report.agents.report_planner import (
    ReportPlan,
    ReportPlannerAgent,
    SectionPlan,
    _normalize_sections,
)
from sinopulse.engines.report.agents.section_writer import (
    SectionContent,
    SectionWriterAgent,
    _build_prompts,
    _extract_cited_evidence_ids,
)
from sinopulse.engines.report.renderers.markdown_renderer import (
    ReportResult,
    render,
)
from sinopulse.models.background_source import BackgroundSource
from sinopulse.models.event import Event
from sinopulse.llm.client import LLMResponse


# ------------------------------------------------------------------
# 工具函数
# ------------------------------------------------------------------

def _make_llm_response(content: str = "", model: str = "test-model") -> LLMResponse:
    return LLMResponse(
        content=content,
        model_name=model,
        prompt_tokens=10,
        completion_tokens=20,
        total_tokens=30,
        is_degraded=False,
        duration_ms=100.0,
    )


# ------------------------------------------------------------------
# 测试 1 — ReportPlanner.parse_output：LLM 输出规范化
# ------------------------------------------------------------------

def test_planner_parse_output_normalizes() -> None:
    """parse_output 应规范化 LLM 输出为 ReportPlan。"""
    agent = ReportPlannerAgent.__new__(ReportPlannerAgent)
    agent.run_mode = "standard"

    parsed = {
        "title": "测试报告",
        "abstract_guidance": "请概述核心发现",
        "sections": [
            {
                "section_id": "sentiment_overview",
                "title": "情感分析",
                "description": "分析情感分布",
                "data_sources": ["sentiment_overview"],
                "order": 1,
            },
        ],
    }

    plan = agent.parse_output(
        parsed=parsed,
        event_context="测试事件",
        analysis_summary={"top_targets": ["美国"], "sentiment_distribution": {"positive": 5}},
        evidence_summary={"sections": ["sentiment_overview"]},
    )

    assert isinstance(plan, ReportPlan)
    assert plan.title == "测试报告"
    assert len(plan.sections) >= 1
    # 必需章节应被补齐
    section_ids = {s.section_id for s in plan.sections}
    assert "executive_summary" in section_ids
    assert "sentiment_overview" in section_ids


def test_planner_parse_output_adds_synthesis_sections_when_available() -> None:
    """有可用综合分析时应补齐跨平台与趋势章节。"""
    agent = ReportPlannerAgent.__new__(ReportPlannerAgent)
    agent.run_mode = "standard"

    plan = agent.parse_output(
        parsed={"title": "测试报告", "abstract_guidance": "摘要", "sections": []},
        event_context="测试事件",
        analysis_summary={"top_targets": ["美国对华关税政策"]},
        evidence_summary={"sections": ["sentiment_overview"]},
        synthesis_summary={
            "cross_platform": {"dimensions": [{"dimension": "情感分布差异"}]},
            "cross_platform_available": True,
            "trend_summary": {
                "trend_summary": "讨论热度波动上升",
                "time_segments": [
                    {"period": "2026-04-01", "volume": 20},
                    {"period": "2026-04-02", "volume": 18},
                    {"period": "2026-04-03", "volume": 22},
                ],
            },
            "trend_meta": {"span_days": 3},
        },
    )

    section_ids = {s.section_id for s in plan.sections}
    assert "cross_platform_comparison" in section_ids
    assert "trend_analysis" in section_ids


def test_planner_parse_output_skips_synthesis_sections_when_unavailable() -> None:
    """综合分析不可用时不应强制加入跨平台/趋势章节。"""
    agent = ReportPlannerAgent.__new__(ReportPlannerAgent)
    agent.run_mode = "standard"

    plan = agent.parse_output(
        parsed={"title": "测试报告", "abstract_guidance": "摘要", "sections": []},
        event_context="测试事件",
        analysis_summary={"top_targets": ["美国对华关税政策"]},
        evidence_summary={"sections": ["sentiment_overview"]},
        synthesis_summary={
            "cross_platform": {},
            "trend_summary": {"trend_summary": "数据不足以做趋势分析", "time_segments": []},
            "trend_meta": {"span_days": 1},
        },
    )

    section_ids = {s.section_id for s in plan.sections}
    assert "cross_platform_comparison" not in section_ids
    assert "trend_analysis" not in section_ids


def test_planner_parse_output_adds_frame_section_when_available() -> None:
    """analysis_summary 含 frame 分布时应补齐 frame_overview 章节。"""
    agent = ReportPlannerAgent.__new__(ReportPlannerAgent)
    agent.run_mode = "standard"

    plan = agent.parse_output(
        parsed={"title": "测试报告", "abstract_guidance": "摘要", "sections": []},
        event_context="测试事件",
        analysis_summary={
            "top_targets": ["美国对华关税政策"],
            "frame_distribution": {"geopolitics": 12, "economic_interest": 8},
        },
        evidence_summary={"sections": ["sentiment_overview", "frame_overview"]},
    )

    section_ids = [s.section_id for s in plan.sections]
    assert "frame_overview" in section_ids
    frame_section = next(s for s in plan.sections if s.section_id == "frame_overview")
    assert "frame_overview" in frame_section.data_sources


# ------------------------------------------------------------------
# 测试 2 — _normalize_sections：去重 + 防御性处理
# ------------------------------------------------------------------

def test_normalize_sections_dedup() -> None:
    """相同 section_id 应被去重。"""
    raw = [
        {"section_id": "s1", "title": "A", "order": 1},
        {"section_id": "s1", "title": "B", "order": 2},
        {"section_id": "s2", "title": "C", "order": 3},
    ]
    result = _normalize_sections(raw)
    ids = [s.section_id for s in result]
    assert ids == ["s1", "s2"]


def test_normalize_sections_non_dict_skipped() -> None:
    """非 dict 项应被跳过。"""
    raw = [{"section_id": "s1", "title": "OK"}, "bad", None, 42]
    result = _normalize_sections(raw)
    assert len(result) == 1


# ------------------------------------------------------------------
# 测试 3 — SectionWriter.write：mock LLM 返回 markdown
# ------------------------------------------------------------------

def test_section_writer_generates_markdown() -> None:
    """SectionWriter 应返回 SectionContent，包含 markdown。"""
    writer = SectionWriterAgent.__new__(SectionWriterAgent)
    writer.run_mode = "standard"
    writer.llm = MagicMock()

    mock_response = _make_llm_response("## 情感分析\n\n正面情感占 60%。[数据来源: post_42]")
    writer.llm.invoke.return_value = mock_response

    section_plan = {"section_id": "sentiment_overview", "title": "情感分析", "description": "分析"}
    evidence_links = [{"id": 1, "record_id": 42, "content": "测试", "link_type": "top_k", "claim_text": "测试"}]

    content = writer.write(
        section_plan=section_plan,
        section_data={},
        evidence_links=evidence_links,
        event_context="测试事件",
    )

    assert isinstance(content, SectionContent)
    assert content.section_id == "sentiment_overview"
    assert content.word_count > 0
    assert 1 in content.evidence_ids_cited


def test_section_writer_uses_report_heavy_override() -> None:
    """SectionWriter 应将报告专用 heavy 覆盖传给 LLMClient。"""
    writer = SectionWriterAgent.__new__(SectionWriterAgent)
    writer.run_mode = "standard"
    writer.model_name_override = "Pro/zai-org/GLM-5"
    writer.llm = MagicMock()

    writer.llm.invoke.return_value = _make_llm_response("正文内容")

    writer.write(
        section_plan={"section_id": "discussion", "title": "讨论", "description": "分析"},
        section_data={},
        evidence_links=[],
        event_context="测试事件",
    )

    _, kwargs = writer.llm.invoke.call_args
    assert kwargs["model_tier"] == "heavy"
    assert kwargs["model_name_override"] == "Pro/zai-org/GLM-5"


# ------------------------------------------------------------------
# 测试 4 — SectionWriter：缺少 section_id 应抛 ValueError
# ------------------------------------------------------------------

def test_section_writer_missing_id_raises() -> None:
    """section_plan 缺少 section_id 应抛 ValueError。"""
    writer = SectionWriterAgent.__new__(SectionWriterAgent)
    writer.run_mode = "standard"
    writer.llm = MagicMock()

    with pytest.raises(ValueError, match="section_id"):
        writer.write(
            section_plan={"section_id": "", "title": "标题"},
            section_data={},
            evidence_links=[],
            event_context="事件",
        )


# ------------------------------------------------------------------
# 测试 5 — _extract_cited_evidence_ids
# ------------------------------------------------------------------

def test_extract_cited_evidence_ids() -> None:
    """应从 markdown 中提取 [数据来源: post_X] 引用。"""
    markdown = "分析表明 [数据来源: post_10] 和 [数据来源: post_20] 的情感一致。"
    evidence_links = [
        {"id": 100, "record_id": 10},
        {"id": 200, "record_id": 20},
        {"id": 300, "record_id": 30},
    ]
    cited = _extract_cited_evidence_ids(markdown, evidence_links)
    assert cited == [100, 200]


def test_extract_cited_no_match() -> None:
    """无匹配引用时返回空列表。"""
    cited = _extract_cited_evidence_ids("无引用文本", [{"id": 1, "record_id": 5}])
    assert cited == []


def test_build_prompts_uses_v2_fact_fields() -> None:
    """Section Writer v2 user template 应注入 facts/data_manifest/evidence_quotes/synthesis。"""
    section_data = {
        "section_id": "sentiment_overview",
        "facts": {
            "section_id": "sentiment_overview",
            "data_manifest": [
                "可用平台：weibo, zhihu（不要引用其他平台）",
                "分析样本总量：200 条（不要使用其他数字）",
            ],
            "statistics": {"sentiment_overview": {"total_labeled": 200}},
            "evidence_quotes": [{"record_id": 42, "content": "样本"}],
        },
        "data_manifest": ["分析样本总量：200 条（不要使用其他数字）"],
        "evidence_quotes": [{"record_id": 42, "content": "样本"}],
        "cross_platform": {"platform_count": 2},
        "trend": {"trend_summary": "整体上升"},
        "trend_meta": {"span_days": 5},
    }
    evidence_links = [{"id": 1, "record_id": 42, "content": "样本"}]

    _, user_prompt = _build_prompts(
        event_context="测试事件背景",
        section_title="情感分析总览",
        section_description="解释情感结构",
        section_data=section_data,
        evidence_links=evidence_links,
    )

    assert "系统预计算的结构化事实" in user_prompt
    assert "数据清单（只能使用以下数据" in user_prompt
    assert "详细统计数据" in user_prompt
    assert "预选证据原文" in user_prompt
    assert "综合分析摘要（Engine 6，若可用）" in user_prompt
    assert "分析样本总量：200 条（不要使用其他数字）" in user_prompt
    assert "\"record_id\": 42" in user_prompt
    assert "\"platform_count\": 2" in user_prompt


# ------------------------------------------------------------------
# 测试 6 — MarkdownRenderer.render：输出格式
# ------------------------------------------------------------------

def test_render_produces_valid_markdown() -> None:
    """render 应输出包含标题、摘要、章节的 Markdown。"""
    sections = [
        {"section_id": "s1", "title": "章节一", "markdown": "内容一", "order": 1},
        {"section_id": "s2", "title": "章节二", "markdown": "内容二", "order": 2},
    ]
    result = render(
        title="测试报告",
        event_id=1,
        abstract="这是摘要",
        sections=sections,
        metadata={"run_mode": "standard"},
        output_dir=None,
    )

    assert isinstance(result, ReportResult)
    assert result.title == "测试报告"
    assert result.section_count == 2
    assert "# 测试报告" in result.markdown
    assert "## 摘要" in result.markdown
    assert "## 章节一" in result.markdown
    assert "## 章节二" in result.markdown
    assert result.file_path is None  # 未指定 output_dir


# ------------------------------------------------------------------
# 测试 7 — MarkdownRenderer.render：写入文件
# ------------------------------------------------------------------

def test_render_writes_file() -> None:
    """指定 output_dir 时应写入 .md 文件。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        result = render(
            title="写入测试",
            event_id=99,
            abstract="摘要",
            sections=[{"section_id": "s1", "title": "章节", "markdown": "内容", "order": 1}],
            output_dir=tmpdir,
        )

        assert result.file_path is not None
        assert result.file_path.exists()
        content = result.file_path.read_text(encoding="utf-8")
        assert "# 写入测试" in content


# ------------------------------------------------------------------
# 测试 8 — MarkdownRenderer：空章节
# ------------------------------------------------------------------

def test_render_empty_sections() -> None:
    """无章节时仍应输出标题和摘要。"""
    result = render(
        title="空报告",
        event_id=1,
        abstract="无内容",
        sections=[],
    )

    assert result.section_count == 0
    assert "# 空报告" in result.markdown
    assert "## 摘要" in result.markdown


# ------------------------------------------------------------------
# 测试 9 — _prepare_section_data：综合章节回退证据
# ------------------------------------------------------------------

@pytest.mark.parametrize("section_id", ["discussion", "synthesis_discussion"])
def test_prepare_section_data_synthesis_fallback_evidence(section_id: str) -> None:
    """综合章节在 data_sources 不匹配时应回退到全部 evidence sections。"""
    section_plan = {
        "section_id": section_id,
        "title": "综合讨论",
        "description": "综合分析",
        "data_sources": ["sentiment_distribution", "total_posts", "sample_count"],
    }
    analysis_summary = {
        "total_posts": 100,
        "sample_count": 30,
        "sentiment_distribution": {"positive": 20, "neutral": 5, "negative": 5},
        "stance_distribution": {},
    }
    evidence_package = EvidencePackage(
        event_id=1,
        conclusions=[
            ConclusionGroup(
                label_type="sentiment",
                label_value="positive",
                target=None,
                report_section="sentiment_overview",
                claim_text="正面占比最高",
                sample_count=20,
            ),
            ConclusionGroup(
                label_type="stance",
                label_value="support",
                target="某方",
                report_section="stance_some_target",
                claim_text="支持比例较高",
                sample_count=10,
            ),
        ],
        total_links=2,
        coverage=1.0,
    )

    def _fake_top_k(event_id: int, report_section: str) -> list[dict]:
        payload_map = {
            "sentiment_overview": [{"id": 1, "record_id": 101}],
            "stance_some_target": [{"id": 2, "record_id": 202}],
        }
        return payload_map.get(report_section, [])

    with patch("sinopulse.engines.report.engine.get_top_k_for_section", side_effect=_fake_top_k):
        _, evidence_rows = _prepare_section_data(section_plan, analysis_summary, evidence_package)

    assert len(evidence_rows) == 2
    assert {row["id"] for row in evidence_rows} == {1, 2}


# ------------------------------------------------------------------
# 测试 10 — _prepare_section_data：非综合章节不回退
# ------------------------------------------------------------------

def test_prepare_section_data_non_synthesis_no_fallback() -> None:
    """methodology 等非综合章节未匹配到证据时应保持空引用。"""
    section_plan = {
        "section_id": "methodology",
        "title": "方法说明",
        "description": "方法",
        "data_sources": ["total_posts"],
    }
    analysis_summary = {
        "total_posts": 100,
        "sample_count": 30,
        "sentiment_distribution": {},
        "stance_distribution": {},
    }
    evidence_package = EvidencePackage(
        event_id=1,
        conclusions=[
            ConclusionGroup(
                label_type="sentiment",
                label_value="positive",
                target=None,
                report_section="sentiment_overview",
                claim_text="正面占比最高",
                sample_count=20,
            ),
        ],
        total_links=1,
        coverage=1.0,
    )

    with patch("sinopulse.engines.report.engine.get_top_k_for_section", return_value=[]):
        _, evidence_rows = _prepare_section_data(section_plan, analysis_summary, evidence_package)

    assert evidence_rows == []


def test_prepare_section_data_uses_synthesis_payload() -> None:
    """cross/trend 章节应写入 synthesis 结构化数据。"""
    section_plan = {
        "section_id": "cross_platform_comparison",
        "title": "跨平台对比分析",
        "description": "综合",
        "data_sources": ["cross_platform_summary", "trend_summary"],
    }
    analysis_summary = {
        "total_posts": 100,
        "sample_count": 30,
        "sentiment_distribution": {},
        "stance_distribution": {},
    }
    evidence_package = EvidencePackage(event_id=1, conclusions=[], total_links=0, coverage=0.0)
    synthesis_summary = {
        "cross_platform": {"cross_platform_summary": "微博与知乎存在差异"},
        "trend_summary": {"trend_summary": "整体波动上升"},
        "trend_meta": {"span_days": 5, "period_count": 5},
    }

    with patch("sinopulse.engines.report.engine.get_top_k_for_section", return_value=[]):
        section_data, _ = _prepare_section_data(
            section_plan,
            analysis_summary,
            evidence_package,
            synthesis_summary=synthesis_summary,
        )

    assert section_data["cross_platform"]["cross_platform_summary"] == "微博与知乎存在差异"
    assert section_data["trend"]["trend_summary"] == "整体波动上升"
    assert int(section_data["trend_meta"]["span_days"]) == 5


def test_prepare_section_data_includes_frame_payload() -> None:
    """frame_overview 章节应写入 frame 分布统计。"""
    section_plan = {
        "section_id": "frame_overview",
        "title": "叙事框架分析",
        "description": "框架分布",
        "data_sources": ["frame_overview"],
    }
    analysis_summary = {
        "total_posts": 80,
        "sample_count": 20,
        "sentiment_distribution": {},
        "stance_distribution": {},
        "frame_distribution": {
            "geopolitics": 7,
            "nationalism": 5,
        },
    }
    evidence_package = EvidencePackage(
        event_id=1,
        conclusions=[
            ConclusionGroup(
                label_type="frame",
                label_value="geopolitics",
                target=None,
                report_section="frame_overview",
                claim_text="地缘政治框架占主导",
                sample_count=7,
            ),
        ],
        total_links=1,
        coverage=1.0,
    )

    with patch(
        "sinopulse.engines.report.engine.get_top_k_for_section",
        return_value=[{"id": 11, "record_id": 501}],
    ):
        section_data, evidence_rows = _prepare_section_data(section_plan, analysis_summary, evidence_package)

    assert int(section_data["frame"]["total"]) == 12
    assert int(section_data["frame"]["distribution"]["geopolitics"]) == 7
    assert evidence_rows[0]["id"] == 11


# ------------------------------------------------------------------
# 测试 11 — _build_event_context：包含 Tavily 背景来源
# ------------------------------------------------------------------

def test_build_event_context_with_background_sources() -> None:
    """有背景来源时应在 event_context 中追加来源摘要。"""
    event = Event(name="中美贸易战", description="围绕关税与贸易规则的持续摩擦")
    background_sources = [
        BackgroundSource(
            event_id=1,
            source_type="tavily",
            title="路透：中美将重启经贸磋商",
            url="https://www.reuters.com/world/example",
            content="报道称双方计划在下月举行新一轮工作组会议。",
            published_date="2026-04-01",
            source="Reuters",
        ),
    ]

    context = _build_event_context(event=event, background_sources=background_sources)
    assert "事件名称：中美贸易战" in context
    assert "背景新闻来源（Tavily）" in context
    assert "路透：中美将重启经贸磋商" in context
    assert "Reuters" in context


def test_build_event_context_without_background_sources() -> None:
    """无背景来源时应仅包含事件基础描述。"""
    event = Event(name="测试事件", description="测试描述")
    context = _build_event_context(event=event, background_sources=[])

    assert "事件名称：测试事件" in context
    assert "事件描述：测试描述" in context
    assert "背景新闻来源（Tavily）" not in context


def test_load_background_sources_uses_data_acquisition_engine() -> None:
    """无缓存时应通过 Engine 2 包装调用 Tavily 搜索。"""

    class _ScalarResult:
        def __init__(self, rows):
            self._rows = rows

        def all(self):
            return self._rows

    event = Event(id=6, name="中美贸易战", description="围绕关税与贸易规则的持续摩擦")
    inserted_source = BackgroundSource(
        event_id=6,
        source_type="tavily",
        title="路透：中美将重启经贸磋商",
        url="https://www.reuters.com/world/example",
        content="报道称双方计划在下月举行新一轮工作组会议。",
        published_date="2026-04-01",
        source="Reuters",
        search_term="围绕关税与贸易规则的持续摩擦",
        relevance_score=0.88,
    )
    session = MagicMock()
    session.scalars.side_effect = [
        _ScalarResult([]),
        _ScalarResult([inserted_source]),
    ]

    with patch(
        "sinopulse.engines.report.engine.da_search_background",
        return_value=[
            {
                "title": "路透：中美将重启经贸磋商",
                "url": "https://www.reuters.com/world/example",
                "content": "报道称双方计划在下月举行新一轮工作组会议。",
                "published_date": "2026-04-01",
                "source": "Reuters",
                "relevance_score": 0.88,
            }
        ],
    ) as mock_search:
        rows = _load_background_sources(session=session, event=event, max_results=3)

    assert rows == [inserted_source]
    mock_search.assert_called_once_with(
        event_id=6,
        event_name="中美贸易战",
        search_terms=["围绕关税与贸易规则的持续摩擦"],
        max_results=3,
        language="zh",
    )
    assert session.add.call_count == 1
    session.flush.assert_called_once()
