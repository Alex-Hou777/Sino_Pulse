"""Report Planner Agent。

根据分析摘要与证据摘要生成结构化报告大纲。
本模块依赖 LLM，但不与其他 Engine 的 Agent 基类耦合。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from sinopulse.engines.report.prompts.templates import (
    REPORT_PLANNER_SYSTEM_PROMPT,
    REPORT_PLANNER_USER_TEMPLATE,
    REPORT_PROMPT_VERSION,
)
from sinopulse.llm.client import LLMClient
from sinopulse.utils.logger import logger


@dataclass
class SectionPlan:
    """一个章节的规划。"""

    section_id: str
    title: str
    description: str
    data_sources: list[str] = field(default_factory=list)
    order: int = 0


@dataclass
class ReportPlan:
    """完整报告规划。"""

    title: str
    abstract_guidance: str
    sections: list[SectionPlan] = field(default_factory=list)


class ReportPlannerAgent:
    """报告规划 Agent。"""

    MODEL_TIER = "medium"
    PROMPT_VERSION = REPORT_PROMPT_VERSION

    def __init__(self, run_mode: str = "standard"):
        self.run_mode = run_mode
        self.llm = LLMClient(
            engine_name="report",
            agent_name="planner",
            run_mode=run_mode,
        )

    def plan(
        self,
        event_context: str,
        analysis_summary: dict[str, Any],
        evidence_summary: dict[str, Any],
        synthesis_summary: dict[str, Any] | None = None,
    ) -> ReportPlan:
        """调用 LLM 规划报告结构。"""
        self._validate_input(event_context, analysis_summary, evidence_summary, synthesis_summary)
        system_prompt, user_prompt = self._build_prompts(
            event_context=event_context,
            analysis_summary=analysis_summary,
            evidence_summary=evidence_summary,
            synthesis_summary=synthesis_summary,
        )

        logger.info(
            "ReportPlanner.plan 开始: run_mode={}, model_tier={}, prompt_version={}",
            self.run_mode,
            self.MODEL_TIER,
            self.PROMPT_VERSION,
        )

        parsed, response = self.llm.invoke_json(
            model_tier=self.MODEL_TIER,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0,
        )

        plan = self.parse_output(
            parsed=parsed,
            event_context=event_context,
            analysis_summary=analysis_summary,
            evidence_summary=evidence_summary,
            synthesis_summary=synthesis_summary,
        )

        logger.info(
            "ReportPlanner.plan 完成: sections={}, model={}, tokens={}, degraded={}",
            len(plan.sections),
            response.model_name,
            response.total_tokens,
            response.is_degraded,
        )
        return plan

    def _validate_input(
        self,
        event_context: str,
        analysis_summary: dict[str, Any],
        evidence_summary: dict[str, Any],
        synthesis_summary: dict[str, Any] | None = None,
    ) -> None:
        """基础输入校验。"""
        if not str(event_context).strip():
            raise ValueError("event_context 不能为空")
        if not isinstance(analysis_summary, dict):
            raise ValueError("analysis_summary 必须是 dict")
        if not isinstance(evidence_summary, dict):
            raise ValueError("evidence_summary 必须是 dict")
        if synthesis_summary is not None and not isinstance(synthesis_summary, dict):
            raise ValueError("synthesis_summary 必须是 dict 或 None")

    def _build_prompts(
        self,
        event_context: str,
        analysis_summary: dict[str, Any],
        evidence_summary: dict[str, Any],
        synthesis_summary: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        """构建 planner 的 system/user prompt。"""
        user_prompt = REPORT_PLANNER_USER_TEMPLATE.format(
            event_context=event_context,
            analysis_summary_json=json.dumps(analysis_summary, ensure_ascii=False, indent=2),
            evidence_summary_json=json.dumps(evidence_summary, ensure_ascii=False, indent=2),
            synthesis_summary_json=json.dumps(
                synthesis_summary or {},
                ensure_ascii=False,
                indent=2,
            ),
        )
        return REPORT_PLANNER_SYSTEM_PROMPT, user_prompt

    def parse_output(
        self,
        parsed: dict[str, Any],
        event_context: str,
        analysis_summary: dict[str, Any],
        evidence_summary: dict[str, Any],
        synthesis_summary: dict[str, Any] | None = None,
    ) -> ReportPlan:
        """解析并校验 LLM 输出。"""
        title = str(parsed.get("title", "")).strip() or _default_title(event_context)
        abstract_guidance = (
            str(parsed.get("abstract_guidance", "")).strip()
            or "请概述核心发现、关键证据与研究意义，保持学术中立与可追溯性。"
        )

        raw_sections = parsed.get("sections", [])
        if not isinstance(raw_sections, list):
            raw_sections = []

        normalized_sections = _normalize_sections(raw_sections)
        completed_sections = _ensure_required_sections(
            sections=normalized_sections,
            analysis_summary=analysis_summary,
            evidence_summary=evidence_summary,
            synthesis_summary=synthesis_summary,
        )

        # 重新排序并写回连续 order
        completed_sections.sort(key=lambda sec: sec.order)
        for idx, section in enumerate(completed_sections, start=1):
            section.order = idx

        return ReportPlan(
            title=title,
            abstract_guidance=abstract_guidance,
            sections=completed_sections,
        )


def plan_report(
    event_context: str,
    analysis_summary: dict,
    evidence_summary: dict,
    synthesis_summary: dict[str, Any] | None = None,
    run_mode: str = "standard",
) -> ReportPlan:
    """规划报告结构。"""
    logger.info("plan_report 开始: run_mode={}", run_mode)
    agent = ReportPlannerAgent(run_mode=run_mode)
    plan = agent.plan(
        event_context=event_context,
        analysis_summary=analysis_summary,
        evidence_summary=evidence_summary,
        synthesis_summary=synthesis_summary,
    )
    logger.info("plan_report 完成: sections={}", len(plan.sections))
    return plan


def _normalize_sections(raw_sections: list[Any]) -> list[SectionPlan]:
    """将 LLM 原始 sections 规范化为 SectionPlan 列表。"""
    sections: list[SectionPlan] = []
    seen_ids: set[str] = set()

    for idx, item in enumerate(raw_sections, start=1):
        if not isinstance(item, dict):
            continue

        section_id = str(item.get("section_id", "")).strip() or f"section_{idx}"
        if section_id in seen_ids:
            continue

        title = str(item.get("title", "")).strip() or section_id.replace("_", " ").title()
        description = str(item.get("description", "")).strip() or "围绕本章节主题进行结构化分析并引用证据。"
        data_sources = item.get("data_sources", [])
        if not isinstance(data_sources, list):
            data_sources = []
        data_sources = [str(source).strip() for source in data_sources if str(source).strip()]

        try:
            order = int(item.get("order", idx))
        except (TypeError, ValueError):
            order = idx

        sections.append(
            SectionPlan(
                section_id=section_id,
                title=title,
                description=description,
                data_sources=data_sources,
                order=order,
            )
        )
        seen_ids.add(section_id)

    return sections


def _ensure_required_sections(
    sections: list[SectionPlan],
    analysis_summary: dict[str, Any],
    evidence_summary: dict[str, Any],
    synthesis_summary: dict[str, Any] | None = None,
) -> list[SectionPlan]:
    """补齐必需章节并统一章节顺序。"""
    section_map = {section.section_id: section for section in sections}
    evidence_sections = _extract_evidence_sections(evidence_summary)
    top_targets = _extract_top_targets(analysis_summary)

    required = [
        _required_section_executive(evidence_sections),
        _required_section_methodology(analysis_summary, evidence_sections),
        _required_section_sentiment(evidence_sections),
    ]
    if _is_frame_available(analysis_summary):
        required.append(_required_section_frame(evidence_sections))
    required.extend(_required_section_stance(target, evidence_sections) for target in top_targets)
    if _is_cross_platform_available(synthesis_summary):
        required.append(_required_section_cross_platform(evidence_sections))
    if _is_trend_available(synthesis_summary):
        required.append(_required_section_trend(evidence_sections))
    required.append(_required_section_discussion(top_targets, evidence_sections))
    required.append(_required_section_limitations())

    merged: list[SectionPlan] = []
    order_cursor = 1
    used_ids: set[str] = set()

    for required_section in required:
        existing = section_map.get(required_section.section_id)
        if existing is None:
            section = required_section
        else:
            section = _merge_section(required_section, existing)
        section.order = order_cursor
        merged.append(section)
        used_ids.add(section.section_id)
        order_cursor += 1

    # 保留 LLM 额外章节（排在必需章节后），但过滤语义重复的
    extras = [
        section for section in sections
        if section.section_id not in used_ids
        and section.section_id not in _DUPLICATE_SECTION_IDS
    ]
    extras.sort(key=lambda sec: sec.order)
    for section in extras:
        section.order = order_cursor
        merged.append(section)
        order_cursor += 1

    return merged


# LLM 常生成与必需章节语义重复的章节 ID，需过滤
# key = LLM 生成的多余 section_id，这些已被必需章节覆盖
_DUPLICATE_SECTION_IDS = frozenset({
    "discussion",               # 与 synthesis_discussion 重复
    "limitations",              # 与 limitations_future_work 重复
    "methodology",              # 与 data_methodology 重复
    "research_limitations",     # 与 limitations_future_work 重复
    "comprehensive_discussion", # 与 synthesis_discussion 重复
    "data_and_methodology",     # 与 data_methodology 重复
    "cross_platform_comparison",
    "trend_analysis",
    "frame_analysis",
})


def _merge_section(default: SectionPlan, existing: SectionPlan) -> SectionPlan:
    """合并默认章节与 LLM 章节内容。"""
    return SectionPlan(
        section_id=default.section_id,
        title=existing.title or default.title,
        description=existing.description or default.description,
        data_sources=existing.data_sources or default.data_sources,
        order=default.order,
    )


def _required_section_executive(evidence_sections: set[str]) -> SectionPlan:
    sources = _pick_sources(evidence_sections, preferred=["sentiment_overview"])
    return SectionPlan(
        section_id="executive_summary",
        title="执行摘要",
        description=(
            "概述事件舆论的核心发现：情感主导方向、主要立场分歧与研究意义；"
            "优先引用最高代表性的 Top-K 证据。"
        ),
        data_sources=sources,
        order=1,
    )


def _required_section_methodology(
    analysis_summary: dict[str, Any],
    evidence_sections: set[str],
) -> SectionPlan:
    total_posts = int(analysis_summary.get("total_posts", 0) or 0)
    sample_count = int(analysis_summary.get("sample_count", 0) or 0)
    sources = _pick_sources(evidence_sections, preferred=["sentiment_overview"])
    return SectionPlan(
        section_id="data_methodology",
        title="数据与方法",
        description=(
            f"说明数据来源、样本量与方法流程（total_posts={total_posts}, sample_count={sample_count}）；"
            "说明情感/立场标签体系、证据链构建方式与可复现性。"
        ),
        data_sources=sources,
        order=2,
    )


def _required_section_sentiment(evidence_sections: set[str]) -> SectionPlan:
    return SectionPlan(
        section_id="sentiment_overview",
        title="情感分析结果",
        description=(
            "解释整体情感分布及关键类别差异，识别主导情绪与潜在转折点；"
            "引用 sentiment_overview 的证据链并给出比例解释。"
        ),
        data_sources=_pick_sources(evidence_sections, preferred=["sentiment_overview"]),
        order=3,
    )


def _required_section_stance(target: str, evidence_sections: set[str]) -> SectionPlan:
    section_id = _stance_section_id(target)
    return SectionPlan(
        section_id=section_id,
        title=f"立场分析：{target}",
        description=(
            f"围绕 target='{target}' 分析支持/反对/中立及倾向立场结构，"
            "比较不同立场的证据强度，并指出争议焦点。"
        ),
        data_sources=_pick_sources(evidence_sections, preferred=[section_id]),
        order=0,
    )


def _required_section_frame(evidence_sections: set[str]) -> SectionPlan:
    return SectionPlan(
        section_id="frame_overview",
        title="叙事框架分析",
        description=(
            "识别并比较主要叙事框架（如地缘政治、民族主义、经济利益框架）的分布，"
            "解释不同框架如何组织论证逻辑与价值诉求，并结合证据说明框架间差异。"
        ),
        data_sources=_pick_sources(evidence_sections, preferred=["frame_overview"]),
        order=0,
    )


def _required_section_discussion(top_targets: list[str], evidence_sections: set[str]) -> SectionPlan:
    preferred_sources = ["sentiment_overview"] + [_stance_section_id(target) for target in top_targets[:3]]
    return SectionPlan(
        section_id="synthesis_discussion",
        title="综合讨论",
        description=(
            "综合情感与立场结果，讨论议题结构、潜在传播机制与政策含义；"
            "明确结论边界并保持证据可追溯。"
        ),
        data_sources=_pick_sources(evidence_sections, preferred=preferred_sources),
        order=0,
    )


def _required_section_cross_platform(evidence_sections: set[str]) -> SectionPlan:
    preferred_sources = ["cross_platform_summary", "cross_platform_comparison", "sentiment_overview"]
    return SectionPlan(
        section_id="cross_platform_comparison",
        title="跨平台对比分析",
        description=(
            "比较不同平台在情感分布、立场结构与议题关注上的差异，"
            "说明平台特征及可能成因，避免过度归因。"
        ),
        data_sources=_pick_sources(evidence_sections, preferred=preferred_sources),
        order=0,
    )


def _required_section_trend(evidence_sections: set[str]) -> SectionPlan:
    preferred_sources = ["trend_summary", "trend_analysis", "sentiment_overview"]
    return SectionPlan(
        section_id="trend_analysis",
        title="趋势演变分析",
        description=(
            "按时间段梳理舆论变化路径，识别关键拐点并讨论潜在触发因素；"
            "对触发因素使用审慎表述（如“可能由…触发”）。"
        ),
        data_sources=_pick_sources(evidence_sections, preferred=preferred_sources),
        order=0,
    )


def _required_section_limitations() -> SectionPlan:
    return SectionPlan(
        section_id="limitations_future_work",
        title="研究局限与展望",
        description=(
            "说明数据覆盖、模型偏差、标签主观性与时效性限制；"
            "提出后续扩展方向（跨平台、跨语种、因果识别等）。"
        ),
        data_sources=[],
        order=0,
    )


def _extract_evidence_sections(evidence_summary: dict[str, Any]) -> set[str]:
    raw_sections = evidence_summary.get("sections", [])
    if not isinstance(raw_sections, list):
        return set()
    return {str(section).strip() for section in raw_sections if str(section).strip()}


def _extract_top_targets(analysis_summary: dict[str, Any]) -> list[str]:
    targets = analysis_summary.get("top_targets", [])
    if isinstance(targets, list):
        normalized = [str(target).strip() for target in targets if str(target).strip()]
        if normalized:
            return normalized

    stance_dist = analysis_summary.get("stance_distribution", {})
    if isinstance(stance_dist, dict):
        return [str(key).strip() for key in stance_dist.keys() if str(key).strip()]

    return []


def _is_cross_platform_available(synthesis_summary: dict[str, Any] | None) -> bool:
    if not isinstance(synthesis_summary, dict):
        return False
    if synthesis_summary.get("cross_platform_available") is True:
        return True
    return bool(synthesis_summary.get("cross_platform"))


def _is_frame_available(analysis_summary: dict[str, Any]) -> bool:
    frame_dist = analysis_summary.get("frame_distribution", {})
    if not isinstance(frame_dist, dict):
        return False
    total = 0
    for value in frame_dist.values():
        try:
            total += int(value)
        except (TypeError, ValueError):
            continue
    return total > 0


def _is_trend_available(synthesis_summary: dict[str, Any] | None) -> bool:
    if not isinstance(synthesis_summary, dict):
        return False
    trend_summary = synthesis_summary.get("trend_summary")
    if not isinstance(trend_summary, dict):
        return False

    trend_summary_text = str(trend_summary.get("trend_summary", "")).strip()
    if "数据不足以做趋势分析" in trend_summary_text:
        return False

    trend_meta = synthesis_summary.get("trend_meta", {})
    if isinstance(trend_meta, dict):
        try:
            if int(trend_meta.get("span_days", 0)) >= 3:
                return True
        except (TypeError, ValueError):
            pass

    time_segments = trend_summary.get("time_segments")
    if isinstance(time_segments, list) and len(time_segments) >= 3:
        return True
    return False


def _pick_sources(evidence_sections: set[str], preferred: list[str]) -> list[str]:
    """从可用证据切片中选取 data_sources。"""
    picked = [source for source in preferred if source in evidence_sections]
    if picked:
        return picked
    return preferred[:1] if preferred else []


def _stance_section_id(target: str) -> str:
    safe_target = re.sub(r"\s+", "_", str(target).strip())
    return f"stance_{safe_target}"


def _default_title(event_context: str) -> str:
    head = str(event_context).strip().splitlines()[0] if str(event_context).strip() else "事件"
    return f"{head}舆情分析报告"


__all__ = [
    "SectionPlan",
    "ReportPlan",
    "ReportPlannerAgent",
    "plan_report",
]
