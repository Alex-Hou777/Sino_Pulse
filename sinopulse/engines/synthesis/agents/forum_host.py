"""ForumHost 辩论主持人 Agent。

编排 3 轮辩论流程：
  Round 1 — 3 个 Debater 独立分析（情感/立场/议题）
  Round 2 — 交叉质疑（每个 Debater 审阅其他 2 位）
  Round 3 — Forum Host 综合裁决
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from sinopulse.engines.synthesis.agents.debater import (
    DebaterAgent,
    DebaterResult,
    ExaminationResult,
)
from sinopulse.engines.synthesis.prompts.templates import (
    FORUM_HOST_SYSTEM_PROMPT,
    FORUM_HOST_USER_TEMPLATE,
    SYNTHESIS_PROMPT_VERSION,
)
from sinopulse.llm.client import LLMClient
from sinopulse.utils.logger import logger

_VALID_EVIDENCE_STRENGTH = {"strong", "moderate", "limited"}
_DEBATE_DIMENSIONS = ["情感分析（sentiment）", "立场分析（stance）", "议题分析（topic）"]


@dataclass(slots=True)
class ForumResult:
    """3 轮辩论的完整结果。"""

    round_1_findings: list[dict[str, Any]]
    round_2_examinations: list[dict[str, Any]]
    round_3_synthesis: dict[str, Any]
    total_tokens: int
    total_duration_ms: float
    model_names: list[str]
    prompt_version: str
    is_degraded: bool


class ForumHostAgent:
    """辩论主持人，编排并执行完整的 3 轮辩论流程。"""

    HOST_TIER = "heavy"
    PROMPT_VERSION = SYNTHESIS_PROMPT_VERSION

    def __init__(self, llm_client: LLMClient, run_mode: str = "standard"):
        self.llm = llm_client
        self.run_mode = run_mode

    def run(self, input_data: dict[str, Any]) -> ForumResult:
        """执行完整 3 轮辩论。

        input_data 必须包含:
          - event_context: str
          - analysis_data: dict (平台聚合分析结果)
          - samples: list[dict] (代表性样本)
          - seed: int | None (可选)
        """
        self._validate_input(input_data)

        event_context = input_data["event_context"]
        analysis_data = input_data["analysis_data"]
        samples = input_data["samples"]
        seed = input_data.get("seed")

        total_tokens = 0
        total_duration = 0.0
        model_names: list[str] = []

        # ── Round 1：独立分析 ──
        logger.info("Forum 辩论 Round 1 开始：3 位 Debater 独立分析")
        debaters: list[DebaterAgent] = []
        round_1_results: list[DebaterResult] = []

        for dimension in _DEBATE_DIMENSIONS:
            debater = DebaterAgent(
                llm_client=self.llm,
                dimension=dimension,
                run_mode=self.run_mode,
            )
            debaters.append(debater)
            result = debater.run_analysis(
                {
                    "event_context": event_context,
                    "analysis_data": analysis_data,
                    "samples": samples,
                    "seed": seed,
                }
            )
            round_1_results.append(result)
            total_tokens += result.total_tokens
            total_duration += result.duration_ms
            model_names.append(result.model_name)

        round_1_findings = [r.data for r in round_1_results]

        # ── Round 2：交叉质疑 ──
        logger.info("Forum 辩论 Round 2 开始：交叉质疑")
        round_2_results: list[ExaminationResult] = []

        for i, debater in enumerate(debaters):
            for j, other_result in enumerate(round_1_results):
                if i == j:
                    continue
                exam_result = debater.run_examination(
                    {
                        "event_context": event_context,
                        "examined_dimension": other_result.dimension,
                        "examined_findings": other_result.data,
                        "seed": seed,
                    }
                )
                round_2_results.append(exam_result)
                total_tokens += exam_result.total_tokens
                total_duration += exam_result.duration_ms
                model_names.append(exam_result.model_name)

        round_2_examinations = [r.data for r in round_2_results]

        # ── Round 3：综合裁决 ──
        logger.info("Forum 辩论 Round 3 开始：综合裁决")

        user_prompt = FORUM_HOST_USER_TEMPLATE.format(
            event_context=event_context,
            all_findings_json=json.dumps(
                round_1_findings, ensure_ascii=False, indent=2
            ),
            all_examinations_json=json.dumps(
                round_2_examinations, ensure_ascii=False, indent=2
            ),
        )

        parsed, response = self.llm.invoke_json(
            model_tier=self.HOST_TIER,
            system_prompt=FORUM_HOST_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0,
            seed=seed,
        )
        total_tokens += response.total_tokens
        total_duration += response.duration_ms
        model_names.append(response.model_name)

        round_3_synthesis = self._normalize_host_output(parsed)

        logger.info(
            "Forum 辩论完成: total_tokens={}, consensus={}, contested={}, duration_ms={:.0f}",
            total_tokens,
            len(round_3_synthesis.get("consensus_findings", [])),
            len(round_3_synthesis.get("contested_findings", [])),
            total_duration,
        )

        return ForumResult(
            round_1_findings=round_1_findings,
            round_2_examinations=round_2_examinations,
            round_3_synthesis=round_3_synthesis,
            total_tokens=total_tokens,
            total_duration_ms=total_duration,
            model_names=list(dict.fromkeys(model_names)),
            prompt_version=self.PROMPT_VERSION,
            is_degraded=False,
        )

    @staticmethod
    def _validate_input(input_data: dict[str, Any]) -> None:
        if not input_data.get("event_context"):
            raise ValueError("缺少 event_context")
        if not input_data.get("analysis_data"):
            raise ValueError("缺少 analysis_data")
        if not input_data.get("samples"):
            raise ValueError("缺少 samples")

    @staticmethod
    def _normalize_host_output(parsed: dict) -> dict[str, Any]:
        """规范化 Forum Host 裁决输出。"""

        # consensus_findings
        consensus = parsed.get("consensus_findings") or []
        if not isinstance(consensus, list):
            consensus = []
        normalized_consensus = []
        for c in consensus:
            if not isinstance(c, dict):
                continue
            strength = str(c.get("evidence_strength") or "moderate").strip()
            if strength not in _VALID_EVIDENCE_STRENGTH:
                strength = "moderate"
            dims = c.get("supporting_dimensions") or []
            if not isinstance(dims, list):
                dims = []
            normalized_consensus.append(
                {
                    "finding": str(c.get("finding") or "").strip(),
                    "supporting_dimensions": [str(d).strip() for d in dims],
                    "evidence_strength": strength,
                }
            )

        # contested_findings
        contested = parsed.get("contested_findings") or []
        if not isinstance(contested, list):
            contested = []
        normalized_contested = []
        for cf in contested:
            if not isinstance(cf, dict):
                continue
            for_args = cf.get("for_arguments") or []
            if not isinstance(for_args, list):
                for_args = []
            against_args = cf.get("against_arguments") or []
            if not isinstance(against_args, list):
                against_args = []
            normalized_contested.append(
                {
                    "finding": str(cf.get("finding") or "").strip(),
                    "for_arguments": [str(a).strip() for a in for_args],
                    "against_arguments": [str(a).strip() for a in against_args],
                    "host_assessment": str(cf.get("host_assessment") or "").strip(),
                }
            )

        # revised_findings
        revised = parsed.get("revised_findings") or []
        if not isinstance(revised, list):
            revised = []
        normalized_revised = []
        for r in revised:
            if not isinstance(r, dict):
                continue
            normalized_revised.append(
                {
                    "original_claim": str(r.get("original_claim") or "").strip(),
                    "revision": str(r.get("revision") or "").strip(),
                    "revision_reason": str(r.get("revision_reason") or "").strip(),
                }
            )

        return {
            "consensus_findings": normalized_consensus,
            "contested_findings": normalized_contested,
            "revised_findings": normalized_revised,
            "overall_synthesis": str(
                parsed.get("overall_synthesis") or ""
            ).strip(),
            "methodology_note": str(
                parsed.get("methodology_note") or ""
            ).strip(),
        }
