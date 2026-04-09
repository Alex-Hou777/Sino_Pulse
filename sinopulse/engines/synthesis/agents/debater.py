"""辩论参与者 Agent。

Round 1：从指定维度进行独立分析（medium 模型）。
Round 2：对其他参与者的分析进行交叉质疑（heavy 模型）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from sinopulse.engines.synthesis.prompts.templates import (
    CROSS_EXAMINATION_SYSTEM_PROMPT,
    CROSS_EXAMINATION_USER_TEMPLATE,
    DEBATER_SYSTEM_PROMPT,
    DEBATER_USER_TEMPLATE,
    SYNTHESIS_PROMPT_VERSION,
)
from sinopulse.llm.client import LLMClient
from sinopulse.utils.logger import logger

_VALID_CONFIDENCE = {"high", "medium", "low"}
_VALID_EXAM_TYPES = {"data", "logic", "perspective", "counterexample"}


@dataclass(slots=True)
class DebaterResult:
    """Round 1 独立分析结果。"""

    dimension: str
    data: dict[str, Any]
    model_name: str
    prompt_version: str
    total_tokens: int
    duration_ms: float


@dataclass(slots=True)
class ExaminationResult:
    """Round 2 交叉质疑结果。"""

    examiner_dimension: str
    examined_dimension: str
    data: dict[str, Any]
    model_name: str
    prompt_version: str
    total_tokens: int
    duration_ms: float


class DebaterAgent:
    """辩论参与者，可执行独立分析和交叉质疑。"""

    ANALYSIS_TIER = "medium"
    EXAMINATION_TIER = "heavy"
    PROMPT_VERSION = SYNTHESIS_PROMPT_VERSION

    def __init__(
        self,
        llm_client: LLMClient,
        dimension: str,
        run_mode: str = "standard",
    ):
        self.llm = llm_client
        self.dimension = dimension
        self.run_mode = run_mode

    # ── Round 1：独立分析 ──

    def run_analysis(self, input_data: dict[str, Any]) -> DebaterResult:
        """执行独立分析（Round 1）。"""
        self._validate_analysis_input(input_data)

        system_prompt = DEBATER_SYSTEM_PROMPT.format(
            analysis_dimension=self.dimension,
        )
        user_prompt = DEBATER_USER_TEMPLATE.format(
            event_context=input_data["event_context"],
            analysis_dimension=self.dimension,
            analysis_data_json=json.dumps(
                input_data["analysis_data"], ensure_ascii=False, indent=2
            ),
            samples_json=json.dumps(
                input_data["samples"], ensure_ascii=False, indent=2
            ),
        )

        parsed, response = self.llm.invoke_json(
            model_tier=self.ANALYSIS_TIER,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0,
            seed=input_data.get("seed"),
        )

        data = self._normalize_analysis_output(parsed)

        logger.info(
            "DebaterAgent 分析完成: dimension={}, findings={}, tokens={}",
            self.dimension,
            len(data.get("findings", [])),
            response.total_tokens,
        )

        return DebaterResult(
            dimension=self.dimension,
            data=data,
            model_name=response.model_name,
            prompt_version=self.PROMPT_VERSION,
            total_tokens=response.total_tokens,
            duration_ms=response.duration_ms,
        )

    # ── Round 2：交叉质疑 ──

    def run_examination(self, input_data: dict[str, Any]) -> ExaminationResult:
        """执行交叉质疑（Round 2）。"""
        self._validate_examination_input(input_data)

        examined_dimension = str(input_data["examined_dimension"])

        system_prompt = CROSS_EXAMINATION_SYSTEM_PROMPT
        user_prompt = CROSS_EXAMINATION_USER_TEMPLATE.format(
            event_context=input_data["event_context"],
            your_dimension=self.dimension,
            examined_dimension=examined_dimension,
            examined_findings_json=json.dumps(
                input_data["examined_findings"], ensure_ascii=False, indent=2
            ),
        )

        parsed, response = self.llm.invoke_json(
            model_tier=self.EXAMINATION_TIER,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0,
            seed=input_data.get("seed"),
        )

        data = self._normalize_examination_output(parsed, examined_dimension)

        logger.info(
            "DebaterAgent 质疑完成: examiner={}, examined={}, challenges={}, tokens={}",
            self.dimension,
            examined_dimension,
            len(data.get("examinations", [])),
            response.total_tokens,
        )

        return ExaminationResult(
            examiner_dimension=self.dimension,
            examined_dimension=examined_dimension,
            data=data,
            model_name=response.model_name,
            prompt_version=self.PROMPT_VERSION,
            total_tokens=response.total_tokens,
            duration_ms=response.duration_ms,
        )

    # ── 校验 ──

    @staticmethod
    def _validate_analysis_input(input_data: dict[str, Any]) -> None:
        if not input_data.get("event_context"):
            raise ValueError("缺少 event_context")
        if not input_data.get("analysis_data"):
            raise ValueError("缺少 analysis_data")
        if not input_data.get("samples"):
            raise ValueError("缺少 samples")

    @staticmethod
    def _validate_examination_input(input_data: dict[str, Any]) -> None:
        if not input_data.get("event_context"):
            raise ValueError("缺少 event_context")
        if not input_data.get("examined_dimension"):
            raise ValueError("缺少 examined_dimension")
        if not input_data.get("examined_findings"):
            raise ValueError("缺少 examined_findings")

    # ── 输出规范化 ──

    def _normalize_analysis_output(self, parsed: dict) -> dict[str, Any]:
        findings = parsed.get("findings") or []
        if not isinstance(findings, list):
            findings = []

        normalized_findings = []
        for f in findings[:5]:
            if not isinstance(f, dict):
                continue
            normalized_findings.append(
                {
                    "claim": str(f.get("claim") or "").strip(),
                    "evidence": str(f.get("evidence") or "").strip(),
                    "confidence": str(f.get("confidence") or "medium").strip()
                    if str(f.get("confidence") or "").strip() in _VALID_CONFIDENCE
                    else "medium",
                    "needs_verification": bool(f.get("needs_verification", False)),
                    "potential_counterargument": (
                        str(f["potential_counterargument"]).strip()
                        if f.get("potential_counterargument")
                        else None
                    ),
                }
            )

        blind_spots = parsed.get("blind_spots") or []
        if not isinstance(blind_spots, list):
            blind_spots = []
        blind_spots = [str(s).strip() for s in blind_spots if str(s).strip()]

        return {
            "dimension": self.dimension,
            "findings": normalized_findings,
            "blind_spots": blind_spots,
        }

    @staticmethod
    def _normalize_examination_output(
        parsed: dict, examined_dimension: str
    ) -> dict[str, Any]:
        examinations = parsed.get("examinations") or []
        if not isinstance(examinations, list):
            examinations = []

        normalized_exams = []
        for e in examinations:
            if not isinstance(e, dict):
                continue
            exam_type = str(e.get("examination_type") or "perspective").strip()
            if exam_type not in _VALID_EXAM_TYPES:
                exam_type = "perspective"
            normalized_exams.append(
                {
                    "target_claim": str(e.get("target_claim") or "").strip(),
                    "examination_type": exam_type,
                    "challenge": str(e.get("challenge") or "").strip(),
                    "suggested_revision": (
                        str(e["suggested_revision"]).strip()
                        if e.get("suggested_revision")
                        else None
                    ),
                }
            )

        agreements = parsed.get("agreements") or []
        if not isinstance(agreements, list):
            agreements = []
        agreements = [str(a).strip() for a in agreements if str(a).strip()]

        new_insights = parsed.get("new_insights") or []
        if not isinstance(new_insights, list):
            new_insights = []
        new_insights = [str(n).strip() for n in new_insights if str(n).strip()]

        return {
            "examined_dimension": examined_dimension,
            "examinations": normalized_exams,
            "agreements": agreements,
            "new_insights": new_insights,
        }
