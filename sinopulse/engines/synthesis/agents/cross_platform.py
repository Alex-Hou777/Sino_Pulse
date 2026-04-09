"""Cross-Platform Analyzer Agent。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from sinopulse.engines.synthesis.prompts.templates import (
    CROSS_PLATFORM_SYSTEM_PROMPT,
    CROSS_PLATFORM_USER_TEMPLATE,
    SYNTHESIS_PROMPT_VERSION,
)
from sinopulse.llm.client import LLMClient, LLMResponse
from sinopulse.utils.logger import logger

_VALID_SIGNIFICANCE = {"high", "medium", "low"}
_MIN_DIMENSIONS = 3
_DEFAULT_DIMENSION_NAMES = [
    "情感分布差异",
    "立场分布差异",
    "议题焦点差异",
]


@dataclass(slots=True)
class CrossPlatformResult:
    """跨平台分析结果。"""

    data: dict[str, Any]
    model_name: str
    prompt_version: str
    total_tokens: int
    is_degraded: bool
    duration_ms: float


class CrossPlatformAgent:
    """跨平台舆论对比分析 Agent。"""

    MODEL_TIER = "heavy"
    PROMPT_VERSION = SYNTHESIS_PROMPT_VERSION

    def __init__(self, llm_client: LLMClient, run_mode: str = "standard"):
        self.llm = llm_client
        self.run_mode = run_mode

    def run(self, input_data: dict[str, Any]) -> CrossPlatformResult:
        """执行跨平台对比分析。"""
        self.validate_input(input_data)
        system_prompt, user_prompt = self.build_prompt(input_data)

        parsed, response = self.llm.invoke_json(
            model_tier=self.MODEL_TIER,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0,
            seed=input_data.get("seed"),
        )
        data = self.parse_output(parsed, response, input_data)

        logger.info(
            "CrossPlatformAgent 完成: model={}, tokens={}, degraded={}, dimensions={}, divergences={}",
            response.model_name,
            response.total_tokens,
            response.is_degraded,
            len(data.get("dimensions", [])),
            len(data.get("key_divergences", [])),
        )
        return CrossPlatformResult(
            data=data,
            model_name=response.model_name,
            prompt_version=self.PROMPT_VERSION,
            total_tokens=response.total_tokens,
            is_degraded=response.is_degraded,
            duration_ms=response.duration_ms,
        )

    @staticmethod
    def validate_input(data: dict[str, Any]) -> None:
        """校验输入完整性。"""
        event_context = str(data.get("event_context") or "").strip()
        if not event_context:
            raise ValueError("input_data.event_context 不能为空")

        platform_results = data.get("platform_results")
        if not isinstance(platform_results, dict) or not platform_results:
            raise ValueError("input_data.platform_results 必须是非空 dict")

        if len(platform_results) < 2:
            raise ValueError("跨平台分析至少需要 2 个平台数据")

        platform_samples = data.get("platform_samples")
        if platform_samples is None:
            raise ValueError("input_data.platform_samples 不能为空")
        if not isinstance(platform_samples, dict):
            raise ValueError("input_data.platform_samples 必须是 dict")

    @staticmethod
    def build_prompt(data: dict[str, Any]) -> tuple[str, str]:
        """构建 Prompt。"""
        user_prompt = CROSS_PLATFORM_USER_TEMPLATE.format(
            event_context=data["event_context"],
            platform_results_json=json.dumps(
                data["platform_results"], ensure_ascii=False, indent=2
            ),
            platform_samples_json=json.dumps(
                data["platform_samples"], ensure_ascii=False, indent=2
            ),
        )
        return CROSS_PLATFORM_SYSTEM_PROMPT, user_prompt

    def parse_output(
        self,
        parsed: dict[str, Any],
        response: LLMResponse,
        input_data: dict[str, Any],
    ) -> dict[str, Any]:
        """解析并归一化 LLM 输出。"""
        normalized: dict[str, Any] = {
            "cross_platform_summary": str(
                parsed.get("cross_platform_summary", "")
            ).strip(),
            "dimensions": self._normalize_dimensions(
                parsed.get("dimensions"),
                list(input_data.get("platform_results", {}).keys()),
            ),
            "key_divergences": self._normalize_divergences(
                parsed.get("key_divergences"),
                list(input_data.get("platform_results", {}).keys()),
            ),
            "limitations": str(parsed.get("limitations", "")).strip(),
        }

        if not normalized["cross_platform_summary"]:
            normalized["cross_platform_summary"] = "跨平台对比已完成，但摘要信息不足。"

        if not normalized["limitations"]:
            normalized["limitations"] = "样本量与平台覆盖存在差异，结论需结合数据范围解释。"

        return normalized

    def _normalize_dimensions(
        self,
        raw_dimensions: Any,
        platform_names: list[str],
    ) -> list[dict[str, Any]]:
        dimensions: list[dict[str, Any]] = []
        if isinstance(raw_dimensions, list):
            for item in raw_dimensions:
                if not isinstance(item, dict):
                    continue
                dimension = str(item.get("dimension", "")).strip()
                findings = str(item.get("findings", "")).strip()
                if not dimension or not findings:
                    continue

                platform_comparison = item.get("platform_comparison")
                if not isinstance(platform_comparison, dict):
                    platform_comparison = {}
                normalized_comparison = {
                    str(k).strip(): str(v).strip()
                    for k, v in platform_comparison.items()
                    if str(k).strip() and str(v).strip()
                }
                if not normalized_comparison:
                    normalized_comparison = {
                        platform: "该维度样本不足，暂无法形成稳定比较结论。"
                        for platform in platform_names
                    }

                significance = str(item.get("significance", "medium")).strip().lower()
                if significance not in _VALID_SIGNIFICANCE:
                    significance = "medium"

                dimensions.append(
                    {
                        "dimension": dimension,
                        "findings": findings,
                        "platform_comparison": normalized_comparison,
                        "significance": significance,
                    }
                )

        if len(dimensions) >= _MIN_DIMENSIONS:
            return dimensions

        existing = {d["dimension"] for d in dimensions}
        for name in _DEFAULT_DIMENSION_NAMES:
            if len(dimensions) >= _MIN_DIMENSIONS:
                break
            if name in existing:
                continue
            dimensions.append(
                {
                    "dimension": name,
                    "findings": "当前样本对该维度的区分度有限，需结合更多平台数据复核。",
                    "platform_comparison": {
                        platform: "样本量有限，观察到趋势但统计稳健性不足。"
                        for platform in platform_names
                    },
                    "significance": "low",
                }
            )
        return dimensions

    @staticmethod
    def _normalize_divergences(
        raw_divergences: Any,
        platform_names: list[str],
    ) -> list[dict[str, Any]]:
        divergences: list[dict[str, Any]] = []
        if isinstance(raw_divergences, list):
            for item in raw_divergences:
                if not isinstance(item, dict):
                    continue
                description = str(item.get("description", "")).strip()
                explanation = str(item.get("possible_explanation", "")).strip()
                platforms = item.get("platforms_involved")
                if not isinstance(platforms, list):
                    platforms = []
                normalized_platforms = [
                    str(platform).strip()
                    for platform in platforms
                    if str(platform).strip()
                ]
                if not description:
                    continue
                if not normalized_platforms:
                    normalized_platforms = platform_names[:]
                if not explanation:
                    explanation = "可能与平台用户画像和内容分发机制差异有关。"

                divergences.append(
                    {
                        "description": description,
                        "platforms_involved": normalized_platforms,
                        "possible_explanation": explanation,
                    }
                )

        if divergences:
            return divergences
        if not platform_names:
            platform_names = ["unknown"]
        return [
            {
                "description": "平台间差异存在但尚不足以形成单一显著分歧。",
                "platforms_involved": platform_names,
                "possible_explanation": "样本规模与平台覆盖限制了可解释性。",
            }
        ]
