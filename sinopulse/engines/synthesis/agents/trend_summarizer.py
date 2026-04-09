"""Trend Summarizer Agent。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from typing import Any

from sinopulse.engines.synthesis.prompts.templates import (
    SYNTHESIS_PROMPT_VERSION,
    TREND_SUMMARIZER_SYSTEM_PROMPT,
    TREND_SUMMARIZER_USER_TEMPLATE,
)
from sinopulse.llm.client import LLMClient
from sinopulse.utils.logger import logger

_VALID_PATTERNS = {
    "爆发-衰减型",
    "持续发酵型",
    "波浪型",
    "极化加深型",
    "共识收敛型",
}
_VALID_CONFIDENCE = {"high", "medium", "low"}
_VALID_SENTIMENT = {
    "strong_positive",
    "positive",
    "neutral",
    "negative",
    "strong_negative",
}
_DEFAULT_PATTERN = "波浪型"


@dataclass(slots=True)
class TrendSummaryResult:
    """趋势分析结果。"""

    data: dict[str, Any]
    model_name: str
    prompt_version: str
    total_tokens: int
    is_degraded: bool
    duration_ms: float
    model_tier: str


class TrendSummarizerAgent:
    """按时间序列数据总结舆论演变趋势。"""

    PROMPT_VERSION = SYNTHESIS_PROMPT_VERSION

    def __init__(self, llm_client: LLMClient, run_mode: str = "standard"):
        self.llm = llm_client
        self.run_mode = run_mode

    def run(self, input_data: dict[str, Any]) -> TrendSummaryResult:
        self.validate_input(input_data)
        system_prompt, user_prompt = self.build_prompt(input_data)
        model_tier = self._resolve_model_tier(input_data)

        parsed, response = self.llm.invoke_json(
            model_tier=model_tier,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0,
            seed=input_data.get("seed"),
        )

        data = self.parse_output(parsed)
        logger.info(
            "TrendSummarizerAgent 完成: model_tier={}, model={}, tokens={}, degraded={}, segments={}, turning_points={}",
            model_tier,
            response.model_name,
            response.total_tokens,
            response.is_degraded,
            len(data.get("time_segments", [])),
            len(data.get("turning_points", [])),
        )
        return TrendSummaryResult(
            data=data,
            model_name=response.model_name,
            prompt_version=self.PROMPT_VERSION,
            total_tokens=response.total_tokens,
            is_degraded=response.is_degraded,
            duration_ms=response.duration_ms,
            model_tier=model_tier,
        )

    @staticmethod
    def validate_input(data: dict[str, Any]) -> None:
        event_context = str(data.get("event_context") or "").strip()
        if not event_context:
            raise ValueError("input_data.event_context 不能为空")

        time_series = data.get("time_series")
        if not isinstance(time_series, list) or not time_series:
            raise ValueError("input_data.time_series 必须是非空 list")

        period_samples = data.get("period_samples")
        if period_samples is None or not isinstance(period_samples, dict):
            raise ValueError("input_data.period_samples 必须是 dict")

    @staticmethod
    def build_prompt(data: dict[str, Any]) -> tuple[str, str]:
        user_prompt = TREND_SUMMARIZER_USER_TEMPLATE.format(
            event_context=data["event_context"],
            time_series_json=json.dumps(
                data["time_series"], ensure_ascii=False, indent=2
            ),
            period_samples_json=json.dumps(
                data["period_samples"], ensure_ascii=False, indent=2
            ),
        )
        return TREND_SUMMARIZER_SYSTEM_PROMPT, user_prompt

    @staticmethod
    def parse_output(parsed: dict[str, Any]) -> dict[str, Any]:
        trend_summary = str(parsed.get("trend_summary", "")).strip()
        if not trend_summary:
            trend_summary = "趋势分析已完成，但摘要信息不足。"

        time_segments: list[dict[str, Any]] = []
        raw_segments = parsed.get("time_segments")
        if isinstance(raw_segments, list):
            for item in raw_segments:
                if not isinstance(item, dict):
                    continue
                period = str(item.get("period", "")).strip()
                if not period:
                    continue
                try:
                    volume = max(0, int(item.get("volume", 0)))
                except (TypeError, ValueError):
                    volume = 0
                dominant_sentiment = str(item.get("dominant_sentiment", "")).strip()
                if dominant_sentiment not in _VALID_SENTIMENT:
                    dominant_sentiment = "neutral"
                dominant_stance = str(item.get("dominant_stance", "")).strip() or "neutral"
                key_observation = str(item.get("key_observation", "")).strip()
                if not key_observation:
                    key_observation = "该时段讨论活跃度与情绪分布存在波动。"

                time_segments.append(
                    {
                        "period": period,
                        "volume": volume,
                        "dominant_sentiment": dominant_sentiment,
                        "dominant_stance": dominant_stance,
                        "key_observation": key_observation,
                    }
                )

        turning_points: list[dict[str, Any]] = []
        raw_points = parsed.get("turning_points")
        if isinstance(raw_points, list):
            for item in raw_points:
                if not isinstance(item, dict):
                    continue
                point_date = str(item.get("date", "")).strip()
                description = str(item.get("description", "")).strip()
                if not point_date or not description:
                    continue
                before = str(item.get("before", "")).strip() or "拐点前状态不明确"
                after = str(item.get("after", "")).strip() or "拐点后状态不明确"
                trigger = str(item.get("possible_trigger", "")).strip() or "可能由外部事件触发（推测）"
                confidence = str(item.get("confidence", "medium")).strip().lower()
                if confidence not in _VALID_CONFIDENCE:
                    confidence = "medium"
                turning_points.append(
                    {
                        "date": point_date,
                        "description": description,
                        "before": before,
                        "after": after,
                        "possible_trigger": trigger,
                        "confidence": confidence,
                    }
                )

        evolution_pattern = str(parsed.get("evolution_pattern", "")).strip()
        if evolution_pattern not in _VALID_PATTERNS:
            evolution_pattern = _DEFAULT_PATTERN

        pattern_explanation = str(parsed.get("pattern_explanation", "")).strip()
        if not pattern_explanation:
            pattern_explanation = "当前样本显示舆论随事件进展存在阶段性波动，需持续观测。"

        return {
            "trend_summary": trend_summary,
            "time_segments": time_segments,
            "turning_points": turning_points,
            "evolution_pattern": evolution_pattern,
            "pattern_explanation": pattern_explanation,
        }

    def _resolve_model_tier(self, input_data: dict[str, Any]) -> str:
        """默认 medium，数据复杂度高时升级 heavy。"""
        time_series = input_data.get("time_series", [])
        if not isinstance(time_series, list):
            return "medium"

        segment_count = len(time_series)
        total_volume = 0
        for item in time_series:
            if not isinstance(item, dict):
                continue
            try:
                total_volume += max(0, int(item.get("volume", 0)))
            except (TypeError, ValueError):
                continue

        span_days = self._estimate_span_days(time_series)
        if segment_count >= 8 or total_volume >= 300 or span_days >= 21:
            return "heavy"
        return "medium"

    @staticmethod
    def _estimate_span_days(time_series: list[dict[str, Any]]) -> int:
        points: list[date] = []
        for item in time_series:
            if not isinstance(item, dict):
                continue
            period = str(item.get("period", "")).strip()
            if not period:
                continue
            # 支持 "YYYY-MM-DD" 或 "YYYY-MM-DD 至 YYYY-MM-DD"
            start_text = period.split("至", 1)[0].strip()
            try:
                points.append(date.fromisoformat(start_text))
            except ValueError:
                continue
        if len(points) < 2:
            return 0
        return (max(points) - min(points)).days
