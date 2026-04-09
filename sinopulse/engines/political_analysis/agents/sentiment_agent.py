"""Sentiment Agent — 情感五分类。

对中文社交媒体文本进行情感分类
（strong_positive / positive / neutral / negative / strong_negative），
特别关注讽刺、反语、阴阳怪气等中文网络特有表达。

模型层级：
- 经济/标准模式 → light
- 研究模式 → medium
"""

from __future__ import annotations

import json
from typing import Any

from sinopulse.engines.political_analysis.agents.base_agent import (
    AgentResult,
    BaseAgent,
)
from sinopulse.engines.political_analysis.prompts.templates import (
    SENTIMENT_PROMPT_VERSION,
    SENTIMENT_SYSTEM_PROMPT,
    SENTIMENT_USER_TEMPLATE_COMMENT,
    SENTIMENT_USER_TEMPLATE,
)
from sinopulse.engines.political_analysis.skills.poliprompt import enhance_prompt
from sinopulse.llm.client import LLMResponse
from sinopulse.utils.logger import logger


class SentimentAgent(BaseAgent):
    """情感五分类 Agent。

    对每条文本输出 sentiment 标签、intensity（1-5）、
    自动推算的 confidence 和一句话判断依据。
    """

    MODEL_TIER = "light"
    AGENT_NAME = "sentiment_agent"
    PROMPT_VERSION = SENTIMENT_PROMPT_VERSION
    SYSTEM_PROMPT = SENTIMENT_SYSTEM_PROMPT
    VALID_LABELS = frozenset({
        "strong_positive",
        "positive",
        "neutral",
        "negative",
        "strong_negative",
    })

    # ------------------------------------------------------------------
    # 子类实现
    # ------------------------------------------------------------------

    def validate_input(self, data: dict[str, Any]) -> None:
        """校验输入：texts 列表非空，每项含 id 和 content。"""

        texts = data.get("texts")
        if not texts or not isinstance(texts, list):
            raise ValueError("input_data 必须包含非空的 texts 列表")

        for idx, item in enumerate(texts):
            if not isinstance(item, dict):
                raise ValueError(f"texts[{idx}] 必须是 dict，实际: {type(item)}")
            if "id" not in item:
                raise ValueError(f"texts[{idx}] 缺少 id 字段")
            if "content" not in item:
                raise ValueError(f"texts[{idx}] 缺少 content 字段")

        if not data.get("event_context"):
            raise ValueError("input_data 必须包含非空的 event_context")

    def build_prompt(self, data: dict[str, Any]) -> tuple[str, str]:
        """构建情感分析 prompt。"""

        texts = data["texts"]
        # 只传 id 和 content 给 LLM，避免泄漏其他字段
        texts_for_llm = [{"id": t["id"], "content": t["content"]} for t in texts]

        record_type = str(data.get("record_type") or "post").strip().lower()
        if record_type == "comment":
            user_prompt = SENTIMENT_USER_TEMPLATE_COMMENT.format(
                event_context=data["event_context"],
                parent_post_content=str(
                    data.get("parent_post_content") or "（未提供主贴上下文）"
                ).strip(),
                n=len(texts_for_llm),
                texts_json=json.dumps(texts_for_llm, ensure_ascii=False, indent=2),
            )
        else:
            user_prompt = SENTIMENT_USER_TEMPLATE.format(
                event_context=data["event_context"],
                n=len(texts_for_llm),
                texts_json=json.dumps(texts_for_llm, ensure_ascii=False, indent=2),
            )
        system_prompt = enhance_prompt(
            base_prompt=SENTIMENT_SYSTEM_PROMPT,
            agent_type=self.AGENT_NAME,
            event_type=data.get("event_type"),
        )
        return system_prompt, user_prompt

    def parse_output(
        self,
        parsed: dict[str, Any],
        response: LLMResponse,
        input_data: dict[str, Any],
    ) -> AgentResult:
        """解析 LLM 输出，校验标签合法性，非法值 fallback。"""

        raw_results = parsed.get("results", [])
        if not isinstance(raw_results, list):
            logger.warning("SentimentAgent: results 不是 list，尝试包装")
            raw_results = [raw_results] if raw_results else []

        # 构建输入 id 集合，用于检测遗漏
        input_ids = {t["id"] for t in input_data["texts"]}
        seen_ids: set[int] = set()
        validated: list[dict[str, Any]] = []

        for item in raw_results:
            if not isinstance(item, dict):
                continue

            record_id = item.get("id")
            if record_id is None:
                logger.warning("SentimentAgent: 结果缺少 id，跳过: %s", item)
                continue

            intensity = self._clamp_intensity(item.get("intensity", 3))

            # 标签校验与 fallback
            sentiment = str(item.get("sentiment", "")).strip().lower()
            if sentiment not in self.VALID_LABELS:
                logger.warning(
                    "SentimentAgent: id=%s 非法标签 '%s'，fallback 到 neutral",
                    record_id, item.get("sentiment"),
                )
                sentiment = "neutral"
            confidence = self._derive_confidence(sentiment, intensity)

            validated.append({
                "id": record_id,
                "sentiment": sentiment,
                "intensity": intensity,
                "confidence": confidence,
                "reasoning": str(item.get("reasoning", "")).strip() or "",
            })
            seen_ids.add(record_id)

        # 补齐遗漏的 id（LLM 有时会少返回）
        missing_ids = input_ids - seen_ids
        if missing_ids:
            logger.warning(
                "SentimentAgent: LLM 遗漏 %d 条，补齐为 neutral: %s",
                len(missing_ids), missing_ids,
            )
            for mid in missing_ids:
                validated.append({
                    "id": mid,
                    "sentiment": "neutral",
                    "intensity": 3,
                    "confidence": 0.3,
                    "reasoning": "LLM 未返回该条结果，自动补齐",
                })

        return self._make_result(validated, response)

    def _resolve_model_tier(self) -> str:
        """研究模式升级到 medium，其余用 light。"""

        if self.run_mode == "research":
            return "medium"
        return self.MODEL_TIER

    @staticmethod
    def _clamp_intensity(value: Any) -> int:
        """将情感强度约束到 1-5。"""
        try:
            intensity = int(value)
        except (TypeError, ValueError):
            return 3
        return max(1, min(5, intensity))

    @staticmethod
    def _derive_confidence(sentiment: str, intensity: int) -> float:
        """基于标签和强度推算 confidence。"""
        if sentiment in {"strong_positive", "strong_negative"} and intensity >= 4:
            return 0.9
        if sentiment == "neutral":
            return 0.75
        return 0.8
