"""Judge Agent — 低置信/分歧裁决仲裁。

审查 Sentiment Agent 和 Stance Agent 对同一条文本（同一 target）的分析结果，
针对 (record_id, label_type, target) 粒度给出最终裁决。

触发条件（满足任一即触发，经济模式除外）：
1. 任一标签 confidence < 0.7
2. 同一 text × 同一 target 逻辑矛盾
3. LLM 输出数量不匹配
4. target 缺失或偏离事件上下文

与 Sentiment/Stance 的关键差异：
- 输入是单条记录 + 两个分析员的结果，不是 texts 批量列表
- 逐条裁决，不走 run_batch
- 同时输出 final_sentiment、final_intensity 和 final_stance
"""

from __future__ import annotations

import json
from typing import Any

from sinopulse.engines.political_analysis.agents.base_agent import (
    AgentResult,
    BaseAgent,
)
from sinopulse.engines.political_analysis.prompts.templates import (
    JUDGE_SYSTEM_PROMPT,
    JUDGE_USER_TEMPLATE,
    PROMPT_VERSION as JUDGE_PROMPT_VERSION,
)
from sinopulse.llm.client import LLMResponse
from sinopulse.utils.logger import logger

# 合法标签集
_SENTIMENT_LABELS = frozenset({
    "strong_positive",
    "positive",
    "neutral",
    "negative",
    "strong_negative",
})
_STANCE_LABELS = frozenset({
    "support",
    "lean_support",
    "neutral",
    "lean_oppose",
    "oppose",
})


class JudgeAgent(BaseAgent):
    """仲裁 Agent。

    裁决粒度：(record_id, label_type, target)。
    每次调用只处理一个 record_id × target 的裁决。
    """

    MODEL_TIER = "heavy"
    AGENT_NAME = "judge_agent"
    PROMPT_VERSION = JUDGE_PROMPT_VERSION
    SYSTEM_PROMPT = JUDGE_SYSTEM_PROMPT
    CONFIDENCE_THRESHOLD = 0.7

    # ------------------------------------------------------------------
    # 触发判断（静态方法，供 engine.py 调用）
    # ------------------------------------------------------------------

    @staticmethod
    def should_trigger(
        sentiment_result: dict[str, Any],
        stance_result: dict[str, Any] | None,
        run_mode: str,
    ) -> bool:
        """判断是否需要对该 (record_id, target) 触发 Judge 裁决。

        Args:
            sentiment_result: {"label": ..., "confidence": ..., "reasoning": ...}
            stance_result: 同上结构，可为 None（表示 stance 缺失该 target）。
            run_mode: "economy" / "standard" / "research"

        Returns:
            True 表示需要触发 Judge。
        """
        # 经济模式永不触发
        if run_mode == "economy":
            return False

        # 研究模式全量触发
        if run_mode == "research":
            return True

        # --- 标准模式：按条件判断 ---

        # 条件 1：任一标签置信度不足
        sent_conf = _safe_confidence(sentiment_result.get("confidence"))
        if sent_conf < JudgeAgent.CONFIDENCE_THRESHOLD:
            return True

        if stance_result is not None:
            stance_conf = _safe_confidence(stance_result.get("confidence"))
            if stance_conf < JudgeAgent.CONFIDENCE_THRESHOLD:
                return True

        # 条件 2：sentiment 与 stance 逻辑矛盾检查
        if stance_result is not None:
            if _is_logically_contradictory(sentiment_result, stance_result):
                return True

        # 条件 4：stance 缺失（target 异常导致 stance 为 None）
        if stance_result is None:
            return True

        # 条件 4：stance target 为空
        if not str(stance_result.get("target", "")).strip():
            return True

        return False

    # ------------------------------------------------------------------
    # BaseAgent 实现
    # ------------------------------------------------------------------

    def validate_input(self, data: dict[str, Any]) -> None:
        """校验裁决输入。"""

        if "record_id" not in data:
            raise ValueError("Judge input 缺少 record_id")
        if not data.get("text"):
            raise ValueError("Judge input 缺少 text")
        if not data.get("target"):
            raise ValueError("Judge input 缺少 target")
        if not data.get("event_context"):
            raise ValueError("Judge input 缺少 event_context")

        sent = data.get("sentiment_result")
        stance = data.get("stance_result")
        if sent is None and stance is None:
            raise ValueError("Judge input 的 sentiment_result 和 stance_result 不能同时为空")

    def build_prompt(self, data: dict[str, Any]) -> tuple[str, str]:
        """构建裁决 prompt。"""

        sentiment_result = data.get("sentiment_result") or {}
        stance_result = data.get("stance_result") or {}

        user_prompt = JUDGE_USER_TEMPLATE.format(
            event_context=data["event_context"],
            target=data["target"],
            text=data["text"],
            sentiment_result_json=json.dumps(sentiment_result, ensure_ascii=False, indent=2),
            stance_result_json=json.dumps(stance_result, ensure_ascii=False, indent=2),
        )
        return JUDGE_SYSTEM_PROMPT, user_prompt

    def parse_output(
        self,
        parsed: dict[str, Any],
        response: LLMResponse,
        input_data: dict[str, Any],
    ) -> AgentResult:
        """解析裁决输出，校验标签合法性。"""

        record_id = input_data["record_id"]
        target = input_data["target"]

        # --- final_sentiment ---
        raw_sentiment = str(parsed.get("final_sentiment", "")).strip().lower()
        sentiment_fallback_used = False
        if raw_sentiment not in _SENTIMENT_LABELS:
            logger.warning(
                "JudgeAgent: record_id=%s 非法 final_sentiment '%s'，"
                "回退到原始 sentiment",
                record_id, parsed.get("final_sentiment"),
            )
            # 回退到输入中的原始 sentiment
            original = (input_data.get("sentiment_result") or {})
            raw_sentiment = str(original.get("label", "neutral")).strip().lower()
            if raw_sentiment not in _SENTIMENT_LABELS:
                raw_sentiment = "neutral"
            sentiment_fallback_used = True

        sent_conf = self._clamp_confidence(
            parsed.get("final_sentiment_confidence", 0.5)
        )
        if sentiment_fallback_used:
            final_intensity = _default_intensity_from_sentiment(raw_sentiment)
        else:
            final_intensity = _safe_intensity(
                parsed.get("final_intensity"),
                fallback=_default_intensity_from_sentiment(raw_sentiment),
            )

        # --- final_stance ---
        raw_stance = str(parsed.get("final_stance", "")).strip().lower()
        if raw_stance not in _STANCE_LABELS:
            logger.warning(
                "JudgeAgent: record_id=%s 非法 final_stance '%s'，"
                "回退到原始 stance",
                record_id, parsed.get("final_stance"),
            )
            original = (input_data.get("stance_result") or {})
            raw_stance = str(original.get("label", "neutral")).strip().lower()
            if raw_stance not in _STANCE_LABELS:
                raw_stance = "neutral"

        stance_conf = self._clamp_confidence(
            parsed.get("final_stance_confidence", 0.5)
        )

        reasoning = str(parsed.get("reasoning", "")).strip()
        override_details = str(parsed.get("override_details", "no_override")).strip()

        result_item = {
            "record_id": record_id,
            "target": target,
            "final_sentiment": raw_sentiment,
            "final_intensity": final_intensity,
            "final_sentiment_confidence": sent_conf,
            "final_stance": raw_stance,
            "final_stance_confidence": stance_conf,
            "reasoning": reasoning,
            "override_details": override_details,
        }

        logger.info(
            "JudgeAgent 裁决完成: record_id=%s, target=%s, "
            "sentiment=%s(intensity=%s, conf=%.2f), stance=%s(%.2f), override=%s",
            record_id, target,
            raw_sentiment, final_intensity, sent_conf,
            raw_stance, stance_conf,
            "yes" if override_details != "no_override" else "no",
        )

        return self._make_result([result_item], response)

    def _resolve_model_tier(self) -> str:
        """Judge 始终用 heavy 模型。"""
        return self.MODEL_TIER


# ----------------------------------------------------------------------
# 模块级工具函数
# ----------------------------------------------------------------------

def _safe_confidence(value: Any) -> float:
    """安全提取 confidence 值，异常时返回 0.0（保守触发）。"""
    try:
        conf = float(value)
        return max(0.0, min(1.0, conf))
    except (TypeError, ValueError):
        return 0.0


def _is_logically_contradictory(
    sentiment: dict[str, Any],
    stance: dict[str, Any],
) -> bool:
    """检查 sentiment 与 stance 在同一 target 上是否存在逻辑矛盾。

    矛盾模式（仅在双方均有较高置信度时判定）：
    - 正面情感（strong_positive/positive）+ 反对立场（lean_oppose/oppose）
    - 负面情感（strong_negative/negative）+ 支持立场（lean_support/support）

    注意：这些组合在讽刺语境下可以并存，因此只在双方 confidence 均 ≥0.7
    且 reasoning 中没有讽刺相关关键词时才判定为矛盾。
    """
    sent_label = str(sentiment.get("label", "")).strip().lower()
    stance_label = str(stance.get("label", "")).strip().lower()
    sent_conf = _safe_confidence(sentiment.get("confidence"))
    stance_conf = _safe_confidence(stance.get("confidence"))

    # 只在双方较确定时才检查矛盾
    if sent_conf < 0.7 or stance_conf < 0.7:
        # 低置信度本身已触发条件 1，无需再判矛盾
        return False

    positive_sentiments = {"strong_positive", "positive"}
    negative_sentiments = {"strong_negative", "negative"}
    support_stances = {"support", "lean_support"}
    oppose_stances = {"oppose", "lean_oppose"}

    contradictory = (
        sent_label in positive_sentiments and stance_label in oppose_stances
    ) or (
        sent_label in negative_sentiments and stance_label in support_stances
    )
    if not contradictory:
        return False

    # 检查 reasoning 中是否有讽刺相关线索（若有则不视为矛盾）
    sarcasm_keywords = ("讽刺", "反讽", "反语", "阴阳", "反串", "嘲讽", "sarcasm", "irony")
    combined_reasoning = (
        str(sentiment.get("reasoning", ""))
        + str(stance.get("reasoning", ""))
    ).lower()

    if any(kw in combined_reasoning for kw in sarcasm_keywords):
        return False

    return True


def _safe_intensity(value: Any, fallback: int = 3) -> int:
    """安全提取 intensity 并约束到 1-5。"""
    try:
        intensity = int(value)
    except (TypeError, ValueError):
        return max(1, min(5, fallback))
    return max(1, min(5, intensity))


def _default_intensity_from_sentiment(sentiment_label: str) -> int:
    """根据情感标签给出默认强度。"""
    if sentiment_label in {"strong_positive", "strong_negative"}:
        return 4
    if sentiment_label == "neutral":
        return 3
    return 3
