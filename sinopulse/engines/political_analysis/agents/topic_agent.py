"""Topic Agent — 议题识别。

对中文社交媒体文本识别其讨论的核心子议题，
每条文本输出 1-2 个 topic 标签（可包含 other:xxx）。

模型层级：
- economy/standard/research 均使用 light（分类任务）
"""

from __future__ import annotations

import json
from typing import Any, Callable

from sinopulse.engines.political_analysis.agents.base_agent import (
    AgentResult,
    BaseAgent,
)
from sinopulse.engines.political_analysis.prompts.templates import (
    TOPIC_PROMPT_VERSION,
    TOPIC_SYSTEM_PROMPT,
    TOPIC_USER_TEMPLATE,
)
from sinopulse.engines.political_analysis.skills.poliprompt import enhance_prompt
from sinopulse.llm.client import LLMResponse
from sinopulse.utils.logger import logger

# 至少覆盖 80% 输入 id，否则触发 LLMClient 内部重试
_ID_COVERAGE_THRESHOLD = 0.8

# 每条文本最多保留 2 个 topic
_MAX_TOPICS_PER_TEXT = 2

# 限制事件内 other:* 变体数量，避免标签碎片化
_MAX_OTHER_VARIANTS = 3

_DEFAULT_TOPIC = "public_opinion"

_VALID_TOPICS = frozenset({
    "economic_impact",
    "tech_competition",
    "military_security",
    "diplomatic_relations",
    "domestic_politics",
    "nationalism",
    "public_opinion",
    "human_rights",
    "environment_energy",
    "cultural_exchange",
    "financial_markets",
    "supply_chain",
    "territorial_sovereignty",
    "media_propaganda",
    "historical_comparison",
})


class TopicAgent(BaseAgent):
    """议题识别 Agent。"""

    MODEL_TIER = "medium"
    AGENT_NAME = "topic_agent"
    PROMPT_VERSION = TOPIC_PROMPT_VERSION
    SYSTEM_PROMPT = TOPIC_SYSTEM_PROMPT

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
        """构建 topic 分析 prompt。"""
        texts = data["texts"]
        texts_for_llm = [{"id": t["id"], "content": t["content"]} for t in texts]

        user_prompt = TOPIC_USER_TEMPLATE.format(
            event_context=data["event_context"],
            n=len(texts_for_llm),
            texts_json=json.dumps(texts_for_llm, ensure_ascii=False, indent=2),
        )
        system_prompt = enhance_prompt(
            base_prompt=TOPIC_SYSTEM_PROMPT,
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
        """解析 LLM 输出，按每条文本 1-2 个 topic 展平输出。"""
        raw_results = parsed.get("results", [])
        if not isinstance(raw_results, list):
            logger.warning("TopicAgent: results 不是 list，尝试包装")
            raw_results = [raw_results] if raw_results else []

        input_ids = {t["id"] for t in input_data["texts"]}
        seen_ids: set[int] = set()
        per_id: dict[int, dict[str, dict[str, Any]]] = {}

        # 收集并限制 other:* 变体
        allowed_other_topics = self._collect_allowed_other_topics(raw_results)

        for item in raw_results:
            if not isinstance(item, dict):
                continue

            record_id = item.get("id")
            if record_id is None:
                logger.warning("TopicAgent: 结果缺少 id，跳过: %s", item)
                continue

            raw_topics = item.get("topics")
            if isinstance(raw_topics, dict):
                raw_topics = [raw_topics]
            if not isinstance(raw_topics, list):
                raw_topics = []

            topic_items = self._normalize_topics(raw_topics, allowed_other_topics)
            if not topic_items:
                topic_items = [{
                    "topic": _DEFAULT_TOPIC,
                    "confidence": 0.3,
                    "reasoning": "LLM 未返回有效 topic，自动补齐",
                }]

            topic_map = per_id.setdefault(record_id, {})
            for topic_item in topic_items[:_MAX_TOPICS_PER_TEXT]:
                topic_key = topic_item["topic"]
                existing = topic_map.get(topic_key)
                if existing is None or topic_item["confidence"] > existing["confidence"]:
                    topic_map[topic_key] = topic_item

            seen_ids.add(record_id)

        # 补齐遗漏 id
        missing_ids = input_ids - seen_ids
        if missing_ids:
            logger.warning(
                "TopicAgent: LLM 遗漏 %d 条，补齐默认 topic: %s",
                len(missing_ids),
                missing_ids,
            )
            for mid in missing_ids:
                per_id[mid] = {
                    _DEFAULT_TOPIC: {
                        "topic": _DEFAULT_TOPIC,
                        "confidence": 0.3,
                        "reasoning": "LLM 未返回该条结果，自动补齐",
                    }
                }

        # 展平输出：每个 topic 一行
        flattened: list[dict[str, Any]] = []
        for record_id, topics_map in per_id.items():
            ranked_topics = sorted(
                topics_map.values(),
                key=lambda x: x["confidence"],
                reverse=True,
            )[:_MAX_TOPICS_PER_TEXT]
            for topic_item in ranked_topics:
                flattened.append({
                    "id": record_id,
                    "topic": topic_item["topic"],
                    "confidence": topic_item["confidence"],
                    "reasoning": topic_item["reasoning"],
                })

        return self._make_result(flattened, response)

    def _get_validator(self, input_data: dict[str, Any]) -> Callable[[dict], bool] | None:
        """校验返回结果至少覆盖 80% 输入 id。"""
        expected_ids = {t.get("id") for t in input_data.get("texts", []) if isinstance(t, dict)}
        expected_ids.discard(None)
        if not expected_ids:
            return None

        def validator(parsed: dict) -> bool:
            results = parsed.get("results", [])
            if not isinstance(results, list):
                return False

            returned_ids = {
                item.get("id")
                for item in results
                if isinstance(item, dict) and item.get("id") is not None
            }
            coverage = len(returned_ids & expected_ids) / len(expected_ids)
            if coverage < _ID_COVERAGE_THRESHOLD:
                logger.warning(
                    "TopicAgent 覆盖率不足: %.1f%% < %.1f%%，触发重试",
                    coverage * 100,
                    _ID_COVERAGE_THRESHOLD * 100,
                )
                return False
            return True

        return validator

    def _normalize_topics(
        self,
        raw_topics: list[Any],
        allowed_other_topics: set[str],
    ) -> list[dict[str, Any]]:
        """将 topics 列表归一化并过滤非法值。"""
        normalized: list[dict[str, Any]] = []
        seen_topics: set[str] = set()

        for item in raw_topics:
            if not isinstance(item, dict):
                continue

            topic = self._normalize_topic_label(item.get("topic"), allowed_other_topics)
            if topic is None or topic in seen_topics:
                continue

            seen_topics.add(topic)
            normalized.append({
                "topic": topic,
                "confidence": self._clamp_confidence(item.get("confidence", 0.5)),
                "reasoning": str(item.get("reasoning", "")).strip() or "",
            })

        return normalized

    @staticmethod
    def _normalize_topic_label(raw_topic: Any, allowed_other_topics: set[str]) -> str | None:
        """归一化单个 topic 标签。

        规则：
        - 预定义 topic：原样保留
        - other:*：标准化为小写前缀，描述保留原文
        - 非法值：返回 None
        """
        text = str(raw_topic or "").strip()
        if not text:
            return None

        lowered = text.lower()
        if lowered in _VALID_TOPICS:
            return lowered

        if lowered.startswith("other:"):
            desc = text.split(":", 1)[1].strip()
            if not desc:
                return None
            normalized_other = f"other:{desc}"
            if normalized_other in allowed_other_topics:
                return normalized_other
            return "other:其他议题"

        return None

    @staticmethod
    def _collect_allowed_other_topics(raw_results: list[Any]) -> set[str]:
        """从原始输出中提取最多 3 种 other:* 作为允许集合。"""
        allowed: list[str] = []
        seen: set[str] = set()

        for item in raw_results:
            if not isinstance(item, dict):
                continue
            raw_topics = item.get("topics")
            if isinstance(raw_topics, dict):
                raw_topics = [raw_topics]
            if not isinstance(raw_topics, list):
                continue

            for topic_item in raw_topics:
                if not isinstance(topic_item, dict):
                    continue
                raw_topic = str(topic_item.get("topic", "")).strip()
                if not raw_topic.lower().startswith("other:"):
                    continue
                desc = raw_topic.split(":", 1)[1].strip()
                if not desc:
                    continue
                topic = f"other:{desc}"
                key = topic.casefold()
                if key in seen:
                    continue
                seen.add(key)
                allowed.append(topic)
                if len(allowed) >= _MAX_OTHER_VARIANTS:
                    return set(allowed)

        return set(allowed)
