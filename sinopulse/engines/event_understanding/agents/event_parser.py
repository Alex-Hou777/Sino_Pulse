"""Event Parser Agent。

解析用户输入的国际政治事件名称，调用 LLM 识别标准化事件名、
涉及主体、时间范围、一句话描述与立场分析对象，输出结构化 dict 供后续 Agent 使用。
"""

from datetime import datetime, timezone

from sinopulse.engines.event_understanding.prompts.templates import (
    EVENT_PARSER_SYSTEM_PROMPT,
    EVENT_PARSER_USER_TEMPLATE,
)
from sinopulse.llm import LLMClient
from sinopulse.utils.logger import logger


# 必需字段列表——LLM 返回缺少任意一项即视为解析失败
_REQUIRED_FIELDS = ("name", "entities", "time_range", "description")


class EventParserAgent:
    """事件解析 Agent。

    接收用户输入的事件名称字符串，通过单次 LLM 调用输出结构化事件信息。
    使用 light 模型层级（事件解析是简单结构化任务）。

    用法::

        client = LLMClient(engine_name="event_understanding", agent_name="event_parser")
        agent = EventParserAgent(client)
        result = agent.parse("中美贸易战")
    """

    MODEL_TIER = "light"

    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def parse(self, event_name: str) -> dict:
        """解析事件名称，返回结构化事件信息。

        Args:
            event_name: 用户输入的事件名称，如"中美贸易战"

        Returns:
            dict，结构如下::

                {
                    "name": str,              # 标准化事件名
                    "entities": list[str],    # 涉及国家/组织/人物
                    "time_range": {
                        "start": str | None,  # "YYYY-MM-DD" 或 None
                        "end": str | None,
                    },
                    "description": str,       # 一句话描述
                    "stance_targets": list[str],  # 立场分析对象（2-5 个）
                }

        Raises:
            ValueError: event_name 为空，或 LLM 返回缺少必需字段
        """
        # 前置校验
        stripped = event_name.strip() if event_name else ""
        if not stripped:
            raise ValueError("event_name 不能为空")

        logger.info(f"EventParserAgent 开始解析事件: {stripped}")

        # 构建 prompt 并调用 LLM
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        user_prompt = EVENT_PARSER_USER_TEMPLATE.format(
            event_name=stripped,
            today=today,
        )

        parsed, response = self.llm.invoke_json(
            model_tier=self.MODEL_TIER,
            system_prompt=EVENT_PARSER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.3,
        )

        # 校验必需字段
        missing = [f for f in _REQUIRED_FIELDS if f not in parsed]
        if missing:
            logger.error(f"EventParserAgent 返回缺少字段: {missing}，原始内容: {parsed}")
            raise ValueError(f"LLM 返回缺少必需字段: {missing}")

        # 规范化 time_range：确保是 dict 且含 start/end
        time_range = parsed["time_range"]
        if not isinstance(time_range, dict):
            logger.warning(f"time_range 格式异常，重置为空: {time_range}")
            parsed["time_range"] = {"start": None, "end": None}
        else:
            parsed["time_range"].setdefault("start", None)
            parsed["time_range"].setdefault("end", None)

        # 规范化 entities：确保是 list
        if not isinstance(parsed["entities"], list):
            parsed["entities"] = [str(parsed["entities"])]
        parsed["entities"] = _normalize_terms(parsed["entities"])

        # 规范化 stance_targets：确保是 list[str]，并具备兼容回退
        parsed["stance_targets"] = _normalize_stance_targets(
            parsed.get("stance_targets"),
            fallback_name=str(parsed.get("name") or stripped),
        )

        logger.info(
            f"EventParserAgent 解析完成: name={parsed['name']}, "
            f"entities={parsed['entities']}, "
            f"stance_targets={parsed['stance_targets']}, "
            f"model={response.model_name}, "
            f"tokens={response.total_tokens}"
        )

        return parsed


def _normalize_terms(raw_items: object) -> list[str]:
    """归一化字符串列表：去空、去重、保序。"""
    if raw_items is None:
        return []

    if isinstance(raw_items, list):
        items = raw_items
    else:
        items = [raw_items]

    seen: set[str] = set()
    normalized: list[str] = []
    for item in items:
        text = str(item).strip()
        key = text.casefold()
        if not text or key in seen:
            continue
        seen.add(key)
        normalized.append(text)
    return normalized


def _normalize_stance_targets(raw_targets: object, fallback_name: str) -> list[str]:
    """归一化 stance target 列表。

    规则：
    - 去空、去重、保序
    - 最多保留 5 个
    - 若为空，回退到 [fallback_name]
    """
    targets = _normalize_terms(raw_targets)
    if not targets:
        fallback = fallback_name.strip()
        return [fallback] if fallback else []
    return targets[:5]
