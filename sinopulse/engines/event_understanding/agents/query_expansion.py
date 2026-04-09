"""Query Expansion Agent。

接收事件解析结果，调用 LLM 生成中文社交媒体搜索词条和排除词列表。
"""

import json

from sinopulse.engines.event_understanding.prompts.templates import (
    QUERY_EXPANSION_SYSTEM_PROMPT,
    QUERY_EXPANSION_USER_TEMPLATE,
)
from sinopulse.llm import LLMClient
from sinopulse.utils.logger import logger


# 必需字段列表——缺失时认为 LLM 返回结构异常
_REQUIRED_FIELDS = ("search_terms", "exclude_terms")


class QueryExpansionAgent:
    """查询扩展 Agent。

    接收 EventParserAgent 输出的事件信息，通过单次 LLM 调用生成：
    - search_terms: 搜索词条列表
    - exclude_terms: 排除词列表

    用法::

        client = LLMClient(engine_name="event_understanding", agent_name="query_expansion")
        agent = QueryExpansionAgent(client)
        result = agent.expand(event_info)
    """

    MODEL_TIER = "light"

    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def expand(self, event_info: dict) -> dict:
        """根据事件信息生成搜索词条。

        Args:
            event_info: EventParserAgent.parse() 的返回值，至少包含 name 字段。

        Returns:
            {
                "search_terms": list[str],
                "exclude_terms": list[str],
            }

        Raises:
            ValueError: event_info 缺少 name 字段，或 search_terms 为空
        """
        if not isinstance(event_info, dict):
            raise ValueError("event_info 必须是 dict")

        event_name = (event_info.get("name") or "").strip()
        if not event_name:
            raise ValueError("event_info 缺少必需字段: name")

        logger.info(f"QueryExpansionAgent 开始扩展词条: name={event_name}")

        user_prompt = QUERY_EXPANSION_USER_TEMPLATE.format(
            event_config_json=json.dumps(event_info, ensure_ascii=False, indent=2)
        )
        parsed, response = self.llm.invoke_json(
            model_tier=self.MODEL_TIER,
            system_prompt=QUERY_EXPANSION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.3,
        )

        missing = [field for field in _REQUIRED_FIELDS if field not in parsed]
        if missing:
            logger.error(f"QueryExpansionAgent 返回缺少字段: {missing}，原始内容: {parsed}")
            raise ValueError(f"LLM 返回缺少必需字段: {missing}")

        search_terms = self._normalize_terms(parsed.get("search_terms"))
        exclude_terms = self._normalize_terms(parsed.get("exclude_terms"))

        if not search_terms:
            logger.error(f"QueryExpansionAgent 未生成搜索词条: name={event_name}")
            raise ValueError("LLM 返回空 search_terms")

        if len(search_terms) < 10:
            logger.warning(
                "QueryExpansionAgent 生成 search_terms 少于 10 条: "
                f"count={len(search_terms)}, name={event_name}"
            )

        if len(exclude_terms) < 1:
            logger.warning(
                "QueryExpansionAgent 未生成 exclude_terms，使用空列表: "
                f"name={event_name}"
            )

        logger.info(
            "QueryExpansionAgent 扩展完成: "
            f"name={event_name}, "
            f"search_terms={len(search_terms)}, "
            f"exclude_terms={len(exclude_terms)}, "
            f"model={response.model_name}, "
            f"tokens={response.total_tokens}"
        )

        return {
            "search_terms": search_terms,
            "exclude_terms": exclude_terms,
        }

    @staticmethod
    def _normalize_terms(raw_terms: object) -> list[str]:
        """规范化词条列表并去重（保序）。"""
        if raw_terms is None:
            return []

        if isinstance(raw_terms, str):
            items = [raw_terms]
        elif isinstance(raw_terms, list):
            items = raw_terms
        else:
            items = [str(raw_terms)]

        normalized: list[str] = []
        seen: set[str] = set()
        for item in items:
            text = str(item).strip()
            if not text or text in seen:
                continue
            seen.add(text)
            normalized.append(text)

        return normalized
