"""
事件理解引擎 Prompt 模板子包。

存放 Engine 1 中各 Agent 使用的 Prompt 模板定义。
"""

from sinopulse.engines.event_understanding.prompts.templates import (
    EVENT_PARSER_SYSTEM_PROMPT,
    EVENT_PARSER_USER_TEMPLATE,
    PROMPT_VERSION,
    QUERY_EXPANSION_SYSTEM_PROMPT,
    QUERY_EXPANSION_USER_TEMPLATE,
)

__all__ = [
    "PROMPT_VERSION",
    "EVENT_PARSER_SYSTEM_PROMPT",
    "EVENT_PARSER_USER_TEMPLATE",
    "QUERY_EXPANSION_SYSTEM_PROMPT",
    "QUERY_EXPANSION_USER_TEMPLATE",
]
