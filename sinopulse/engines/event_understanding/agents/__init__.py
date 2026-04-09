"""
事件理解引擎 Agent 子包。

包含：
- EventParserAgent：解析事件描述，输出结构化 EventConfig
- QueryExpansionAgent：生成同义词和排除词条
"""

from sinopulse.engines.event_understanding.agents.event_parser import EventParserAgent
from sinopulse.engines.event_understanding.agents.query_expansion import QueryExpansionAgent

__all__ = ["EventParserAgent", "QueryExpansionAgent"]
