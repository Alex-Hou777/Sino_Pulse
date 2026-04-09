"""
事件理解引擎 Skill 子包。

包含轻量级确定性（或单次 LLM）技能模块：
- SynonymGenerator：同义词生成 Skill，被 Agent 调用
"""

from sinopulse.engines.event_understanding.skills.synonym_generator import SynonymGenerator

__all__ = ["SynonymGenerator"]
