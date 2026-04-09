"""
Engine 6：综合分析引擎（Synthesis Engine，P1）。

负责跨平台综合分析、趋势归纳、争议焦点排序，
以及 ForumEngine 多 Agent 辩论。
对外暴露 synthesize() 接口。
"""

from sinopulse.engines.synthesis.engine import SynthesisReport, synthesize

__all__ = ["SynthesisReport", "synthesize"]
