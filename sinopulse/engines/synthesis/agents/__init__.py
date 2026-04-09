"""
综合分析引擎 Agent 子包（P1）。

包含：
- CrossPlatformAgent：对比分析各平台间的舆论差异
- TrendSummarizerAgent：时间维度趋势归纳
- DebaterAgent：辩论参与者（独立分析 + 交叉质疑）
- ForumHostAgent：主持多 Agent 辩论，综合分歧，输出最终结论
"""

from sinopulse.engines.synthesis.agents.cross_platform import (
    CrossPlatformAgent,
    CrossPlatformResult,
)
from sinopulse.engines.synthesis.agents.debater import (
    DebaterAgent,
    DebaterResult,
    ExaminationResult,
)
from sinopulse.engines.synthesis.agents.forum_host import (
    ForumHostAgent,
    ForumResult,
)
from sinopulse.engines.synthesis.agents.trend_summarizer import (
    TrendSummarizerAgent,
    TrendSummaryResult,
)

__all__ = [
    "CrossPlatformAgent",
    "CrossPlatformResult",
    "TrendSummarizerAgent",
    "TrendSummaryResult",
    "DebaterAgent",
    "DebaterResult",
    "ExaminationResult",
    "ForumHostAgent",
    "ForumResult",
]
