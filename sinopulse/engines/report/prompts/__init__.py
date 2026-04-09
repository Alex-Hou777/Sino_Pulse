"""报告引擎 Prompt 模板子包。

存放 Engine 6（报告引擎）中 Report Planner 和 Section Writer 使用的 Prompt 模板。
"""

from sinopulse.engines.report.prompts.templates import (
    REPORT_PLANNER_SYSTEM_PROMPT,
    REPORT_PLANNER_USER_TEMPLATE,
    REPORT_PROMPT_VERSION,
    SECTION_WRITER_SYSTEM_PROMPT,
    SECTION_WRITER_USER_TEMPLATE,
)

__all__ = [
    "REPORT_PROMPT_VERSION",
    "REPORT_PLANNER_SYSTEM_PROMPT",
    "REPORT_PLANNER_USER_TEMPLATE",
    "SECTION_WRITER_SYSTEM_PROMPT",
    "SECTION_WRITER_USER_TEMPLATE",
]
