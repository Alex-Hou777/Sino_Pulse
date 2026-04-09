"""
Engine 7：报告引擎（Report Engine）。

负责将分析结果组织为结构化报告，并输出 Markdown / HTML /（可选）PDF。
对外暴露 generate_report() 接口，输出报告文件到 reports/ 目录。
"""

from sinopulse.engines.report.engine import generate_report

__all__ = ["generate_report"]
