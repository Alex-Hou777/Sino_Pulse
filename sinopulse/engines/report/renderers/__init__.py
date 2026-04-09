"""
报告引擎渲染器子包。

包含：
- MarkdownRenderer：将报告结构渲染为最终 Markdown 文件输出
- HtmlRenderer：将报告结构渲染为学术风格 HTML
- PdfRenderer：基于 HTML 生成 PDF（可选依赖 weasyprint）
"""

from sinopulse.engines.report.renderers.html_renderer import HtmlReportResult, render_html
from sinopulse.engines.report.renderers.markdown_renderer import (
    ReportResult,
    render,
)
from sinopulse.engines.report.renderers.pdf_renderer import PdfReportResult, render_pdf

__all__ = [
    "ReportResult",
    "render",
    "HtmlReportResult",
    "render_html",
    "PdfReportResult",
    "render_pdf",
]
