"""PDF 报告渲染器（HTML -> PDF）。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from sinopulse.utils.logger import logger


@dataclass(slots=True)
class PdfReportResult:
    """PDF 渲染结果。"""

    status: str  # success / skipped / failed
    file_path: Path | None
    error: str | None = None


def render_pdf(
    html_content: str,
    event_id: int,
    output_dir: str | Path | None = None,
    base_url: str | None = None,
) -> PdfReportResult:
    """将 HTML 报告转换为 PDF。"""
    if output_dir is None:
        return PdfReportResult(status="skipped", file_path=None, error="未提供 output_dir")

    try:
        from weasyprint import HTML
    except Exception as exc:  # pragma: no cover - 环境可选依赖
        logger.warning("WeasyPrint 不可用，跳过 PDF 渲染: {}", str(exc))
        return PdfReportResult(status="skipped", file_path=None, error=str(exc))

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now().strftime("%Y%m%d")
    output_path = out_dir / f"report_{event_id}_{date_str}.pdf"

    try:
        HTML(string=str(html_content or ""), base_url=base_url or str(out_dir)).write_pdf(
            str(output_path)
        )
    except Exception as exc:  # pragma: no cover - 外部依赖渲染异常
        logger.warning("PDF 渲染失败: event_id={}, error={}", event_id, str(exc))
        return PdfReportResult(status="failed", file_path=None, error=str(exc))

    logger.info("PDFRenderer 写入完成: path={}", str(output_path))
    return PdfReportResult(status="success", file_path=output_path)


__all__ = ["PdfReportResult", "render_pdf"]
