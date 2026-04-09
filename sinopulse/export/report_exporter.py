"""报告文件导出器。"""

from __future__ import annotations

import re
import shutil
from datetime import datetime
from pathlib import Path

from sinopulse.utils.logger import logger


def export_report(
    event_id: int,
    output_dir: str | Path,
    report_markdown: str | None = None,
) -> dict:
    """导出报告文件。"""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now().strftime("%Y%m%d")
    target_file = out_dir / f"report_{event_id}_{date_str}.md"

    logger.info(
        "export_report 开始: event_id={}, output_dir={}, markdown_provided={}",
        event_id,
        str(out_dir),
        report_markdown is not None,
    )

    if report_markdown is not None:
        target_file.write_text(report_markdown, encoding="utf-8")
        word_count = _count_words(report_markdown)
        logger.info(
            "export_report 完成(直接写入): file={}, words={}",
            str(target_file),
            word_count,
        )
        return {
            "file": target_file,
            "word_count": word_count,
        }

    source_file = _find_latest_report_file(event_id)
    if source_file is None:
        raise ValueError(f"未找到 event_id={event_id} 的现有报告文件")

    if source_file.resolve() != target_file.resolve():
        shutil.copy2(source_file, target_file)
    else:
        # 源文件与目标文件同一路径，视为已导出
        target_file = source_file

    content = target_file.read_text(encoding="utf-8")
    word_count = _count_words(content)
    logger.info(
        "export_report 完成(复制): source={}, target={}, words={}",
        str(source_file),
        str(target_file),
        word_count,
    )
    return {
        "file": target_file,
        "word_count": word_count,
    }


def _find_latest_report_file(event_id: int) -> Path | None:
    report_dir = _project_root() / "reports"
    if not report_dir.exists():
        return None

    pattern = f"report_{event_id}_*.md"
    candidates = list(report_dir.glob(pattern))
    if not candidates:
        return None

    candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0]


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _count_words(markdown: str) -> int:
    return len(re.sub(r"\s+", "", markdown))


__all__ = ["export_report"]
