"""辩论日志记录模块。

将完整 3 轮辩论日志持久化到 reports/{event_id}/discussion_log.json。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from sinopulse.utils.logger import logger


@dataclass
class DiscussionLog:
    """完整辩论日志，作为报告的方法论附录。"""

    event_id: int
    round_1_findings: list[dict[str, Any]] = field(default_factory=list)
    round_2_examinations: list[dict[str, Any]] = field(default_factory=list)
    round_3_synthesis: dict[str, Any] = field(default_factory=dict)
    total_tokens: int = 0
    total_duration_seconds: float = 0.0


def save_discussion_log(
    log: DiscussionLog,
    base_dir: str | Path = "reports",
) -> Path:
    """将辩论日志写入 JSON 文件。

    Returns:
        写入的文件路径。
    """
    output_dir = Path(base_dir) / str(log.event_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "discussion_log.json"
    data = asdict(log)
    output_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    logger.info(
        "辩论日志已保存: path={}, tokens={}, duration={:.1f}s",
        output_path,
        log.total_tokens,
        log.total_duration_seconds,
    )
    return output_path
