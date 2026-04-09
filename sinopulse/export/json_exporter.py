"""JSON 导出器。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select

from sinopulse.models.analysis_batch import AnalysisBatch
from sinopulse.models.analysis_result import AnalysisResult
from sinopulse.models.database import get_session
from sinopulse.models.event import Event
from sinopulse.models.evidence import EvidenceLink
from sinopulse.models.post import Post
from sinopulse.utils.logger import logger


def export_json(
    event_id: int,
    output_dir: str | Path,
    batch_id: int | None = None,
    include_evidence: bool = True,
) -> dict:
    """导出为结构化 JSON。"""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_batch_id = _resolve_batch_id(event_id, batch_id)

    logger.info(
        "export_json 开始: event_id={}, batch_id={}, include_evidence={}",
        event_id,
        resolved_batch_id,
        include_evidence,
    )

    with get_session() as session:
        event = session.get(Event, event_id)
        if event is None:
            raise ValueError(f"event_id={event_id} 不存在")
        event_payload = {
            "id": int(event.id),
            "name": str(event.name),
            "description": event.description,
        }

        post_rows = session.execute(
            select(
                Post.id,
                Post.platform,
                Post.clean_content,
                Post.content,
            )
            .where(Post.event_id == event_id)
            .order_by(Post.id.asc())
        ).all()
        posts = [
            {
                "id": int(post_id),
                "platform": str(platform),
                "content": str(clean_content or content or "").strip(),
            }
            for post_id, platform, clean_content, content in post_rows
        ]
        post_ids = [post["id"] for post in posts]

        analysis_rows: list[dict[str, Any]] = []
        if post_ids:
            raw_analysis_rows = session.execute(
                select(
                    AnalysisResult.record_id,
                    AnalysisResult.label_type,
                    AnalysisResult.label_value,
                    AnalysisResult.target,
                    AnalysisResult.confidence,
                )
                .where(
                    AnalysisResult.batch_id == resolved_batch_id,
                    AnalysisResult.record_type == "post",
                    AnalysisResult.record_id.in_(post_ids),
                )
                .order_by(AnalysisResult.id.asc())
            ).all()
            analysis_rows = [
                {
                    "record_id": int(record_id),
                    "label_type": str(label_type),
                    "label_value": str(label_value),
                    "target": target,
                    "confidence": float(confidence),
                }
                for record_id, label_type, label_value, target, confidence in raw_analysis_rows
            ]

        evidence_map: dict[int, list[dict[str, str]]] = {}
        if include_evidence and post_ids:
            evidence_rows = session.execute(
                select(
                    EvidenceLink.record_id,
                    EvidenceLink.claim_text,
                    EvidenceLink.report_section,
                )
                .where(
                    EvidenceLink.event_id == event_id,
                    EvidenceLink.record_type == "post",
                    EvidenceLink.record_id.in_(post_ids),
                )
                .order_by(EvidenceLink.id.asc())
            ).all()
            for record_id, claim_text, report_section in evidence_rows:
                evidence_map.setdefault(int(record_id), []).append(
                    {
                        "claim": str(claim_text),
                        "section": str(report_section),
                    }
                )

    result_map: dict[int, dict[str, Any]] = {}
    for row in analysis_rows:
        bucket = result_map.setdefault(
            int(row["record_id"]),
            {
                "sentiment": None,
                "stances": [],
                "intensity": None,
            },
        )
        if row["label_type"] == "sentiment":
            current = bucket["sentiment"]
            if current is None or float(row["confidence"]) > float(current["confidence"]):
                bucket["sentiment"] = {
                    "label": row["label_value"],
                    "confidence": float(row["confidence"]),
                }
            continue

        if row["label_type"] == "stance":
            bucket["stances"].append(
                {
                    "target": row["target"],
                    "label": row["label_value"],
                    "confidence": float(row["confidence"]),
                }
            )
            continue

        if row["label_type"] in {"intensity", "sentiment_intensity"}:
            try:
                bucket["intensity"] = int(row["label_value"])
            except (TypeError, ValueError):
                bucket["intensity"] = row["label_value"]

    results: list[dict[str, Any]] = []
    for post in posts:
        post_id = int(post["id"])
        analysis = result_map.get(post_id)
        if analysis is None:
            continue

        record: dict[str, Any] = {
            "post_id": post_id,
            "platform": post["platform"],
            "content": post["content"],
            "analysis": {
                "sentiment": analysis.get("sentiment"),
                "stances": analysis.get("stances", []),
                "intensity": analysis.get("intensity"),
            },
        }
        if include_evidence:
            record["evidence_links"] = evidence_map.get(post_id, [])
        results.append(record)

    payload = {
        "event": event_payload,
        "metadata": {
            "export_time": datetime.now().isoformat(timespec="seconds"),
            "batch_id": resolved_batch_id,
            "total_posts": len(posts),
        },
        "results": results,
    }

    output_file = out_dir / f"analysis_{event_id}.json"
    output_file.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    logger.info(
        "export_json 完成: file={}, records={}",
        str(output_file),
        len(results),
    )
    return {
        "file": output_file,
        "record_count": len(results),
    }


def _resolve_batch_id(event_id: int, batch_id: int | None) -> int:
    with get_session() as session:
        if batch_id is not None:
            batch = session.get(AnalysisBatch, int(batch_id))
            if batch is None:
                raise ValueError(f"batch_id={batch_id} 不存在")
            if int(batch.event_id) != int(event_id):
                raise ValueError(
                    f"batch_id={batch_id} 不属于 event_id={event_id}（实际 event_id={batch.event_id}）"
                )
            return int(batch.id)

        stmt = (
            select(AnalysisBatch.id)
            .where(AnalysisBatch.event_id == event_id)
            .order_by(AnalysisBatch.id.desc())
            .limit(1)
        )
        latest = session.scalar(stmt)
        if latest is None:
            raise ValueError(f"event_id={event_id} 无可用 AnalysisBatch")
        return int(latest)


__all__ = ["export_json"]
