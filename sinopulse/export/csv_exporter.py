"""CSV 导出器。"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from sqlalchemy import select

from sinopulse.models.analysis_batch import AnalysisBatch
from sinopulse.models.analysis_result import AnalysisResult
from sinopulse.models.database import get_session
from sinopulse.models.post import Post
from sinopulse.utils.logger import logger


def export_csv(
    event_id: int,
    output_dir: str | Path,
    batch_id: int | None = None,
    include_text: bool = True,
    anonymize: bool = True,
) -> dict:
    """导出分析结果为 CSV。"""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_batch_id = _resolve_batch_id(event_id, batch_id)
    logger.info(
        "export_csv 开始: event_id={}, batch_id={}, include_text={}, anonymize={}",
        event_id,
        resolved_batch_id,
        include_text,
        anonymize,
    )

    posts, analysis_rows = _load_post_and_results(event_id, resolved_batch_id)
    rows = _build_export_rows(
        posts,
        analysis_rows,
        include_text=include_text,
        anonymize=anonymize,
    )

    data_file = out_dir / f"data_export_{event_id}.csv"
    codebook_file = out_dir / f"codebook_{event_id}.csv"

    fields = _data_columns(include_text=include_text, anonymize=anonymize)
    with data_file.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    with codebook_file.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=["field_name", "description", "valid_values", "notes"],
        )
        writer.writeheader()
        writer.writerows(
            _codebook_rows(include_text=include_text, anonymize=anonymize)
        )

    logger.info(
        "export_csv 完成: data_file={}, codebook_file={}, rows={}",
        str(data_file),
        str(codebook_file),
        len(rows),
    )
    return {
        "data_file": data_file,
        "codebook_file": codebook_file,
        "row_count": len(rows),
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


def _load_post_and_results(
    event_id: int,
    batch_id: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    with get_session() as session:
        post_rows = session.execute(
            select(
                Post.id,
                Post.platform,
                Post.clean_content,
                Post.content,
                Post.cluster_id,
                Post.is_sample,
                Post.author_id,
            )
            .where(Post.event_id == event_id)
            .order_by(Post.id.asc())
        ).all()
        posts = [
            {
                "id": int(post_id),
                "platform": str(platform),
                "clean_content": clean_content,
                "content": content,
                "cluster_id": cluster_id,
                "is_sample": bool(is_sample),
                "author_id": author_id,
            }
            for post_id, platform, clean_content, content, cluster_id, is_sample, author_id in post_rows
        ]

        post_ids = [post["id"] for post in posts]
        if not post_ids:
            return [], []

        result_rows = session.execute(
            select(
                AnalysisResult.record_id,
                AnalysisResult.label_type,
                AnalysisResult.label_value,
                AnalysisResult.target,
                AnalysisResult.confidence,
                AnalysisResult.model_name,
                AnalysisResult.is_inferred,
            )
            .where(
                AnalysisResult.batch_id == batch_id,
                AnalysisResult.record_type == "post",
                AnalysisResult.record_id.in_(post_ids),
            )
            .order_by(AnalysisResult.id.asc())
        ).all()
        results = [
            {
                "record_id": int(record_id),
                "label_type": str(label_type),
                "label_value": str(label_value),
                "target": target,
                "confidence": float(confidence),
                "model_name": model_name,
                "is_inferred": bool(is_inferred),
            }
            for (
                record_id,
                label_type,
                label_value,
                target,
                confidence,
                model_name,
                is_inferred,
            ) in result_rows
        ]
        return posts, results


def _build_export_rows(
    posts: list[dict[str, Any]],
    analysis_rows: list[dict[str, Any]],
    include_text: bool,
    anonymize: bool,
) -> list[dict[str, Any]]:
    by_post: dict[int, dict[str, Any]] = {}
    for row in analysis_rows:
        post_bucket = by_post.setdefault(
            int(row["record_id"]),
            {"sentiment": None, "intensity": None, "stances": []},
        )

        if row["label_type"] == "sentiment":
            current = post_bucket["sentiment"]
            if current is None or float(row["confidence"]) > float(current["confidence"]):
                post_bucket["sentiment"] = {
                    "label": row["label_value"],
                    "confidence": float(row["confidence"]),
                    "model_name": row["model_name"],
                    "is_inferred": bool(row["is_inferred"]),
                }
            continue

        if row["label_type"] in {"intensity", "sentiment_intensity"}:
            post_bucket["intensity"] = row["label_value"]
            continue

        if row["label_type"] == "stance":
            post_bucket["stances"].append(
                {
                    "target": row["target"],
                    "label": row["label_value"],
                    "confidence": float(row["confidence"]),
                    "model_name": row["model_name"],
                    "is_inferred": bool(row["is_inferred"]),
                }
            )

    rows: list[dict[str, Any]] = []
    for post in posts:
        post_id = int(post["id"])
        bucket = by_post.get(post_id, {"sentiment": None, "intensity": None, "stances": []})
        sentiment = bucket["sentiment"]
        intensity = bucket["intensity"]
        stances = bucket["stances"] or [None]

        for stance in stances:
            row: dict[str, Any] = {
                "post_id": post_id,
                "platform": post["platform"],
                "sentiment": sentiment["label"] if sentiment else "",
                "sentiment_confidence": sentiment["confidence"] if sentiment else "",
                "stance_target": stance["target"] if stance else "",
                "stance": stance["label"] if stance else "",
                "stance_confidence": stance["confidence"] if stance else "",
                "intensity": intensity or "",
                "cluster_id": post.get("cluster_id") or "",
                "is_sample": bool(post.get("is_sample", False)),
                "is_inferred": (
                    bool(stance["is_inferred"]) if stance else (
                        bool(sentiment["is_inferred"]) if sentiment else False
                    )
                ),
                "model_name": (
                    stance["model_name"] if stance else (
                        sentiment["model_name"] if sentiment else ""
                    )
                ),
            }
            if include_text:
                row["content"] = str(
                    post.get("clean_content") or post.get("content") or ""
                ).strip()
            if not anonymize:
                row["author_id"] = post.get("author_id") or ""
            rows.append(row)

    return rows


def _data_columns(include_text: bool, anonymize: bool) -> list[str]:
    cols = [
        "post_id",
        "platform",
    ]
    if not anonymize:
        cols.append("author_id")
    if include_text:
        cols.append("content")
    cols.extend(
        [
            "sentiment",
            "sentiment_confidence",
            "stance_target",
            "stance",
            "stance_confidence",
            "intensity",
            "cluster_id",
            "is_sample",
            "is_inferred",
            "model_name",
        ]
    )
    return cols


def _codebook_rows(include_text: bool, anonymize: bool) -> list[dict[str, str]]:
    rows = [
        {
            "field_name": "post_id",
            "description": "帖子主键 ID",
            "valid_values": "int",
            "notes": "系统内部唯一标识",
        },
        {
            "field_name": "platform",
            "description": "平台标识",
            "valid_values": "weibo/bilibili/douyin/zhihu/xiaohongshu/kuaishou/tieba",
            "notes": "采集来源平台",
        },
    ]
    if not anonymize:
        rows.append(
            {
                "field_name": "author_id",
                "description": "作者 ID（数据库外键）",
                "valid_values": "int/''",
                "notes": "仅 anonymize=False 时导出",
            }
        )
    if include_text:
        rows.append(
            {
                "field_name": "content",
                "description": "帖子正文（优先 clean_content）",
                "valid_values": "string",
                "notes": "用于人工复核",
            }
        )
    rows.extend(
        [
            {
                "field_name": "sentiment",
                "description": "情感标签",
                "valid_values": "strong_positive/positive/neutral/negative/strong_negative",
                "notes": "一条帖子一个主情感标签",
            },
            {
                "field_name": "sentiment_confidence",
                "description": "情感置信度",
                "valid_values": "0.0-1.0",
                "notes": "模型输出置信度",
            },
            {
                "field_name": "stance_target",
                "description": "立场目标对象",
                "valid_values": "string",
                "notes": "一条帖子可能有多个 target",
            },
            {
                "field_name": "stance",
                "description": "立场标签",
                "valid_values": "support/lean_support/neutral/lean_oppose/oppose",
                "notes": "按 target 粒度输出",
            },
            {
                "field_name": "stance_confidence",
                "description": "立场置信度",
                "valid_values": "0.0-1.0",
                "notes": "模型输出置信度",
            },
            {
                "field_name": "intensity",
                "description": "情绪强度",
                "valid_values": "1-5",
                "notes": "可为空",
            },
            {
                "field_name": "cluster_id",
                "description": "聚类 ID",
                "valid_values": "string",
                "notes": "Engine 3 生成",
            },
            {
                "field_name": "is_sample",
                "description": "是否采样",
                "valid_values": "True/False",
                "notes": "True 表示进入分析样本集",
            },
            {
                "field_name": "is_inferred",
                "description": "是否推断标签",
                "valid_values": "True/False",
                "notes": "True 表示聚类传播得到",
            },
            {
                "field_name": "model_name",
                "description": "模型名称",
                "valid_values": "string",
                "notes": "生成该标签的模型",
            },
        ]
    )
    return rows


__all__ = ["export_csv"]
