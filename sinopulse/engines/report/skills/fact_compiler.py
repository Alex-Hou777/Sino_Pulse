"""Fact Compiler — 结构化事实编译 Skill。

从数据库预先计算报告所需的定量事实，输出 section_facts 字典，
作为 Section Writer 的高置信输入层。

LLM 不负责“生成数字”，只负责“解释数字”。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from sqlalchemy import distinct, func, select

from sinopulse.engines.evidence_audit.engine import get_top_k_for_section
from sinopulse.engines.political_analysis.skills.label_sampler import (
    get_latest_human_review_metrics,
)
from sinopulse.engines.report.skills.platform_comparability import (
    generate_comparability_note,
    persist_platform_crawl_metrics,
    serialize_platform_metrics,
)
from sinopulse.models.analysis_batch import AnalysisBatch
from sinopulse.models.analysis_result import AnalysisResult
from sinopulse.models.database import get_session
from sinopulse.models.evidence import EvidenceLink
from sinopulse.models.pipeline_run import PipelineRun
from sinopulse.models.post import Post
from sinopulse.models.process_batch import ProcessBatchSummary
from sinopulse.utils.logger import logger

_SYNTHESIS_SECTIONS = {
    "discussion",
    "synthesis_discussion",
    "key_findings",
    "cross_platform_comparison",
    "trend_analysis",
}


@dataclass
class SectionFacts:
    """单个章节的结构化事实。"""

    section_id: str
    data_manifest: list[str] = field(default_factory=list)
    statistics: dict[str, Any] = field(default_factory=dict)
    evidence_quotes: list[dict[str, Any]] = field(default_factory=list)
    platforms_available: list[str] = field(default_factory=list)
    sample_count: int = 0
    methodology_params: dict[str, Any] | None = None


class FactCompiler:
    """从数据库编译报告所需的全部定量事实。"""

    def compile(
        self,
        event_id: int,
        sections: list[dict[str, Any]],
        batch_id: int | None = None,
        run_id: int | None = None,
    ) -> dict[str, SectionFacts]:
        """为每个章节预计算事实。"""
        section_specs = [sec for sec in sections if isinstance(sec, dict)]
        resolved_batch_id = self._resolve_batch_id(event_id=event_id, batch_id=batch_id)
        total_posts, sample_count = self._load_event_counts(event_id=event_id)
        platforms_available = self._load_platforms(event_id=event_id)
        evidence_sections = self._load_evidence_sections(event_id=event_id)

        sentiment_facts = self._compile_sentiment_facts(event_id=event_id, batch_id=resolved_batch_id)
        frame_facts = self._compile_frame_facts(event_id=event_id, batch_id=resolved_batch_id)
        platform_facts = self._compile_platform_facts(event_id=event_id, batch_id=resolved_batch_id)
        intensity_facts = self._compile_intensity_facts(event_id=event_id, batch_id=resolved_batch_id)
        methodology_facts = self._compile_methodology_facts(
            event_id=event_id,
            run_id=run_id,
            batch_id=resolved_batch_id,
        )
        comparability_note = generate_comparability_note(platforms_available)
        platform_metrics_payload: dict[str, Any] = {}
        try:
            platform_metrics = persist_platform_crawl_metrics(event_id=event_id)
            platform_metrics_payload = serialize_platform_metrics(platform_metrics)
        except Exception as exc:  # pragma: no cover - 防御性降级
            logger.warning("平台采集质量指标计算失败，已跳过: event_id={}, error={}", event_id, str(exc))

        compiled: dict[str, SectionFacts] = {}
        for section in section_specs:
            section_id = str(section.get("section_id", "")).strip()
            if not section_id:
                continue

            data_sources = self._normalize_data_sources(section=section)
            statistics: dict[str, Any] = {
                "total_posts": total_posts,
                "sample_count": sample_count,
            }

            if "sentiment_overview" in data_sources or section_id in {"sentiment_overview", "executive_summary"}:
                statistics["sentiment_overview"] = sentiment_facts

            if "frame_overview" in data_sources or section_id == "frame_overview":
                statistics["frame_overview"] = frame_facts

            if "intensity_overview" in data_sources or section_id == "intensity_overview":
                statistics["intensity_overview"] = intensity_facts

            stance_targets = self._extract_stance_targets(section_id=section_id, data_sources=data_sources)
            for target in stance_targets:
                statistics[f"stance_{target}"] = self._compile_stance_facts(
                    event_id=event_id,
                    batch_id=resolved_batch_id,
                    target=target,
                )

            if (
                "cross_platform_summary" in data_sources
                or "cross_platform_comparison" in data_sources
                or section_id == "cross_platform_comparison"
            ):
                statistics["platform_overview"] = platform_facts
                statistics["comparability_note"] = comparability_note
                if platform_metrics_payload:
                    statistics["platform_crawl_metrics"] = platform_metrics_payload

            methodology_params = (
                methodology_facts
                if section_id in {"methodology", "data_methodology"}
                else None
            )
            if methodology_params:
                statistics["methodology"] = methodology_params

            evidence_quotes = self._compile_evidence_quotes(
                event_id=event_id,
                section_id=section_id,
                data_sources=data_sources,
                evidence_sections=evidence_sections,
            )

            facts = SectionFacts(
                section_id=section_id,
                statistics=statistics,
                evidence_quotes=evidence_quotes,
                platforms_available=platforms_available,
                sample_count=sample_count,
                methodology_params=methodology_params,
            )
            facts.data_manifest = self._build_data_manifest(facts)
            compiled[section_id] = facts

        logger.info(
            "FactCompiler.compile 完成: event_id={}, batch_id={}, sections={}",
            event_id,
            resolved_batch_id,
            len(compiled),
        )
        return compiled

    def _compile_sentiment_facts(self, event_id: int, batch_id: int) -> dict[str, Any]:
        """SQL 查询情感分布，返回精确数字。"""
        with get_session() as session:
            stmt = (
                select(
                    AnalysisResult.label_value,
                    func.count(AnalysisResult.id).label("n"),
                )
                .join(Post, Post.id == AnalysisResult.record_id)
                .where(
                    AnalysisResult.batch_id == batch_id,
                    AnalysisResult.record_type == "post",
                    AnalysisResult.label_type == "sentiment",
                    Post.event_id == event_id,
                )
                .group_by(AnalysisResult.label_value)
                .order_by(AnalysisResult.label_value.asc())
            )
            rows = session.execute(stmt).all()

        total = sum(int(n) for _, n in rows)
        distribution: dict[str, dict[str, float | int]] = {}
        for label_value, count in rows:
            label = str(label_value or "unknown")
            cnt = int(count)
            distribution[label] = {
                "count": cnt,
                "pct": self._pct(cnt, total),
            }
        return {
            "total_labeled": total,
            "distribution": distribution,
        }

    def _compile_stance_facts(self, event_id: int, batch_id: int, target: str) -> dict[str, Any]:
        """SQL 查询特定 target 的立场分布。"""
        with get_session() as session:
            stmt = (
                select(
                    AnalysisResult.label_value,
                    func.count(AnalysisResult.id).label("n"),
                )
                .join(Post, Post.id == AnalysisResult.record_id)
                .where(
                    AnalysisResult.batch_id == batch_id,
                    AnalysisResult.record_type == "post",
                    AnalysisResult.label_type == "stance",
                    AnalysisResult.target == target,
                    Post.event_id == event_id,
                )
                .group_by(AnalysisResult.label_value)
                .order_by(AnalysisResult.label_value.asc())
            )
            rows = session.execute(stmt).all()

        total = sum(int(n) for _, n in rows)
        distribution: dict[str, dict[str, float | int]] = {}
        for label_value, count in rows:
            label = str(label_value or "unknown")
            cnt = int(count)
            distribution[label] = {
                "count": cnt,
                "pct": self._pct(cnt, total),
            }
        return {
            "target": target,
            "total_labeled": total,
            "distribution": distribution,
        }

    def _compile_frame_facts(self, event_id: int, batch_id: int) -> dict[str, Any]:
        """SQL 查询叙事框架分布。"""
        with get_session() as session:
            stmt = (
                select(
                    AnalysisResult.label_value,
                    func.count(AnalysisResult.id).label("n"),
                )
                .join(Post, Post.id == AnalysisResult.record_id)
                .where(
                    AnalysisResult.batch_id == batch_id,
                    AnalysisResult.record_type == "post",
                    AnalysisResult.label_type == "frame",
                    Post.event_id == event_id,
                )
                .group_by(AnalysisResult.label_value)
                .order_by(AnalysisResult.label_value.asc())
            )
            rows = session.execute(stmt).all()

        total = sum(int(n) for _, n in rows)
        distribution: dict[str, dict[str, float | int]] = {}
        for label_value, count in rows:
            label = str(label_value or "unknown")
            cnt = int(count)
            distribution[label] = {
                "count": cnt,
                "pct": self._pct(cnt, total),
            }
        top_frames = sorted(distribution.keys(), key=lambda key: -int(distribution[key]["count"]))
        return {
            "total_labeled": total,
            "distribution": distribution,
            "top_frames": top_frames,
        }

    def _compile_platform_facts(self, event_id: int, batch_id: int) -> dict[str, Any]:
        """SQL 查询各平台数据量、情感分布差异。"""
        with get_session() as session:
            sample_stmt = (
                select(
                    Post.platform,
                    func.count(Post.id).label("n"),
                )
                .where(
                    Post.event_id == event_id,
                    Post.is_sample == True,  # noqa: E712
                )
                .group_by(Post.platform)
                .order_by(Post.platform.asc())
            )
            sample_rows = session.execute(sample_stmt).all()

            sentiment_stmt = (
                select(
                    Post.platform,
                    AnalysisResult.label_value,
                    func.count(AnalysisResult.id).label("n"),
                )
                .join(Post, Post.id == AnalysisResult.record_id)
                .where(
                    AnalysisResult.batch_id == batch_id,
                    AnalysisResult.record_type == "post",
                    AnalysisResult.label_type == "sentiment",
                    Post.event_id == event_id,
                )
                .group_by(Post.platform, AnalysisResult.label_value)
                .order_by(Post.platform.asc(), AnalysisResult.label_value.asc())
            )
            sentiment_rows = session.execute(sentiment_stmt).all()

        sample_count_by_platform = {
            str(platform): int(count) for platform, count in sample_rows
        }
        total_samples = sum(sample_count_by_platform.values())

        sentiment_by_platform: dict[str, dict[str, dict[str, float | int]]] = {}
        platform_sentiment_totals: dict[str, int] = {}
        for platform, label_value, count in sentiment_rows:
            plat = str(platform or "unknown")
            label = str(label_value or "unknown")
            cnt = int(count)
            sentiment_by_platform.setdefault(plat, {})
            sentiment_by_platform[plat][label] = {"count": cnt, "pct": 0.0}
            platform_sentiment_totals[plat] = platform_sentiment_totals.get(plat, 0) + cnt

        for plat, label_map in sentiment_by_platform.items():
            plat_total = int(platform_sentiment_totals.get(plat, 0))
            for label, payload in label_map.items():
                payload["pct"] = self._pct(int(payload["count"]), plat_total)
                label_map[label] = payload

        return {
            "platform_count": len(sample_count_by_platform),
            "sample_total": total_samples,
            "sample_count_by_platform": sample_count_by_platform,
            "sample_share_pct": {
                plat: self._pct(count, total_samples)
                for plat, count in sample_count_by_platform.items()
            },
            "sentiment_by_platform": sentiment_by_platform,
        }

    def _compile_methodology_facts(
        self,
        event_id: int,
        run_id: int | None,
        batch_id: int,
    ) -> dict[str, Any]:
        """从 PipelineRun/AnalysisBatch/ProcessBatchSummary 编译方法论参数。"""
        with get_session() as session:
            batch = session.get(AnalysisBatch, int(batch_id))
            if batch is None:
                raise ValueError(f"batch_id={batch_id} 不存在")
            batch_payload = {
                "analysis_batch_id": int(batch.id),
                "analysis_mode": str(batch.mode),
                "analysis_model_name": str(batch.model_name),
                "analysis_prompt_version": str(batch.prompt_version),
                "analysis_llm_seed": int(batch.llm_seed) if batch.llm_seed is not None else None,
                "analysis_temperature": 0,
                "analysis_total_analyzed": int(batch.total_analyzed),
            }

            process_stmt = (
                select(ProcessBatchSummary)
                .where(ProcessBatchSummary.event_id == event_id)
                .order_by(ProcessBatchSummary.id.desc())
                .limit(1)
            )
            process_summary = session.scalar(process_stmt)
            process_payload: dict[str, Any] = {}
            if process_summary is not None:
                process_payload = {
                    "processing_batch_type": str(process_summary.batch_type),
                    "processing_total_input": int(process_summary.total_input),
                    "processing_total_after_dedup": int(process_summary.total_after_dedup),
                    "processing_total_after_filter": int(process_summary.total_after_filter),
                    "processing_num_clusters": int(process_summary.num_clusters),
                    "processing_num_samples": int(process_summary.num_samples),
                    "processing_dedup_rate": self._round(process_summary.dedup_rate),
                    "processing_filter_rate": self._round(process_summary.filter_rate),
                    "processing_time_seconds": self._round(process_summary.processing_time_seconds),
                }

            pipeline_run = None
            if run_id is not None:
                pipeline_run = session.get(PipelineRun, int(run_id))
            if pipeline_run is None:
                run_stmt = (
                    select(PipelineRun)
                    .where(PipelineRun.event_id == event_id)
                    .order_by(PipelineRun.id.desc())
                    .limit(1)
                )
                pipeline_run = session.scalar(run_stmt)
            run_payload = {
                "run_id": int(pipeline_run.id) if pipeline_run is not None else None,
                "run_mode": str(pipeline_run.mode) if pipeline_run is not None else None,
                "run_state": str(pipeline_run.state.value) if pipeline_run is not None else None,
                "run_started_at": (
                    self._to_iso(pipeline_run.started_at) if pipeline_run is not None else None
                ),
                "run_ended_at": self._to_iso(pipeline_run.ended_at) if pipeline_run is not None else None,
            }

        payload: dict[str, Any] = {**batch_payload, **run_payload, **process_payload}
        human_review = get_latest_human_review_metrics(event_id=event_id)
        payload["human_review"] = human_review
        payload["human_review_available"] = bool(human_review.get("available"))
        payload["human_review_agreement_rate"] = float(human_review.get("agreement_rate", 0.0) or 0.0)
        payload["human_review_reviewed_count"] = int(human_review.get("reviewed_count", 0) or 0)
        payload["human_review_compared_count"] = int(human_review.get("compared_count", 0) or 0)
        payload["human_review_matched_count"] = int(human_review.get("matched_count", 0) or 0)
        payload["human_review_by_label_type"] = human_review.get("by_label_type", {})
        return payload

    def _compile_intensity_facts(self, event_id: int, batch_id: int) -> dict[str, Any]:
        """SQL 查询情感强度分布（若有）。"""
        with get_session() as session:
            stmt = (
                select(AnalysisResult.label_value)
                .join(Post, Post.id == AnalysisResult.record_id)
                .where(
                    AnalysisResult.batch_id == batch_id,
                    AnalysisResult.record_type == "post",
                    AnalysisResult.label_type.in_(("intensity", "sentiment_intensity")),
                    Post.event_id == event_id,
                )
            )
            values = [str(item[0]) for item in session.execute(stmt).all()]

        parsed: list[int] = []
        for raw in values:
            try:
                parsed.append(int(raw))
            except (TypeError, ValueError):
                continue

        if not parsed:
            return {"count": 0, "mean": None, "median": None}

        parsed.sort()
        count = len(parsed)
        mean = round(sum(parsed) / count, 3)
        mid = count // 2
        if count % 2 == 1:
            median = float(parsed[mid])
        else:
            median = float((parsed[mid - 1] + parsed[mid]) / 2)
        return {
            "count": count,
            "mean": mean,
            "median": median,
        }

    def _build_data_manifest(self, facts: SectionFacts) -> list[str]:
        """生成自然语言描述的数据清单，告诉 LLM 边界。"""
        platforms = ", ".join(facts.platforms_available) if facts.platforms_available else "无"
        lines = [
            f"可用平台：{platforms}（不要引用其他平台）",
            f"分析样本总量：{facts.sample_count} 条（不要使用其他数字）",
        ]
        for key, value in facts.statistics.items():
            lines.append(f"{key}：{self._to_manifest_str(value)}")
        lines.append("以上为全部可用数字，不要编造清单之外的数据。")
        return lines

    def _compile_evidence_quotes(
        self,
        event_id: int,
        section_id: str,
        data_sources: list[str],
        evidence_sections: set[str],
    ) -> list[dict[str, Any]]:
        """预选章节代表性原文（含 record_id）。"""
        candidate_sections = [source for source in data_sources if source in evidence_sections]
        if section_id in evidence_sections and section_id not in candidate_sections:
            candidate_sections.append(section_id)

        if not candidate_sections and section_id in _SYNTHESIS_SECTIONS:
            candidate_sections = sorted(evidence_sections)

        quotes: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        for report_section in candidate_sections:
            rows = get_top_k_for_section(event_id=event_id, report_section=report_section)
            for row in rows:
                if not isinstance(row, dict):
                    continue
                try:
                    evidence_id = int(row.get("id"))
                    record_id = int(row.get("record_id"))
                except (TypeError, ValueError):
                    continue
                if evidence_id in seen_ids:
                    continue
                seen_ids.add(evidence_id)
                quotes.append(
                    {
                        "id": evidence_id,
                        "record_id": record_id,
                        "report_section": report_section,
                        "content": str(row.get("content", "")).strip(),
                        "claim_text": str(row.get("claim_text", "")).strip(),
                    }
                )
        return quotes

    def _load_event_counts(self, event_id: int) -> tuple[int, int]:
        with get_session() as session:
            total_posts = int(
                session.scalar(select(func.count(Post.id)).where(Post.event_id == event_id)) or 0
            )
            sample_count = int(
                session.scalar(
                    select(func.count(Post.id)).where(
                        Post.event_id == event_id,
                        Post.is_sample == True,  # noqa: E712
                    )
                )
                or 0
            )
        return total_posts, sample_count

    def _load_platforms(self, event_id: int) -> list[str]:
        with get_session() as session:
            sample_stmt = (
                select(distinct(Post.platform))
                .where(
                    Post.event_id == event_id,
                    Post.is_sample == True,  # noqa: E712
                )
                .order_by(Post.platform.asc())
            )
            platforms = [str(item[0]) for item in session.execute(sample_stmt).all() if item[0]]
            if platforms:
                return platforms

            all_stmt = (
                select(distinct(Post.platform))
                .where(Post.event_id == event_id)
                .order_by(Post.platform.asc())
            )
            return [str(item[0]) for item in session.execute(all_stmt).all() if item[0]]

    def _load_evidence_sections(self, event_id: int) -> set[str]:
        with get_session() as session:
            stmt = (
                select(distinct(EvidenceLink.report_section))
                .where(EvidenceLink.event_id == event_id, EvidenceLink.record_type == "post")
            )
            return {str(item[0]) for item in session.execute(stmt).all() if item and item[0]}

    def _resolve_batch_id(self, event_id: int, batch_id: int | None) -> int:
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

    @staticmethod
    def _normalize_data_sources(section: dict[str, Any]) -> list[str]:
        data_sources = section.get("data_sources", [])
        if not isinstance(data_sources, list):
            return []
        return [str(item).strip() for item in data_sources if str(item).strip()]

    @staticmethod
    def _extract_stance_targets(section_id: str, data_sources: list[str]) -> list[str]:
        targets: list[str] = []
        seen: set[str] = set()
        for source in list(data_sources) + [section_id]:
            if not str(source).startswith("stance_"):
                continue
            target = FactCompiler._decode_stance_target(str(source))
            if not target:
                continue
            key = target.casefold()
            if key in seen:
                continue
            seen.add(key)
            targets.append(target)
        return targets

    @staticmethod
    def _decode_stance_target(source: str) -> str:
        raw = source[len("stance_"):] if source.startswith("stance_") else source
        return raw.replace("_", " ").strip()

    @staticmethod
    def _pct(value: int, total: int) -> float:
        if total <= 0:
            return 0.0
        return round(value * 100.0 / total, 1)

    @staticmethod
    def _to_iso(value: datetime | None) -> str | None:
        if value is None:
            return None
        return value.isoformat()

    @staticmethod
    def _to_manifest_str(value: Any) -> str:
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False, sort_keys=True)
        return str(value)

    @staticmethod
    def _round(value: float | None, digits: int = 4) -> float | None:
        if value is None:
            return None
        try:
            return round(float(value), digits)
        except (TypeError, ValueError):
            return None


__all__ = ["SectionFacts", "FactCompiler"]
