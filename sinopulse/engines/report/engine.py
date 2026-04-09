"""Engine 7：报告引擎入口。"""

from __future__ import annotations

import json
import re
import statistics
from datetime import date
from pathlib import Path
from typing import Any

from sqlalchemy import func, select

from sinopulse.engines.data_acquisition.engine import (
    search_background as da_search_background,
)
from sinopulse.engines.evidence_audit.engine import get_top_k_for_section
from sinopulse.engines.evidence_audit.linker import (
    ConclusionGroup,
    EvidencePackage,
)
from sinopulse.engines.report.agents.report_planner import plan_report
from sinopulse.engines.report.agents.section_writer import write_all_sections
from sinopulse.engines.report.renderers.html_renderer import render_html
from sinopulse.engines.report.renderers.markdown_renderer import (
    ReportResult,
    render,
)
from sinopulse.engines.report.renderers.pdf_renderer import render_pdf
from sinopulse.engines.report.skills.claim_extractor import extract_claims
from sinopulse.engines.report.skills.citation_formatter import (
    build_citation_entries,
    normalize_citation_style,
    render_citations_markdown,
    render_citations_plain,
)
from sinopulse.engines.report.skills.fact_compiler import SectionFacts, FactCompiler
from sinopulse.engines.report.skills.report_benchmark import (
    BenchmarkResult,
    ReportBenchmark,
)
from sinopulse.engines.report.skills.report_verifier import (
    ReportVerifier,
    VerificationResult,
)
from sinopulse.engines.synthesis.engine import synthesize
from sinopulse.models.analysis_batch import AnalysisBatch
from sinopulse.models.analysis_result import AnalysisResult
from sinopulse.models.background_source import BackgroundSource
from sinopulse.models.database import get_session
from sinopulse.models.event import Event
from sinopulse.models.post import Post
from sinopulse.utils.logger import logger


_SYNTHESIS_SECTIONS = {
    "discussion",
    "synthesis_discussion",
    "key_findings",
    "cross_platform_comparison",
    "trend_analysis",
}


def generate_report(
    event_id: int,
    batch_id: int | None = None,
    run_mode: str = "standard",
    output_dir: str | Path | None = None,
    citation_style: str = "apa7",
) -> ReportResult:
    """生成完整分析报告。"""
    logger.info(
        "generate_report 开始: event_id={}, batch_id={}, run_mode={}, citation_style={}",
        event_id,
        batch_id,
        run_mode,
        citation_style,
    )

    default_output_dir: str | Path = output_dir or (_project_root() / "reports")

    fallback_title = f"事件{event_id}分析报告"
    fallback_abstract = "报告生成失败，请检查日志。"
    fallback_sections: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {
        "run_mode": run_mode,
        "status": "in_progress",
    }

    try:
        with get_session() as session:
            event = session.get(Event, event_id)
            if event is None:
                raise ValueError(f"event_id={event_id} 不存在")
            resolved_batch_id, batch_obj = _resolve_batch(session, event_id, batch_id)
            background_sources = _load_background_sources(session=session, event=event)
            event_context = _build_event_context(event=event, background_sources=background_sources)
            batch_model_name = str(batch_obj.model_name)
            batch_prompt_version = str(batch_obj.prompt_version)

        analysis_summary = _build_analysis_summary(event_id, resolved_batch_id)
        synthesis_summary = _load_synthesis_summary(event_id=event_id, run_mode=run_mode)
        evidence_package = _load_evidence_package(event_id, resolved_batch_id)
        evidence_sections = sorted({item.report_section for item in evidence_package.conclusions})
        evidence_summary = {
            "total_conclusions": len(evidence_package.conclusions),
            "total_links": evidence_package.total_links,
            "sections": evidence_sections,
        }

        plan = plan_report(
            event_context=event_context,
            analysis_summary=analysis_summary,
            evidence_summary=evidence_summary,
            synthesis_summary=synthesis_summary,
            run_mode=run_mode,
        )
        fallback_title = plan.title
        fallback_abstract = plan.abstract_guidance

        plan_sections = [
            {
                "section_id": section.section_id,
                "title": section.title,
                "description": section.description,
                "data_sources": list(section.data_sources),
                "order": section.order,
            }
            for section in plan.sections
        ]
        report_plan_dict = {
            "title": plan.title,
            "abstract_guidance": plan.abstract_guidance,
            "sections": plan_sections,
        }
        fact_compiler = FactCompiler()
        compiled_facts = fact_compiler.compile(
            event_id=event_id,
            sections=plan_sections,
            batch_id=resolved_batch_id,
        )

        all_section_data: dict[str, dict] = {}
        all_evidence: dict[str, list[dict]] = {}
        for section_plan in plan_sections:
            section_id = str(section_plan.get("section_id", "")).strip()
            section_facts = compiled_facts.get(section_id)
            section_data, evidence_links = _prepare_section_data(
                section_plan=section_plan,
                analysis_summary=analysis_summary,
                evidence_package=evidence_package,
                synthesis_summary=synthesis_summary,
                section_facts=section_facts,
            )
            all_section_data[section_id] = section_data
            all_evidence[section_id] = evidence_links

        # RAG 检索器（可选，chromadb 未安装或知识库不存在时优雅降级）
        rag_retriever = None
        try:
            from sinopulse.engines.report.rag.retriever import create_retriever
            chroma_path = _project_root() / "knowledge_base" / "chroma_db"
            rag_retriever = create_retriever(chroma_path, model_name="BAAI/bge-m3")
        except ImportError:
            logger.debug("chromadb 未安装，跳过 RAG 检索器")

        section_contents = write_all_sections(
            report_plan=report_plan_dict,
            all_section_data=all_section_data,
            all_evidence=all_evidence,
            event_context=event_context,
            run_mode=run_mode,
            retriever=rag_retriever,
        )
        verifier = ReportVerifier()
        benchmarker = ReportBenchmark()
        verification_results: dict[str, VerificationResult] = {}
        benchmark_results: dict[str, BenchmarkResult] = {}
        total_issues = 0
        total_errors = 0
        total_warnings = 0
        for item in section_contents:
            section_id = str(item.section_id)
            section_facts = compiled_facts.get(section_id)
            if section_facts is None:
                continue

            claims = extract_claims(report_text=item.markdown, section_id=section_id)
            verification = verifier.verify(claims=claims, section_facts=section_facts)
            benchmark = benchmarker.evaluate_section(claims=claims, section_facts=section_facts)
            verification_results[section_id] = verification
            benchmark_results[section_id] = benchmark
            total_issues += len(verification.issues)
            total_errors += sum(1 for issue in verification.issues if issue.severity == "error")
            total_warnings += sum(1 for issue in verification.issues if issue.severity == "warning")
            item.markdown = _apply_verification_policy(item.markdown, verification)
        benchmark_summary = benchmarker.aggregate(list(benchmark_results.values()))

        section_order_map = {
            str(section["section_id"]): int(section.get("order", 0))
            for section in plan_sections
        }
        section_title_map = {
            str(section["section_id"]): str(section.get("title", ""))
            for section in plan_sections
        }

        abstract = plan.abstract_guidance
        rendered_sections: list[dict[str, Any]] = []
        for item in section_contents:
            if item.section_id == "executive_summary":
                abstract = item.markdown
                continue

            rendered_sections.append(
                {
                    "section_id": item.section_id,
                    "title": section_title_map.get(item.section_id, item.title),
                    "markdown": item.markdown,
                    "order": section_order_map.get(item.section_id, 999),
                }
            )

        normalized_citation_style = normalize_citation_style(citation_style)
        citation_record_ids = _collect_citation_record_ids(compiled_facts)
        citation_entries = build_citation_entries(
            event_id=event_id,
            record_ids=citation_record_ids,
            style=normalized_citation_style,
        )
        if citation_entries:
            next_order = (
                max((int(section.get("order", 0)) for section in rendered_sections), default=0) + 1
            )
            rendered_sections.append(
                {
                    "section_id": "references",
                    "title": "参考文献",
                    "markdown": render_citations_markdown(citation_entries),
                    "order": next_order,
                }
            )

        fallback_sections = rendered_sections
        metadata = {
            "run_mode": run_mode,
            "status": "success",
            "batch_id": resolved_batch_id,
            "analysis_model": batch_model_name,
            "analysis_prompt_version": batch_prompt_version,
            "synthesis_available": bool(synthesis_summary),
            "evidence_total_links": evidence_package.total_links,
            "evidence_total_conclusions": len(evidence_package.conclusions),
            "section_count": len(rendered_sections),
            "verification_total_issues": total_issues,
            "verification_errors": total_errors,
            "verification_warnings": total_warnings,
            "verification_passed_sections": sum(
                1 for result in verification_results.values() if result.passed
            ),
            "verification_failed_sections": sum(
                1 for result in verification_results.values() if not result.passed
            ),
            "benchmark_numeric_consistency": benchmark_summary.numeric_consistency,
            "benchmark_platform_consistency": benchmark_summary.platform_consistency,
            "benchmark_unsupported_claim_rate": benchmark_summary.unsupported_claim_rate,
            "benchmark_evidence_coverage": benchmark_summary.evidence_coverage,
            "benchmark_methodology_fidelity": benchmark_summary.methodology_fidelity,
            "benchmark_theory_overreach_rate": benchmark_summary.theory_overreach_rate,
            "citation_style": normalized_citation_style,
            "citation_count": len(citation_entries),
        }

        plotly_payload = _build_plotly_payload(
            analysis_summary=analysis_summary,
            compiled_facts=compiled_facts,
        )
        result = render(
            title=plan.title,
            event_id=event_id,
            abstract=abstract,
            sections=rendered_sections,
            metadata=metadata,
            output_dir=default_output_dir,
        )
        html_result = render_html(
            title=plan.title,
            event_id=event_id,
            abstract=abstract,
            sections=rendered_sections,
            metadata=metadata,
            output_dir=default_output_dir,
            plotly_payload=plotly_payload,
            citation_entries=render_citations_plain(citation_entries),
        )
        pdf_result = render_pdf(
            html_content=html_result.html,
            event_id=event_id,
            output_dir=default_output_dir,
            base_url=str(_project_root()),
        )
        result.html_path = html_result.file_path
        result.pdf_path = pdf_result.file_path
        logger.info(
            "generate_report 完成: event_id={}, batch_id={}, md={}, html={}, pdf={}, words={}, sections={}",
            event_id,
            resolved_batch_id,
            str(result.file_path) if result.file_path else None,
            str(result.html_path) if result.html_path else None,
            str(result.pdf_path) if result.pdf_path else None,
            result.word_count,
            result.section_count,
        )
        return result

    except Exception as exc:
        logger.exception(
            "generate_report 失败: event_id={}, batch_id={}, run_mode={}, error={}",
            event_id,
            batch_id,
            run_mode,
            str(exc),
        )
        metadata = {
            **metadata,
            "status": "failed",
            "error": str(exc),
        }
        if not fallback_sections:
            fallback_sections = [
                {
                    "section_id": "generation_error",
                    "title": "生成异常说明",
                    "markdown": f"报告生成过程中出现异常：{exc}",
                    "order": 1,
                }
            ]
        try:
            return render(
                title=fallback_title,
                event_id=event_id,
                abstract=fallback_abstract,
                sections=fallback_sections,
                metadata=metadata,
                output_dir=default_output_dir,
            )
        except Exception as render_exc:
            logger.exception(
                "generate_report 降级渲染失败: event_id={}, error={}",
                event_id,
                str(render_exc),
            )
            markdown = (
                f"# {fallback_title}\n\n"
                f"## 摘要\n{fallback_abstract}\n\n"
                f"## 生成异常说明\n报告生成失败：{exc}\n"
            )
            return ReportResult(
                title=fallback_title,
                event_id=event_id,
                markdown=markdown,
                file_path=None,
                word_count=len("".join(markdown.split())),
                section_count=1,
            )


def _build_analysis_summary(event_id: int, batch_id: int) -> dict:
    """从数据库构建分析结果摘要。"""
    with get_session() as session:
        total_posts = int(
            session.scalar(
                select(func.count(Post.id)).where(Post.event_id == event_id)
            )
            or 0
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

        stmt = (
            select(
                AnalysisResult.label_type,
                AnalysisResult.label_value,
                AnalysisResult.target,
            )
            .join(Post, Post.id == AnalysisResult.record_id)
            .where(
                AnalysisResult.batch_id == batch_id,
                AnalysisResult.record_type == "post",
                Post.event_id == event_id,
            )
        )
        rows = session.execute(stmt).all()

    sentiment_distribution: dict[str, int] = {}
    stance_distribution: dict[str, dict[str, int]] = {}
    frame_distribution: dict[str, int] = {}
    intensity_values: list[int] = []

    for label_type, label_value, target in rows:
        label_type = str(label_type or "").strip()
        label_value = str(label_value or "").strip()

        if label_type == "sentiment":
            sentiment_distribution[label_value] = sentiment_distribution.get(label_value, 0) + 1
            continue

        if label_type == "stance":
            target_key = str(target or "unknown_target")
            if target_key not in stance_distribution:
                stance_distribution[target_key] = {}
            stance_distribution[target_key][label_value] = (
                stance_distribution[target_key].get(label_value, 0) + 1
            )
            continue

        if label_type == "frame":
            frame_distribution[label_value] = frame_distribution.get(label_value, 0) + 1
            continue

        if label_type in {"intensity", "sentiment_intensity"}:
            try:
                intensity_values.append(int(label_value))
            except (TypeError, ValueError):
                continue

    top_targets = sorted(
        stance_distribution.keys(),
        key=lambda target_key: -sum(stance_distribution[target_key].values()),
    )
    top_frames = sorted(
        frame_distribution.keys(),
        key=lambda frame_key: -frame_distribution[frame_key],
    )

    intensity_stats = {"mean": None, "median": None}
    if intensity_values:
        intensity_stats = {
            "mean": round(float(statistics.mean(intensity_values)), 3),
            "median": float(statistics.median(intensity_values)),
        }

    summary = {
        "total_posts": total_posts,
        "sample_count": sample_count,
        "sentiment_distribution": dict(sorted(sentiment_distribution.items())),
        "stance_distribution": stance_distribution,
        "frame_distribution": dict(sorted(frame_distribution.items())),
        "top_targets": top_targets,
        "top_frames": top_frames,
        "intensity_stats": intensity_stats,
    }
    logger.info(
        "_build_analysis_summary 完成: event_id={}, batch_id={}, sentiments={}, stance_targets={}, frames={}, intensity_count={}",
        event_id,
        batch_id,
        len(sentiment_distribution),
        len(stance_distribution),
        len(frame_distribution),
        len(intensity_values),
    )
    return summary


def _prepare_section_data(
    section_plan: dict,
    analysis_summary: dict,
    evidence_package: EvidencePackage,
    synthesis_summary: dict[str, Any] | None = None,
    section_facts: SectionFacts | None = None,
) -> tuple[dict, list[dict]]:
    """为单个章节准备数据切片和证据。"""
    section_id = str(section_plan.get("section_id", "")).strip()
    data_sources = section_plan.get("data_sources", [])
    if not isinstance(data_sources, list):
        data_sources = []
    data_sources = [str(item).strip() for item in data_sources if str(item).strip()]
    if not data_sources:
        data_sources = [section_id]

    section_data: dict[str, Any] = {
        "section_id": section_id,
        "title": section_plan.get("title", ""),
        "description": section_plan.get("description", ""),
        "total_posts": analysis_summary.get("total_posts", 0),
        "sample_count": analysis_summary.get("sample_count", 0),
        "data_sources": data_sources,
    }

    sentiment_dist = analysis_summary.get("sentiment_distribution", {})
    stance_dist = analysis_summary.get("stance_distribution", {})
    frame_dist = analysis_summary.get("frame_distribution", {})

    for source in data_sources:
        if source == "sentiment_overview":
            section_data["sentiment"] = {
                "distribution": sentiment_dist,
                "total": sum(sentiment_dist.values()) if isinstance(sentiment_dist, dict) else 0,
            }
            continue

        if source == "intensity_overview":
            section_data["intensity"] = analysis_summary.get("intensity_stats", {})
            continue

        if source.startswith("stance_"):
            target = _resolve_target_from_source(source, stance_dist)
            section_data.setdefault("stance", []).append(
                {
                    "source": source,
                    "target": target,
                    "distribution": stance_dist.get(target, {}),
                }
            )
            continue

        if source == "frame_overview":
            frame_total = 0
            if isinstance(frame_dist, dict):
                for value in frame_dist.values():
                    try:
                        frame_total += int(value)
                    except (TypeError, ValueError):
                        continue
            section_data["frame"] = {
                "distribution": frame_dist if isinstance(frame_dist, dict) else {},
                "total": frame_total,
            }
            continue

        if source in {"cross_platform_summary", "cross_platform_comparison"}:
            if isinstance(synthesis_summary, dict):
                section_data["cross_platform"] = synthesis_summary.get("cross_platform", {})
            continue

        if source in {"trend_summary", "trend_analysis"}:
            if isinstance(synthesis_summary, dict):
                section_data["trend"] = synthesis_summary.get("trend_summary", {})
                section_data["trend_meta"] = synthesis_summary.get("trend_meta", {})
            continue

        if source in analysis_summary:
            section_data[source] = analysis_summary[source]

    evidence_sections = {item.report_section for item in evidence_package.conclusions}
    candidate_sections = [src for src in data_sources if src in evidence_sections]
    if section_id in evidence_sections and section_id not in candidate_sections:
        candidate_sections.append(section_id)

    evidence_rows: list[dict] = []
    seen_ids: set[int] = set()
    for report_section in candidate_sections:
        rows = get_top_k_for_section(
            event_id=evidence_package.event_id,
            report_section=report_section,
        )
        for row in rows:
            if not isinstance(row, dict):
                continue
            try:
                evidence_id = int(row.get("id"))
            except (TypeError, ValueError):
                continue
            if evidence_id in seen_ids:
                continue
            evidence_rows.append(row)
            seen_ids.add(evidence_id)

    # 综合性章节（discussion / synthesis_discussion / key_findings）若未匹配到证据，
    # 回退到所有可用 evidence sections，避免因 data_sources 为聚合键而丢失引用。
    if not evidence_rows and section_id in _SYNTHESIS_SECTIONS:
        for report_section in sorted(evidence_sections):
            rows = get_top_k_for_section(
                event_id=evidence_package.event_id,
                report_section=report_section,
            )
            for row in rows:
                if not isinstance(row, dict):
                    continue
                try:
                    evidence_id = int(row.get("id"))
                except (TypeError, ValueError):
                    continue
                if evidence_id in seen_ids:
                    continue
                evidence_rows.append(row)
                seen_ids.add(evidence_id)

    logger.info(
        "_prepare_section_data 完成: section_id={}, sources={}, evidence_rows={}",
        section_id,
        data_sources,
        len(evidence_rows),
    )
    if section_facts is not None:
        section_data["facts"] = {
            "section_id": section_facts.section_id,
            "data_manifest": list(section_facts.data_manifest),
            "statistics": section_facts.statistics,
            "evidence_quotes": section_facts.evidence_quotes,
            "platforms_available": list(section_facts.platforms_available),
            "sample_count": int(section_facts.sample_count),
            "methodology_params": section_facts.methodology_params,
        }
        section_data["data_manifest"] = list(section_facts.data_manifest)
        section_data["evidence_quotes"] = section_facts.evidence_quotes
        if section_id == "cross_platform_comparison":
            comparability_note = section_facts.statistics.get("comparability_note")
            if comparability_note:
                section_data["comparability_note"] = str(comparability_note)
            crawl_metrics = section_facts.statistics.get("platform_crawl_metrics")
            if isinstance(crawl_metrics, dict):
                section_data["platform_crawl_metrics"] = crawl_metrics

    return section_data, evidence_rows


def _resolve_batch(
    session,
    event_id: int,
    batch_id: int | None,
) -> tuple[int, AnalysisBatch]:
    """解析并获取批次对象。"""
    if batch_id is not None:
        batch = session.get(AnalysisBatch, int(batch_id))
        if batch is None:
            raise ValueError(f"batch_id={batch_id} 不存在")
        if int(batch.event_id) != int(event_id):
            raise ValueError(
                f"batch_id={batch_id} 不属于 event_id={event_id}（实际 event_id={batch.event_id}）"
            )
        return int(batch.id), batch

    stmt = (
        select(AnalysisBatch)
        .where(AnalysisBatch.event_id == event_id)
        .order_by(AnalysisBatch.id.desc())
        .limit(1)
    )
    latest = session.scalar(stmt)
    if latest is None:
        raise ValueError(f"event_id={event_id} 无可用 AnalysisBatch")
    return int(latest.id), latest


def _build_event_context(
    event: Event,
    background_sources: list[BackgroundSource] | None = None,
) -> str:
    parts = [f"事件名称：{event.name}"]
    if event.description:
        parts.append(f"事件描述：{event.description}")

    sources = background_sources or []
    if sources:
        lines = ["背景新闻来源（Tavily）："]
        for source in sources[:5]:
            title = str(source.title or "").strip()
            if not title:
                continue
            media = str(source.source or "unknown").strip()
            published = str(source.published_date or "未知时间").strip()
            url = str(source.url or "").strip()
            summary = _trim_text(str(source.content or "").strip(), 120)

            line = f"- [{media} | {published}] {title}"
            if summary:
                line += f"：{summary}"
            if url:
                line += f"（{url}）"
            lines.append(line)
        if len(lines) > 1:
            parts.append("\n".join(lines))

    return "\n".join(parts)


def _resolve_target_from_source(source: str, stance_distribution: dict[str, dict[str, int]]) -> str:
    """将 report_section 的 stance_xxx 映射回 target。"""
    if not source.startswith("stance_"):
        return source
    raw = source[len("stance_"):]
    direct = raw.replace("_", " ")
    if direct in stance_distribution:
        return direct

    raw_norm = raw.replace(" ", "_")
    for key in stance_distribution:
        if key.replace(" ", "_") == raw_norm:
            return key
    return direct


def _load_background_sources(session, event: Event, max_results: int = 8) -> list[BackgroundSource]:
    """加载事件背景来源；若缓存为空则尝试 Tavily 抓取并入库。"""
    stmt = (
        select(BackgroundSource)
        .where(BackgroundSource.event_id == event.id)
        .order_by(BackgroundSource.id.desc())
        .limit(max(1, int(max_results)))
    )
    cached = list(session.scalars(stmt).all())
    if cached:
        return cached

    search_terms = _resolve_background_search_terms(event)
    rows = da_search_background(
        event_id=event.id,
        event_name=event.name,
        search_terms=search_terms,
        max_results=max_results,
        language="zh",
    )
    if not rows:
        return []

    inserted = 0
    seen_urls: set[str] = set()
    seed_term = search_terms[0] if search_terms else event.name
    for row in rows:
        if not isinstance(row, dict):
            continue
        title = str(row.get("title", "")).strip()
        url = str(row.get("url", "")).strip()
        if not title or not url:
            continue
        if url in seen_urls:
            continue
        seen_urls.add(url)

        source = BackgroundSource(
            event_id=event.id,
            source_type="tavily",
            title=title,
            url=url,
            content=str(row.get("content", "") or "").strip() or None,
            published_date=str(row.get("published_date", "") or "").strip() or None,
            source=str(row.get("source", "") or "").strip() or None,
            search_term=seed_term,
            relevance_score=row.get("relevance_score"),
        )
        session.add(source)
        inserted += 1

    if inserted == 0:
        return []

    session.flush()
    logger.info(
        "事件背景来源已写入: event_id={}, inserted={}",
        event.id,
        inserted,
    )
    return list(session.scalars(stmt).all())


def _resolve_background_search_terms(event: Event) -> list[str]:
    """为背景检索生成搜索词。优先 stance_targets，其次事件描述。"""
    terms: list[str] = []
    seen: set[str] = set()

    raw_targets = str(event.stance_targets or "").strip()
    if raw_targets:
        try:
            parsed = json.loads(raw_targets)
        except json.JSONDecodeError:
            parsed = []
            logger.warning("event.stance_targets 解析失败，忽略该字段: event_id={}", event.id)

        if isinstance(parsed, list):
            for item in parsed:
                text = str(item).strip()
                if not text:
                    continue
                key = text.casefold()
                if key in seen:
                    continue
                seen.add(key)
                terms.append(text)
                if len(terms) >= 4:
                    return terms

    desc = str(event.description or "").strip()
    if desc:
        key = desc.casefold()
        if key not in seen:
            terms.append(desc[:40])

    return terms


def _trim_text(text: str, max_len: int) -> str:
    """截断过长文本，避免上下文注水。"""
    if max_len <= 0:
        return ""
    stripped = str(text or "").strip()
    if len(stripped) <= max_len:
        return stripped
    return stripped[: max_len - 1].rstrip() + "…"


def _load_evidence_package(event_id: int, batch_id: int) -> EvidencePackage:
    """从数据库加载已有的证据链，不重新构建。

    供 Report Engine 使用，避免重复调用 audit()。
    Pipeline 中 Engine 5 已经构建并写入证据链，此处只读取摘要。
    """
    from sinopulse.models.evidence import EvidenceLink

    with get_session() as session:
        stmt = (
            select(
                EvidenceLink.report_section,
                func.count(EvidenceLink.id).label("link_count"),
            )
            .where(
                EvidenceLink.event_id == event_id,
                EvidenceLink.record_type == "post",
            )
            .group_by(EvidenceLink.report_section)
        )
        rows = session.execute(stmt).all()

    conclusions = []
    total_links = 0
    for report_section, link_count in rows:
        conclusions.append(
            ConclusionGroup(
                label_type="",
                label_value="",
                target=None,
                report_section=str(report_section),
                claim_text="",
                sample_count=int(link_count),
            )
        )
        total_links += int(link_count)

    coverage = 1.0 if conclusions else 0.0

    logger.info(
        "_load_evidence_package 完成: event_id={}, sections={}, total_links={}",
        event_id,
        len(conclusions),
        total_links,
    )
    return EvidencePackage(
        event_id=event_id,
        conclusions=conclusions,
        total_links=total_links,
        coverage=coverage,
    )


def _load_synthesis_summary(event_id: int, run_mode: str) -> dict[str, Any]:
    """加载 Engine 6 综合分析摘要，失败时降级为空字典。"""
    try:
        report = synthesize(
            event_id=event_id,
            run_mode=run_mode,
            include_forum=False,
        )
    except Exception as exc:
        logger.warning(
            "加载综合分析失败，报告继续生成: event_id={}, run_mode={}, error={}",
            event_id,
            run_mode,
            str(exc),
        )
        return {}

    cross_platform = report.cross_platform if isinstance(report.cross_platform, dict) else {}
    trend_summary = report.trend_summary if isinstance(report.trend_summary, dict) else {}
    trend_meta = _derive_trend_meta(trend_summary)

    summary = {
        "status": report.status,
        "message": report.message,
        "platform_count": int(report.platform_count),
        "platforms": list(report.platforms),
        "cross_platform_available": bool(cross_platform),
        "cross_platform": cross_platform,
        "trend_available": bool(trend_summary) and not bool(trend_meta.get("is_insufficient")),
        "trend_summary": trend_summary,
        "trend_meta": trend_meta,
        "model_name": report.model_name,
        "prompt_version": report.prompt_version,
    }
    logger.info(
        "_load_synthesis_summary 完成: event_id={}, cross_platform={}, trend_available={}, trend_periods={}",
        event_id,
        summary["cross_platform_available"],
        summary["trend_available"],
        trend_meta.get("period_count", 0),
    )
    return summary


def _derive_trend_meta(trend_summary: dict[str, Any]) -> dict[str, Any]:
    """从趋势结果中提取结构化元信息。"""
    if not isinstance(trend_summary, dict):
        return {
            "period_count": 0,
            "total_volume": 0,
            "span_days": 0,
            "is_insufficient": True,
            "insufficient_reason": "缺少 trend_summary",
        }

    segments = trend_summary.get("time_segments", [])
    if not isinstance(segments, list):
        segments = []

    total_volume = 0
    period_labels: list[str] = []
    for item in segments:
        if not isinstance(item, dict):
            continue
        period = str(item.get("period", "")).strip()
        if period:
            period_labels.append(period)
        try:
            total_volume += int(item.get("volume", 0) or 0)
        except (TypeError, ValueError):
            continue

    span_days = _period_span_days(period_labels)
    trend_text = str(trend_summary.get("trend_summary", "")).strip()
    insufficient = "数据不足以做趋势分析" in trend_text
    reasons: list[str] = []
    if insufficient:
        reasons.append("趋势结果标记为数据不足")
    if len(segments) < 3:
        reasons.append(f"时间段不足（{len(segments)} < 3）")
    if span_days < 3:
        reasons.append(f"时间跨度过短（{span_days} 天）")
    if total_volume < 50:
        reasons.append(f"样本量不足（{total_volume} < 50）")

    return {
        "period_count": len(segments),
        "total_volume": total_volume,
        "span_days": span_days,
        "is_insufficient": insufficient or bool(reasons),
        "insufficient_reason": "；".join(reasons) if reasons else "",
    }


def _period_span_days(periods: list[str]) -> int:
    """计算时间段跨度（按自然日计，包含首尾）。"""
    points: list[date] = []
    for period in periods:
        for match in re.findall(r"\d{4}-\d{2}-\d{2}", str(period)):
            try:
                points.append(date.fromisoformat(match))
            except ValueError:
                continue
    if not points:
        return 0
    if len(points) == 1:
        return 1
    return (max(points) - min(points)).days + 1


def _collect_citation_record_ids(compiled_facts: dict[str, SectionFacts]) -> list[int]:
    """从 section_facts 的 evidence_quotes 收集引用 record_id。"""
    ids: list[int] = []
    seen: set[int] = set()
    for facts in compiled_facts.values():
        quotes = facts.evidence_quotes if isinstance(facts.evidence_quotes, list) else []
        for row in quotes:
            if not isinstance(row, dict):
                continue
            try:
                record_id = int(row.get("record_id"))
            except (TypeError, ValueError):
                continue
            if record_id in seen:
                continue
            seen.add(record_id)
            ids.append(record_id)
    return ids


def _build_plotly_payload(
    *,
    analysis_summary: dict[str, Any],
    compiled_facts: dict[str, SectionFacts],
) -> dict[str, Any]:
    """构建 HTML 图表用的 Plotly 数据载荷。"""
    sentiment_dist = analysis_summary.get("sentiment_distribution", {})
    if not isinstance(sentiment_dist, dict):
        sentiment_dist = {}
    sentiment_labels = list(sentiment_dist.keys())
    sentiment_values = [int(sentiment_dist.get(label, 0) or 0) for label in sentiment_labels]

    platform_labels: list[str] = []
    platform_values: list[int] = []
    cross = compiled_facts.get("cross_platform_comparison")
    if cross is not None:
        overview = cross.statistics.get("platform_overview", {})
        if isinstance(overview, dict):
            by_platform = overview.get("sample_count_by_platform", {})
            if isinstance(by_platform, dict):
                platform_labels = list(by_platform.keys())
                platform_values = [int(by_platform.get(name, 0) or 0) for name in platform_labels]

    payload: dict[str, Any] = {}
    if sentiment_labels and sentiment_values:
        payload["sentiment"] = {
            "labels": sentiment_labels,
            "values": sentiment_values,
        }
    if platform_labels and platform_values:
        payload["platform"] = {
            "platforms": platform_labels,
            "counts": platform_values,
        }
    return payload


def _apply_verification_policy(markdown: str, verification: VerificationResult) -> str:
    """根据校验结果修正章节文本。

    - error: 替换问题句为更自然的边界声明
    - warning: 保留问题句并追加 "[⚠ 未验证]"
    """
    if not verification.issues:
        return markdown

    severity_rank = {"warning": 1, "error": 2}
    claim_levels: dict[str, str] = {}
    for issue in verification.issues:
        claim = str(issue.claim_text or "").strip()
        if not claim:
            continue
        current = claim_levels.get(claim)
        if current is None or severity_rank.get(issue.severity, 0) > severity_rank.get(current, 0):
            claim_levels[claim] = issue.severity

    updated = str(markdown or "")
    for claim_text, severity in claim_levels.items():
        escaped = re.escape(claim_text)
        if severity == "error":
            updated, _ = re.subn(
                escaped,
                "现有数据不足以支持该具体断言。",
                updated,
                count=1,
            )
            continue

        if "[⚠ 未验证]" in claim_text:
            continue
        updated, _ = re.subn(escaped, f"{claim_text}[⚠ 未验证]", updated, count=1)

    return _cleanup_verification_placeholders(updated)


def _cleanup_verification_placeholders(markdown: str) -> str:
    """清理校验替换后残留的占位句，保持文档可读性。"""
    updated = str(markdown or "")
    placeholder = re.escape("现有数据不足以支持该具体断言。")

    # 连续占位句压缩为一句
    updated = re.sub(
        rf"(?:{placeholder}\s*){{2,}}",
        "现有数据不足，相关扩展结论从略。\n",
        updated,
    )
    # 单独成行的占位句直接移除
    updated = re.sub(
        rf"(?m)^[ \t>*-]*{placeholder}[ \t]*$",
        "",
        updated,
    )
    # 紧挨着后续正文的占位句直接删掉，保留后面的有效文本
    updated = re.sub(
        rf"{placeholder}\s*(?=[\u4e00-\u9fffA-Za-z0-9\"“‘(<])",
        "",
        updated,
    )
    # 清理多余空行
    updated = re.sub(r"\n{3,}", "\n\n", updated)
    return updated.strip()


def _project_root() -> Path:
    """返回项目根目录。"""
    return Path(__file__).resolve().parents[3]


__all__ = [
    "generate_report",
    "_build_analysis_summary",
    "_prepare_section_data",
    "_apply_verification_policy",
]
