"""Engine 6：综合分析引擎入口。"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import select

from sinopulse.engines.synthesis.agents.cross_platform import CrossPlatformAgent
from sinopulse.engines.synthesis.agents.forum_host import ForumHostAgent
from sinopulse.engines.synthesis.agents.trend_summarizer import TrendSummarizerAgent
from sinopulse.engines.synthesis.discussion_logger import DiscussionLog, save_discussion_log
from sinopulse.llm.client import LLMClient
from sinopulse.models.analysis_batch import AnalysisBatch
from sinopulse.models.analysis_result import AnalysisResult
from sinopulse.models.database import get_session
from sinopulse.models.event import Event
from sinopulse.models.post import Post
from sinopulse.utils.logger import logger

_SUPPORTED_RUN_MODES = {"economy", "standard", "research"}
_MAX_SAMPLES_PER_PLATFORM = 5
_MAX_TOPICS_PER_PLATFORM = 8
_MAX_SAMPLES_PER_PERIOD = 5
_MIN_TREND_PERIODS = 3
_MIN_TREND_VOLUME = 50


@dataclass(slots=True)
class SynthesisReport:
    """Engine 6 一次综合分析的结果。"""

    event_id: int
    batch_id: int
    run_mode: str
    platform_count: int
    platforms: list[str]
    status: str
    message: str
    cross_platform: dict[str, Any] | None
    trend_summary: dict[str, Any] | None
    forum_debate: dict[str, Any] | None
    model_name: str | None
    prompt_version: str | None
    total_tokens: int


def synthesize(
    event_id: int,
    run_mode: str = "standard",
    seed: int | None = None,
    include_forum: bool = True,
) -> SynthesisReport:
    """跨平台综合分析。

    Args:
        event_id: 事件 ID。
        run_mode: 运行模式（economy / standard / research）。
        seed: LLM seed。
        include_forum: 是否执行 research 模式下的 Forum 辩论。
    """
    if run_mode not in _SUPPORTED_RUN_MODES:
        raise ValueError(
            f"run_mode 必须是 {sorted(_SUPPORTED_RUN_MODES)} 之一，实际: {run_mode!r}"
        )

    with get_session() as session:
        event = session.get(Event, event_id)
        if event is None:
            raise ValueError(f"event_id={event_id} 不存在")

        batch_id, _ = _resolve_batch(session, event_id)
        platform_results, platform_samples = _build_platform_inputs(
            session=session,
            event_id=event_id,
            batch_id=batch_id,
        )
        time_series, period_samples, trend_meta = _build_time_series_inputs(
            session=session,
            event_id=event_id,
            batch_id=batch_id,
        )
        event_context = _build_event_context(event)

    platforms = sorted(platform_results.keys())
    platform_count = len(platforms)

    cross_platform_result = None
    trend_result = None
    cross_platform_payload: dict[str, Any] | None = None
    trend_payload: dict[str, Any] | None = None
    status = "completed"
    messages: list[str] = []
    total_tokens = 0

    # 1) 跨平台对比：至少 2 个平台才执行
    if platform_count >= 2:
        cross_llm = LLMClient(
            engine_name="synthesis",
            agent_name="cross_platform_agent",
            run_mode=run_mode,
        )
        cross_platform_agent = CrossPlatformAgent(llm_client=cross_llm, run_mode=run_mode)
        cross_platform_result = cross_platform_agent.run(
            {
                "event_context": event_context,
                "platform_results": platform_results,
                "platform_samples": platform_samples,
                "seed": seed,
            }
        )
        cross_platform_payload = cross_platform_result.data
        total_tokens += cross_platform_result.total_tokens
    else:
        status = "degraded"
        messages.append(
            f"仅检测到 {platform_count} 个平台，已跳过跨平台对比分析。"
        )

    # 2) 趋势分析：优先执行；数据不足时降级输出
    if trend_meta["is_insufficient"]:
        trend_payload = _build_insufficient_trend_summary(
            time_series=time_series,
            reason=str(trend_meta["insufficient_reason"]),
        )
        messages.append("趋势分析降级：数据不足。")
    else:
        trend_llm = LLMClient(
            engine_name="synthesis",
            agent_name="trend_summarizer_agent",
            run_mode=run_mode,
        )
        trend_agent = TrendSummarizerAgent(llm_client=trend_llm, run_mode=run_mode)
        trend_result = trend_agent.run(
            {
                "event_context": event_context,
                "time_series": time_series,
                "period_samples": period_samples,
                "seed": seed,
            }
        )
        trend_payload = trend_result.data
        total_tokens += trend_result.total_tokens

    # 3) Forum 辩论：research 模式且有分析数据时执行
    forum_payload: dict[str, Any] | None = None
    if include_forum and run_mode == "research" and platform_results:
        forum_llm = LLMClient(
            engine_name="synthesis",
            agent_name="forum_host_agent",
            run_mode=run_mode,
        )
        forum_agent = ForumHostAgent(llm_client=forum_llm, run_mode=run_mode)

        # 合并所有平台的样本
        all_samples = []
        for plat_samples in platform_samples.values():
            all_samples.extend(plat_samples)

        forum_result = forum_agent.run(
            {
                "event_context": event_context,
                "analysis_data": platform_results,
                "samples": all_samples[:15],
                "seed": seed,
            }
        )
        forum_payload = forum_result.round_3_synthesis
        total_tokens += forum_result.total_tokens

        # 保存辩论日志
        discussion_log = DiscussionLog(
            event_id=event_id,
            round_1_findings=forum_result.round_1_findings,
            round_2_examinations=forum_result.round_2_examinations,
            round_3_synthesis=forum_result.round_3_synthesis,
            total_tokens=forum_result.total_tokens,
            total_duration_seconds=forum_result.total_duration_ms / 1000.0,
        )
        save_discussion_log(discussion_log)

        messages.append("Forum 辩论完成")
    elif run_mode != "research":
        pass  # economy/standard 不执行辩论
    elif not include_forum:
        messages.append("Forum 辩论已跳过（报告摘要模式）。")
    else:
        messages.append("无分析数据，已跳过 Forum 辩论。")

    if not messages:
        messages.append("跨平台分析与趋势分析完成")

    logger.info(
        "Engine 6 synthesize 完成: event_id={}, batch_id={}, platforms={}, "
        "cross_done={}, trend_done={}, forum_done={}, status={}",
        event_id,
        batch_id,
        platform_count,
        cross_platform_payload is not None,
        trend_payload is not None,
        forum_payload is not None,
        status,
    )

    model_name = None
    prompt_version = None
    if cross_platform_result is not None:
        model_name = cross_platform_result.model_name
        prompt_version = cross_platform_result.prompt_version
    elif trend_result is not None:
        model_name = trend_result.model_name
        prompt_version = trend_result.prompt_version

    return SynthesisReport(
        event_id=event_id,
        batch_id=batch_id,
        run_mode=run_mode,
        platform_count=platform_count,
        platforms=platforms,
        status=status,
        message="；".join(messages),
        cross_platform=cross_platform_payload,
        trend_summary=trend_payload,
        forum_debate=forum_payload,
        model_name=model_name,
        prompt_version=prompt_version,
        total_tokens=total_tokens,
    )


def _resolve_batch(
    session,
    event_id: int,
    batch_id: int | None = None,
) -> tuple[int, AnalysisBatch]:
    """解析并获取分析批次。"""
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


def _build_platform_inputs(
    session,
    event_id: int,
    batch_id: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """按平台聚合分析结果，构建 Agent 输入。"""
    stmt = (
        select(
            Post.platform,
            Post.id,
            Post.clean_content,
            Post.content,
            Post.likes,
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

    record_ids: dict[str, set[int]] = defaultdict(set)
    sentiment_dist: dict[str, Counter[str]] = defaultdict(Counter)
    stance_dist: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    topic_dist: dict[str, Counter[str]] = defaultdict(Counter)
    sample_posts: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)

    for (
        platform,
        record_id,
        clean_content,
        content,
        likes,
        label_type,
        label_value,
        target,
    ) in rows:
        platform_key = str(platform or "").strip() or "unknown"
        record_key = int(record_id)
        record_ids[platform_key].add(record_key)

        label_type_key = str(label_type or "").strip()
        label_value_key = str(label_value or "").strip()

        if label_type_key == "sentiment":
            sentiment_dist[platform_key][label_value_key] += 1
        elif label_type_key == "stance":
            target_key = str(target or "unknown_target").strip()
            stance_dist[platform_key][target_key][label_value_key] += 1
        elif label_type_key == "topic":
            topic_dist[platform_key][label_value_key] += 1

        if record_key not in sample_posts[platform_key]:
            text = str(clean_content or content or "").strip()
            sample_posts[platform_key][record_key] = {
                "id": record_key,
                "content": text,
                "likes": int(likes or 0),
            }

    platform_results: dict[str, dict[str, Any]] = {}
    platform_samples: dict[str, list[dict[str, Any]]] = {}

    for platform in sorted(record_ids.keys()):
        sentiments = _normalize_sentiment_distribution(sentiment_dist[platform])
        stances = {
            target: _normalize_stance_distribution(label_counter)
            for target, label_counter in stance_dist[platform].items()
        }
        topics = dict(
            sorted(
                topic_dist[platform].items(),
                key=lambda x: (-x[1], x[0]),
            )[:_MAX_TOPICS_PER_PLATFORM]
        )
        platform_results[platform] = {
            "sample_size": len(record_ids[platform]),
            "sentiment_distribution": sentiments,
            "sentiment_polarization": _calc_sentiment_polarization(sentiments),
            "stance_distribution": stances,
            "topic_distribution": topics,
            "topic_diversity": len(topic_dist[platform]),
        }

        sorted_samples = sorted(
            sample_posts[platform].values(),
            key=lambda x: (-int(x["likes"]), int(x["id"])),
        )
        platform_samples[platform] = sorted_samples[:_MAX_SAMPLES_PER_PLATFORM]

    return platform_results, platform_samples


def _normalize_sentiment_distribution(counter: Counter[str]) -> dict[str, int]:
    labels = {
        "strong_positive": 0,
        "positive": 0,
        "neutral": 0,
        "negative": 0,
        "strong_negative": 0,
    }
    for key, value in counter.items():
        if key in labels:
            labels[key] += int(value)
    return labels


def _normalize_stance_distribution(counter: Counter[str]) -> dict[str, int]:
    labels = {
        "support": 0,
        "lean_support": 0,
        "neutral": 0,
        "lean_oppose": 0,
        "oppose": 0,
    }
    for key, value in counter.items():
        if key in labels:
            labels[key] += int(value)
    return labels


def _calc_sentiment_polarization(sentiment_distribution: dict[str, int]) -> float:
    total = sum(int(v) for v in sentiment_distribution.values())
    if total <= 0:
        return 0.0
    strong = int(sentiment_distribution.get("strong_positive", 0)) + int(
        sentiment_distribution.get("strong_negative", 0)
    )
    return round(strong / total, 4)


def _build_event_context(event: Event) -> str:
    parts = [f"事件名称：{event.name}"]
    if event.description:
        parts.append(f"事件描述：{event.description}")
    if event.start_date:
        date_range = str(event.start_date)
        if event.end_date:
            date_range += f" 至 {event.end_date}"
        parts.append(f"事件时间：{date_range}")
    return "\n".join(parts)


def _build_time_series_inputs(
    session,
    event_id: int,
    batch_id: int,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """按时间分段构建趋势分析输入。"""
    stmt = (
        select(
            Post.id,
            Post.publish_time,
            Post.crawl_time,
            Post.clean_content,
            Post.content,
            Post.likes,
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

    period_data: dict[str, dict[str, Any]] = {}
    global_stance_targets: Counter[str] = Counter()
    for (
        record_id,
        publish_time,
        crawl_time,
        clean_content,
        content,
        likes,
        label_type,
        label_value,
        target,
    ) in rows:
        period_key = _resolve_period_key(publish_time, crawl_time)
        if period_key not in period_data:
            period_data[period_key] = {
                "record_ids": set(),
                "sentiment_counter": Counter(),
                "stance_counter_by_target": defaultdict(Counter),
                "sample_posts": {},
            }
        bucket = period_data[period_key]
        rec_id = int(record_id)
        bucket["record_ids"].add(rec_id)

        label_type_key = str(label_type or "").strip()
        label_value_key = str(label_value or "").strip()
        if label_type_key == "sentiment":
            bucket["sentiment_counter"][label_value_key] += 1
        elif label_type_key == "stance":
            target_key = str(target or "unknown_target").strip()
            bucket["stance_counter_by_target"][target_key][label_value_key] += 1
            global_stance_targets[target_key] += 1

        if rec_id not in bucket["sample_posts"]:
            text = str(clean_content or content or "").strip()
            bucket["sample_posts"][rec_id] = {
                "id": rec_id,
                "content": text,
                "likes": int(likes or 0),
            }

    major_target = None
    if global_stance_targets:
        major_target = global_stance_targets.most_common(1)[0][0]

    time_series: list[dict[str, Any]] = []
    period_samples: dict[str, list[dict[str, Any]]] = {}

    sorted_periods = sorted(period_data.keys())
    for period in sorted_periods:
        bucket = period_data[period]
        volume = len(bucket["record_ids"])
        sentiments = _normalize_sentiment_distribution(bucket["sentiment_counter"])
        dominant_sentiment = _majority_label(sentiments, default="neutral")

        dominant_stance = "neutral"
        stance_distribution: dict[str, int] = {}
        if major_target:
            stance_counter = bucket["stance_counter_by_target"].get(major_target, Counter())
            stance_distribution = _normalize_stance_distribution(stance_counter)
            dominant_stance = _majority_label(stance_distribution, default="neutral")

        key_observation = (
            f"该时段样本量 {volume}，主导情感为 {dominant_sentiment}，"
            f"主要立场倾向为 {dominant_stance}。"
        )
        if volume < 10:
            key_observation += "样本量偏小，结论仅供参考。"

        time_series.append(
            {
                "period": period,
                "volume": volume,
                "dominant_sentiment": dominant_sentiment,
                "dominant_stance": dominant_stance,
                "key_observation": key_observation,
                "major_target": major_target or "unknown_target",
                "sentiment_distribution": sentiments,
                "stance_distribution": stance_distribution,
            }
        )

        samples = sorted(
            bucket["sample_posts"].values(),
            key=lambda x: (-int(x["likes"]), int(x["id"])),
        )
        period_samples[period] = samples[:_MAX_SAMPLES_PER_PERIOD]

    total_volume = sum(item["volume"] for item in time_series)
    span_days = _period_span_days(sorted_periods)
    reasons: list[str] = []
    if len(time_series) < _MIN_TREND_PERIODS:
        reasons.append(f"时间段不足（{len(time_series)} < {_MIN_TREND_PERIODS}）")
    if total_volume < _MIN_TREND_VOLUME:
        reasons.append(f"样本量不足（{total_volume} < {_MIN_TREND_VOLUME}）")
    if span_days < _MIN_TREND_PERIODS:
        reasons.append(f"时间跨度过短（{span_days} 天）")

    meta = {
        "period_count": len(time_series),
        "total_volume": total_volume,
        "span_days": span_days,
        "is_insufficient": len(reasons) > 0,
        "insufficient_reason": "；".join(reasons) if reasons else "",
    }
    return time_series, period_samples, meta


def _resolve_period_key(publish_time, crawl_time) -> str:
    dt = publish_time or crawl_time
    if isinstance(dt, datetime):
        return dt.date().isoformat()
    return "unknown_date"


def _period_span_days(periods: list[str]) -> int:
    points = []
    for period in periods:
        try:
            points.append(datetime.fromisoformat(period))
        except ValueError:
            continue
    if len(points) < 2:
        return 0
    return (max(points) - min(points)).days


def _majority_label(distribution: dict[str, int], default: str) -> str:
    if not distribution:
        return default
    best_label = default
    best_value = -1
    for label, value in distribution.items():
        iv = int(value)
        if iv > best_value:
            best_value = iv
            best_label = str(label)
    return best_label


def _build_insufficient_trend_summary(
    time_series: list[dict[str, Any]],
    reason: str,
) -> dict[str, Any]:
    """趋势分析降级输出。"""
    explanation = "数据不足以做趋势分析。"
    if reason:
        explanation += f" 原因：{reason}。"
    explanation += " 建议扩展采集时间窗口或提高样本量后重试。"

    return {
        "trend_summary": "数据不足以做趋势分析",
        "time_segments": [
            {
                "period": item.get("period", "unknown"),
                "volume": int(item.get("volume", 0)),
                "dominant_sentiment": item.get("dominant_sentiment", "neutral"),
                "dominant_stance": item.get("dominant_stance", "neutral"),
                "key_observation": str(item.get("key_observation", "")),
            }
            for item in time_series
        ],
        "turning_points": [],
        "evolution_pattern": "数据不足以做趋势分析",
        "pattern_explanation": explanation,
    }


__all__ = ["SynthesisReport", "synthesize"]
