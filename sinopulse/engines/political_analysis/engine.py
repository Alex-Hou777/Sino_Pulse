"""Engine 4 — Political Analysis Engine 主入口。

对 Engine 3 采样数据（Post.is_sample=True）执行情感/立场/议题/框架分类，
管理 Judge 裁决流程，执行聚类推断传播，写入 AnalysisResult 表。

对外接口：
    analyze(event_id, mode, seed) → AnalysisReport
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from sinopulse.engines.political_analysis.agents.judge_agent import JudgeAgent
from sinopulse.engines.political_analysis.agents.sentiment_agent import SentimentAgent
from sinopulse.engines.political_analysis.agents.stance_agent import StanceAgent
from sinopulse.engines.political_analysis.agents.topic_agent import TopicAgent
from sinopulse.engines.political_analysis.agents.frame_agent import FrameAgent
from sinopulse.engines.political_analysis.prompts.templates import PROMPT_VERSION
from sinopulse.llm.client import LLMClient
from sinopulse.llm.models import get_model_config
from sinopulse.models.analysis_batch import AnalysisBatch
from sinopulse.models.analysis_result import AnalysisResult
from sinopulse.models.comment import Comment
from sinopulse.models.database import get_session
from sinopulse.models.event import Event
from sinopulse.models.post import Post
from sinopulse.engines.political_analysis.skills.label_deriver import (
    derive_country_image,
    derive_policy_attitude,
)
from sinopulse.engines.political_analysis.skills.target_selector import select_targets
from sinopulse.utils.logger import logger

# 三档模式配置
_MODE_CONFIG: dict[str, dict[str, Any]] = {
    "economy": {
        "batch_size": 20,
        "sentiment_tier": "light",
        "stance_tier": "light",
        "topic_tier": "light",
        "frame_tier": "medium",
        "topic_enabled": False,
        "frame_enabled": False,
        "judge_enabled": False,
    },
    "standard": {
        "batch_size": 10,
        "sentiment_tier": "light",
        "stance_tier": "heavy",
        "topic_tier": "light",
        "frame_tier": "medium",
        "topic_enabled": True,
        "frame_enabled": True,
        "judge_enabled": True,
    },
    "research": {
        "batch_size": 5,
        "sentiment_tier": "medium",
        "stance_tier": "heavy",
        "topic_tier": "light",
        "frame_tier": "medium",
        "topic_enabled": True,
        "frame_enabled": True,
        "judge_enabled": True,
    },
}

_EVENT_TYPE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "trade_conflict": (
        "贸易",
        "关税",
        "出口",
        "进口",
        "经贸",
        "制裁",
        "tariff",
        "trade",
    ),
    "territorial_dispute": (
        "领土",
        "主权",
        "边界",
        "海域",
        "岛礁",
        "南海",
        "台海",
        "争端",
        "dispute",
    ),
    "diplomatic_incident": (
        "外交",
        "使馆",
        "会晤",
        "访问",
        "声明",
        "抗议",
        "谈判",
        "diplomatic",
    ),
    "military_security": (
        "军事",
        "军演",
        "安全",
        "导弹",
        "战机",
        "航母",
        "冲突",
        "战争",
        "war",
        "military",
    ),
}

_POLICY_TARGET_KEYWORDS = ("政策", "措施", "法案")
_COUNTRY_TARGET_HINTS = (
    "中国",
    "美国",
    "俄罗斯",
    "日本",
    "欧盟",
    "欧洲",
    "印度",
    "乌克兰",
    "台湾",
    "政府",
    "当局",
    "国家",
)


@dataclass(slots=True)
class AnalysisReport:
    """Engine 4 一次分析运行的汇总报告。"""

    event_id: int
    batch_id: int
    mode: str
    total_samples: int
    total_inferred: int
    total_judged: int
    sentiment_distribution: dict[str, int]
    stance_distribution: dict[str, dict[str, int]]
    processing_time_seconds: float


def analyze(
    event_id: int,
    mode: str = "standard",
    seed: int | None = None,
    record_type: str = "post",
) -> AnalysisReport:
    """对事件的采样集执行政治分析。

    Args:
        event_id: 事件 ID。
        mode: 分析模式（economy / standard / research）。
        seed: LLM seed，透传给所有 Agent，保证结果可复现。
        record_type: 分析对象类型（post / comment）。

    Returns:
        AnalysisReport 包含标注统计摘要。
    """
    if mode not in _MODE_CONFIG:
        raise ValueError(f"mode 必须是 {list(_MODE_CONFIG.keys())} 之一，实际: {mode!r}")
    if record_type not in {"post", "comment"}:
        raise ValueError(f"record_type 必须是 'post' 或 'comment'，实际: {record_type!r}")

    start_ts = time.perf_counter()
    cfg = _MODE_CONFIG[mode]

    logger.info(
        "Engine 4 analyze 开始: event_id={}, mode={}, record_type={}, seed={}",
        event_id,
        mode,
        record_type,
        seed,
    )

    with get_session() as session:
        # --- 1. 查询事件上下文和 stance_targets ---
        event = session.get(Event, event_id)
        if event is None:
            raise ValueError(f"event_id={event_id} 不存在")

        event_context = _build_event_context(event)
        stance_targets = _resolve_targets(event)
        event_type = _infer_event_type(event)
        target_event_config = {"event_name": event.name, "stance_targets": stance_targets}

        logger.info(
            "事件: name={}, event_type={}, stance_targets={}",
            event.name,
            event_type,
            stance_targets,
        )

        # --- 2. 查询采样集 ---
        sample_records = _load_sample_records(
            session=session,
            event_id=event_id,
            record_type=record_type,
        )
        total_samples = len(sample_records)

        llm = LLMClient(
            engine_name="political_analysis",
            run_mode=mode,
        )
        sentiment_agent = SentimentAgent(llm, run_mode=mode)
        stance_agent = StanceAgent(llm, run_mode=mode)
        topic_agent = TopicAgent(llm, run_mode=mode)
        frame_agent = FrameAgent(llm, run_mode=mode)
        judge_agent = JudgeAgent(llm, run_mode=mode)
        batch_prompt_version = sentiment_agent.prompt_version
        batch_prompt_version_id = sentiment_agent.prompt_version_id

        if total_samples == 0:
            logger.warning(
                "event_id={} 无可分析 {} 记录，跳过分析",
                event_id,
                record_type,
            )
            batch = _create_analysis_batch(
                session,
                event_id,
                mode,
                seed,
                0,
                prompt_version=batch_prompt_version,
                prompt_version_id=batch_prompt_version_id,
            )
            session.flush()
            elapsed = float(time.perf_counter() - start_ts)
            return AnalysisReport(
                event_id=event_id,
                batch_id=batch.id,
                mode=mode,
                total_samples=0,
                total_inferred=0,
                total_judged=0,
                sentiment_distribution={"positive": 0, "neutral": 0, "negative": 0},
                stance_distribution={},
                processing_time_seconds=elapsed,
            )

        # --- 3. 创建 AnalysisBatch ---
        batch = _create_analysis_batch(
            session,
            event_id,
            mode,
            seed,
            total_samples,
            prompt_version=batch_prompt_version,
            prompt_version_id=batch_prompt_version_id,
        )
        session.flush()
        batch_id = batch.id

        # --- 5. 分批标注 ---
        batch_size: int = cfg["batch_size"]
        all_sentiment: dict[int, dict[str, Any]] = {}   # record_id → sentiment结果
        all_stance: dict[int, list[dict[str, Any]]] = defaultdict(list)  # record_id → stance结果列表
        all_topic: dict[int, list[dict[str, Any]]] = defaultdict(list)  # record_id → topic结果列表
        all_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)  # record_id → frame结果列表
        total_judged = 0

        for batch_idx, batch_records in enumerate(_chunk(sample_records, batch_size)):
            logger.info(
                "分析批次 {}/{}: size={}",
                batch_idx + 1,
                -(-total_samples // batch_size),
                len(batch_records),
            )

            texts = [_build_text_item(record, record_type) for record in batch_records]
            parent_post_context = _resolve_parent_post_context(texts, record_type)

            # Sentiment 标注
            sent_input = {
                "texts": texts,
                "event_context": event_context,
                "record_type": record_type,
                "parent_post_content": parent_post_context,
                "seed": seed,
                "expected_count": len(texts),
                "event_type": event_type,
            }
            sent_result = sentiment_agent.run(sent_input)
            for item in sent_result.results:
                all_sentiment[item["id"]] = item

            # Stance 标注（per-post target selection）
            stance_result_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
            if stance_targets:
                for text_item in texts:
                    post_tgts = select_targets(
                        text_item["content"],
                        candidates=stance_targets,
                        max_targets=4,
                        event_config=target_event_config,
                    )
                    if not post_tgts:
                        continue
                    stance_input = {
                        "texts": [text_item],
                        "event_context": event_context,
                        "stance_targets": post_tgts,
                        "record_type": record_type,
                        "parent_post_content": text_item.get("parent_post_content"),
                        "seed": seed,
                        "event_type": event_type,
                    }
                    stance_result = stance_agent.run(stance_input)
                    for item in stance_result.results:
                        stance_result_map[item["id"]].append(item)
                        all_stance[item["id"]].append(item)

            # Topic 标注（每条文本 1-2 个议题）
            if cfg.get("topic_enabled", True):
                topic_input = {
                    "texts": texts,
                    "event_context": event_context,
                    "record_type": record_type,
                    "seed": seed,
                    "event_type": event_type,
                }
                topic_result = topic_agent.run(topic_input)
                for item in topic_result.results:
                    all_topic[item["id"]].append(item)

            # Frame 标注（每条文本 1-2 个框架）
            if cfg.get("frame_enabled", True):
                frame_input = {
                    "texts": texts,
                    "event_context": event_context,
                    "record_type": record_type,
                    "seed": seed,
                    "event_type": event_type,
                }
                frame_result = frame_agent.run(frame_input)
                for item in frame_result.results:
                    all_frame[item["id"]].append(item)

            # Judge 触发判断（逐条逐 target）
            if cfg["judge_enabled"] and stance_targets:
                for record in batch_records:
                    record_id = int(record["id"])
                    sent = all_sentiment.get(record_id)
                    if sent is None:
                        continue

                    # 只对该 post 实际被选中的 targets 做 judge
                    post_stance_targets = [
                        s.get("target") for s in stance_result_map.get(record_id, [])
                    ]
                    for target in post_stance_targets:
                        # 找该 target 的 stance 结果
                        stance_for_target = next(
                            (s for s in stance_result_map.get(record_id, [])
                             if s.get("target") == target),
                            None,
                        )

                        sent_dict = {
                            "label": sent.get("sentiment", "neutral"),
                            "confidence": sent.get("confidence", 0.5),
                            "reasoning": sent.get("reasoning", ""),
                        }
                        stance_dict = (
                            {
                                "label": stance_for_target.get("stance", "neutral"),
                                "confidence": stance_for_target.get("confidence", 0.5),
                                "reasoning": stance_for_target.get("reasoning", ""),
                                "target": target,
                            }
                            if stance_for_target
                            else None
                        )

                        if not JudgeAgent.should_trigger(sent_dict, stance_dict, mode):
                            continue

                        logger.debug(
                            "Judge 触发: record_type={}, record_id={}, target={}",
                            record_type, record_id, target,
                        )

                        judge_input = {
                            "record_id": record_id,
                            "text": str(record.get("content") or "").strip(),
                            "target": target,
                            "event_context": event_context,
                            "sentiment_result": sent_dict,
                            "stance_result": stance_dict,
                            "seed": seed,
                            "event_type": event_type,
                        }
                        judge_result = judge_agent.run(judge_input)
                        if judge_result.results:
                            verdict = judge_result.results[0]
                            total_judged += 1

                            # 用裁决结果覆盖原始标注
                            all_sentiment[record_id] = {
                                "id": record_id,
                                "sentiment": verdict["final_sentiment"],
                                "confidence": verdict["final_sentiment_confidence"],
                                "reasoning": verdict.get("reasoning", ""),
                                "model_name": judge_result.model_name,
                                "prompt_version": judge_result.prompt_version,
                            }
                            # 覆盖该 target 的 stance
                            updated = False
                            for item in all_stance[record_id]:
                                if item.get("target") == target:
                                    item.update({
                                        "stance": verdict["final_stance"],
                                        "confidence": verdict["final_stance_confidence"],
                                        "reasoning": verdict.get("reasoning", ""),
                                        "model_name": judge_result.model_name,
                                        "prompt_version": judge_result.prompt_version,
                                    })
                                    updated = True
                                    break
                            if not updated:
                                all_stance[record_id].append({
                                    "id": record_id,
                                    "target": target,
                                    "stance": verdict["final_stance"],
                                    "confidence": verdict["final_stance_confidence"],
                                    "reasoning": verdict.get("reasoning", ""),
                                    "model_name": judge_result.model_name,
                                    "prompt_version": judge_result.prompt_version,
                                })

        # --- 6. Label Writer：写入 AnalysisResult ---
        model_name = get_model_config(cfg["sentiment_tier"]).model_name

        for record_id, sent in all_sentiment.items():
                session.add(AnalysisResult(
                    record_type=record_type,
                    record_id=record_id,
                    label_type="sentiment",
                    label_value=sent.get("sentiment", "neutral"),
                    target=None,
                    confidence=float(sent.get("confidence", 0.5)),
                    model_name=sent.get("model_name", model_name),
                    prompt_version=sent.get("prompt_version", batch.prompt_version),
                    batch_id=batch_id,
                    is_inferred=False,
                ))

        stance_model_name = get_model_config(cfg["stance_tier"]).model_name
        for record_id, stance_list in all_stance.items():
            for stance_item in stance_list:
                session.add(AnalysisResult(
                    record_type=record_type,
                    record_id=record_id,
                    label_type="stance",
                    label_value=stance_item.get("stance", "neutral"),
                    target=stance_item.get("target"),
                    confidence=float(stance_item.get("confidence", 0.5)),
                    model_name=stance_item.get("model_name", stance_model_name),
                    prompt_version=stance_item.get("prompt_version", batch.prompt_version),
                    batch_id=batch_id,
                    is_inferred=False,
                ))

        topic_model_name = (
            get_model_config(cfg["topic_tier"]).model_name
            if cfg.get("topic_enabled", True)
            else None
        )
        for record_id, topic_list in all_topic.items():
            for topic_item in topic_list:
                session.add(AnalysisResult(
                    record_type=record_type,
                    record_id=record_id,
                    label_type="topic",
                    label_value=topic_item.get("topic", "public_opinion"),
                    target=None,
                    confidence=float(topic_item.get("confidence", 0.5)),
                    model_name=topic_item.get("model_name", topic_model_name),
                    prompt_version=topic_item.get("prompt_version", batch.prompt_version),
                    batch_id=batch_id,
                    is_inferred=False,
                ))

        frame_model_name = (
            get_model_config(cfg["frame_tier"]).model_name
            if cfg.get("frame_enabled", True)
            else None
        )
        for record_id, frame_list in all_frame.items():
            for frame_item in frame_list:
                session.add(AnalysisResult(
                    record_type=record_type,
                    record_id=record_id,
                    label_type="frame",
                    label_value=frame_item.get("frame", "other:框架不明确"),
                    target=None,
                    confidence=float(frame_item.get("confidence", 0.5)),
                    model_name=frame_item.get("model_name", frame_model_name),
                    prompt_version=frame_item.get("prompt_version", batch.prompt_version),
                    batch_id=batch_id,
                    is_inferred=False,
                ))

        # 确定性派生标签：policy_attitude + country_image
        all_record_ids = set(all_sentiment.keys()) | set(all_stance.keys())
        for record_id in sorted(all_record_ids):
            stance_rows = all_stance.get(record_id, [])
            sentiment_row = all_sentiment.get(record_id, {})
            sentiment_label = str(sentiment_row.get("sentiment", "neutral"))

            policy_attitude = derive_policy_attitude(stance_rows)
            policy_confidence = _derive_policy_attitude_confidence(stance_rows)
            session.add(AnalysisResult(
                record_type=record_type,
                record_id=record_id,
                label_type="policy_attitude",
                label_value=policy_attitude,
                target=None,
                confidence=policy_confidence,
                model_name="label_deriver",
                prompt_version="rule_v1",
                batch_id=batch_id,
                is_inferred=False,
            ))

            stance_for_country, stance_country_conf = _select_country_stance(stance_rows)
            country_image = derive_country_image(sentiment_label, stance_for_country)
            sentiment_conf = float(sentiment_row.get("confidence", 0.5))
            country_confidence = max(stance_country_conf, round(sentiment_conf * 0.8, 4))
            session.add(AnalysisResult(
                record_type=record_type,
                record_id=record_id,
                label_type="country_image",
                label_value=country_image,
                target=None,
                confidence=country_confidence,
                model_name="label_deriver",
                prompt_version="rule_v1",
                batch_id=batch_id,
                is_inferred=False,
            ))

        session.flush()
        logger.info(
            "Label Writer 完成: record_type={}, sentiment={}, stance={}, topic={}, frame={}, policy_attitude={}, country_image={}",
            record_type,
            len(all_sentiment),
            sum(len(v) for v in all_stance.values()),
            sum(len(v) for v in all_topic.values()),
            sum(len(v) for v in all_frame.values()),
            len(all_record_ids),
            len(all_record_ids),
        )

        # --- 7. Cluster Propagator（仅主贴） ---
        if record_type == "post":
            total_inferred = _propagate_clusters(
                session=session,
                event_id=event_id,
                batch_id=batch_id,
                stance_targets=stance_targets,
                sentiment_model_name=model_name,
                stance_model_name=stance_model_name,
                prompt_version=batch.prompt_version,
            )
        else:
            total_inferred = 0

        # --- 8. 更新 AnalysisBatch.total_analyzed ---
        batch.total_analyzed = total_samples + total_inferred
        session.flush()

        # --- 9. 统计分布 ---
        sentiment_dist = _compute_sentiment_distribution(session, batch_id)
        stance_dist = _compute_stance_distribution(session, batch_id, stance_targets)

        elapsed = float(time.perf_counter() - start_ts)

        logger.info(
            "Engine 4 analyze 完成: event_id={}, batch_id={}, "
            "record_type={}, samples={}, inferred={}, judged={}, elapsed={:.1f}s",
            event_id,
            batch_id,
            record_type,
            total_samples,
            total_inferred,
            total_judged,
            elapsed,
        )

        return AnalysisReport(
            event_id=event_id,
            batch_id=batch_id,
            mode=mode,
            total_samples=total_samples,
            total_inferred=total_inferred,
            total_judged=total_judged,
            sentiment_distribution=sentiment_dist,
            stance_distribution=stance_dist,
            processing_time_seconds=elapsed,
        )


# ----------------------------------------------------------------------
# 内部辅助函数
# ----------------------------------------------------------------------

def _build_event_context(event: Event) -> str:
    """从 Event 构建传给 Agent 的事件背景文本。"""
    parts = [event.name]
    if event.description:
        parts.append(event.description)
    if event.start_date:
        date_range = str(event.start_date)
        if event.end_date:
            date_range += f" 至 {event.end_date}"
        parts.append(f"时间：{date_range}")
    return "；".join(parts)


def _resolve_targets(event: Event) -> list[str]:
    """从 Event 获取 stance targets 列表。

    兼容策略：
    - 优先使用 event.stance_targets（JSON 序列化）
    - 无该字段或解析失败时，回退到 [event.name]
    """
    raw = event.stance_targets
    if not raw:
        return [event.name]

    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        logger.warning("event_id={} stance_targets 解析失败，回退 event.name", event.id)
        return [event.name]

    if not isinstance(parsed, list):
        logger.warning("event_id={} stance_targets 非列表，回退 event.name", event.id)
        return [event.name]

    normalized: list[str] = []
    seen: set[str] = set()
    for item in parsed:
        text = str(item).strip()
        key = text.casefold()
        if not text or key in seen:
            continue
        seen.add(key)
        normalized.append(text)

    return normalized or [event.name]


def _infer_event_type(event: Event) -> str | None:
    """根据事件名称和描述推断事件类型，用于 PoliPrompt 增强。"""
    text = " ".join(
        [
            str(event.name or "").strip().lower(),
            str(event.description or "").strip().lower(),
            str(event.stance_targets or "").strip().lower(),
        ]
    ).strip()
    if not text:
        return None

    scores: dict[str, int] = {}
    for event_type, keywords in _EVENT_TYPE_KEYWORDS.items():
        score = 0
        for keyword in keywords:
            token = keyword.strip().lower()
            if token and token in text:
                score += 1
        scores[event_type] = score

    best_type, best_score = max(scores.items(), key=lambda item: item[1])
    if best_score <= 0:
        return None
    return best_type


def _derive_policy_attitude_confidence(stance_rows: list[dict[str, Any]]) -> float:
    """为 policy_attitude 标签计算确定性置信度。"""
    if not stance_rows:
        return 0.35

    policy_rows = [
        row for row in stance_rows if _is_policy_target(str(row.get("target") or ""))
    ]
    if not policy_rows:
        return 0.35

    dominant = max(policy_rows, key=lambda row: _safe_confidence(row.get("confidence")))
    conf = _safe_confidence(dominant.get("confidence"))
    stance = str(dominant.get("stance") or "").strip().lower()
    if stance in {"support", "lean_support", "oppose", "lean_oppose"}:
        return round(max(conf, 0.4), 4)
    return round(max(conf * 0.7, 0.3), 4)


def _select_country_stance(stance_rows: list[dict[str, Any]]) -> tuple[str | None, float]:
    """从 stance 结果中选择最可能代表国家形象的立场。"""
    if not stance_rows:
        return None, 0.0

    prioritized: list[dict[str, Any]] = []
    for row in stance_rows:
        target = str(row.get("target") or "").strip()
        if not target or _is_policy_target(target):
            continue
        if any(hint in target for hint in _COUNTRY_TARGET_HINTS):
            prioritized.append(row)

    candidates = prioritized or [
        row
        for row in stance_rows
        if str(row.get("target") or "").strip()
        and not _is_policy_target(str(row.get("target") or ""))
    ]
    if not candidates:
        return None, 0.0

    dominant = max(candidates, key=lambda row: _safe_confidence(row.get("confidence")))
    stance = str(dominant.get("stance") or "").strip().lower()
    conf = _safe_confidence(dominant.get("confidence"))
    if stance in {"support", "lean_support", "oppose", "lean_oppose"}:
        return stance, round(conf, 4)
    return None, round(max(conf * 0.6, 0.25), 4)


def _is_policy_target(target: str) -> bool:
    normalized = str(target or "").strip()
    if not normalized:
        return False
    return any(keyword in normalized for keyword in _POLICY_TARGET_KEYWORDS)


def _safe_confidence(value: Any) -> float:
    try:
        conf = float(value)
    except (TypeError, ValueError):
        return 0.0
    if conf < 0:
        return 0.0
    if conf > 1:
        return 1.0
    return conf


def _load_sample_records(
    session: Session,
    event_id: int,
    record_type: str,
) -> list[dict[str, Any]]:
    """按 record_type 加载待分析样本记录。"""
    if record_type == "post":
        return _load_sample_posts(session, event_id)
    if record_type == "comment":
        return _load_sample_comments(session, event_id)
    return []


def _load_sample_posts(session: Session, event_id: int) -> list[dict[str, Any]]:
    """查询事件下所有 is_sample=True 的 Post，按 id 升序。"""
    stmt = (
        select(Post)
        .where(Post.event_id == event_id, Post.is_sample == True)  # noqa: E712
        .order_by(Post.id.asc())
    )
    posts = list(session.scalars(stmt).all())
    return [
        {
            "id": post.id,
            "content": (post.clean_content or post.content or "").strip(),
        }
        for post in posts
    ]


def _load_sample_comments(session: Session, event_id: int) -> list[dict[str, Any]]:
    """查询事件下可分析的评论样本。

    当前策略：使用 parent Post.is_sample=True 的评论作为分析输入。
    """
    stmt = (
        select(
            Comment.id.label("comment_id"),
            Comment.content.label("comment_content"),
            Comment.clean_content.label("comment_clean_content"),
            Post.content.label("parent_post_content"),
            Post.clean_content.label("parent_post_clean_content"),
        )
        .join(Post, Post.id == Comment.post_id)
        .where(
            Post.event_id == event_id,
            Post.is_sample == True,  # noqa: E712
        )
        .order_by(Comment.id.asc())
    )
    rows = session.execute(stmt).all()
    return [
        {
            "id": int(row.comment_id),
            "content": str(
                row.comment_clean_content or row.comment_content or ""
            ).strip(),
            "parent_post_content": str(
                row.parent_post_clean_content or row.parent_post_content or ""
            ).strip(),
        }
        for row in rows
    ]


def _build_text_item(record: dict[str, Any], record_type: str) -> dict[str, Any]:
    """构建 Agent 输入文本项。"""
    item = {
        "id": int(record["id"]),
        "content": str(record.get("content") or "").strip(),
    }
    if record_type == "comment":
        item["parent_post_content"] = str(record.get("parent_post_content") or "").strip()
    return item


def _resolve_parent_post_context(texts: list[dict[str, Any]], record_type: str) -> str:
    """解析评论批次共用的主贴上下文。"""
    if record_type != "comment":
        return ""

    contexts = {
        str(t.get("parent_post_content") or "").strip()
        for t in texts
        if str(t.get("parent_post_content") or "").strip()
    }
    if not contexts:
        return "（未提供主贴上下文）"
    if len(contexts) == 1:
        return next(iter(contexts))
    return "（本批评论来自多个主贴，已按评论文本语义综合判断）"


def _create_analysis_batch(
    session: Session,
    event_id: int,
    mode: str,
    seed: int | None,
    total_analyzed: int,
    prompt_version: str = PROMPT_VERSION,
    prompt_version_id: int | None = None,
) -> AnalysisBatch:
    """创建并持久化 AnalysisBatch 记录。"""
    cfg = _MODE_CONFIG[mode]
    model_name = get_model_config(cfg["stance_tier"]).model_name  # 主分析模型

    batch = AnalysisBatch(
        event_id=event_id,
        mode=mode,
        model_name=model_name,
        prompt_version=prompt_version,
        prompt_version_id=prompt_version_id,
        llm_seed=seed,
        total_analyzed=total_analyzed,
    )
    session.add(batch)
    return batch


def _propagate_clusters(
    session: Session,
    event_id: int,
    batch_id: int,
    stance_targets: list[str],
    sentiment_model_name: str,
    stance_model_name: str,
    prompt_version: str,
) -> int:
    """聚类推断传播：将样本标签传播到同簇非样本 Post。

    策略：
    - 按 cluster_id 分组已标注的 sample Post
    - 多数投票确定簇标签
    - 对非样本 Post 写入 is_inferred=True 的 AnalysisResult
    - 推断置信度 = 簇内平均置信度 × 0.9

    Returns:
        total_inferred: 实际写入的推断标签行数。
    """
    # 查询所有已标注样本的结果
    stmt_samples = (
        select(AnalysisResult, Post.cluster_id)
        .join(Post, Post.id == AnalysisResult.record_id)
        .where(
            Post.event_id == event_id,
            Post.is_sample == True,  # noqa: E712
            AnalysisResult.batch_id == batch_id,
            AnalysisResult.is_inferred == False,  # noqa: E712
        )
    )
    sample_rows = session.execute(stmt_samples).all()

    if not sample_rows:
        logger.info("Cluster Propagator: 无已标注样本，跳过")
        return 0

    # 按 cluster_id 分组：cluster_id → {label_type → {target → [results]}}
    cluster_labels: dict[str, dict[str, dict[str | None, list[AnalysisResult]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )

    for ar, cluster_id in sample_rows:
        if cluster_id is None:
            continue
        cluster_labels[cluster_id][ar.label_type][ar.target].append(ar)

    if not cluster_labels:
        logger.info("Cluster Propagator: 无有效 cluster_id，跳过")
        return 0

    # 查询所有非样本 Post（有 cluster_id）
    stmt_non_samples = (
        select(Post)
        .where(
            Post.event_id == event_id,
            Post.is_sample == False,  # noqa: E712
            Post.cluster_id.isnot(None),
        )
        .order_by(Post.id.asc())
    )
    non_sample_posts = list(session.scalars(stmt_non_samples).all())

    if not non_sample_posts:
        logger.info("Cluster Propagator: 无非样本 Post，跳过")
        return 0

    total_inferred = 0

    for post in non_sample_posts:
        cluster_id = post.cluster_id
        if cluster_id not in cluster_labels:
            continue

        for label_type, target_map in cluster_labels[cluster_id].items():
            for target, results in target_map.items():
                if not results:
                    continue

                # 多数投票
                label_counter: Counter[str] = Counter(r.label_value for r in results)
                majority_label, _ = label_counter.most_common(1)[0]

                # 平均置信度 × 衰减系数
                avg_confidence = sum(r.confidence for r in results) / len(results)
                inferred_confidence = round(avg_confidence * 0.9, 4)

                session.add(AnalysisResult(
                    record_type="post",
                    record_id=post.id,
                    label_type=label_type,
                    label_value=majority_label,
                    target=target,
                    confidence=inferred_confidence,
                    model_name="cluster_propagation",
                    prompt_version=prompt_version,
                    batch_id=batch_id,
                    is_inferred=True,
                ))
                total_inferred += 1

    session.flush()
    logger.info("Cluster Propagator 完成: total_inferred={}", total_inferred)
    return total_inferred


def _compute_sentiment_distribution(
    session: Session,
    batch_id: int,
) -> dict[str, int]:
    """统计本批次 sentiment 标签分布（含推断）。"""
    stmt = (
        select(AnalysisResult.label_value)
        .where(
            AnalysisResult.batch_id == batch_id,
            AnalysisResult.label_type == "sentiment",
        )
    )
    labels = list(session.scalars(stmt).all())
    dist: dict[str, int] = {
        "strong_positive": 0,
        "positive": 0,
        "neutral": 0,
        "negative": 0,
        "strong_negative": 0,
    }
    for label in labels:
        if label in dist:
            dist[label] += 1
    return dist


def _compute_stance_distribution(
    session: Session,
    batch_id: int,
    stance_targets: list[str],
) -> dict[str, dict[str, int]]:
    """统计本批次 stance 标签分布，按 target 分组（含推断）。"""
    if not stance_targets:
        return {}

    stmt = (
        select(AnalysisResult.target, AnalysisResult.label_value)
        .where(
            AnalysisResult.batch_id == batch_id,
            AnalysisResult.label_type == "stance",
        )
    )
    rows = session.execute(stmt).all()

    dist: dict[str, dict[str, int]] = {
        t: {
            "support": 0,
            "lean_support": 0,
            "neutral": 0,
            "lean_oppose": 0,
            "oppose": 0,
        }
        for t in stance_targets
    }
    for target, label in rows:
        if target in dist and label in dist[target]:
            dist[target][label] += 1

    return dist


def _chunk(lst: list[Any], size: int):
    """将列表切分为固定大小的批次。"""
    for i in range(0, len(lst), size):
        yield lst[i:i + size]
