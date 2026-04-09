"""评估 LLM prompt 与人工 gold standard 的一致率。

对 66 条 gold standard 样本执行 sentiment/stance LLM 推理，
计算 Accuracy 和 Cohen's Kappa，输出评估报告。
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sinopulse.engines.political_analysis.agents.sentiment_agent import SentimentAgent
from sinopulse.engines.political_analysis.agents.stance_agent import StanceAgent
from sinopulse.engines.political_analysis.skills.target_selector import (
    select_targets,
    select_targets_batch,
)
from sinopulse.llm.client import LLMClient
from sinopulse.models.database import get_session
from sinopulse.models.event import Event
from sinopulse.models.post import Post
from sinopulse.utils.logger import logger
from sqlalchemy import select

GOLD_CSV = Path(
    "/Users/alex/Library/Mobile Documents/com~apple~CloudDocs/Sino Pulse/Sino_Pulse"
    "/data/annotation/gold_standard_event2.csv"
)

EVENT_ID = 2


def _load_gold_standard() -> dict[int, list[dict]]:
    """加载 gold standard CSV，按 post_id 分组。"""
    data: dict[int, list[dict]] = defaultdict(list)
    with GOLD_CSV.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            pid = int(row["id"])
            data[pid].append(row)
    return dict(data)


def _load_sample_posts(post_ids: list[int]) -> list[dict[str, Any]]:
    """从数据库加载 Post 文本。"""
    with get_session() as session:
        stmt = (
            select(Post)
            .where(Post.event_id == EVENT_ID, Post.id.in_(post_ids))
            .order_by(Post.id.asc())
        )
        posts = list(session.scalars(stmt).all())
        result = [
            {
                "id": p.id,
                "content": (p.clean_content or p.content or "").strip(),
            }
            for p in posts
        ]
    return result


def _get_event_context() -> str:
    """获取事件描述。"""
    with get_session() as session:
        event = session.get(Event, EVENT_ID)
        parts = [event.name]
        if event.description:
            parts.append(event.description)
    return "；".join(parts)


def cohens_kappa(y_true: list[str], y_pred: list[str]) -> float:
    """计算 Cohen's Kappa 系数。"""
    assert len(y_true) == len(y_pred)
    n = len(y_true)
    if n == 0:
        return 0.0

    labels = sorted(set(y_true) | set(y_pred))
    label2idx = {label: i for i, label in enumerate(labels)}
    k = len(labels)

    # 混淆矩阵
    matrix = [[0] * k for _ in range(k)]
    for t, p in zip(y_true, y_pred):
        matrix[label2idx[t]][label2idx[p]] += 1

    # 观察一致率
    p_o = sum(matrix[i][i] for i in range(k)) / n

    # 期望一致率
    p_e = 0.0
    for i in range(k):
        row_sum = sum(matrix[i][j] for j in range(k))
        col_sum = sum(matrix[j][i] for j in range(k))
        p_e += (row_sum * col_sum)
    p_e /= (n * n)

    if p_e == 1.0:
        return 1.0
    return (p_o - p_e) / (1 - p_e)


def _collapse_sentiment_3(label: str) -> str:
    """5 档 → 3 档。"""
    if label in {"strong_positive", "positive"}:
        return "positive"
    if label in {"strong_negative", "negative"}:
        return "negative"
    return "neutral"


def _collapse_stance_3(label: str) -> str:
    """5 档 → 3 档。"""
    if label in {"support", "lean_support"}:
        return "support"
    if label in {"oppose", "lean_oppose"}:
        return "oppose"
    return "neutral"


def evaluate():
    gold_data = _load_gold_standard()
    # 主行（每个 ID 第一条 = primary target）
    primary_gold: dict[int, dict] = {}
    all_gold_targets: set[str] = set()
    for pid, rows in gold_data.items():
        primary_gold[pid] = rows[0]
        for r in rows:
            all_gold_targets.add(r["human_stance_target"])

    post_ids = sorted(primary_gold.keys())
    print(f"Gold standard: {len(post_ids)} 条, targets: {len(all_gold_targets)} 种")

    # 加载文本
    texts = _load_sample_posts(post_ids)
    event_context = _get_event_context()

    # 初始化 agents
    llm = LLMClient(engine_name="political_analysis", agent_name="eval", run_mode="standard")
    sentiment_agent = SentimentAgent(llm, run_mode="standard")
    stance_agent = StanceAgent(llm, run_mode="standard")

    # ── Sentiment 评估 ──
    print("\n=== Sentiment 评估 ===")
    print(f"发送 {len(texts)} 条文本到 LLM...")

    # 分批处理（每批 5 条，降低超时风险）
    all_sent_results: dict[int, dict] = {}
    batch_size = 5
    total_batches = -(-len(texts) // batch_size)
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        print(f"  批次 {i // batch_size + 1}/{total_batches}, size={len(batch)}")
        sent_input = {
            "texts": batch,
            "event_context": event_context,
            "seed": 42,
            "expected_count": len(batch),
        }
        for attempt in range(3):
            try:
                result = sentiment_agent.run(sent_input)
                for item in result.results:
                    all_sent_results[item["id"]] = item
                break
            except Exception as e:
                print(f"    重试 {attempt + 1}/3: {e!r}")
                if attempt == 2:
                    print(f"    跳过该批次")
                    for t in batch:
                        all_sent_results[t["id"]] = {
                            "id": t["id"], "sentiment": "neutral",
                            "intensity": 3, "confidence": 0.0,
                            "reasoning": "API timeout",
                        }

    # 对比
    y_true_sent5: list[str] = []
    y_pred_sent5: list[str] = []
    y_true_sent3: list[str] = []
    y_pred_sent3: list[str] = []
    y_true_int: list[int] = []
    y_pred_int: list[int] = []
    sent_errors: list[dict] = []

    for pid in post_ids:
        human = primary_gold[pid]["human_sentiment"].strip().lower()
        llm_item = all_sent_results.get(pid)
        if not llm_item:
            continue
        pred = llm_item["sentiment"]

        y_true_sent5.append(human)
        y_pred_sent5.append(pred)
        y_true_sent3.append(_collapse_sentiment_3(human))
        y_pred_sent3.append(_collapse_sentiment_3(pred))

        h_int = int(primary_gold[pid].get("sentiment_intensity", 3) or 3)
        p_int = llm_item.get("intensity", 3)
        y_true_int.append(h_int)
        y_pred_int.append(p_int)

        if human != pred:
            sent_errors.append({
                "id": pid,
                "human": human,
                "llm": pred,
                "reasoning": llm_item.get("reasoning", "")[:60],
            })

    sent_acc5 = sum(1 for a, b in zip(y_true_sent5, y_pred_sent5) if a == b) / len(y_true_sent5) * 100
    sent_kappa5 = cohens_kappa(y_true_sent5, y_pred_sent5)
    sent_acc3 = sum(1 for a, b in zip(y_true_sent3, y_pred_sent3) if a == b) / len(y_true_sent3) * 100
    sent_kappa3 = cohens_kappa(y_true_sent3, y_pred_sent3)
    int_exact = sum(1 for a, b in zip(y_true_int, y_pred_int) if a == b) / len(y_true_int) * 100
    int_within1 = sum(1 for a, b in zip(y_true_int, y_pred_int) if abs(a - b) <= 1) / len(y_true_int) * 100

    print(f"\nSentiment (5-class): Accuracy={sent_acc5:.1f}%, Kappa={sent_kappa5:.3f}")
    print(f"Sentiment (3-class): Accuracy={sent_acc3:.1f}%, Kappa={sent_kappa3:.3f}")
    print(f"Intensity: Exact={int_exact:.1f}%, Within±1={int_within1:.1f}%")
    print(f"错误案例: {len(sent_errors)} 条")
    for e in sent_errors[:10]:
        print(f"  ID {e['id']}: human={e['human']} → llm={e['llm']} | {e['reasoning']}")

    # ── Stance 评估（per-post target selection） ──
    print("\n=== Stance 评估 ===")
    stance_candidates = sorted(all_gold_targets)
    print(f"全量 targets: {len(stance_candidates)} 种")

    # Per-post target selection：每条文本只发送相关的 1-3 个 target
    post_targets = select_targets_batch(texts, stance_candidates, max_targets=4)
    total_pairs = sum(len(ts) for ts in post_targets.values())
    no_target_count = sum(1 for ts in post_targets.values() if not ts)
    print(
        f"Per-post target selection: "
        f"avg={total_pairs / len(texts):.1f} targets/post, "
        f"total_pairs={total_pairs} "
        f"(原 {len(texts)}×{len(stance_candidates)}={len(texts) * len(stance_candidates)}), "
        f"无匹配={no_target_count} 条"
    )

    all_stance_results: dict[int, dict[str, dict]] = defaultdict(dict)  # pid → {target → result}

    for idx, text_item in enumerate(texts):
        pid = text_item["id"]
        targets = post_targets.get(pid, [])
        if not targets:
            print(f"  [{idx + 1}/{len(texts)}] id={pid} 无匹配 target，跳过")
            continue

        print(f"  [{idx + 1}/{len(texts)}] id={pid}, targets({len(targets)})={targets}")
        stance_input = {
            "texts": [text_item],
            "event_context": event_context,
            "stance_targets": targets,
            "seed": 42,
        }
        for attempt in range(3):
            try:
                result = stance_agent.run(stance_input)
                for item in result.results:
                    all_stance_results[item["id"]][item["target"]] = item
                break
            except Exception as e:
                print(f"    重试 {attempt + 1}/3: {e!r}")
                if attempt == 2:
                    print(f"    跳过 id={pid}")

    # 对比：只比较 gold standard 中出现的 (id, target) 组合
    y_true_stance5: list[str] = []
    y_pred_stance5: list[str] = []
    y_true_stance3: list[str] = []
    y_pred_stance3: list[str] = []
    stance_errors: list[dict] = []

    for pid in post_ids:
        for gold_row in gold_data[pid]:
            target = gold_row["human_stance_target"].strip()
            human_stance = gold_row["human_stance"].strip().lower()

            llm_stance_item = all_stance_results.get(pid, {}).get(target)
            if not llm_stance_item:
                # LLM 没返回这个 target，算 neutral
                pred_stance = "neutral"
            else:
                pred_stance = llm_stance_item["stance"]

            y_true_stance5.append(human_stance)
            y_pred_stance5.append(pred_stance)
            y_true_stance3.append(_collapse_stance_3(human_stance))
            y_pred_stance3.append(_collapse_stance_3(pred_stance))

            if human_stance != pred_stance:
                stance_errors.append({
                    "id": pid,
                    "target": target,
                    "human": human_stance,
                    "llm": pred_stance,
                })

    stance_acc5 = sum(1 for a, b in zip(y_true_stance5, y_pred_stance5) if a == b) / len(y_true_stance5) * 100
    stance_kappa5 = cohens_kappa(y_true_stance5, y_pred_stance5)
    stance_acc3 = sum(1 for a, b in zip(y_true_stance3, y_pred_stance3) if a == b) / len(y_true_stance3) * 100
    stance_kappa3 = cohens_kappa(y_true_stance3, y_pred_stance3)

    print(f"\nStance (5-class): Accuracy={stance_acc5:.1f}%, Kappa={stance_kappa5:.3f}")
    print(f"Stance (3-class): Accuracy={stance_acc3:.1f}%, Kappa={stance_kappa3:.3f}")
    print(f"错误案例: {len(stance_errors)} 条")
    for e in stance_errors[:10]:
        print(f"  ID {e['id']} [{e['target']}]: human={e['human']} → llm={e['llm']}")

    # ── 汇总 ──
    print("\n" + "=" * 60)
    print("评估汇总")
    print("=" * 60)
    print(f"{'指标':<30s} {'数值':>10s} {'达标':>6s}")
    print("-" * 50)
    print(f"{'Sentiment Accuracy (5-class)':<30s} {sent_acc5:>9.1f}% {'✓' if sent_acc5 >= 70 else '✗':>5s}")
    print(f"{'Sentiment Accuracy (3-class)':<30s} {sent_acc3:>9.1f}% {'✓' if sent_acc3 >= 80 else '✗':>5s}")
    print(f"{'Sentiment Kappa (5-class)':<30s} {sent_kappa5:>10.3f} {'✓' if sent_kappa5 >= 0.5 else '✗':>5s}")
    print(f"{'Stance Accuracy (5-class)':<30s} {stance_acc5:>9.1f}% {'✓' if stance_acc5 >= 65 else '✗':>5s}")
    print(f"{'Stance Accuracy (3-class)':<30s} {stance_acc3:>9.1f}% {'✓' if stance_acc3 >= 75 else '✗':>5s}")
    print(f"{'Stance Kappa (5-class)':<30s} {stance_kappa5:>10.3f} {'✓' if stance_kappa5 >= 0.5 else '✗':>5s}")
    print(f"{'Intensity Exact Match':<30s} {int_exact:>9.1f}%")
    print(f"{'Intensity Within ±1':<30s} {int_within1:>9.1f}%")

    # ── LLM 分布 vs Gold 分布 ──
    print("\n--- Sentiment 分布对比 ---")
    print(f"{'标签':<20s} {'Gold':>6s} {'LLM':>6s}")
    gold_dist = Counter(y_true_sent5)
    llm_dist = Counter(y_pred_sent5)
    for label in ["strong_positive", "positive", "neutral", "negative", "strong_negative"]:
        print(f"{label:<20s} {gold_dist.get(label, 0):>6d} {llm_dist.get(label, 0):>6d}")

    print("\n--- Stance 分布对比 ---")
    print(f"{'标签':<20s} {'Gold':>6s} {'LLM':>6s}")
    gold_sdist = Counter(y_true_stance5)
    llm_sdist = Counter(y_pred_stance5)
    for label in ["support", "lean_support", "neutral", "lean_oppose", "oppose"]:
        print(f"{label:<20s} {gold_sdist.get(label, 0):>6d} {llm_sdist.get(label, 0):>6d}")


if __name__ == "__main__":
    evaluate()
