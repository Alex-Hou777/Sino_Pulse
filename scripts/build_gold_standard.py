"""多数表决法生成 gold standard 标注文件。

将 Mr. K、Mr. C、克劳德 三位标注者的结果合并，
统一 target 命名后，对 5 个维度进行 2-of-3 多数投票。
"""

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import openpyxl

ANNOTATION_DIR = Path(
    "/Users/alex/Library/Mobile Documents/com~apple~CloudDocs/Sino Pulse/code book/标注结果"
)
OUTPUT_PATH = Path(
    "/Users/alex/Library/Mobile Documents/com~apple~CloudDocs/Sino Pulse/Sino_Pulse/data/annotation/gold_standard_event2.csv"
)

# ── Mr. C target → 标准 target 映射表 ──
# 标准 target 列表来自 K 和 Claude 的共识命名
TARGET_MAP_C = {
    # === 已经是标准名称 ===
    "一个中国政策": "一个中国政策",
    "中国出口竞争力": "中国出口竞争力",
    "中国半导体自主化战略": "中国半导体自主化战略",
    "中国反制关税措施": "中国反制关税措施",
    "中国发展模式": "中国发展模式",
    "人民币汇率政策": "人民币汇率政策",
    "美国对伊朗军事行动": "美国对伊朗军事行动",
    "美国对华关税政策": "美国对华关税政策",
    "美联储货币政策": "美联储货币政策",
    "鸿蒙生态系统": "鸿蒙生态系统",
    "亲美舆论群体": "亲美舆论群体",
    # === 需要归一化的 ===
    # 关税政策变体 → 美国对华关税政策
    "美国升级关税威胁": "美国对华关税政策",
    "美国上调对华关税": "美国对华关税政策",
    "美国加征对华关税": "美国对华关税政策",
    "美国对华高关税政策": "美国对华关税政策",
    "美国关税政策": "美国对华关税政策",
    "特朗普全球关税政策": "美国对华关税政策",
    "特朗普对等关税政策": "美国对华关税政策",
    "美国301调查": "美国对华关税政策",
    "贸易战冲击": "美国对华关税政策",
    "美国对华遏制政策": "美国对华关税政策",
    "美国遏制中国战略": "美国对华关税政策",
    "美国制造业回流政策": "美国对华关税政策",
    "美日同盟对华经贸遏制": "美国对华关税政策",
    "中美全面脱钩": "美国对华关税政策",
    # 反制变体 → 中国反制关税措施
    "中国对美反制措施": "中国反制关税措施",
    # 谈判变体 → 中美贸易谈判进程
    "中美关税缓和": "中美贸易谈判进程",
    "中美贸易休战": "中美贸易谈判进程",
    "中美农产品贸易重启": "中美贸易谈判进程",
    "美国对华谈判施压": "中美贸易谈判进程",
    # 科技/半导体变体 → 中国半导体自主化战略 或 美国对华科技出口管制
    "中国科技产业升级": "中国半导体自主化战略",
    "中国产业升级": "中国半导体自主化战略",
    "美国对华半导体策略": "美国对华科技出口管制",
    "全球存储芯片供应": "中国半导体自主化战略",
    "存储芯片涨价逻辑": "中国半导体自主化战略",
    "芯片板块": "中国半导体自主化战略",
    "AI大规模替代就业": "中国半导体自主化战略",
    # 出口/供应链变体 → 中国出口竞争力
    "中国供应链主导地位": "中国出口竞争力",
    "中国自给自足战略": "中国出口竞争力",
    "出口依赖型增长模式": "中国出口竞争力",
    # 军事/中东变体 → 美国对伊朗军事行动
    "中东战争升级": "美国对伊朗军事行动",
    "伊朗战争持续升级": "美国对伊朗军事行动",
    # 货币变体 → 美联储货币政策
    "美元霸权": "美联储货币政策",
    # 台海变体
    "日本涉台言论": "台海和平统一前景",
    "美日同盟关系": "美国国际信誉",
    # 金融市场
    "A股市场": "美国对华关税政策",  # 相关帖文讨论关税对 A 股影响
    # 舆论相关
    "网络情绪化传播": "亲美舆论群体",
}

# K 也有一个需要归一化的（出现在 ID 233）
TARGET_MAP_K = {
    "中美贸易摩擦": "美国对华关税政策",
}


def _normalize_target(target: str, annotator: str) -> str:
    """将 target 归一化到标准名称。"""
    t = target.strip()
    if annotator == "C":
        return TARGET_MAP_C.get(t, t)
    if annotator == "K":
        return TARGET_MAP_K.get(t, t)
    return t  # Claude 已经标准化


# ── 数据加载 ──

def load_k() -> dict[int, list[dict]]:
    data: dict[int, list[dict]] = defaultdict(list)
    path = ANNOTATION_DIR / "Mr. K.csv"
    with path.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            pid = int(row["id"])
            data[pid].append(row)
    return dict(data)


def load_c() -> dict[int, list[dict]]:
    data: dict[int, list[dict]] = defaultdict(list)
    wb = openpyxl.load_workbook(ANNOTATION_DIR / "Mr. C.xlsx")
    ws = wb.active
    headers = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))]
    for row in ws.iter_rows(min_row=2, values_only=True):
        d = {h: (str(v) if v is not None else "") for h, v in zip(headers, row)}
        pid = int(d["id"])
        data[pid].append(d)
    return dict(data)


def load_cl() -> dict[int, list[dict]]:
    data: dict[int, list[dict]] = defaultdict(list)
    path = ANNOTATION_DIR / "克劳德.csv"
    with path.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            pid = int(row["id"])
            data[pid].append(row)
    return dict(data)


def _get_field(rows: list[dict], field: str) -> str:
    """取第一行的指定字段（primary target 对应的那行）。"""
    return (rows[0].get(field, "") or "").strip()


def _majority_vote(vals: list[str]) -> str | None:
    """三选二多数投票。返回多数值或 None（三方不一致）。"""
    if not vals:
        return None
    counter = Counter(vals)
    top, count = counter.most_common(1)[0]
    if count >= 2:
        return top
    return None


def _majority_vote_intensity(vals: list[str]) -> str | None:
    """intensity 是数值型，三方不一致时取中位数。"""
    ints = []
    for v in vals:
        try:
            i = int(v)
            if 1 <= i <= 5:
                ints.append(i)
        except (TypeError, ValueError):
            continue
    if not ints:
        return None
    if len(ints) <= 1:
        return str(ints[0])
    # 多数投票
    counter = Counter(ints)
    top, count = counter.most_common(1)[0]
    if count >= 2:
        return str(top)
    # 三方都不同 → 取中位数
    ints.sort()
    return str(ints[len(ints) // 2])


def build_gold_standard():
    k_data = load_k()
    c_data = load_c()
    cl_data = load_cl()

    common_ids = sorted(set(k_data) & set(c_data) & set(cl_data))
    print(f"共同 ID 数: {len(common_ids)}")

    # 统计
    stats = {
        "sentiment": {"agree": 0, "disagree": 0},
        "intensity": {"agree": 0, "disagree": 0},
        "stance": {"agree": 0, "disagree": 0},
        "text_type": {"agree": 0, "disagree": 0},
        "frame": {"agree": 0, "disagree": 0},
        "target": {"agree": 0, "disagree": 0},
    }

    gold_rows: list[dict] = []

    for pid in common_ids:
        k_rows = k_data[pid]
        c_rows = c_data[pid]
        cl_rows = cl_data[pid]

        # ── 1. Target 统一 ──
        # 每个标注者的 primary target（第一个）
        k_target = _normalize_target(_get_field(k_rows, "human_stance_target"), "K")
        c_target = _normalize_target(_get_field(c_rows, "human_stance_target"), "C")
        cl_target = _normalize_target(_get_field(cl_rows, "human_stance_target"), "Cl")

        # 多数投票选 primary target
        target_vote = _majority_vote([k_target, c_target, cl_target])
        if target_vote:
            stats["target"]["agree"] += 1
            primary_target = target_vote
        else:
            stats["target"]["disagree"] += 1
            # 三方不一致时取 K 的（K 标注质量最稳定，target 与 Claude 高度一致）
            primary_target = k_target

        # ── 2. 获取各标注者对 primary target 对应的 target_original_phrase ──
        # 取多数 target 来源的 original phrase
        best_phrase = ""
        for rows, ann_target in [
            (k_rows, k_target),
            (c_rows, c_target),
            (cl_rows, cl_target),
        ]:
            if ann_target == primary_target:
                phrase = _get_field(rows, "target_original_phrase")
                if phrase and not best_phrase:
                    best_phrase = phrase

        # ── 3. Sentiment 多数投票 ──
        k_sent = _get_field(k_rows, "human_sentiment").lower()
        c_sent = _get_field(c_rows, "human_sentiment").lower()
        cl_sent = _get_field(cl_rows, "human_sentiment").lower()
        sent_vote = _majority_vote([k_sent, c_sent, cl_sent])
        if sent_vote:
            stats["sentiment"]["agree"] += 1
        else:
            stats["sentiment"]["disagree"] += 1
            # 三方不一致时取 K 的判断
            sent_vote = k_sent

        # ── 4. Intensity 多数投票 ──
        k_int = _get_field(k_rows, "sentiment_intensity")
        c_int = _get_field(c_rows, "sentiment_intensity")
        cl_int = _get_field(cl_rows, "sentiment_intensity")
        int_vote = _majority_vote_intensity([k_int, c_int, cl_int])
        if int_vote:
            stats["intensity"]["agree"] += 1
        else:
            stats["intensity"]["disagree"] += 1
            int_vote = k_int

        # ── 5. Stance 多数投票 ──
        # 取与 primary target 匹配的那行
        def _get_stance_for_target(rows, annotator, target):
            """找到与 target 最匹配的行的 stance。"""
            for r in rows:
                ann_t = _normalize_target(
                    (r.get("human_stance_target", "") or "").strip(), annotator
                )
                if ann_t == target:
                    return (r.get("human_stance", "") or "").strip().lower()
            # 找不到匹配的 target，用第一行
            return (rows[0].get("human_stance", "") or "").strip().lower()

        k_stance = _get_stance_for_target(k_rows, "K", primary_target)
        c_stance = _get_stance_for_target(c_rows, "C", primary_target)
        cl_stance = _get_stance_for_target(cl_rows, "Cl", primary_target)
        stance_vote = _majority_vote([k_stance, c_stance, cl_stance])
        if stance_vote:
            stats["stance"]["agree"] += 1
        else:
            stats["stance"]["disagree"] += 1
            stance_vote = k_stance

        # ── 6. Text Type 多数投票 ──
        k_tt = _get_field(k_rows, "text_type").lower()
        c_tt = _get_field(c_rows, "text_type").lower()
        cl_tt = _get_field(cl_rows, "text_type").lower()
        tt_vote = _majority_vote([k_tt, c_tt, cl_tt])
        if tt_vote:
            stats["text_type"]["agree"] += 1
        else:
            stats["text_type"]["disagree"] += 1
            tt_vote = k_tt

        # ── 7. Frame 多数投票 ──
        k_fr = _get_field(k_rows, "dominant_frame").lower()
        c_fr = _get_field(c_rows, "dominant_frame").lower()
        cl_fr = _get_field(cl_rows, "dominant_frame").lower()
        fr_vote = _majority_vote([k_fr, c_fr, cl_fr])
        if fr_vote:
            stats["frame"]["agree"] += 1
        else:
            stats["frame"]["disagree"] += 1
            fr_vote = k_fr

        # ── 8. Reasoning: 取 K 的 reasoning（最详细）──
        reasoning = _get_field(k_rows, "human_reasoning")

        # ── 9. 检测额外 target（K 和 Claude 都标了第二个 target 时保留）──
        k_targets_all = [
            _normalize_target((r.get("human_stance_target", "") or "").strip(), "K")
            for r in k_rows
        ]
        cl_targets_all = [
            _normalize_target((r.get("human_stance_target", "") or "").strip(), "Cl")
            for r in cl_rows
        ]
        extra_targets = set(k_targets_all) & set(cl_targets_all) - {primary_target}

        # 主行
        gold_rows.append(
            {
                "id": pid,
                "human_sentiment": sent_vote,
                "sentiment_intensity": int_vote,
                "human_stance_target": primary_target,
                "target_original_phrase": best_phrase,
                "human_stance": stance_vote,
                "text_type": tt_vote,
                "dominant_frame": fr_vote,
                "human_reasoning": reasoning,
            }
        )

        # 额外 target 行（2-of-3 同意存在的）
        for et in sorted(extra_targets):
            et_stance_k = _get_stance_for_target(k_rows, "K", et)
            et_stance_cl = _get_stance_for_target(cl_rows, "Cl", et)
            # C 也可能有变体匹配
            c_targets_all = [
                _normalize_target(
                    (r.get("human_stance_target", "") or "").strip(), "C"
                )
                for r in c_rows
            ]
            if et in c_targets_all:
                et_stance_c = _get_stance_for_target(c_rows, "C", et)
                et_stance = _majority_vote(
                    [et_stance_k, et_stance_c, et_stance_cl]
                ) or et_stance_k
            else:
                # 只有 K 和 Claude 有这个 target，取多数
                et_stance = (
                    et_stance_k if et_stance_k == et_stance_cl else et_stance_k
                )

            # 找 original phrase
            et_phrase = ""
            for rows, ann in [(k_rows, "K"), (cl_rows, "Cl")]:
                for r in rows:
                    t = _normalize_target(
                        (r.get("human_stance_target", "") or "").strip(), ann
                    )
                    if t == et:
                        p = (r.get("target_original_phrase", "") or "").strip()
                        if p:
                            et_phrase = p
                            break
                if et_phrase:
                    break

            gold_rows.append(
                {
                    "id": pid,
                    "human_sentiment": sent_vote,
                    "sentiment_intensity": int_vote,
                    "human_stance_target": et,
                    "target_original_phrase": et_phrase,
                    "human_stance": et_stance,
                    "text_type": tt_vote,
                    "dominant_frame": fr_vote,
                    "human_reasoning": f"(第二个target) {reasoning}",
                }
            )

    # ── 输出 CSV ──
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "human_sentiment",
        "sentiment_intensity",
        "human_stance_target",
        "target_original_phrase",
        "human_stance",
        "text_type",
        "dominant_frame",
        "human_reasoning",
    ]
    with OUTPUT_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(gold_rows)

    # ── 统计报告 ──
    print(f"\n=== Gold Standard 生成完成 ===")
    print(f"输出路径: {OUTPUT_PATH}")
    print(f"总记录数: {len(gold_rows)} (含 {len(gold_rows) - len(common_ids)} 条额外 target 行)")
    print(f"\n--- 多数投票一致率 ---")
    for dim, s in stats.items():
        total = s["agree"] + s["disagree"]
        rate = s["agree"] / total * 100 if total > 0 else 0
        print(f"  {dim:15s}: {s['agree']}/{total} ({rate:.1f}%)")

    # ── 检查 fallback 情况 ──
    print(f"\n--- Fallback (三方不一致，取 K 的判断) ---")
    for dim, s in stats.items():
        if s["disagree"] > 0:
            print(f"  {dim}: {s['disagree']} 条")

    # ── 标签分布 ──
    print(f"\n--- Gold Standard 标签分布 ---")
    primary_rows = [r for i, r in enumerate(gold_rows) if i < len(common_ids) or r["human_reasoning"].startswith("(第二个target)") is False]
    # 简化：用全部主行
    main_rows = gold_rows[:len(common_ids)]  # 不完全准确，但额外 target 行穿插了
    # 更好的方式
    seen_ids = set()
    main_rows = []
    for r in gold_rows:
        if r["id"] not in seen_ids:
            main_rows.append(r)
            seen_ids.add(r["id"])

    for dim in ["human_sentiment", "human_stance", "text_type", "dominant_frame"]:
        print(f"\n  {dim}:")
        c = Counter(r[dim] for r in main_rows)
        for label, cnt in c.most_common():
            print(f"    {label:20s}: {cnt} ({cnt/len(main_rows)*100:.1f}%)")

    print(f"\n  intensity:")
    c = Counter(r["sentiment_intensity"] for r in main_rows)
    for label, cnt in sorted(c.items()):
        print(f"    {label:20s}: {cnt} ({cnt/len(main_rows)*100:.1f}%)")

    print(f"\n  target (top 10):")
    all_target_counts = Counter(r["human_stance_target"] for r in gold_rows)
    for label, cnt in all_target_counts.most_common(10):
        print(f"    {label:25s}: {cnt}")


if __name__ == "__main__":
    build_gold_standard()
