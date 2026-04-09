"""Per-post stance target selector（确定性 Skill）。

根据文本中的实体命中和关键词匹配，为每条文本筛选 1-3 个最相关的
stance target，避免将全部 target 广播给每条文本。

设计原则：
- 纯确定性逻辑，不依赖 LLM
- 每个标准 target 配备一组判别关键词
- 未注册的 target 使用 jieba 分词自动提取关键词匹配
"""

from __future__ import annotations

from typing import Any

import jieba

# ------------------------------------------------------------------
# 标准 target → 判别关键词映射
# 关键词来源：gold standard 标注 + TARGET_MAP_C 别名归纳
# ------------------------------------------------------------------

TARGET_KEYWORDS: dict[str, list[str]] = {
    "美国对华关税政策": [
        "关税", "加征", "贸易战", "贸易摩擦", "对等关税",
        "脱钩", "遏制", "301", "制造业回流",
    ],
    "中国半导体自主化战略": [
        "半导体", "芯片", "存储芯片", "光刻机", "国产替代",
        "自主可控", "产业升级", "科技竞争", "晶圆",
        "AI", "大模型", "人工智能",
    ],
    "中国出口竞争力": [
        "出口", "外贸", "贸易顺差", "顺差", "供应链",
        "出口竞争",
    ],
    "美国对伊朗军事行动": [
        "伊朗", "中东", "军事行动", "以色列",
        "地面部队", "战争预算",
    ],
    "中美贸易谈判进程": [
        "谈判", "磋商", "休战", "缓和", "让步",
        "访华", "协议", "大豆", "进博", "重启",
    ],
    "美国国际信誉": [
        "信誉", "国际形象", "盟友", "孤立",
        "美日同盟", "国际地位", "信任",
        "衰落", "衰退", "回流", "忍让", "珍珠港",
    ],
    "美国对华科技出口管制": [
        "出口管制", "实体清单", "技术封锁",
        "芯片禁令", "制裁", "许可", "科技战",
    ],
    "美联储货币政策": [
        "美联储", "利率", "降息", "加息", "货币政策",
        "通胀", "联储",
    ],
    "亲美舆论群体": [
        "精神美国人", "精美", "公知", "带路党",
        "跪族", "捏造", "抹黑", "恶心",
    ],
    "人民币汇率政策": [
        "人民币", "汇率", "贬值", "升值", "中间价",
        "外汇",
    ],
    "鸿蒙生态系统": [
        "鸿蒙", "HarmonyOS", "华为",
    ],
    "中国反制关税措施": [
        "反制", "反击", "报复", "对美加征",
        "稀土",
    ],
    "中国发展模式": [
        "发展模式", "中国模式", "崛起",
        "超级大国", "金融系统", "金融霸权", "发展道路",
    ],
    "台海和平统一前景": [
        "台海", "台湾", "统一", "两岸", "涉台",
    ],
    "中国能源安全战略": [
        "能源安全", "石油", "天然气", "炼油",
        "能源",
    ],
    "一个中国政策": [
        "一个中国", "一中", "九二共识",
    ],
}


def get_targets_from_event_config(event_config: dict[str, Any] | None) -> list[str]:
    """从 EventConfig 读取 target 列表。

    规则：
    - 优先使用 event_config["stance_targets"]
    - 若为空，回退到 event_config["event_name"]
    """
    if not isinstance(event_config, dict):
        return []

    stance_targets = _normalize_terms(event_config.get("stance_targets"))
    if stance_targets:
        return stance_targets[:5]

    fallback_name = str(event_config.get("event_name") or "").strip()
    return [fallback_name] if fallback_name else []


def select_targets(
    text: str,
    candidates: list[str] | None = None,
    max_targets: int = 3,
    event_config: dict[str, Any] | None = None,
) -> list[str]:
    """为一条文本从候选 target 中筛选最相关的。

    匹配逻辑：
    1. 合并候选 target（candidates + EventConfig.stance_targets）
    2. 对每个候选 target，统计其关键词在文本中的命中次数
    3. 对未注册关键词的 target，使用 jieba 分词自动匹配
    4. 按命中次数降序排列，返回前 max_targets 个（score > 0）
    5. 若无任何命中，返回空列表

    Args:
        text: 文本内容。
        candidates: 候选 target 列表（可为空）。
        max_targets: 最多返回的 target 数量，默认 3。
        event_config: 事件配置（可选），支持从中读取 stance_targets。

    Returns:
        筛选后的 target 列表（0 ~ max_targets 个）。
    """
    resolved_candidates = _resolve_candidates(candidates, event_config)
    if not text or not resolved_candidates:
        return []

    scores: dict[str, int] = {}

    for target in resolved_candidates:
        keywords = TARGET_KEYWORDS.get(target)
        if keywords:
            score = sum(1 for kw in keywords if kw in text)
        else:
            # 未注册 target：jieba 分词后逐词匹配
            auto_keywords = _auto_segment_keywords(target)
            score = sum(1 for kw in auto_keywords if kw in text)

        if score > 0:
            scores[target] = score

    if not scores:
        return []

    sorted_targets = sorted(scores.items(), key=lambda x: -x[1])
    return [t for t, _ in sorted_targets[:max_targets]]


# 缓存未注册 target 的分词结果，避免重复分词
_auto_keywords_cache: dict[str, list[str]] = {}


def _auto_segment_keywords(target: str) -> list[str]:
    """用 jieba 将未注册的 target 名称自动拆分为关键词。

    保留长度 >= 2 的词，过滤停用词和虚词。
    结果会被缓存以避免重复分词开销。
    """
    if target in _auto_keywords_cache:
        return _auto_keywords_cache[target]

    stop_words = {"的", "了", "在", "是", "与", "和", "对", "等", "及", "之"}
    words = [w for w in jieba.cut(target) if len(w) >= 2 and w not in stop_words]
    _auto_keywords_cache[target] = words
    return words


def select_targets_batch(
    texts: list[dict[str, Any]],
    candidates: list[str] | None = None,
    max_targets: int = 3,
    event_config: dict[str, Any] | None = None,
) -> dict[int, list[str]]:
    """为一批文本各自筛选 targets。

    Args:
        texts: [{"id": int, "content": str}, ...]
        candidates: 全量候选 target 列表（可为空）。
        max_targets: 每条文本最多返回的 target 数量。
        event_config: 事件配置（可选），支持从中读取 stance_targets。

    Returns:
        {post_id: [target1, target2, ...], ...}
    """
    return {
        item["id"]: select_targets(
            item["content"],
            candidates=candidates,
            max_targets=max_targets,
            event_config=event_config,
        )
        for item in texts
    }


def _resolve_candidates(
    candidates: list[str] | None,
    event_config: dict[str, Any] | None,
) -> list[str]:
    """合并并去重候选 target 列表（保序）。"""
    merged: list[str] = []
    merged.extend(_normalize_terms(candidates))
    merged.extend(get_targets_from_event_config(event_config))
    return _normalize_terms(merged)


def _normalize_terms(raw_items: Any) -> list[str]:
    """归一化字符串列表：去空、去重、保序。"""
    if raw_items is None:
        return []
    if isinstance(raw_items, list):
        items = raw_items
    else:
        items = [raw_items]

    seen: set[str] = set()
    normalized: list[str] = []
    for item in items:
        text = str(item).strip()
        key = text.casefold()
        if not text or key in seen:
            continue
        seen.add(key)
        normalized.append(text)
    return normalized
