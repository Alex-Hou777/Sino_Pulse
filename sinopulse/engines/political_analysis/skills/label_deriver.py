"""Label Deriver — 确定性派生标签 Skill。

从已有标签结果中派生：
- policy_attitude（对政策态度）
- country_image（国家形象）

原则：纯规则推导，不调用 LLM。
"""

from __future__ import annotations

from typing import Any

_POLICY_TARGET_KEYWORDS = ("政策", "措施", "法案")


def derive_policy_attitude(stance_results: list[dict[str, Any]]) -> str:
    """从 stance 结果推导 policy_attitude。"""
    policy_targets = [
        row
        for row in (stance_results or [])
        if _is_policy_target(row.get("target"))
    ]
    if not policy_targets:
        return "无明确态度"

    dominant = max(policy_targets, key=lambda row: _safe_confidence(row.get("confidence")))
    stance = str(dominant.get("stance") or "").strip().lower()

    if stance in {"support", "lean_support"}:
        return "支持当前政策"
    if stance in {"oppose", "lean_oppose"}:
        return "反对当前政策"
    return "无明确态度"


def derive_country_image(sentiment: str, stance_for_country: str | None) -> str:
    """从 sentiment + stance 推导 country_image。"""
    del sentiment  # 预留字段，当前规则优先依据 country stance。

    stance = str(stance_for_country or "").strip().lower()
    if stance in {"support", "lean_support"}:
        return "正面"
    if stance in {"oppose", "lean_oppose"}:
        return "负面"
    return "中立"


def _is_policy_target(target: Any) -> bool:
    text = str(target or "").strip()
    if not text:
        return False
    return any(keyword in text for keyword in _POLICY_TARGET_KEYWORDS)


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


__all__ = [
    "derive_policy_attitude",
    "derive_country_image",
]
