"""Label Deriver 单元测试。"""

from __future__ import annotations

from sinopulse.engines.political_analysis.skills.label_deriver import (
    derive_country_image,
    derive_policy_attitude,
)


def test_derive_policy_attitude_no_policy_target() -> None:
    rows = [
        {"target": "美国", "stance": "oppose", "confidence": 0.9},
        {"target": "中美贸易摩擦", "stance": "neutral", "confidence": 0.8},
    ]
    assert derive_policy_attitude(rows) == "无明确态度"


def test_derive_policy_attitude_support_and_oppose() -> None:
    support_rows = [
        {"target": "美国关税政策", "stance": "lean_support", "confidence": 0.71},
        {"target": "中国反制措施", "stance": "oppose", "confidence": 0.55},
    ]
    assert derive_policy_attitude(support_rows) == "支持当前政策"

    oppose_rows = [
        {"target": "美国关税法案", "stance": "lean_support", "confidence": 0.41},
        {"target": "中国反制措施", "stance": "lean_oppose", "confidence": 0.87},
    ]
    assert derive_policy_attitude(oppose_rows) == "反对当前政策"


def test_derive_policy_attitude_unknown_stance_returns_neutral_text() -> None:
    rows = [
        {"target": "美国关税政策", "stance": "unknown", "confidence": 0.9},
    ]
    assert derive_policy_attitude(rows) == "无明确态度"


def test_derive_country_image_from_stance() -> None:
    assert derive_country_image("positive", "support") == "正面"
    assert derive_country_image("negative", "lean_support") == "正面"
    assert derive_country_image("positive", "oppose") == "负面"
    assert derive_country_image("strong_negative", "lean_oppose") == "负面"
    assert derive_country_image("strong_positive", None) == "中立"
    assert derive_country_image("negative", "neutral") == "中立"
