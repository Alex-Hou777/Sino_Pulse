"""PoliPrompt Skill 单元测试。"""

from __future__ import annotations

import pytest

from sinopulse.engines.political_analysis.skills.poliprompt import enhance_prompt


def test_enhance_prompt_injects_event_rules() -> None:
    """已知 event_type 应注入对应增强规则。"""
    base = "你是立场分析专家。"
    enriched = enhance_prompt(
        base_prompt=base,
        agent_type="stance_agent",
        event_type="trade_conflict",
    )

    assert "你是立场分析专家。" in enriched
    assert "<!-- poliprompt:event:trade_conflict -->" in enriched
    assert "事件类型：trade_conflict" in enriched
    assert "对贸易战本身的态度" in enriched


def test_enhance_prompt_supports_event_alias() -> None:
    """event_type 别名应能映射到标准类型。"""
    base = "你是情感分析专家。"
    enriched = enhance_prompt(
        base_prompt=base,
        agent_type="sentiment_agent",
        event_type="trade_war",
    )

    assert "<!-- poliprompt:event:trade_conflict -->" in enriched
    assert "事件类型：trade_conflict" in enriched


def test_enhance_prompt_injects_writer_sections() -> None:
    """Section Writer 应注入术语表与 IR 理论提示。"""
    base = "你是学术报告写作专家。"
    enriched = enhance_prompt(
        base_prompt=base,
        agent_type="section_writer",
        event_type="diplomatic_incident",
    )

    assert "<!-- poliprompt:academic-terminology -->" in enriched
    assert "情感分析（sentiment analysis）" in enriched
    assert "<!-- poliprompt:ir-theory -->" in enriched
    assert "建构主义（constructivism）" in enriched


def test_enhance_prompt_is_idempotent() -> None:
    """重复增强不应重复注入同一段。"""
    base = "你是报告写作专家。"
    once = enhance_prompt(base, agent_type="section_writer", event_type="military_security")
    twice = enhance_prompt(once, agent_type="section_writer", event_type="military_security")

    assert twice.count("<!-- poliprompt:event:military_security -->") == 1
    assert twice.count("<!-- poliprompt:academic-terminology -->") == 1
    assert twice.count("<!-- poliprompt:ir-theory -->") == 1


def test_enhance_prompt_empty_base_raises() -> None:
    """空 prompt 应抛 ValueError。"""
    with pytest.raises(ValueError):
        enhance_prompt(base_prompt="", agent_type="stance_agent", event_type="trade_conflict")
