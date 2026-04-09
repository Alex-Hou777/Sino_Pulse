"""PoliPrompt — 政治文本分析 Prompt 增强 Skill。

确定性增强，不调用 LLM。

注入内容：
1. 事件类型特定判断规则
2. 中英对照学术术语表（供 Section Writer）
3. IR 理论框架提示（供 Section Writer 讨论章节）
"""

from __future__ import annotations

from typing import Any

EVENT_TYPE_ENHANCEMENTS: dict[str, dict[str, Any]] = {
    "trade_conflict": {
        "extra_rules": [
            "'反制''报复性关税'通常表达对本国政策的支持。",
            "经济数据可被不同立场引用为论据，需区分数据事实与立场判断。",
            "区分'对贸易战本身的态度'与'对具体关税措施的态度'。",
        ],
    },
    "territorial_dispute": {
        "extra_rules": [
            "领土争端中民族主义情绪浓度高，注意 strong_negative 的边界。",
            "主权表述通常伴随对本国立场 support 或对他国立场 oppose。",
            "区分法理主张、历史叙事与现实安全考量三类论证逻辑。",
        ],
    },
    "diplomatic_incident": {
        "extra_rules": [
            "外交辞令中的委婉表达可能隐含明确立场，避免机械按中性处理。",
            "区分对事件处置程序的评价与对国家关系总体走向的判断。",
            "注意官方声明与民间评论的语体差异，避免跨语体误判。",
        ],
    },
    "military_security": {
        "extra_rules": [
            "军事安全议题常出现威慑性表达，不应自动等同极端负面情绪。",
            "区分'风险预警'与'战争鼓动'，二者在情绪与框架上不同。",
            "区分对军事行动的规范性评价与对战略后果的工具性分析。",
        ],
    },
}

_EVENT_TYPE_ALIASES = {
    "trade": "trade_conflict",
    "trade_war": "trade_conflict",
    "territory": "territorial_dispute",
    "territorial": "territorial_dispute",
    "diplomatic": "diplomatic_incident",
    "security": "military_security",
    "military": "military_security",
}

ACADEMIC_TERMINOLOGY = """首次使用以下术语时附英文：
- 情感分析（sentiment analysis）
- 立场检测（stance detection）
- 叙事框架（framing）
- 议程设置（agenda-setting）
- 框架效应（framing effect）
- 舆论极化（opinion polarization）
- 大语言模型辅助标注（LLM-assisted annotation）"""

IR_THEORY_HINTS = """讨论章节可谨慎使用以下理论框架（需数据支撑）：
- 建构主义（constructivism）：关注身份认同、话语建构与意义竞争。
- 现实主义（realism）：关注安全困境、权力平衡与战略博弈。
- 自由主义（liberalism）：关注制度合作、相互依赖与规则约束。
- 议程设置（agenda-setting）：关注媒体与平台对议题显著性的塑造。
- 框架效应（framing effect）：关注表述方式如何影响风险感知与态度形成。

写作要求：明确区分“数据显示”与“理论推测”，避免理论越界。"""

_WRITER_AGENT_TYPES = {
    "section_writer",
    "report_writer",
    "report_section_writer",
}


def enhance_prompt(base_prompt: str, agent_type: str, event_type: str | None) -> str:
    """增强 Agent 的 system prompt。"""
    prompt = str(base_prompt or "").strip()
    if not prompt:
        raise ValueError("base_prompt 不能为空")

    normalized_agent = _normalize_token(agent_type)
    normalized_event = _normalize_event_type(event_type)

    if normalized_event in EVENT_TYPE_ENHANCEMENTS:
        payload = EVENT_TYPE_ENHANCEMENTS[normalized_event]
        rules = payload.get("extra_rules") or []
        rule_lines = [f"{idx}. {str(rule).strip()}" for idx, rule in enumerate(rules, start=1)]
        section = (
            "## PoliPrompt 事件类型增强规则\n\n"
            f"事件类型：{normalized_event}\n\n"
            + "\n".join(rule_lines)
        )
        prompt = _append_section(
            prompt,
            marker=f"poliprompt:event:{normalized_event}",
            section_body=section,
        )

    if normalized_agent in _WRITER_AGENT_TYPES:
        prompt = _append_section(
            prompt,
            marker="poliprompt:academic-terminology",
            section_body="## PoliPrompt 学术术语规范\n\n" + ACADEMIC_TERMINOLOGY,
        )
        prompt = _append_section(
            prompt,
            marker="poliprompt:ir-theory",
            section_body="## PoliPrompt 理论框架提示\n\n" + IR_THEORY_HINTS,
        )

    return prompt


def _append_section(prompt: str, marker: str, section_body: str) -> str:
    marker_line = f"<!-- {marker} -->"
    if marker_line in prompt:
        return prompt
    return f"{prompt}\n\n{marker_line}\n{section_body.strip()}"


def _normalize_event_type(event_type: str | None) -> str:
    raw = _normalize_token(event_type)
    if not raw:
        return ""
    return _EVENT_TYPE_ALIASES.get(raw, raw)


def _normalize_token(value: str | None) -> str:
    return str(value or "").strip().lower()


__all__ = [
    "EVENT_TYPE_ENHANCEMENTS",
    "ACADEMIC_TERMINOLOGY",
    "IR_THEORY_HINTS",
    "enhance_prompt",
]
