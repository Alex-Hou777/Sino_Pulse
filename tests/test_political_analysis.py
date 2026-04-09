"""Engine 4 — Political Analysis 单元测试。

测试策略：
- 全部使用 Mock，不依赖真实 API Key 或数据库连接
- 覆盖 9 个关键路径：sentiment 基础流、非法标签回退、stance 多 target、
  stance target 缺失补齐、judge 触发判断、judge 裁决回退、label 写入、
  聚类传播和集成流程快照
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from sinopulse.engines.political_analysis.engine import (
    _MODE_CONFIG,
    _derive_policy_attitude_confidence,
    _infer_event_type,
    _resolve_targets,
    _select_country_stance,
)
from sinopulse.engines.political_analysis.skills.target_selector import (
    get_targets_from_event_config,
    select_targets,
)
from sinopulse.engines.political_analysis.agents.base_agent import AgentResult
from sinopulse.engines.political_analysis.agents.judge_agent import (
    JudgeAgent,
    _is_logically_contradictory,
    _safe_confidence,
)
from sinopulse.engines.political_analysis.agents.sentiment_agent import SentimentAgent
from sinopulse.engines.political_analysis.agents.stance_agent import StanceAgent
from sinopulse.engines.political_analysis.agents.topic_agent import TopicAgent
from sinopulse.engines.political_analysis.agents.frame_agent import FrameAgent
from sinopulse.engines.political_analysis.prompts.templates import (
    SENTIMENT_USER_TEMPLATE_COMMENT,
    STANCE_USER_TEMPLATE_COMMENT,
)
from sinopulse.llm.client import LLMClient, LLMResponse
from sinopulse.models.event import Event


# ------------------------------------------------------------------
# 测试工具
# ------------------------------------------------------------------

def _make_llm_response(model_name: str = "test-model", tokens: int = 30) -> LLMResponse:
    """构造最简 LLMResponse。"""
    return LLMResponse(
        content="",
        model_name=model_name,
        prompt_tokens=10,
        completion_tokens=tokens - 10,
        total_tokens=tokens,
        is_degraded=False,
        duration_ms=100.0,
    )


def _make_agent(cls, run_mode: str = "standard") -> tuple:
    """返回 (agent, mock_llm_client)。"""
    mock_llm = MagicMock(spec=LLMClient)
    agent = cls(llm_client=mock_llm, run_mode=run_mode)
    return agent, mock_llm


# ------------------------------------------------------------------
# 测试 1 — SentimentAgent：正常输入返回完整结构
# ------------------------------------------------------------------

def test_sentiment_agent_basic() -> None:
    """SentimentAgent 正常调用应返回与输入 id 对应的标签结果。"""
    agent, mock_llm = _make_agent(SentimentAgent)

    llm_output = {
        "results": [
            {"id": 1, "sentiment": "strong_positive", "intensity": 5, "reasoning": "表达强烈支持"},
            {"id": 2, "sentiment": "negative", "intensity": 3, "reasoning": "表达不满"},
        ]
    }
    mock_llm.invoke_json.return_value = (llm_output, _make_llm_response())

    result = agent.run({
        "texts": [
            {"id": 1, "content": "这个政策很好"},
            {"id": 2, "content": "真是太差了"},
        ],
        "event_context": "中美贸易争端",
    })

    assert isinstance(result, AgentResult)
    assert len(result.results) == 2

    by_id = {r["id"]: r for r in result.results}
    assert by_id[1]["sentiment"] == "strong_positive"
    assert by_id[1]["intensity"] == 5
    assert by_id[1]["confidence"] == pytest.approx(0.9)
    assert by_id[2]["sentiment"] == "negative"
    assert by_id[2]["intensity"] == 3
    assert by_id[2]["confidence"] == pytest.approx(0.8)


# ------------------------------------------------------------------
# 测试 2 — SentimentAgent：非法标签 fallback 到 neutral
# ------------------------------------------------------------------

def test_sentiment_invalid_label_fallback() -> None:
    """LLM 返回非法 sentiment 标签时应 fallback 到 neutral。"""
    agent, mock_llm = _make_agent(SentimentAgent)

    llm_output = {
        "results": [
            {"id": 10, "sentiment": "UNKNOWN_LABEL", "intensity": 9, "reasoning": "测试"},
        ]
    }
    mock_llm.invoke_json.return_value = (llm_output, _make_llm_response())

    result = agent.run({
        "texts": [{"id": 10, "content": "测试文本"}],
        "event_context": "测试事件",
    })

    assert result.results[0]["sentiment"] == "neutral"
    assert result.results[0]["intensity"] == 5
    assert result.results[0]["confidence"] == pytest.approx(0.75)


# ------------------------------------------------------------------
# 测试 3 — SentimentAgent：LLM 遗漏条目自动补齐
# ------------------------------------------------------------------

def test_sentiment_missing_id_filled() -> None:
    """LLM 未返回某 id 时，应自动以 neutral/0.3 补齐。"""
    agent, mock_llm = _make_agent(SentimentAgent)

    # LLM 只返回 id=1，遗漏 id=2
    llm_output = {
        "results": [
            {"id": 1, "sentiment": "neutral", "intensity": 2, "reasoning": "中性"},
        ]
    }
    mock_llm.invoke_json.return_value = (llm_output, _make_llm_response())

    result = agent.run({
        "texts": [
            {"id": 1, "content": "中性文本"},
            {"id": 2, "content": "被遗漏的文本"},
        ],
        "event_context": "测试事件",
    })

    ids = {r["id"] for r in result.results}
    assert 1 in ids
    assert 2 in ids

    missing = next(r for r in result.results if r["id"] == 2)
    assert missing["sentiment"] == "neutral"
    assert missing["intensity"] == 3
    assert missing["confidence"] == pytest.approx(0.3)


# ------------------------------------------------------------------
# 测试 4 — StanceAgent：多 target N×T 输出
# ------------------------------------------------------------------

def test_stance_multi_target() -> None:
    """StanceAgent 对 1 条文本 × 2 个 target 应返回 2 条结果。"""
    agent, mock_llm = _make_agent(StanceAgent)

    targets = ["中国政府", "美国政府"]
    llm_output = {
        "results": [
            {"id": 5, "target": "中国政府", "stance": "lean_support", "confidence": 0.88, "reasoning": ""},
            {"id": 5, "target": "美国政府", "stance": "lean_oppose", "confidence": 0.75, "reasoning": ""},
        ]
    }
    mock_llm.invoke_json.return_value = (llm_output, _make_llm_response())

    result = agent.run({
        "texts": [{"id": 5, "content": "支持中国反对美国"}],
        "event_context": "贸易战",
        "stance_targets": targets,
    })

    assert len(result.results) == 2
    by_target = {r["target"]: r for r in result.results}
    assert by_target["中国政府"]["stance"] == "lean_support"
    assert by_target["美国政府"]["stance"] == "lean_oppose"


# ------------------------------------------------------------------
# 测试 5 — StanceAgent：缺失 (id, target) 对自动补齐
# ------------------------------------------------------------------

def test_stance_missing_target_filled() -> None:
    """LLM 遗漏某 (id, target) 组合时，应补齐为 neutral/0.3。"""
    agent, mock_llm = _make_agent(StanceAgent)

    targets = ["中国政府", "美国政府"]
    # 只返回一个 target 的结果
    llm_output = {
        "results": [
            {"id": 7, "target": "中国政府", "stance": "neutral", "confidence": 0.6, "reasoning": ""},
        ]
    }
    mock_llm.invoke_json.return_value = (llm_output, _make_llm_response())

    result = agent.run({
        "texts": [{"id": 7, "content": "某段文本"}],
        "event_context": "测试事件",
        "stance_targets": targets,
    })

    assert len(result.results) == 2
    missing = next(r for r in result.results if r["target"] == "美国政府")
    assert missing["stance"] == "neutral"
    assert missing["confidence"] == pytest.approx(0.3)


# ------------------------------------------------------------------
# 测试 6 — JudgeAgent.should_trigger：触发逻辑
# ------------------------------------------------------------------

def test_judge_should_trigger_logic() -> None:
    """should_trigger 应正确识别各触发条件。"""
    high_conf_sent = {"label": "positive", "confidence": 0.9, "reasoning": ""}
    high_conf_stance = {"label": "support", "confidence": 0.85, "reasoning": "", "target": "中国政府"}
    low_conf_sent = {"label": "negative", "confidence": 0.5, "reasoning": ""}

    # 经济模式永不触发
    assert JudgeAgent.should_trigger(high_conf_sent, high_conf_stance, "economy") is False

    # 研究模式全量触发
    assert JudgeAgent.should_trigger(high_conf_sent, high_conf_stance, "research") is True

    # 标准模式：低置信度触发
    assert JudgeAgent.should_trigger(low_conf_sent, high_conf_stance, "standard") is True

    # 标准模式：stance 为 None 触发
    assert JudgeAgent.should_trigger(high_conf_sent, None, "standard") is True

    # 标准模式：双高置信度且无矛盾 → 不触发
    assert JudgeAgent.should_trigger(high_conf_sent, high_conf_stance, "standard") is False


# ------------------------------------------------------------------
# 测试 7 — JudgeAgent：矛盾检测（positive + oppose）
# ------------------------------------------------------------------

def test_judge_contradiction_detection() -> None:
    """(strong_positive, lean_oppose) 双高置信度且无讽刺线索时应判定为矛盾。"""
    sent = {"label": "strong_positive", "confidence": 0.9, "reasoning": "明显正面"}
    stance = {"label": "lean_oppose", "confidence": 0.85, "reasoning": "明确反对"}

    assert _is_logically_contradictory(sent, stance) is True

    # 有讽刺关键词时不矛盾
    sent_sarcasm = {"label": "strong_positive", "confidence": 0.9, "reasoning": "这是讽刺表达"}
    assert _is_logically_contradictory(sent_sarcasm, stance) is False

    # 低置信度时不判矛盾（低置信已触发条件1）
    sent_low = {"label": "strong_positive", "confidence": 0.6, "reasoning": "不确定"}
    assert _is_logically_contradictory(sent_low, stance) is False


# ------------------------------------------------------------------
# 测试 8 — JudgeAgent：裁决输出校验与 fallback
# ------------------------------------------------------------------

def test_judge_parse_output_fallback() -> None:
    """JudgeAgent 非法标签应回退到输入原始值。"""
    agent, mock_llm = _make_agent(JudgeAgent)

    # LLM 返回非法标签
    llm_output = {
        "final_sentiment": "INVALID",
        "final_intensity": 7,
        "final_sentiment_confidence": 0.8,
        "final_stance": "ALSO_INVALID",
        "final_stance_confidence": 0.75,
        "reasoning": "测试裁决",
        "override_details": "no_override",
    }
    mock_llm.invoke_json.return_value = (llm_output, _make_llm_response())

    input_data = {
        "record_id": 42,
        "text": "某段文本",
        "target": "中国政府",
        "event_context": "贸易战",
        "sentiment_result": {"label": "negative", "confidence": 0.6, "reasoning": ""},
        "stance_result": {"label": "oppose", "confidence": 0.55, "reasoning": ""},
    }

    result = agent.run(input_data)

    assert len(result.results) == 1
    item = result.results[0]
    # 应回退到原始输入值
    assert item["final_sentiment"] == "negative"
    assert item["final_intensity"] == 3
    assert item["final_stance"] == "oppose"
    assert item["record_id"] == 42


# ------------------------------------------------------------------
# 测试 9 — _safe_confidence 边界值
# ------------------------------------------------------------------

def test_safe_confidence_boundaries() -> None:
    """_safe_confidence 应将非数字、超界值约束到 [0, 1]。"""
    assert _safe_confidence(None) == pytest.approx(0.0)
    assert _safe_confidence("abc") == pytest.approx(0.0)
    assert _safe_confidence(-0.5) == pytest.approx(0.0)
    assert _safe_confidence(1.5) == pytest.approx(1.0)
    assert _safe_confidence(0.7) == pytest.approx(0.7)
    assert _safe_confidence("0.85") == pytest.approx(0.85)


def test_resolve_targets_from_event_json_and_fallback() -> None:
    """_resolve_targets 应优先读 Event.stance_targets，异常时回退 event.name。"""
    event_with_targets = Event(
        name="中美贸易战",
        stance_targets='["美国对华关税政策","中国反制关税措施"]',
        status="active",
    )
    assert _resolve_targets(event_with_targets) == ["美国对华关税政策", "中国反制关税措施"]

    event_invalid_json = Event(
        name="中美贸易战",
        stance_targets="{not-json}",
        status="active",
    )
    assert _resolve_targets(event_invalid_json) == ["中美贸易战"]

    event_no_targets = Event(name="中美贸易战", stance_targets=None, status="active")
    assert _resolve_targets(event_no_targets) == ["中美贸易战"]


def test_target_selector_supports_event_config_targets() -> None:
    """select_targets 应支持从 EventConfig 读取 stance_targets。"""
    event_config = {
        "event_name": "中美贸易战",
        "stance_targets": ["美国对华关税政策", "中美贸易谈判进程"],
    }
    assert get_targets_from_event_config(event_config) == [
        "美国对华关税政策", "中美贸易谈判进程"
    ]

    selected = select_targets(
        text="美国继续加征关税，希望重启谈判",
        candidates=None,
        event_config=event_config,
        max_targets=3,
    )
    assert "美国对华关税政策" in selected
    assert "中美贸易谈判进程" in selected


def test_infer_event_type_from_event_text() -> None:
    """_infer_event_type 应基于事件关键词返回事件类型。"""
    event = Event(
        name="中美关税博弈升级",
        description="双方围绕关税和经贸规则继续施压",
        status="active",
    )
    assert _infer_event_type(event) == "trade_conflict"

    unknown = Event(name="普通事件", description="没有明显类别线索", status="active")
    assert _infer_event_type(unknown) is None


def test_derived_label_helpers_country_and_policy_confidence() -> None:
    """派生标签辅助函数应稳定返回可写库结果。"""
    stance_rows = [
        {"target": "美国对华关税政策", "stance": "oppose", "confidence": 0.82},
        {"target": "美国政府", "stance": "lean_oppose", "confidence": 0.74},
    ]

    policy_conf = _derive_policy_attitude_confidence(stance_rows)
    assert policy_conf == pytest.approx(0.82)

    stance_for_country, country_conf = _select_country_stance(stance_rows)
    assert stance_for_country == "lean_oppose"
    assert country_conf == pytest.approx(0.74)


def test_topic_agent_basic() -> None:
    """TopicAgent 正常调用应返回每条文本 1-2 个 topic（展平结构）。"""
    agent, mock_llm = _make_agent(TopicAgent)

    llm_output = {
        "results": [
            {
                "id": 1,
                "topics": [
                    {"topic": "economic_impact", "confidence": 0.91, "reasoning": "讨论关税影响出口"},
                    {"topic": "supply_chain", "confidence": 0.78, "reasoning": "提到产业链转移"},
                ],
            },
            {
                "id": 2,
                "topics": [
                    {"topic": "tech_competition", "confidence": 0.86, "reasoning": "讨论芯片封锁"},
                ],
            },
        ]
    }
    mock_llm.invoke_json.return_value = (llm_output, _make_llm_response())

    result = agent.run({
        "texts": [
            {"id": 1, "content": "关税政策导致出口和产业链调整"},
            {"id": 2, "content": "芯片禁令加剧科技竞争"},
        ],
        "event_context": "中美贸易摩擦",
    })

    assert len(result.results) == 3
    by_id = {}
    for item in result.results:
        by_id.setdefault(item["id"], []).append(item["topic"])
    assert set(by_id[1]) == {"economic_impact", "supply_chain"}
    assert set(by_id[2]) == {"tech_competition"}


def test_topic_agent_missing_id_filled() -> None:
    """TopicAgent 遗漏某 id 时应补齐默认 topic。"""
    agent, mock_llm = _make_agent(TopicAgent)

    llm_output = {
        "results": [
            {
                "id": 10,
                "topics": [{"topic": "public_opinion", "confidence": 0.81, "reasoning": "讨论舆论热度"}],
            },
        ]
    }
    mock_llm.invoke_json.return_value = (llm_output, _make_llm_response())

    result = agent.run({
        "texts": [
            {"id": 10, "content": "全网都在讨论"},
            {"id": 11, "content": "另一条文本"},
        ],
        "event_context": "测试事件",
    })

    by_id = {}
    for item in result.results:
        by_id.setdefault(item["id"], []).append(item)

    assert 10 in by_id and 11 in by_id
    assert any(x["topic"] == "public_opinion" for x in by_id[11])
    assert any(x["confidence"] == pytest.approx(0.3) for x in by_id[11])


def test_topic_agent_limits_other_variants() -> None:
    """TopicAgent 应将超出 3 种的 other:* 归并为 other:其他议题。"""
    agent, mock_llm = _make_agent(TopicAgent)

    llm_output = {
        "results": [
            {"id": 1, "topics": [{"topic": "other:体育争议", "confidence": 0.8, "reasoning": ""}]},
            {"id": 2, "topics": [{"topic": "other:国际法争议", "confidence": 0.8, "reasoning": ""}]},
            {"id": 3, "topics": [{"topic": "other:外交礼仪争议", "confidence": 0.8, "reasoning": ""}]},
            {"id": 4, "topics": [{"topic": "other:贸易术语争议", "confidence": 0.8, "reasoning": ""}]},
        ]
    }
    mock_llm.invoke_json.return_value = (llm_output, _make_llm_response())

    result = agent.run({
        "texts": [
            {"id": 1, "content": "a"},
            {"id": 2, "content": "b"},
            {"id": 3, "content": "c"},
            {"id": 4, "content": "d"},
        ],
        "event_context": "测试事件",
    })

    topics = [x["topic"] for x in result.results]
    assert "other:其他议题" in topics


def test_frame_agent_basic() -> None:
    """FrameAgent 正常调用应返回每条文本 1-2 个 frame（展平结构）。"""
    agent, mock_llm = _make_agent(FrameAgent)

    llm_output = {
        "results": [
            {
                "id": 1,
                "frames": [
                    {"frame": "geopolitics", "confidence": 0.91, "reasoning": "强调战略博弈"},
                    {"frame": "economic_interest", "confidence": 0.79, "reasoning": "讨论成本收益"},
                ],
            },
            {
                "id": 2,
                "frames": [
                    {"frame": "peace_stability", "confidence": 0.84, "reasoning": "强调对话合作"},
                ],
            },
        ]
    }
    mock_llm.invoke_json.return_value = (llm_output, _make_llm_response())

    result = agent.run({
        "texts": [
            {"id": 1, "content": "这本质是大国博弈，也影响经济利益"},
            {"id": 2, "content": "应通过对话合作维护地区稳定"},
        ],
        "event_context": "中美贸易摩擦",
    })

    assert len(result.results) == 3
    by_id = {}
    for item in result.results:
        by_id.setdefault(item["id"], []).append(item["frame"])
    assert set(by_id[1]) == {"geopolitics", "economic_interest"}
    assert set(by_id[2]) == {"peace_stability"}


def test_frame_agent_missing_id_filled() -> None:
    """FrameAgent 遗漏某 id 时应补齐默认 frame。"""
    agent, mock_llm = _make_agent(FrameAgent)

    llm_output = {
        "results": [
            {
                "id": 10,
                "frames": [{"frame": "nationalism", "confidence": 0.83, "reasoning": "强调民族尊严"}],
            },
        ]
    }
    mock_llm.invoke_json.return_value = (llm_output, _make_llm_response())

    result = agent.run({
        "texts": [
            {"id": 10, "content": "这关系到国家尊严"},
            {"id": 11, "content": "另一条文本"},
        ],
        "event_context": "测试事件",
    })

    by_id = {}
    for item in result.results:
        by_id.setdefault(item["id"], []).append(item)

    assert 10 in by_id and 11 in by_id
    assert any(x["frame"] == "other:框架不明确" for x in by_id[11])
    assert any(x["confidence"] == pytest.approx(0.3) for x in by_id[11])


def test_frame_agent_limits_other_variants() -> None:
    """FrameAgent 应将超出 3 种的 other:* 归并为 other:其他框架。"""
    agent, mock_llm = _make_agent(FrameAgent)

    llm_output = {
        "results": [
            {"id": 1, "frames": [{"frame": "other:产业安全框架", "confidence": 0.8, "reasoning": ""}]},
            {"id": 2, "frames": [{"frame": "other:文明冲突框架", "confidence": 0.8, "reasoning": ""}]},
            {"id": 3, "frames": [{"frame": "other:制度竞争框架", "confidence": 0.8, "reasoning": ""}]},
            {"id": 4, "frames": [{"frame": "other:精英阴谋框架", "confidence": 0.8, "reasoning": ""}]},
        ]
    }
    mock_llm.invoke_json.return_value = (llm_output, _make_llm_response())

    result = agent.run({
        "texts": [
            {"id": 1, "content": "a"},
            {"id": 2, "content": "b"},
            {"id": 3, "content": "c"},
            {"id": 4, "content": "d"},
        ],
        "event_context": "测试事件",
    })

    frames = [x["frame"] for x in result.results]
    assert "other:其他框架" in frames


def test_mode_config_topic_flags() -> None:
    """_MODE_CONFIG 应正确配置 topic 开关。"""
    assert _MODE_CONFIG["economy"]["topic_enabled"] is False
    assert _MODE_CONFIG["standard"]["topic_enabled"] is True
    assert _MODE_CONFIG["research"]["topic_enabled"] is True
    assert _MODE_CONFIG["standard"]["topic_tier"] == "light"


def test_sentiment_comment_prompt_path() -> None:
    """record_type=comment 时应走评论模板路径。"""
    agent, _ = _make_agent(SentimentAgent)

    _, user_prompt = agent.build_prompt({
        "texts": [{"id": 1, "content": "666"}],
        "event_context": "测试事件",
        "record_type": "comment",
        "parent_post_content": "美国宣布加征关税",
    })

    assert "主贴内容（评论的上下文）" in user_prompt
    assert "待分析评论" in user_prompt
    # 模板可正常 format（避免回归）
    SENTIMENT_USER_TEMPLATE_COMMENT.format(
        event_context="x",
        parent_post_content="y",
        n=1,
        texts_json="[]",
    )


def test_stance_comment_prompt_path() -> None:
    """record_type=comment 时 StanceAgent 应走评论模板路径。"""
    agent, _ = _make_agent(StanceAgent)

    _, user_prompt = agent.build_prompt({
        "texts": [{"id": 1, "content": "啊对对对"}],
        "event_context": "测试事件",
        "record_type": "comment",
        "parent_post_content": "中美贸易谈判暂停",
        "stance_targets": ["中美贸易谈判进程"],
    })

    assert "主贴内容（评论的上下文）" in user_prompt
    assert "待分析评论" in user_prompt
    STANCE_USER_TEMPLATE_COMMENT.format(
        event_context="x",
        parent_post_content="y",
        stance_targets_list="a",
        n=1,
        texts_json="[]",
    )
