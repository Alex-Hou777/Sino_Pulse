"""事件理解引擎测试。

测试策略：
- 单元测试全部使用 Mock，不依赖真实 API Key
- 集成测试（真实 LLM）需使用 @pytest.mark.integration，默认跳过
"""

import json
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from sinopulse.engines.event_understanding.agents.event_parser import EventParserAgent
from sinopulse.engines.event_understanding.agents.query_expansion import QueryExpansionAgent
from sinopulse.engines.event_understanding.engine import EventUnderstandingEngine
from sinopulse.engines.event_understanding.prompts.templates import (
    EVENT_PARSER_USER_TEMPLATE,
    PROMPT_VERSION,
    QUERY_EXPANSION_USER_TEMPLATE,
)
from sinopulse.llm import LLMClient, LLMResponse
from sinopulse.models.database import Base
from sinopulse.models.event import Event, Keyword


def make_mock_response() -> LLMResponse:
    """构造统一的 LLMResponse mock 数据。"""
    return LLMResponse(
        content="",
        model_name="test-model",
        prompt_tokens=10,
        completion_tokens=20,
        total_tokens=30,
    )


def test_event_parser_valid_input() -> None:
    """EventParserAgent：正常输入应返回完整结构。"""
    mock_client = MagicMock(spec=LLMClient)
    mock_client.invoke_json.return_value = (
        {
            "name": "中美贸易战",
            "entities": ["中国", "美国"],
            "time_range": {"start": "2018-01-01", "end": None},
            "description": "中美之间的关税争端",
            "stance_targets": [
                "美国对华关税政策",
                "中国反制关税措施",
                "中美贸易谈判进程",
            ],
        },
        make_mock_response(),
    )

    agent = EventParserAgent(mock_client)
    result = agent.parse("中美贸易战")

    assert result["name"] == "中美贸易战", "应返回标准化事件名"
    assert "中国" in result["entities"] and "美国" in result["entities"], "应包含关键主体"
    assert "time_range" in result and "start" in result["time_range"], "应返回时间范围"
    assert result["description"], "应返回一句话描述"
    assert len(result["stance_targets"]) >= 2, "应返回多个立场分析对象"


def test_event_parser_empty_input() -> None:
    """EventParserAgent：空输入应直接报错且不调用 LLM。"""
    mock_client = MagicMock(spec=LLMClient)
    agent = EventParserAgent(mock_client)

    with pytest.raises(ValueError):
        agent.parse("")

    mock_client.invoke_json.assert_not_called()


def test_query_expansion_valid_input() -> None:
    """QueryExpansionAgent：正常输入应生成至少 5 个搜索词。"""
    mock_client = MagicMock(spec=LLMClient)
    mock_client.invoke_json.return_value = (
        {
            "search_terms": [
                "中美贸易战",
                "关税战",
                "中美关税",
                "贸易摩擦",
                "trade war",
            ],
            "exclude_terms": ["贸易战游戏"],
        },
        make_mock_response(),
    )

    agent = QueryExpansionAgent(mock_client)
    event_info = {
        "name": "中美贸易战",
        "entities": ["中国", "美国"],
        "time_range": {"start": "2018-01-01", "end": None},
        "description": "中美之间的关税争端",
    }
    result = agent.expand(event_info)

    assert len(result["search_terms"]) >= 5, "search_terms 至少应有 5 条"


def test_engine_parse_event_full_flow() -> None:
    """EventUnderstandingEngine：parse_event 应输出完整 EventConfig。"""
    with patch("sinopulse.engines.event_understanding.engine.LLMClient"):
        engine = EventUnderstandingEngine()

    with patch.object(engine.event_parser, "parse") as mock_parse, patch.object(
        engine.query_expansion, "expand"
    ) as mock_expand:
        mock_parse.return_value = {
            "name": "中美贸易战",
            "entities": ["中国", "美国"],
            "time_range": {"start": "2018-01-01", "end": None},
            "description": "中美之间的关税争端",
            "stance_targets": [
                "美国对华关税政策",
                "中国反制关税措施",
                "中美贸易谈判进程",
            ],
        }
        mock_expand.return_value = {
            "search_terms": ["中美贸易战", "关税战", "中美关税", "贸易摩擦", "trade war"],
            "exclude_terms": ["贸易战游戏"],
        }

        result = engine.parse_event("中美贸易战")

    required_keys = {
        "event_name",
        "description",
        "entities",
        "stance_targets",
        "time_range",
        "search_terms",
        "exclude_terms",
        "platforms",
        "status",
    }
    assert required_keys.issubset(result.keys()), "parse_event 返回缺少必需字段"


def test_engine_save_event() -> None:
    """EventUnderstandingEngine：save_event 应创建 Event 与 Keyword。"""
    db_engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(db_engine)

    with patch("sinopulse.engines.event_understanding.engine.LLMClient"):
        event_engine = EventUnderstandingEngine()

    event_config = {
        "event_name": "中美贸易战",
        "description": "中美之间的关税争端",
        "entities": ["中国", "美国"],
        "stance_targets": [
            "美国对华关税政策",
            "中国反制关税措施",
            "中美贸易谈判进程",
        ],
        "time_range": {"start": "2018-01-01", "end": None},
        "search_terms": ["中美贸易战", "关税战", "中美关税", "贸易摩擦", "trade war"],
        "exclude_terms": ["贸易战游戏"],
        "platforms": ["weibo"],
        "status": "draft",
    }

    with Session(db_engine) as session:
        event = event_engine.save_event(session, event_config)

        keyword_count = session.query(Keyword).filter_by(event_id=event.id).count()
        primary_keyword = session.scalar(
            select(Keyword).where(Keyword.event_id == event.id, Keyword.is_primary.is_(True))
        )
        created_event = session.scalar(select(Event).where(Event.id == event.id))

        assert created_event is not None, "Event 记录应创建成功"
        assert keyword_count >= 5, "Keyword 数量应不少于 5"
        assert primary_keyword is not None, "应存在 is_primary=True 的核心词条"
        assert created_event.stance_targets is not None, "Event.stance_targets 应被持久化"
        assert json.loads(created_event.stance_targets) == event_config["stance_targets"]


def test_engine_parse_event_fallback_stance_targets() -> None:
    """EventUnderstandingEngine：旧输出无 stance_targets 时回退到 event_name。"""
    with patch("sinopulse.engines.event_understanding.engine.LLMClient"):
        engine = EventUnderstandingEngine()

    with patch.object(engine.event_parser, "parse") as mock_parse, patch.object(
        engine.query_expansion, "expand"
    ) as mock_expand:
        mock_parse.return_value = {
            "name": "中美贸易战",
            "entities": ["中国", "美国"],
            "time_range": {"start": "2018-01-01", "end": None},
            "description": "中美之间的关税争端",
        }
        mock_expand.return_value = {
            "search_terms": ["中美贸易战", "关税战"],
            "exclude_terms": [],
        }
        result = engine.parse_event("中美贸易战")

    assert result["stance_targets"] == ["中美贸易战"]


def test_prompt_templates_format() -> None:
    """模板格式化应无 KeyError，版本号应为非空字符串。"""
    EVENT_PARSER_USER_TEMPLATE.format(event_name="test", today="2026-01-01")
    QUERY_EXPANSION_USER_TEMPLATE.format(event_config_json="{}")

    assert isinstance(PROMPT_VERSION, str) and PROMPT_VERSION.strip(), "PROMPT_VERSION 应为非空字符串"
