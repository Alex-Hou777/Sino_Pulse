"""PromptVersion 与 BaseAgent 版本同步单元测试。"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from sinopulse.engines.political_analysis.agents.base_agent import BaseAgent
from sinopulse.llm.client import LLMClient, LLMResponse
from sinopulse.models.database import Base
from sinopulse.models.prompt_version import PromptVersion, sync_prompt_version


def _make_in_memory_session_factory():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine), engine


class _DummyAgent(BaseAgent):
    MODEL_TIER = "light"
    AGENT_NAME = "dummy_agent"
    PROMPT_VERSION = "v0.1.0"
    SYSTEM_PROMPT = "dummy system prompt"

    def validate_input(self, data):  # type: ignore[override]
        if "text" not in data:
            raise ValueError("missing text")

    def build_prompt(self, data):  # type: ignore[override]
        return self.SYSTEM_PROMPT, str(data["text"])

    def parse_output(self, parsed, response, input_data):  # type: ignore[override]
        _ = parsed
        _ = input_data
        return self._make_result([{"id": 1}], response)


def test_sync_prompt_version_registers_code_but_keeps_active() -> None:
    """已有 active 版本时，新代码版本应注册但不自动切换为 active。"""
    SessionLocal, engine = _make_in_memory_session_factory()

    @contextmanager
    def _test_get_session():
        with SessionLocal() as session:
            try:
                yield session
                session.commit()
            except Exception:
                session.rollback()
                raise

    with SessionLocal() as session:
        session.add(
            PromptVersion(
                agent_name="sentiment_agent",
                version="v9.9.9",
                system_prompt_hash="a" * 64,
                description="manual active",
                is_active=True,
                created_at=datetime.now(timezone.utc),
            )
        )
        session.commit()

    with patch("sinopulse.models.prompt_version.get_session", _test_get_session):
        ref = sync_prompt_version(
            agent_name="sentiment_agent",
            version="v0.3.1",
            system_prompt="new system prompt",
            description="auto register",
        )

    assert ref.version == "v9.9.9"
    assert ref.is_active is True

    with SessionLocal() as session:
        rows = list(
            session.scalars(
                select(PromptVersion).where(PromptVersion.agent_name == "sentiment_agent")
            ).all()
        )
    assert len(rows) == 2
    assert sum(1 for row in rows if row.is_active) == 1
    assert any(row.version == "v0.3.1" and row.is_active is False for row in rows)

    Base.metadata.drop_all(engine)


def test_base_agent_uses_active_prompt_version() -> None:
    """BaseAgent 启动时应读取 active 版本并写入 AgentResult.prompt_version。"""
    SessionLocal, engine = _make_in_memory_session_factory()

    @contextmanager
    def _test_get_session():
        with SessionLocal() as session:
            try:
                yield session
                session.commit()
            except Exception:
                session.rollback()
                raise

    with SessionLocal() as session:
        session.add(
            PromptVersion(
                agent_name="dummy_agent",
                version="v2.0.0",
                system_prompt_hash="b" * 64,
                description="active",
                is_active=True,
                created_at=datetime.now(timezone.utc),
            )
        )
        session.commit()

    mock_llm = MagicMock(spec=LLMClient)
    response = LLMResponse(
        content='{"results":[{"id":1}]}',
        model_name="test-model",
        prompt_tokens=10,
        completion_tokens=10,
        total_tokens=20,
        is_degraded=False,
        duration_ms=10.0,
    )
    mock_llm.invoke_json.return_value = ({"results": [{"id": 1}]}, response)

    with patch("sinopulse.models.prompt_version.get_session", _test_get_session):
        agent = _DummyAgent(llm_client=mock_llm, run_mode="standard")
        result = agent.run({"text": "hello"})

    assert agent.prompt_version == "v2.0.0"
    assert agent.prompt_version_id is not None
    assert mock_llm.agent_name == "dummy_agent"
    assert result.prompt_version == "v2.0.0"

    Base.metadata.drop_all(engine)
