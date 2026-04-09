"""usage_tracker 单元测试。"""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.pool import StaticPool

import sinopulse.llm.usage_tracker as usage_tracker
import sinopulse.models.database as database
from sinopulse.llm.usage_tracker import flush_usage_queue, record_usage
from sinopulse.models.database import get_session, init_db
from sinopulse.models.llm_usage import LLMUsageLog


@pytest.fixture
def usage_db(monkeypatch):
    """为 usage_tracker 提供独立的内存 SQLite 数据库。"""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    monkeypatch.setattr(database, "engine", engine)

    # 每个测试前后清空队列，避免模块级状态污染。
    with usage_tracker._lock:
        usage_tracker._usage_queue.clear()

    init_db()

    yield

    with usage_tracker._lock:
        usage_tracker._usage_queue.clear()

    database.Base.metadata.drop_all(engine)
    engine.dispose()


def test_flush_usage_queue_batch_writes_all_records(usage_db) -> None:
    """100 条入队记录应被一次 flush 全部写入数据库。"""
    for idx in range(100):
        record_usage(
            engine_name="political_analysis",
            agent_name=f"agent_{idx % 2}",
            model_name="test-model",
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.01,
            run_mode="standard",
        )

    assert flush_usage_queue() == 100
    assert flush_usage_queue() == 0

    with get_session() as session:
        total_rows = session.scalar(
            select(func.count()).select_from(LLMUsageLog)
        )

    assert total_rows == 100
