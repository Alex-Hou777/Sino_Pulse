"""SQLAlchemy 引擎、Session、Base 定义。

负责数据库连接管理和会话生命周期。
初始化时自动启用 WAL 模式，解决 Streamlit UI 与后台 Pipeline 并发读写冲突。
"""

from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session

from sinopulse.config import settings


class Base(DeclarativeBase):
    """所有 ORM 模型的声明式基类。"""
    pass


engine = create_engine(
    f"sqlite:///{settings.db_path}",
    connect_args={"check_same_thread": False},
)


@event.listens_for(engine, "connect")
def _set_sqlite_pragmas(dbapi_connection, connection_record) -> None:
    """每次建立新连接时设置 SQLite PRAGMA。

    - WAL 模式：允许读写并发，避免 Streamlit 多线程环境下的写锁冲突
    - busy_timeout：写入锁定时等待 5 秒再报错，避免 database is locked
    """
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA busy_timeout=5000")
    cursor.close()


def init_db() -> None:
    """根据所有已注册的模型创建数据库表（若不存在）。

    必须在调用前先导入所有模型，以确保其完成注册。
    """
    # 延迟导入以避免循环依赖；触发所有模型类注册到 Base.metadata
    from sinopulse.models import (  # noqa: F401
        EventGroup,
        Event, Keyword,
        Post,
        Comment,
        Author,
        AnalysisBatch,
        AnalysisResult,
        CleanLog,
        ProcessBatchSummary,
        CrawlLog,
        EvidenceLink,
        BackgroundSource,
        PipelineRun,
        LLMUsageLog,
        PromptVersion,
    )
    Base.metadata.create_all(engine)
    _apply_sqlite_schema_patches()


def _apply_sqlite_schema_patches() -> None:
    """对历史 SQLite 库执行最小 schema 补丁。"""
    if engine.dialect.name != "sqlite":
        return

    insp = inspect(engine)
    table_names = set(insp.get_table_names())
    if not table_names:
        return

    with engine.begin() as conn:
        if "event" in table_names:
            event_columns = {col["name"] for col in insp.get_columns("event")}
            if "stance_targets" not in event_columns:
                conn.execute(text("ALTER TABLE event ADD COLUMN stance_targets TEXT"))
            if "group_id" not in event_columns:
                conn.execute(text("ALTER TABLE event ADD COLUMN group_id INTEGER"))
            conn.execute(
                text("CREATE INDEX IF NOT EXISTS ix_event_group_id ON event(group_id)")
            )

        if "crawl_log" in table_names:
            crawl_columns = {col["name"] for col in insp.get_columns("crawl_log")}
            if "metrics_json" not in crawl_columns:
                conn.execute(text("ALTER TABLE crawl_log ADD COLUMN metrics_json TEXT"))

        if "analysis_batch" in table_names:
            batch_columns = {col["name"] for col in insp.get_columns("analysis_batch")}
            if "prompt_version_id" not in batch_columns:
                conn.execute(text("ALTER TABLE analysis_batch ADD COLUMN prompt_version_id INTEGER"))
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_analysis_batch_prompt_version_id "
                    "ON analysis_batch(prompt_version_id)"
                )
            )


@contextmanager
def get_session() -> Generator[Session, None, None]:
    """提供数据库会话的上下文管理器。

    自动处理事务提交和异常回滚，确保会话正确关闭。

    用法::

        with get_session() as session:
            session.add(obj)
    """
    with Session(engine) as session:
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
