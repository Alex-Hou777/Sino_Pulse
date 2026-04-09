"""EventGroup 模型测试。"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from sinopulse.models.database import Base
from sinopulse.models.event import Event
from sinopulse.models.event_group import EventGroup


def test_event_group_relation() -> None:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)

    try:
        with SessionLocal() as session:
            group = EventGroup(group_name="亚太安全事件", description="批量跟踪")
            session.add(group)
            session.flush()

            event = Event(
                group_id=group.id,
                name="测试事件",
                description="测试",
                status="active",
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
            )
            session.add(event)
            session.commit()
            event_id = int(event.id)
            group_id = int(group.id)

        with Session(engine) as session:
            loaded_event = session.get(Event, event_id)
            loaded_group = session.get(EventGroup, group_id)
            assert loaded_event is not None
            assert loaded_group is not None
            assert loaded_event.group_id == group_id
            assert loaded_event.group is not None
            assert loaded_event.group.group_name == "亚太安全事件"
            assert any(item.id == event_id for item in loaded_group.events)
    finally:
        Base.metadata.drop_all(engine)
