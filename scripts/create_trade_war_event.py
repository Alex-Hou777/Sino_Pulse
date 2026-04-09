"""创建“特朗普第二任期中美贸易战”事件。"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sinopulse.engines.event_understanding.engine import EventUnderstandingEngine
from sinopulse.models.database import get_session


EVENT_NAME = "特朗普第二任期中美贸易战"


def main() -> None:
    engine = EventUnderstandingEngine(run_mode="standard")
    result = engine.parse_event(EVENT_NAME)

    with get_session() as session:
        event = engine.save_event(session, result)
        print(f"Event id={event.id}, name={event.name}")


if __name__ == "__main__":
    main()
