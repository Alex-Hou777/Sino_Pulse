"""Event Understanding Engine。

Engine 1 对外入口：负责事件解析、词条扩展与事件落库。
"""

import json
from datetime import date, datetime, timezone

from sqlalchemy.orm import Session

from sinopulse.engines.event_understanding.agents.event_parser import EventParserAgent
from sinopulse.engines.event_understanding.agents.query_expansion import QueryExpansionAgent
from sinopulse.llm import LLMClient
from sinopulse.models.event import Event, Keyword
from sinopulse.utils.logger import logger


class EventUnderstandingEngine:
    """事件理解引擎。

    串联 EventParserAgent 与 QueryExpansionAgent，
    对外提供解析与落库能力。
    """

    def __init__(self, run_mode: str = "standard"):
        """初始化 Engine 及其依赖 Agent。"""
        self.llm = LLMClient(engine_name="event_understanding", run_mode=run_mode)
        self.event_parser = EventParserAgent(self.llm)
        self.query_expansion = QueryExpansionAgent(self.llm)

    def parse_event(self, event_name: str) -> dict:
        """解析事件名称，返回完整 EventConfig。"""
        normalized_name = event_name.strip() if event_name else ""
        if not normalized_name:
            raise ValueError("event_name 不能为空")

        started_at = datetime.now(timezone.utc)
        logger.info(f"EventUnderstandingEngine 开始解析事件: {normalized_name}")

        event_info = self.event_parser.parse(normalized_name)
        expansion = self.query_expansion.expand(event_info)

        search_terms = self._dedupe_terms(expansion.get("search_terms", []))
        exclude_terms = self._dedupe_terms(expansion.get("exclude_terms", []))

        time_range = event_info.get("time_range") or {}
        if not isinstance(time_range, dict):
            logger.warning(f"EventUnderstandingEngine 收到异常 time_range，重置为空: {time_range}")
            time_range = {}

        event_config = {
            "event_name": (event_info.get("name") or normalized_name).strip(),
            "description": str(event_info.get("description") or "").strip(),
            "entities": self._dedupe_terms(event_info.get("entities", [])),
            "stance_targets": self._resolve_stance_targets(
                event_info.get("stance_targets"),
                fallback_name=(event_info.get("name") or normalized_name),
            ),
            "time_range": {
                "start": time_range.get("start"),
                "end": time_range.get("end"),
            },
            "search_terms": search_terms,
            "exclude_terms": exclude_terms,
            "platforms": ["weibo"],
            "status": "draft",
        }

        duration_ms = (datetime.now(timezone.utc) - started_at).total_seconds() * 1000
        logger.info(
            "EventUnderstandingEngine 解析完成: "
            f"event_name={event_config['event_name']}, "
            f"stance_targets={event_config['stance_targets']}, "
            f"search_terms={len(search_terms)}, "
            f"exclude_terms={len(exclude_terms)}, "
            f"duration_ms={duration_ms:.1f}"
        )

        return event_config

    def save_event(self, session: Session, event_config: dict) -> Event:
        """将 EventConfig 写入数据库（Event + Keyword）。"""
        if not isinstance(event_config, dict):
            raise ValueError("event_config 必须是 dict")

        event_name = str(event_config.get("event_name") or "").strip()
        if not event_name:
            raise ValueError("event_config 缺少必需字段: event_name")

        time_range = event_config.get("time_range") or {}
        if not isinstance(time_range, dict):
            time_range = {}

        event = Event(
            name=event_name,
            description=str(event_config.get("description") or "").strip() or None,
            stance_targets=json.dumps(
                self._resolve_stance_targets(
                    event_config.get("stance_targets"),
                    fallback_name=event_name,
                ),
                ensure_ascii=False,
            ),
            start_date=self._parse_optional_date(time_range.get("start")),
            end_date=self._parse_optional_date(time_range.get("end")),
            status=str(event_config.get("status") or "draft"),
        )
        session.add(event)
        session.flush()

        inserted: set[str] = set()

        # event_name 作为核心词条写入（is_primary=True）
        primary_keyword = event_name.strip()
        if primary_keyword:
            canonical = primary_keyword.casefold()
            if canonical not in inserted:
                session.add(
                    Keyword(
                        event_id=event.id,
                        keyword=primary_keyword,
                        is_primary=True,
                        platform_scope=None,
                    )
                )
                inserted.add(canonical)

        # search_terms 作为扩展词条写入（is_primary=False）
        for term in self._dedupe_terms(event_config.get("search_terms", [])):
            canonical = term.casefold()
            if canonical in inserted:
                continue
            session.add(
                Keyword(
                    event_id=event.id,
                    keyword=term,
                    is_primary=False,
                    platform_scope=None,
                )
            )
            inserted.add(canonical)

        session.flush()

        logger.info(
            "EventUnderstandingEngine 保存事件完成: "
            f"event_id={event.id}, "
            f"event_name={event_name}, "
            f"keywords={len(inserted)}"
        )

        return event

    @staticmethod
    def _dedupe_terms(raw_terms: object) -> list[str]:
        """词条去重并保留顺序。"""
        if raw_terms is None:
            return []

        if isinstance(raw_terms, str):
            items = [raw_terms]
        elif isinstance(raw_terms, list):
            items = raw_terms
        else:
            items = [str(raw_terms)]

        result: list[str] = []
        seen: set[str] = set()
        for item in items:
            text = str(item).strip()
            key = text.casefold()
            if not text or key in seen:
                continue
            seen.add(key)
            result.append(text)

        return result

    @staticmethod
    def _parse_optional_date(value: object) -> date | None:
        """解析可选日期字段，非法值返回 None 并记录警告。"""
        if value in (None, ""):
            return None
        if isinstance(value, date):
            return value

        text = str(value).strip()
        if not text:
            return None

        try:
            return date.fromisoformat(text)
        except ValueError:
            logger.warning(f"EventUnderstandingEngine 日期格式非法，置为 None: {value}")
            return None

    @staticmethod
    def _resolve_stance_targets(raw_targets: object, fallback_name: str) -> list[str]:
        """归一化 EventConfig 中的 stance_targets。"""
        targets = EventUnderstandingEngine._dedupe_terms(raw_targets)
        if not targets:
            fallback = str(fallback_name or "").strip()
            return [fallback] if fallback else []
        return targets[:5]
