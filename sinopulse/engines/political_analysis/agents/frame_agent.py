"""Frame Agent — 叙事框架识别。

对中文社交媒体文本识别其使用的主要论证框架（1-2 个）。

模型层级：
- standard/research 使用 medium
- economy 模式由 Engine 调度层决定是否跳过（本 Agent 不主动短路）
"""

from __future__ import annotations

import json
from typing import Any, Callable

from sinopulse.engines.political_analysis.agents.base_agent import (
    AgentResult,
    BaseAgent,
)
from sinopulse.engines.political_analysis.prompts.templates import (
    FRAME_PROMPT_VERSION,
    FRAME_SYSTEM_PROMPT,
    FRAME_USER_TEMPLATE,
)
from sinopulse.engines.political_analysis.skills.poliprompt import enhance_prompt
from sinopulse.llm.client import LLMResponse
from sinopulse.utils.logger import logger

# 至少覆盖 80% 输入 id，否则触发 LLMClient 内部重试
_ID_COVERAGE_THRESHOLD = 0.8

# 每条文本最多保留 2 个 frame
_MAX_FRAMES_PER_TEXT = 2

# 限制事件内 other:* 变体数量，避免标签碎片化
_MAX_OTHER_VARIANTS = 3

_DEFAULT_FRAME = "other:框架不明确"

_VALID_FRAMES = frozenset({
    "economic_interest",
    "nationalism",
    "peace_stability",
    "human_rights",
    "geopolitics",
    "historical_memory",
})


class FrameAgent(BaseAgent):
    """叙事框架识别 Agent。"""

    MODEL_TIER = "medium"
    AGENT_NAME = "frame_agent"
    PROMPT_VERSION = FRAME_PROMPT_VERSION
    SYSTEM_PROMPT = FRAME_SYSTEM_PROMPT

    def validate_input(self, data: dict[str, Any]) -> None:
        """校验输入：texts 列表非空，每项含 id 和 content。"""
        texts = data.get("texts")
        if not texts or not isinstance(texts, list):
            raise ValueError("input_data 必须包含非空的 texts 列表")

        for idx, item in enumerate(texts):
            if not isinstance(item, dict):
                raise ValueError(f"texts[{idx}] 必须是 dict，实际: {type(item)}")
            if "id" not in item:
                raise ValueError(f"texts[{idx}] 缺少 id 字段")
            if "content" not in item:
                raise ValueError(f"texts[{idx}] 缺少 content 字段")

        if not data.get("event_context"):
            raise ValueError("input_data 必须包含非空的 event_context")

    def build_prompt(self, data: dict[str, Any]) -> tuple[str, str]:
        """构建 frame 分析 prompt。"""
        texts = data["texts"]
        texts_for_llm = [{"id": t["id"], "content": t["content"]} for t in texts]

        user_prompt = FRAME_USER_TEMPLATE.format(
            event_context=data["event_context"],
            n=len(texts_for_llm),
            texts_json=json.dumps(texts_for_llm, ensure_ascii=False, indent=2),
        )
        system_prompt = enhance_prompt(
            base_prompt=FRAME_SYSTEM_PROMPT,
            agent_type=self.AGENT_NAME,
            event_type=data.get("event_type"),
        )
        return system_prompt, user_prompt

    def parse_output(
        self,
        parsed: dict[str, Any],
        response: LLMResponse,
        input_data: dict[str, Any],
    ) -> AgentResult:
        """解析 LLM 输出，按每条文本 1-2 个 frame 展平输出。"""
        raw_results = parsed.get("results", [])
        if not isinstance(raw_results, list):
            logger.warning("FrameAgent: results 不是 list，尝试包装")
            raw_results = [raw_results] if raw_results else []

        input_ids = {t["id"] for t in input_data["texts"]}
        seen_ids: set[int] = set()
        per_id: dict[int, dict[str, dict[str, Any]]] = {}

        allowed_other_frames = self._collect_allowed_other_frames(raw_results)

        for item in raw_results:
            if not isinstance(item, dict):
                continue

            record_id = item.get("id")
            if record_id is None:
                logger.warning("FrameAgent: 结果缺少 id，跳过: %s", item)
                continue

            raw_frames = item.get("frames")
            if isinstance(raw_frames, dict):
                raw_frames = [raw_frames]
            if not isinstance(raw_frames, list):
                raw_frames = []

            frame_items = self._normalize_frames(raw_frames, allowed_other_frames)
            if not frame_items:
                frame_items = [{
                    "frame": _DEFAULT_FRAME,
                    "confidence": 0.3,
                    "reasoning": "LLM 未返回有效 frame，自动补齐",
                }]

            frame_map = per_id.setdefault(record_id, {})
            for frame_item in frame_items[:_MAX_FRAMES_PER_TEXT]:
                frame_key = frame_item["frame"]
                existing = frame_map.get(frame_key)
                if existing is None or frame_item["confidence"] > existing["confidence"]:
                    frame_map[frame_key] = frame_item

            seen_ids.add(record_id)

        missing_ids = input_ids - seen_ids
        if missing_ids:
            logger.warning(
                "FrameAgent: LLM 遗漏 %d 条，补齐默认 frame: %s",
                len(missing_ids),
                missing_ids,
            )
            for mid in missing_ids:
                per_id[mid] = {
                    _DEFAULT_FRAME: {
                        "frame": _DEFAULT_FRAME,
                        "confidence": 0.3,
                        "reasoning": "LLM 未返回该条结果，自动补齐",
                    }
                }

        flattened: list[dict[str, Any]] = []
        for record_id, frame_map in per_id.items():
            ranked_frames = sorted(
                frame_map.values(),
                key=lambda x: x["confidence"],
                reverse=True,
            )[:_MAX_FRAMES_PER_TEXT]
            for frame_item in ranked_frames:
                flattened.append({
                    "id": record_id,
                    "frame": frame_item["frame"],
                    "confidence": frame_item["confidence"],
                    "reasoning": frame_item["reasoning"],
                })

        return self._make_result(flattened, response)

    def _get_validator(self, input_data: dict[str, Any]) -> Callable[[dict], bool] | None:
        """校验返回结果至少覆盖 80% 输入 id。"""
        expected_ids = {t.get("id") for t in input_data.get("texts", []) if isinstance(t, dict)}
        expected_ids.discard(None)
        if not expected_ids:
            return None

        def validator(parsed: dict) -> bool:
            results = parsed.get("results", [])
            if not isinstance(results, list):
                return False

            returned_ids = {
                item.get("id")
                for item in results
                if isinstance(item, dict) and item.get("id") is not None
            }
            coverage = len(returned_ids & expected_ids) / len(expected_ids)
            if coverage < _ID_COVERAGE_THRESHOLD:
                logger.warning(
                    "FrameAgent 覆盖率不足: %.1f%% < %.1f%%，触发重试",
                    coverage * 100,
                    _ID_COVERAGE_THRESHOLD * 100,
                )
                return False
            return True

        return validator

    def _normalize_frames(
        self,
        raw_frames: list[Any],
        allowed_other_frames: set[str],
    ) -> list[dict[str, Any]]:
        """将 frames 列表归一化并过滤非法值。"""
        normalized: list[dict[str, Any]] = []
        seen_frames: set[str] = set()

        for item in raw_frames:
            if not isinstance(item, dict):
                continue

            frame = self._normalize_frame_label(item.get("frame"), allowed_other_frames)
            if frame is None or frame in seen_frames:
                continue

            seen_frames.add(frame)
            normalized.append({
                "frame": frame,
                "confidence": self._clamp_confidence(item.get("confidence", 0.5)),
                "reasoning": str(item.get("reasoning", "")).strip() or "",
            })

        return normalized

    @staticmethod
    def _normalize_frame_label(raw_frame: Any, allowed_other_frames: set[str]) -> str | None:
        """归一化单个 frame 标签。"""
        text = str(raw_frame or "").strip()
        if not text:
            return None

        lowered = text.lower()
        if lowered in _VALID_FRAMES:
            return lowered

        if lowered.startswith("other:"):
            desc = text.split(":", 1)[1].strip()
            if not desc:
                return None
            normalized_other = f"other:{desc}"
            if normalized_other in allowed_other_frames:
                return normalized_other
            return "other:其他框架"

        return None

    @staticmethod
    def _collect_allowed_other_frames(raw_results: list[Any]) -> set[str]:
        """从原始输出中提取最多 3 种 other:* 作为允许集合。"""
        allowed: list[str] = []
        seen: set[str] = set()

        for item in raw_results:
            if not isinstance(item, dict):
                continue

            raw_frames = item.get("frames")
            if isinstance(raw_frames, dict):
                raw_frames = [raw_frames]
            if not isinstance(raw_frames, list):
                continue

            for frame_item in raw_frames:
                if not isinstance(frame_item, dict):
                    continue
                raw_frame = str(frame_item.get("frame", "")).strip()
                if not raw_frame.lower().startswith("other:"):
                    continue
                desc = raw_frame.split(":", 1)[1].strip()
                if not desc:
                    continue

                frame = f"other:{desc}"
                key = frame.casefold()
                if key in seen:
                    continue
                seen.add(key)
                allowed.append(frame)
                if len(allowed) >= _MAX_OTHER_VARIANTS:
                    return set(allowed)

        return set(allowed)
