"""Stance Agent — 立场五分类。

对中文社交媒体文本判断其对特定立场对象（target）的立场倾向
（support / lean_support / neutral / lean_oppose / oppose）。

每条文本 × 每个 target 输出一行，即 N×T 行结果。
特别处理讽刺识别（表面支持实则反对）和无关内容（自动归 neutral）。

模型层级：
- 经济模式 → light（降级节省成本）
- 标准/研究模式 → heavy
"""

from __future__ import annotations

import json
from typing import Any, Callable

from sinopulse.engines.political_analysis.agents.base_agent import (
    AgentResult,
    BaseAgent,
)
from sinopulse.engines.political_analysis.prompts.templates import (
    STANCE_PROMPT_VERSION,
    STANCE_SYSTEM_PROMPT,
    STANCE_USER_TEMPLATE_COMMENT,
    STANCE_USER_TEMPLATE,
)
from sinopulse.engines.political_analysis.skills.poliprompt import enhance_prompt
from sinopulse.llm.client import LLMResponse
from sinopulse.utils.logger import logger

# 覆盖率校验阈值：LLM 返回的 (id, target) 对至少覆盖期望组合的 80%
_COVERAGE_THRESHOLD = 0.8


class StanceAgent(BaseAgent):
    """立场五分类 Agent。

    对每条文本 × 每个 target 输出 stance 标签、置信度和判断依据。
    同一条文本对不同 target 可能有不同立场，属于正常情况。
    """

    MODEL_TIER = "heavy"
    AGENT_NAME = "stance_agent"
    PROMPT_VERSION = STANCE_PROMPT_VERSION
    SYSTEM_PROMPT = STANCE_SYSTEM_PROMPT
    VALID_LABELS = frozenset({
        "support",
        "lean_support",
        "neutral",
        "lean_oppose",
        "oppose",
    })

    # ------------------------------------------------------------------
    # 子类实现
    # ------------------------------------------------------------------

    def validate_input(self, data: dict[str, Any]) -> None:
        """校验输入：texts 非空、每项含 id/content，stance_targets 非空列表。"""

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

        targets = data.get("stance_targets")
        if not targets or not isinstance(targets, list):
            raise ValueError("input_data 必须包含非空的 stance_targets 列表")
        if not all(isinstance(t, str) and t.strip() for t in targets):
            raise ValueError("stance_targets 中的每个元素必须是非空字符串")

    def build_prompt(self, data: dict[str, Any]) -> tuple[str, str]:
        """构建立场分析 prompt。"""

        texts = data["texts"]
        targets: list[str] = data["stance_targets"]

        texts_for_llm = [{"id": t["id"], "content": t["content"]} for t in texts]

        record_type = str(data.get("record_type") or "post").strip().lower()
        if record_type == "comment":
            user_prompt = STANCE_USER_TEMPLATE_COMMENT.format(
                event_context=data["event_context"],
                parent_post_content=str(
                    data.get("parent_post_content") or "（未提供主贴上下文）"
                ).strip(),
                stance_targets_list="、".join(targets),
                n=len(texts_for_llm),
                texts_json=json.dumps(texts_for_llm, ensure_ascii=False, indent=2),
            )
        else:
            user_prompt = STANCE_USER_TEMPLATE.format(
                event_context=data["event_context"],
                stance_targets_list="、".join(targets),
                n=len(texts_for_llm),
                texts_json=json.dumps(texts_for_llm, ensure_ascii=False, indent=2),
            )
        system_prompt = enhance_prompt(
            base_prompt=STANCE_SYSTEM_PROMPT,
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
        """解析 LLM 输出，校验标签合法性，补齐遗漏的 (id, target) 组合。"""

        raw_results = parsed.get("results", [])
        if not isinstance(raw_results, list):
            logger.warning("StanceAgent: results 不是 list，尝试包装")
            raw_results = [raw_results] if raw_results else []

        targets: list[str] = input_data["stance_targets"]
        # 规范化 target 映射：stripped.lower() → 原始值
        target_norm: dict[str, str] = {t.strip().lower(): t for t in targets}

        input_ids = {t["id"] for t in input_data["texts"]}
        # 期望的完整 (id, target) 组合集合
        expected_pairs: set[tuple[Any, str]] = {
            (rid, tgt) for rid in input_ids for tgt in targets
        }
        seen_pairs: set[tuple[Any, str]] = set()
        validated: list[dict[str, Any]] = []

        for item in raw_results:
            if not isinstance(item, dict):
                continue

            record_id = item.get("id")
            if record_id is None:
                logger.warning("StanceAgent: 结果缺少 id，跳过: %s", item)
                continue

            # target 匹配（容忍大小写和首尾空格差异）
            raw_target = str(item.get("target", "")).strip()
            canonical = raw_target.lower()
            matched_target = target_norm.get(canonical)
            if matched_target is None:
                # 二次尝试：partial match（target 是 LLM 返回值的子串或反之）
                matched_target = self._fuzzy_match_target(raw_target, target_norm)

            if matched_target is None:
                logger.warning(
                    "StanceAgent: id=%s target='%s' 不在 stance_targets 中，跳过",
                    record_id, raw_target,
                )
                continue

            # 标签校验与 fallback
            stance = str(item.get("stance", "")).strip().lower()
            if stance not in self.VALID_LABELS:
                logger.warning(
                    "StanceAgent: id=%s target=%s 非法标签 '%s'，fallback 到 neutral",
                    record_id, matched_target, item.get("stance"),
                )
                stance = "neutral"
                confidence = 0.5
            else:
                confidence = self._clamp_confidence(item.get("confidence", 0.5))

            pair = (record_id, matched_target)
            if pair in seen_pairs:
                # 重复的 (id, target) 保留置信度更高的那条
                for existing in validated:
                    if existing["id"] == record_id and existing["target"] == matched_target:
                        if confidence > existing["confidence"]:
                            existing.update({
                                "stance": stance,
                                "confidence": confidence,
                                "reasoning": str(item.get("reasoning", "")).strip(),
                            })
                        break
                continue

            validated.append({
                "id": record_id,
                "target": matched_target,
                "stance": stance,
                "confidence": confidence,
                "reasoning": str(item.get("reasoning", "")).strip() or "",
            })
            seen_pairs.add(pair)

        # 补齐遗漏的 (id, target) 组合
        missing_pairs = expected_pairs - seen_pairs
        if missing_pairs:
            logger.warning(
                "StanceAgent: LLM 遗漏 %d 个 (id, target) 组合，补齐为 neutral",
                len(missing_pairs),
            )
            for rid, tgt in missing_pairs:
                validated.append({
                    "id": rid,
                    "target": tgt,
                    "stance": "neutral",
                    "confidence": 0.3,
                    "reasoning": "LLM 未返回该组合，自动补齐",
                })

        return self._make_result(validated, response)

    def _resolve_model_tier(self) -> str:
        """经济模式降级到 light，标准/研究模式用 heavy。"""

        if self.run_mode == "economy":
            return "light"
        return self.MODEL_TIER

    def _get_validator(self, input_data: dict[str, Any]) -> Callable[[dict], bool] | None:
        """返回覆盖率校验函数：至少 80% 的 (id, target) 组合必须在结果中。"""

        texts = input_data.get("texts", [])
        targets = input_data.get("stance_targets", [])
        expected_count = len(texts) * len(targets)

        if expected_count == 0:
            return None

        def validator(parsed: dict) -> bool:
            results = parsed.get("results", [])
            if not isinstance(results, list):
                return False
            # 统计不重复的 (id, target) 对数量
            pairs = {
                (item.get("id"), str(item.get("target", "")).strip())
                for item in results
                if isinstance(item, dict) and item.get("id") is not None
            }
            coverage = len(pairs) / expected_count
            if coverage < _COVERAGE_THRESHOLD:
                logger.warning(
                    "StanceAgent 覆盖率不足: %.1f%% < %.1f%%，触发重试",
                    coverage * 100, _COVERAGE_THRESHOLD * 100,
                )
                return False
            return True

        return validator

    def _build_batch_input(
        self,
        texts: list[dict[str, Any]],
        event_context: str,
        seed: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Stance 批次输入需要额外传入 stance_targets。"""

        stance_targets = kwargs.get("stance_targets")
        if not stance_targets:
            raise ValueError("StanceAgent.run_batch 需要传入 stance_targets")

        return {
            "texts": texts,
            "event_context": event_context,
            "seed": seed,
            "stance_targets": stance_targets,
            # stance 不用 expected_count（结果数 = texts × targets，不定长）
        }

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------

    @staticmethod
    def _fuzzy_match_target(raw: str, target_norm: dict[str, str]) -> str | None:
        """宽松匹配：支持子串匹配和 jieba 分词关键词重叠匹配。

        匹配策略（按优先级）：
        1. 子串匹配：raw 是某 target 的子串，或反之
        2. 关键词重叠：raw 与 target 经 jieba 分词后有 >= 1 个共同关键词（len>=2）
        """
        raw_lower = raw.lower()

        # 策略 1：子串匹配
        for norm_key, original in target_norm.items():
            if raw_lower in norm_key or norm_key in raw_lower:
                return original

        # 策略 2：jieba 分词关键词重叠
        raw_keywords = _segment_keywords(raw)
        if not raw_keywords:
            return None

        best_target: str | None = None
        best_overlap = 0
        for norm_key, original in target_norm.items():
            target_keywords = _segment_keywords(original)
            overlap = len(raw_keywords & target_keywords)
            if overlap > best_overlap:
                best_overlap = overlap
                best_target = original

        if best_overlap >= 1:
            return best_target
        return None


# jieba 分词缓存，避免重复分词
_segment_cache: dict[str, set[str]] = {}

_STOP_WORDS = frozenset({"的", "了", "在", "是", "与", "和", "对", "等", "及", "之"})


def _segment_keywords(text: str) -> set[str]:
    """将文本用 jieba 分词，返回长度 >= 2 的非停用词集合。"""
    if text in _segment_cache:
        return _segment_cache[text]

    import jieba
    keywords = {w for w in jieba.cut(text) if len(w) >= 2 and w not in _STOP_WORDS}
    _segment_cache[text] = keywords
    return keywords
