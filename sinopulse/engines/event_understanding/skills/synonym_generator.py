"""Synonym Generator Skill。

轻量级同义词生成 Skill：基于事件名称与主体列表，
通过单次 LLM 调用生成中文社交媒体检索可用的同义词候选。
"""

import json

from sinopulse.llm import JSONParseError, LLMClient
from sinopulse.utils.logger import logger


# 内联系统提示词：Skill 仅做单一任务，不依赖外部模板文件
SYNONYM_SYSTEM_PROMPT = (
    "你是中文社交媒体舆情检索专家。"
    "任务是基于给定国际政治事件名称与相关主体，"
    "生成可用于中文平台搜索的同义词或近义表达。"
    "请严格输出 JSON，格式为："
    '{"synonyms": ["词1", "词2", "词3"]}'
)


class SynonymGenerator:
    """同义词生成 Skill。"""

    MODEL_TIER = "light"

    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def generate(self, event_name: str, entities: list[str]) -> list[str]:
        """生成同义词候选列表。

        Args:
            event_name: 标准化事件名称
            entities: 涉及的国家/组织/人物列表

        Returns:
            同义词候选列表（字符串列表），可能为空（LLM 失败时返回空列表）
        """
        normalized_name = event_name.strip() if event_name else ""
        if not normalized_name:
            logger.warning("SynonymGenerator 输入 event_name 为空，返回空列表")
            return []

        safe_entities = [str(item).strip() for item in entities if str(item).strip()]

        user_prompt = json.dumps(
            {
                "event_name": normalized_name,
                "entities": safe_entities,
                "instruction": "请生成同义词/近义词候选，返回 JSON。",
            },
            ensure_ascii=False,
            indent=2,
        )

        try:
            parsed, response = self.llm.invoke_json(
                model_tier=self.MODEL_TIER,
                system_prompt=SYNONYM_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.3,
            )
        except JSONParseError as exc:
            logger.warning(f"SynonymGenerator JSON 解析失败，返回空列表: {exc}")
            return []
        except Exception as exc:
            logger.warning(f"SynonymGenerator 调用失败，返回空列表: {type(exc).__name__}: {exc}")
            return []

        synonyms = self._normalize_synonyms(parsed.get("synonyms"))

        logger.info(
            "SynonymGenerator 生成完成: "
            f"event={normalized_name}, "
            f"entities={len(safe_entities)}, "
            f"synonyms={len(synonyms)}, "
            f"model={response.model_name}, "
            f"tokens={response.total_tokens}"
        )

        return synonyms

    @staticmethod
    def _normalize_synonyms(raw_synonyms: object) -> list[str]:
        """规范化同义词列表并去重（保序）。"""
        if raw_synonyms is None:
            return []

        if isinstance(raw_synonyms, str):
            items = [raw_synonyms]
        elif isinstance(raw_synonyms, list):
            items = raw_synonyms
        else:
            items = [str(raw_synonyms)]

        normalized: list[str] = []
        seen: set[str] = set()
        for item in items:
            text = str(item).strip()
            if not text or text in seen:
                continue
            seen.add(text)
            normalized.append(text)

        return normalized
