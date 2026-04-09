"""Engine 4 Agent 基类。

所有政治分析 Agent（Sentiment / Stance / Judge）继承此基类，
确保统一的输入校验、LLM 调用、输出解析和日志行为。

核心约定：
- 所有 LLM 调用 temperature=0（保证可复现）
- seed 由 engine.py 透传（来自 AnalysisBatch.llm_seed）
- Agent 不写数据库，只返回结构化结果；写库由 engine.py 统一处理
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import re
from typing import Any, Callable

from sinopulse.llm.client import LLMClient, LLMResponse
from sinopulse.models.prompt_version import sync_prompt_version
from sinopulse.utils.logger import logger


@dataclass(slots=True)
class AgentResult:
    """单次 Agent 调用的结构化结果。

    results 列表中每个 dict 对应一条标签，具体字段由子类决定：
    - SentimentAgent: {id, sentiment, intensity, confidence, reasoning}
    - StanceAgent:    {id, target, stance, confidence, reasoning}
    - JudgeAgent:     {record_id, target, final_sentiment, final_stance, ...}
    """

    results: list[dict[str, Any]]
    model_name: str
    prompt_version: str
    total_tokens: int
    is_degraded: bool
    duration_ms: float


class BaseAgent(ABC):
    """政治分析 Agent 抽象基类。

    子类必须实现：
    - validate_input(data)  — 校验输入数据完整性
    - build_prompt(data)    — 构建 (system_prompt, user_prompt) 元组
    - parse_output(parsed, response, input_data) — 解析 LLM JSON 输出为 AgentResult
    """

    # 子类覆盖：模型层级和 prompt 版本
    MODEL_TIER: str = "light"
    PROMPT_VERSION: str = "v0.2.0"
    AGENT_NAME: str | None = None
    SYSTEM_PROMPT: str = ""
    PROMPT_DESCRIPTION: str = "auto-registered from code"

    def __init__(self, llm_client: LLMClient, run_mode: str = "standard"):
        """初始化 Agent。

        Args:
            llm_client: 已配置 engine_name 和 agent_name 的 LLMClient 实例。
            run_mode: 运行模式（economy / standard / research），影响模型选择和 Judge 触发。
        """
        self.llm = llm_client
        self.run_mode = run_mode
        self.agent_name = self._resolve_agent_name()
        if not getattr(self.llm, "agent_name", None):
            self.llm.agent_name = self.agent_name

        self.prompt_version = str(self.PROMPT_VERSION)
        self.prompt_version_id: int | None = None
        self.system_prompt_hash = ""
        self._sync_prompt_version_registry()

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def run(self, input_data: dict[str, Any]) -> AgentResult:
        """统一入口：校验 → 构建 prompt → 调用 LLM → 解析输出。

        Args:
            input_data: 输入数据字典，具体字段由子类定义。
                        通用字段：seed(int|None), expected_count(int|None)

        Returns:
            AgentResult 包含标签结果和调用元数据。
        """
        self.validate_input(input_data)

        system_prompt, user_prompt = self.build_prompt(input_data)
        model_tier = self._resolve_model_tier()

        logger.info(
            "{}._run 开始: model_tier={}, run_mode={}",
            self.__class__.__name__, model_tier, self.run_mode,
        )

        parsed, response = self.llm.invoke_json(
            model_tier=model_tier,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0,
            seed=input_data.get("seed"),
            expected_count=input_data.get("expected_count"),
            result_validator=self._get_validator(input_data),
        )

        result = self.parse_output(parsed, response, input_data)

        logger.info(
            "{}._run 完成: results={}, model={}, tokens={}, degraded={}",
            self.__class__.__name__,
            len(result.results),
            result.model_name,
            result.total_tokens,
            result.is_degraded,
        )

        return result

    def run_batch(
        self,
        texts: list[dict[str, Any]],
        event_context: str,
        batch_size: int = 10,
        seed: int | None = None,
        **kwargs: Any,
    ) -> list[AgentResult]:
        """将 texts 按 batch_size 分批，逐批调用 run()。

        Args:
            texts: 待分析文本列表，每项至少包含 {id, content}。
            event_context: 事件背景描述。
            batch_size: 每批文本数量。
            seed: LLM seed（透传给每批调用）。
            **kwargs: 透传给 _build_batch_input 的额外参数（如 stance_targets）。

        Returns:
            AgentResult 列表，每个元素对应一批的结果。
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")

        total = len(texts)
        if total == 0:
            logger.info("{}.run_batch: 输入为空，跳过", self.__class__.__name__)
            return []

        batches = [texts[i:i + batch_size] for i in range(0, total, batch_size)]
        results: list[AgentResult] = []

        logger.info(
            "{}.run_batch 开始: total={}, batch_size={}, batches={}",
            self.__class__.__name__, total, batch_size, len(batches),
        )

        for batch_idx, batch_texts in enumerate(batches):
            logger.debug(
                "{}.run_batch 进度: batch {}/{}, size={}",
                self.__class__.__name__, batch_idx + 1, len(batches), len(batch_texts),
            )
            input_data = self._build_batch_input(
                texts=batch_texts,
                event_context=event_context,
                seed=seed,
                **kwargs,
            )
            batch_result = self.run(input_data)
            results.append(batch_result)

        total_results = sum(len(r.results) for r in results)
        total_tokens = sum(r.total_tokens for r in results)
        logger.info(
            "{}.run_batch 完成: batches={}, total_results={}, total_tokens={}",
            self.__class__.__name__, len(results), total_results, total_tokens,
        )

        return results

    # ------------------------------------------------------------------
    # 子类必须实现
    # ------------------------------------------------------------------

    @abstractmethod
    def validate_input(self, data: dict[str, Any]) -> None:
        """校验输入数据完整性，不合法时抛出 ValueError。"""
        ...

    @abstractmethod
    def build_prompt(self, data: dict[str, Any]) -> tuple[str, str]:
        """构建 LLM 调用所需的 (system_prompt, user_prompt) 元组。"""
        ...

    @abstractmethod
    def parse_output(
        self,
        parsed: dict[str, Any],
        response: LLMResponse,
        input_data: dict[str, Any],
    ) -> AgentResult:
        """将 LLM JSON 输出解析为 AgentResult。

        实现要求：
        - 校验每条结果的字段合法性（标签值、置信度范围）
        - 非法值 fallback 到安全默认值，不抛异常
        - 填充 AgentResult 的元数据字段
        """
        ...

    # ------------------------------------------------------------------
    # 子类可覆盖的钩子
    # ------------------------------------------------------------------

    def _resolve_model_tier(self) -> str:
        """按 run_mode 解析实际使用的模型层级。

        默认返回 MODEL_TIER 常量，子类可根据 run_mode 动态调整。
        例如 SentimentAgent 在研究模式下从 light 提升到 medium。
        """
        return self.MODEL_TIER

    def _get_validator(self, input_data: dict[str, Any]) -> Callable[[dict], bool] | None:
        """返回自定义 JSON 校验函数，传给 LLMClient.invoke_json 的 result_validator。

        默认 None（不做自定义校验，仅依赖 expected_count）。
        StanceAgent 覆盖此方法以校验 (id, target) 覆盖率。
        """
        return None

    def _build_batch_input(
        self,
        texts: list[dict[str, Any]],
        event_context: str,
        seed: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """为 run_batch 的每个批次构建 run() 所需的 input_data。

        默认实现适用于 Sentiment/Stance；Judge 不走 run_batch，可不覆盖。
        """
        return {
            "texts": texts,
            "event_context": event_context,
            "seed": seed,
            "expected_count": len(texts),
            **kwargs,
        }

    # ------------------------------------------------------------------
    # 工具方法（子类可直接使用）
    # ------------------------------------------------------------------

    @staticmethod
    def _clamp_confidence(value: Any) -> float:
        """将置信度值约束到 [0.0, 1.0] 区间。"""
        try:
            conf = float(value)
        except (TypeError, ValueError):
            return 0.5
        return max(0.0, min(1.0, conf))

    def _make_result(
        self,
        results: list[dict[str, Any]],
        response: LLMResponse,
    ) -> AgentResult:
        """从解析后的 results 列表和 LLMResponse 构建 AgentResult。"""
        return AgentResult(
            results=results,
            model_name=response.model_name,
            prompt_version=self.prompt_version,
            total_tokens=response.total_tokens,
            is_degraded=response.is_degraded,
            duration_ms=response.duration_ms,
        )

    def _sync_prompt_version_registry(self) -> None:
        """同步 PromptVersion 表并加载当前激活版本。"""
        system_prompt = str(getattr(self, "SYSTEM_PROMPT", "") or "")
        try:
            ref = sync_prompt_version(
                agent_name=self.agent_name,
                version=str(self.PROMPT_VERSION),
                system_prompt=system_prompt,
                description=str(getattr(self, "PROMPT_DESCRIPTION", "") or ""),
            )
        except Exception as exc:
            logger.warning(
                "{} PromptVersion 同步失败，回退到代码版本: agent={}, version={}, error={}",
                self.__class__.__name__,
                self.agent_name,
                self.PROMPT_VERSION,
                str(exc),
            )
            return

        self.prompt_version = str(ref.version)
        self.prompt_version_id = int(ref.id)
        self.system_prompt_hash = str(ref.system_prompt_hash)

    def _resolve_agent_name(self) -> str:
        raw = str(getattr(self, "AGENT_NAME", "") or "").strip()
        if raw:
            return raw
        class_name = self.__class__.__name__
        snake = re.sub(r"(?<!^)(?=[A-Z])", "_", class_name).lower()
        return snake
