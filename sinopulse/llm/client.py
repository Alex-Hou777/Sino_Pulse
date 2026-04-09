"""统一 LLM 客户端。

所有 LLM 调用通过此模块管理，对接硅基流动（SiliconFlow）OpenAI 兼容接口。
提供统一调用入口、JSON 解析容错、fallback 降级、用量自动记录。
"""

import json
import re
import time
from dataclasses import dataclass
from typing import Callable

from openai import (
    OpenAI,
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)

from sinopulse.config import settings
from sinopulse.llm.models import ModelConfig, get_model_config
from sinopulse.llm.usage_tracker import record_usage
from sinopulse.utils.logger import logger


# 可重试异常（timeout 除外——timeout 直接触发降级而非重试）
_RETRYABLE_ERRORS = (RateLimitError, InternalServerError, APIConnectionError)

# 可降级异常 = timeout + 重试耗尽后的可重试异常
_FALLBACK_ERRORS = (APITimeoutError,) + _RETRYABLE_ERRORS


class JSONParseError(Exception):
    """JSON 解析失败（三层兜底均未成功）。"""
    pass


@dataclass
class LLMResponse:
    """单次 LLM 调用的结果及元数据。

    业务层通过 is_degraded / original_tier / resolved_model 判断是否发生降级，
    由 Engine / Pipeline 决定是否在 PipelineRun 或日志中记录降级事件。
    duration_ms 仅存在于此对象中，不写入数据库。
    """
    content: str
    model_name: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    is_degraded: bool = False
    original_tier: str = ""
    resolved_model: str = ""
    duration_ms: float = 0.0


class LLMClient:
    """统一 LLM 客户端。

    每个 Engine/Agent 实例化自己的 LLMClient，传入 engine_name 和 agent_name
    以便用量自动归因到正确的调用来源。

    用法::

        client = LLMClient(engine_name="political_analysis", agent_name="sentiment_agent")
        response = client.invoke("light", system_prompt, user_prompt)
    """

    def __init__(
        self,
        engine_name: str = "unknown",
        agent_name: str | None = None,
        run_mode: str | None = None,
        max_concurrent: int = 5,
    ):
        """
        Args:
            engine_name: 调用来源 Engine 名称（用于用量归因）
            agent_name: 调用来源 Agent 名称（用于用量归因）
            run_mode: 运行模式（economy / standard / research）
            max_concurrent: 最大并发数（预留给未来 async 路径的 Semaphore）
        """
        self._openai = OpenAI(
            api_key=settings.siliconflow_api_key,
            base_url=settings.siliconflow_base_url,
            max_retries=0,  # 由 _call_with_retry 自行管理重试
        )
        self.engine_name = engine_name
        self.agent_name = agent_name
        self.run_mode = run_mode
        self._max_concurrent = max_concurrent

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def invoke(
        self,
        model_tier: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
        json_mode: bool = False,
        seed: int | None = None,
        model_name_override: str | None = None,
    ) -> LLMResponse:
        """统一 LLM 调用入口。

        自动处理重试、fallback 降级和用量记录。
        Political Analysis 类调用应由 Agent 显式传入 temperature=0 和 seed。
        """
        config = get_model_config(
            model_tier,
            model_name_override=model_name_override,
        )
        original_tier = model_tier
        is_degraded = False

        try:
            raw_response, duration_ms = self._call_with_retry(
                config, system_prompt, user_prompt, temperature, json_mode, seed
            )
        except _FALLBACK_ERRORS as e:
            if config.fallback_tier:
                logger.warning(
                    f"LLM 调用失败 tier={model_tier} model={config.model_name}: "
                    f"{type(e).__name__}: {e}，降级到 tier={config.fallback_tier}"
                )
                fallback_config = get_model_config(config.fallback_tier)
                is_degraded = True
                raw_response, duration_ms = self._call_with_retry(
                    fallback_config, system_prompt, user_prompt,
                    temperature, json_mode, seed
                )
                config = fallback_config
            elif isinstance(e, APITimeoutError):
                # 最低层级无 fallback，超时时重试一次
                logger.warning(
                    f"LLM 最低层级超时 tier={model_tier} model={config.model_name}: "
                    f"{e}，重试一次"
                )
                is_degraded = True
                raw_response, duration_ms = self._call_with_retry(
                    config, system_prompt, user_prompt,
                    temperature, json_mode, seed
                )
            else:
                raise

        # 提取响应
        choice = raw_response.choices[0]
        usage = raw_response.usage

        llm_response = LLMResponse(
            content=choice.message.content or "",
            model_name=config.model_name,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            total_tokens=usage.total_tokens if usage else 0,
            is_degraded=is_degraded,
            original_tier=original_tier,
            resolved_model=config.model_name,
            duration_ms=duration_ms,
        )

        # 自动记录用量
        record_usage(
            engine_name=self.engine_name,
            agent_name=self.agent_name,
            model_name=config.model_name,
            prompt_tokens=llm_response.prompt_tokens,
            completion_tokens=llm_response.completion_tokens,
            total_tokens=llm_response.total_tokens,
            run_mode=self.run_mode,
        )

        return llm_response

    def invoke_batch(
        self,
        model_tier: str,
        system_prompt: str,
        user_prompts: list[str],
        **kwargs,
    ) -> list[LLMResponse]:
        """批量串行调用（逐条调用 invoke，逐条记录用量）。

        与 ARC 一致：默认串行。如需并发，由上层另行实现 async 版本。
        """
        results = []
        for i, prompt in enumerate(user_prompts):
            logger.debug(f"invoke_batch 进度: {i + 1}/{len(user_prompts)}")
            response = self.invoke(model_tier, system_prompt, prompt, **kwargs)
            results.append(response)
        return results

    def invoke_json(
        self,
        model_tier: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
        seed: int | None = None,
        expected_count: int | None = None,
        result_validator: Callable[[dict], bool] | None = None,
        model_name_override: str | None = None,
    ) -> tuple[dict, LLMResponse]:
        """调用 LLM 并解析 JSON 响应，支持校验和重试。

        校验策略：
        - expected_count：仅用于"一条输入对应一条输出"的任务，校验 results 列表长度
        - result_validator：自定义校验函数，适用于 stance 等多 target 任务

        校验或解析失败时自动重试 1 次（第四层兜底），使用更严格的 prompt。

        Returns:
            (parsed_dict, LLMResponse) 元组
        """
        response = self.invoke(
            model_tier, system_prompt, user_prompt,
            temperature=temperature,
            json_mode=True,
            seed=seed,
            model_name_override=model_name_override,
        )

        # 尝试解析
        try:
            parsed = self.parse_json_response(response.content)
        except JSONParseError:
            parsed = None

        # 校验
        needs_retry = parsed is None
        if parsed is not None:
            if expected_count is not None:
                results = parsed.get("results", [])
                if len(results) != expected_count:
                    logger.warning(
                        f"JSON 结果数量不匹配: "
                        f"expected={expected_count}, got={len(results)}"
                    )
                    needs_retry = True
            if result_validator is not None and not result_validator(parsed):
                logger.warning("JSON 自定义校验失败，触发重试")
                needs_retry = True

        # 第四层兜底：重试 1 次，要求纯 JSON 输出
        if needs_retry:
            retry_prompt = (
                f"{user_prompt}\n\n"
                "【重要提示】请只输出纯 JSON，不要添加任何解释文字。"
            )
            response = self.invoke(
                model_tier, system_prompt, retry_prompt,
                temperature=temperature,
                json_mode=True,
                seed=seed,
                model_name_override=model_name_override,
            )
            parsed = self.parse_json_response(response.content)

            # 重试后再校验（仅警告，不再重试）
            if expected_count is not None:
                results = parsed.get("results", [])
                if len(results) != expected_count:
                    logger.warning(
                        f"JSON 重试后结果数量仍不匹配: "
                        f"expected={expected_count}, got={len(results)}"
                    )

        return parsed, response

    def parse_json_response(self, raw: str) -> dict:
        """JSON 解析容错层（三层兜底）。

        1. 正则提取 JSON 块（markdown 围栏、前缀文字、多 JSON 块取第一个）
        2. 修复不完整 JSON（截断括号、多余逗号）
        3. json_repair 库兜底

        规范化：list → {"results": [...]}

        Raises:
            JSONParseError: 三层兜底均失败
        """
        text = raw.strip()
        if not text:
            raise JSONParseError("LLM 返回空内容")

        # 预处理：去除 Qwen3 等模型的 <think>...</think> 标签
        text = re.sub(r'<think>[\s\S]*?</think>', '', text).strip()
        if not text:
            raise JSONParseError("LLM 返回内容仅含 <think> 标签，无有效 JSON")

        # 第一层：直接解析
        parsed = self._try_parse_json(text)
        if parsed is not None:
            return self._normalize_json_output(parsed)

        # 提取 JSON 块（去除围栏、前缀文字等）
        extracted = self._extract_json_block(text)
        if extracted:
            parsed = self._try_parse_json(extracted)
            if parsed is not None:
                return self._normalize_json_output(parsed)

        # 第二层：修复不完整 JSON
        target = extracted or text
        fixed = self._fix_incomplete_json(target)
        parsed = self._try_parse_json(fixed)
        if parsed is not None:
            return self._normalize_json_output(parsed)

        # 第三层：json_repair 兜底
        try:
            import json_repair
            repaired = json_repair.repair_json(target, return_objects=True)
            if isinstance(repaired, (dict, list)):
                return self._normalize_json_output(repaired)
        except ImportError:
            logger.debug("json_repair 未安装，跳过第三层兜底")
        except Exception as e:
            logger.debug(f"json_repair 失败: {e}")

        raise JSONParseError(
            f"JSON 解析失败（三层兜底均未成功），原文前 200 字符: {raw[:200]}"
        )

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _call_with_retry(
        self,
        config: ModelConfig,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        json_mode: bool,
        seed: int | None,
    ) -> tuple:
        """带重试的 API 调用。

        - APITimeoutError：不重试，直接抛出（由 invoke 处理降级）
        - RateLimitError / InternalServerError / APIConnectionError：
          指数退避重试，最多 max_retries 次
        """
        last_error: Exception | None = None

        for attempt in range(config.max_retries + 1):
            try:
                start = time.monotonic()

                kwargs: dict = {
                    "model": config.model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": temperature,
                    "timeout": float(config.timeout),
                }
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                if seed is not None:
                    kwargs["seed"] = seed

                response = self._openai.chat.completions.create(**kwargs)
                duration_ms = (time.monotonic() - start) * 1000
                return response, duration_ms

            except APITimeoutError:
                # 模型推理过慢，重试无意义，直接抛出触发降级
                raise

            except _RETRYABLE_ERRORS as e:
                last_error = e
                if attempt < config.max_retries:
                    wait = min(2 ** attempt, 16)
                    logger.warning(
                        f"LLM 调用失败 ({attempt + 1}/{config.max_retries + 1}): "
                        f"model={config.model_name}, {type(e).__name__}: {e}，"
                        f"{wait}s 后重试"
                    )
                    time.sleep(wait)
                else:
                    logger.error(
                        f"LLM 重试耗尽: model={config.model_name}, "
                        f"共 {config.max_retries + 1} 次尝试"
                    )
                    raise

        raise last_error  # type: ignore[misc]

    @staticmethod
    def _try_parse_json(text: str) -> dict | list | None:
        """尝试 json.loads，仅接受 dict 或 list。"""
        try:
            result = json.loads(text)
            if isinstance(result, (dict, list)):
                return result
            return None
        except (json.JSONDecodeError, ValueError):
            return None

    @staticmethod
    def _extract_json_block(text: str) -> str | None:
        """从混合文本中提取 JSON 块。"""
        # markdown 代码围栏
        match = re.search(r'```(?:json)?\s*\n?([\s\S]*?)\n?\s*```', text)
        if match:
            return match.group(1).strip()

        # 查找第一个 { 或 [ 开头的块
        for open_ch, close_ch in [('{', '}'), ('[', ']')]:
            start = text.find(open_ch)
            if start != -1:
                end = text.rfind(close_ch)
                if end > start:
                    return text[start:end + 1]
                # 无匹配闭合符号，返回起始到末尾（交给 fix_incomplete 处理）
                return text[start:]

        return None

    @staticmethod
    def _fix_incomplete_json(text: str) -> str:
        """修复常见 JSON 问题：未闭合引号、未闭合括号、尾部多余逗号。"""
        # 补全未闭合引号
        quote_count = len(re.findall(r'(?<!\\)"', text))
        if quote_count % 2 != 0:
            text += '"'

        # 补全未闭合括号
        open_brackets = text.count('[') - text.count(']')
        open_braces = text.count('{') - text.count('}')
        if open_brackets > 0:
            text += ']' * open_brackets
        if open_braces > 0:
            text += '}' * open_braces

        # 移除 } 或 ] 前的多余逗号（在括号补全后执行）
        text = re.sub(r',\s*([}\]])', r'\1', text)

        return text

    @staticmethod
    def _normalize_json_output(parsed: dict | list) -> dict:
        """list → {"results": [...]}"""
        if isinstance(parsed, list):
            return {"results": parsed}
        return parsed
