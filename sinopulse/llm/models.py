"""LLM 模型分级配置。

定义 heavy/medium/light 三档模型的独立配置（模型名、超时、重试、降级层级）。
模型名从 .env / settings 读取，其余为固定策略。
"""

from dataclasses import dataclass, replace

from sinopulse.config import settings


@dataclass(frozen=True)
class ModelConfig:
    """单个模型层级的配置。

    Attributes:
        model_name: 模型全名（如 deepseek-ai/DeepSeek-V3）
        timeout: 单次 API 调用超时秒数
        max_retries: 最大重试次数（不含首次调用）
        fallback_tier: 超时/失败后降级到的层级名；None 表示无降级（已是最低层级）
    """
    model_name: str
    timeout: int
    max_retries: int
    fallback_tier: str | None


def _build_model_configs() -> dict[str, ModelConfig]:
    """从 settings 构建三档模型配置。"""
    return {
        "heavy": ModelConfig(
            model_name=settings.llm_model_heavy,
            timeout=300,
            max_retries=3,
            fallback_tier="medium",
        ),
        "medium": ModelConfig(
            model_name=settings.llm_model_medium,
            timeout=180,
            max_retries=4,
            fallback_tier="light",
        ),
        "light": ModelConfig(
            model_name=settings.llm_model_light,
            timeout=180,
            max_retries=5,
            fallback_tier=None,
        ),
    }


MODEL_CONFIGS: dict[str, ModelConfig] = _build_model_configs()


def get_model_config(
    tier: str,
    model_name_override: str | None = None,
) -> ModelConfig:
    """获取指定层级的模型配置。

    Args:
        tier: 模型层级名（heavy / medium / light）
        model_name_override: 可选的模型名覆盖，仅替换模型名，保留 timeout /
            retry / fallback 策略不变

    Raises:
        ValueError: 未知的模型层级
    """
    if tier not in MODEL_CONFIGS:
        raise ValueError(
            f"未知的模型层级: {tier!r}，可选值: {list(MODEL_CONFIGS.keys())}"
        )
    config = MODEL_CONFIGS[tier]
    override = (model_name_override or "").strip()
    if not override:
        return config
    return replace(config, model_name=override)
