"""重试装饰器模块（基于 Tenacity）。

提供三种预配置的重试策略，分别适用于不同场景：
- llm_retry: LLM 调用重试（处理 API 限流、临时故障）
- api_retry: 外部 API 调用重试（处理网络波动、服务暂不可用）
- db_retry: 数据库操作重试（处理并发冲突、锁等待超时）
"""

from functools import wraps
from typing import Callable, TypeVar

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    stop_after_delay,
    wait_exponential,
    wait_fixed,
)

F = TypeVar("F", bound=Callable)


# =============================================================================
# LLM 调用重试策略
# =============================================================================

def llm_retry(func: F) -> F:
    """LLM API 调用重试装饰器。

    适用场景：
    - SiliconFlow API 调用
    - 大语言模型推理请求

    重试策略：
    - 指数退避：1s → 2s → 4s → 8s → 16s（最多 5 次）
    - 总超时：60 秒
    - 触发条件：OpenAI API 相关异常、网络超时

    Example:
        >>> @llm_retry
        ... def call_llm(prompt: str) -> str:
        ...     return client.chat.completions.create(...)
    """
    from openai import APIError, APITimeoutError, RateLimitError

    @retry(
        # 指数退避：initial=1, multiplier=2, max=16
        wait=wait_exponential(multiplier=1, min=1, max=16),
        # 最多重试 5 次，或总超时 60 秒
        stop=stop_after_attempt(5) | stop_after_delay(60),
        # 只对特定异常重试
        retry=retry_if_exception_type(
            (RateLimitError, APITimeoutError, APIError, ConnectionError)
        ),
        reraise=True,
    )
    @wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)

    return wrapper  # type: ignore[return-value]


# =============================================================================
# 通用 API 调用重试策略
# =============================================================================

def api_retry(func: F) -> F:
    """外部 API 调用重试装饰器。

    适用场景：
    - Tavily 搜索 API
    - MediaCrawler 数据接口
    - 第三方数据服务

    重试策略：
    - 固定间隔：每次间隔 2 秒
    - 最多重试 3 次
    - 触发条件：连接错误、超时、HTTP 5xx 错误

    Example:
        >>> @api_retry
        ... def fetch_data(url: str) -> dict:
        ...     response = requests.get(url, timeout=30)
        ...     response.raise_for_status()
        ...     return response.json()
    """
    import requests

    @retry(
        # 固定间隔 2 秒
        wait=wait_fixed(2),
        # 最多重试 3 次
        stop=stop_after_attempt(3),
        # 触发条件：连接/超时/HTTP 错误
        retry=retry_if_exception_type(
            (
                requests.ConnectionError,
                requests.Timeout,
                requests.HTTPError,
            )
        ),
        reraise=True,
    )
    @wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)

    return wrapper  # type: ignore[return-value]


# =============================================================================
# 数据库操作重试策略
# =============================================================================

def db_retry(func: F) -> F:
    """数据库操作重试装饰器。

    适用场景：
    - SQLite 并发写入冲突
    - 数据库连接池耗尽
    - 锁等待超时

    重试策略：
    - 指数退避：0.1s → 0.2s → 0.4s → 0.8s（最多 4 次）
    - 总超时：10 秒
    - 触发条件：数据库锁定错误、连接错误

    Example:
        >>> @db_retry
        ... def insert_record(session: Session, record: Post) -> None:
        ...     session.add(record)
        ...     session.commit()
    """
    from sqlalchemy.exc import OperationalError

    @retry(
        # 短间隔指数退避（数据库操作应快速完成）
        wait=wait_exponential(multiplier=0.1, min=0.1, max=1),
        # 最多重试 4 次，或总超时 10 秒
        stop=stop_after_attempt(4) | stop_after_delay(10),
        # 只对数据库操作错误重试
        retry=retry_if_exception_type(
            (OperationalError, ConnectionError, TimeoutError)
        ),
        reraise=True,
    )
    @wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)

    return wrapper  # type: ignore[return-value]


__all__ = ["llm_retry", "api_retry", "db_retry"]
