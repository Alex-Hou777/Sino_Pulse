"""LLM 用量追踪。

每次 LLM 调用后先写入内存队列，避免高并发场景下频繁争抢数据库写锁。
在流水线结束时统一批量刷写到 LLMUsageLog 表。
"""

from collections import deque
import threading

from sinopulse.models.database import get_session
from sinopulse.models.llm_usage import LLMUsageLog
from sinopulse.utils.logger import logger


# 使用模块级队列缓存用量记录，减少每次调用的数据库 I/O。
_usage_queue: deque[dict[str, str | int | float | None]] = deque()
_lock = threading.Lock()


def record_usage(
    engine_name: str,
    agent_name: str | None,
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    cost_usd: float | None = None,
    run_mode: str | None = None,
) -> None:
    """将一条 LLM 用量记录追加到内存队列。"""
    with _lock:
        _usage_queue.append({
            "engine_name": engine_name,
            "agent_name": agent_name,
            "model_name": model_name,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost_usd": cost_usd,
            "run_mode": run_mode,
        })

    logger.debug("LLM 用量已记录: model={}, tokens={}", model_name, total_tokens)


def flush_usage_queue() -> int:
    """批量刷写内存中的 LLM 用量记录，返回成功写入的条数。"""
    with _lock:
        queued_items = list(_usage_queue)
        _usage_queue.clear()

    if not queued_items:
        return 0

    try:
        with get_session() as session:
            session.add_all([
                LLMUsageLog(
                    engine_name=item["engine_name"],
                    agent_name=item["agent_name"],
                    model_name=item["model_name"],
                    prompt_tokens=item["prompt_tokens"],
                    completion_tokens=item["completion_tokens"],
                    total_tokens=item["total_tokens"],
                    cost_usd=item["cost_usd"],
                    run_mode=item["run_mode"],
                )
                for item in queued_items
            ])
    except Exception as exc:
        logger.error("LLM 用量队列刷写失败: {}", exc)
        return 0

    return len(queued_items)
