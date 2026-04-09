"""任务状态机（Pipeline 内部 Engine 执行状态）。

Pipeline 使用 TaskState 跟踪每个 Engine 步骤的执行状态，
与 PipelineRun 表中的 PipelineState 配合：
- PipelineState 描述整条流水线的宏观状态（写入数据库）
- TaskState 描述单个 Engine 步骤的微观状态（内存中）
"""

from enum import Enum


class TaskState(str, Enum):
    """单个 Engine 步骤的执行状态。

    状态流转：
        queued → running → completed
                    ↓
               llm_calling → completed
                    ↓
               retrying → llm_calling（成功） / degraded（降级） / failed（耗尽）
                    ↓
               partial_failed → completed（跳过失败部分）
    """

    QUEUED = "queued"
    RUNNING = "running"
    LLM_CALLING = "llm_calling"
    RETRYING = "retrying"
    DEGRADED = "degraded"
    PARTIAL_FAILED = "partial_failed"
    COMPLETED = "completed"
    FAILED = "failed"
