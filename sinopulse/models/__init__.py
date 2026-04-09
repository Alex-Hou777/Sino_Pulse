"""数据模型层。

定义系统所有 SQLAlchemy ORM 模型，对应数据库中的每张表。
包含 Event、Post、Comment、Author、AnalysisResult 等核心实体，
以及 CrawlLog、CleanLog、LLMUsageLog 等日志类实体。

导入顺序遵循依赖关系：Base → 无 FK 的表 → 有 FK 的表。
"""

from sinopulse.models.event import Event, Keyword
from sinopulse.models.event_group import EventGroup
from sinopulse.models.author import Author
from sinopulse.models.post import Post
from sinopulse.models.comment import Comment
from sinopulse.models.analysis_batch import AnalysisBatch
from sinopulse.models.analysis_result import AnalysisResult
from sinopulse.models.clean_log import CleanLog
from sinopulse.models.process_batch import ProcessBatchSummary
from sinopulse.models.crawl_log import CrawlLog
from sinopulse.models.evidence import EvidenceLink
from sinopulse.models.background_source import BackgroundSource
from sinopulse.models.pipeline_run import PipelineRun, PipelineState
from sinopulse.models.llm_usage import LLMUsageLog
from sinopulse.models.prompt_version import PromptVersion

__all__ = [
    # 事件与关键词
    "Event",
    "EventGroup",
    "Keyword",
    # 内容数据
    "Author",
    "Post",
    "Comment",
    # 分析结果
    "AnalysisBatch",
    "AnalysisResult",
    # 日志
    "CleanLog",
    "ProcessBatchSummary",
    "CrawlLog",
    # 审计与运行
    "EvidenceLink",
    "BackgroundSource",
    "PipelineRun",
    "PipelineState",
    "LLMUsageLog",
    "PromptVersion",
]
