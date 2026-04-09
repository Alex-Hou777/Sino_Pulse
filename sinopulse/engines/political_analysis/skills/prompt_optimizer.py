"""PoliPrompt Stage 1 — Map-Reduce Prompt 优化器。

从人工标注样例（AnalysisResult.model_name="human"）中自动归纳标注规则，
生成优化后的 Task Description，用于增强 Sentiment/Stance Agent 的 prompt。

流程：
1. 查询人工标注 → 关联原文 → 构建样例列表
2. Map：分组（每组 10 条），LLM 逐组归纳 3-5 条规则
3. Reduce：LLM 合并所有组规则，生成 200-400 字 Task Description
4. 返回优化结果（不写文件，由调用方决定使用方式）
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select

from sinopulse.engines.political_analysis.prompts.templates import PROMPT_VERSION
from sinopulse.llm.client import LLMClient
from sinopulse.models.analysis_result import AnalysisResult
from sinopulse.models.database import get_session
from sinopulse.models.post import Post
from sinopulse.utils.logger import logger

# Map 阶段每组样例数
_GROUP_SIZE = 10

# 合法 task_type
_VALID_TASK_TYPES = {"sentiment", "stance"}


@dataclass(slots=True)
class OptimizeResult:
    """Prompt 优化结果。"""

    task_type: str
    optimized_description: str
    num_exemplars: int
    num_groups: int
    map_rules: list[str]
    prompt_version: str


def optimize_prompts(
    event_id: int,
    task_type: str,
    run_mode: str = "standard",
) -> OptimizeResult:
    """从人工标注样例中归纳规则并生成优化 Task Description。

    Args:
        event_id: 事件 ID。
        task_type: "sentiment" 或 "stance"。
        run_mode: 运行模式（影响日志，不影响模型选择——Map 固定 medium，Reduce 固定 heavy）。

    Returns:
        OptimizeResult，包含优化后的 description 和审计信息。

    Raises:
        ValueError: task_type 非法或无人工标注数据。
    """
    if task_type not in _VALID_TASK_TYPES:
        raise ValueError(f"task_type 必须是 {_VALID_TASK_TYPES} 之一，实际: {task_type}")

    logger.info(
        "prompt_optimizer 开始: event_id={}, task_type={}",
        event_id, task_type,
    )

    # --- 1. 查询人工标注样例 ---
    exemplars = _load_human_annotations(event_id, task_type)
    if not exemplars:
        raise ValueError(
            f"event_id={event_id} 下无 task_type={task_type} 的人工标注数据"
        )

    logger.info("加载人工标注样例: {} 条", len(exemplars))

    # --- 2. Map 阶段 ---
    llm = LLMClient(engine_name="political_analysis", agent_name="prompt_optimizer", run_mode=run_mode)
    groups = [exemplars[i:i + _GROUP_SIZE] for i in range(0, len(exemplars), _GROUP_SIZE)]
    all_rules: list[str] = []

    for group_idx, group in enumerate(groups):
        logger.info("Map 阶段: group {}/{}, size={}", group_idx + 1, len(groups), len(group))
        group_rules = _map_extract_rules(llm, group, task_type)
        all_rules.extend(group_rules)
        logger.debug("Group {} 归纳 {} 条规则", group_idx + 1, len(group_rules))

    logger.info("Map 阶段完成: 共 {} 条规则", len(all_rules))

    # --- 3. Reduce 阶段 ---
    description, key_rules = _reduce_merge_rules(llm, all_rules, task_type, len(groups))

    # --- 4. 版本号递增 ---
    new_version = _increment_version(PROMPT_VERSION)

    result = OptimizeResult(
        task_type=task_type,
        optimized_description=description,
        num_exemplars=len(exemplars),
        num_groups=len(groups),
        map_rules=all_rules,
        prompt_version=new_version,
    )

    logger.info(
        "prompt_optimizer 完成: task_type={}, exemplars={}, groups={}, rules={}, version={}",
        task_type, len(exemplars), len(groups), len(all_rules), new_version,
    )

    return result


# ----------------------------------------------------------------------
# 数据加载
# ----------------------------------------------------------------------

def _load_human_annotations(event_id: int, task_type: str) -> list[dict[str, Any]]:
    """查询人工标注（model_name='human'）并关联 Post 原文。"""

    with get_session() as session:
        stmt = (
            select(AnalysisResult, Post.content, Post.clean_content)
            .join(Post, Post.id == AnalysisResult.record_id)
            .where(
                Post.event_id == event_id,
                AnalysisResult.record_type == "post",
                AnalysisResult.label_type == task_type,
                AnalysisResult.model_name == "human",
            )
            .order_by(AnalysisResult.record_id.asc())
        )
        rows = session.execute(stmt).all()
        # 在 session 内提取所有字段，避免 session 关闭后 DetachedInstanceError
        raw_items = [
            {
                "record_id": ar.record_id,
                "label_value": ar.label_value,
                "target": ar.target,
                "content": content,
                "clean_content": clean_content,
            }
            for ar, content, clean_content in rows
        ]

    exemplars: list[dict[str, Any]] = []
    for item in raw_items:
        text = (item["clean_content"] or item["content"] or "").strip()
        if not text:
            continue

        exemplar: dict[str, Any] = {
            "id": item["record_id"],
            "text": text,
            "label": item["label_value"],
        }
        if task_type == "stance" and item["target"]:
            exemplar["target"] = item["target"]

        exemplars.append(exemplar)

    return exemplars


# ----------------------------------------------------------------------
# Map 阶段
# ----------------------------------------------------------------------

_MAP_SYSTEM_PROMPT = """你是一名文本分析方法论专家。
以下是一组经过人工标注的中文社交媒体文本及其 {task_type} 标签。
请归纳这组样例体现的 3-5 条标注规则。

规则要求：
1. 具体可执行（不要"根据语境判断"这种空话）
2. 包含正例和反例说明
3. 特别关注中文网络表达的特殊模式（讽刺、反语、谐音、阴阳怪气）
4. 每条规则 30-60 字

以 JSON 格式输出，不要添加额外文字：
{{"rules": ["规则1", "规则2", ...]}}"""

_MAP_USER_TEMPLATE = """标注样例（共 {n} 条）：

{group_json}"""


def _map_extract_rules(
    llm: LLMClient,
    group: list[dict[str, Any]],
    task_type: str,
) -> list[str]:
    """Map 阶段：对一组标注样例提取规则。"""

    system_prompt = _MAP_SYSTEM_PROMPT.format(task_type=task_type)
    user_prompt = _MAP_USER_TEMPLATE.format(
        n=len(group),
        group_json=json.dumps(group, ensure_ascii=False, indent=2),
    )

    parsed, _ = llm.invoke_json(
        model_tier="medium",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.3,
    )

    rules = parsed.get("rules", [])
    if not isinstance(rules, list):
        logger.warning("Map 阶段返回 rules 非 list: %s", type(rules))
        return []

    # 过滤空字符串
    return [str(r).strip() for r in rules if str(r).strip()]


# ----------------------------------------------------------------------
# Reduce 阶段
# ----------------------------------------------------------------------

_REDUCE_SYSTEM_PROMPT = """你是一名 AI 标注系统的 prompt 工程专家。
以下是从 {num_groups} 组人工标注样例中归纳出的标注规则。
请将这些规则合并去重，生成一份 200-400 字的 Task Description。

Task Description 要求：
1. 以第二人称指导 AI 标注员（"你需要..."）
2. 包含清晰的标签定义和边界案例
3. 强调中文社交媒体特有的表达模式（讽刺、反讽、谐音梗、阴阳怪气）
4. 不要包含具体的样例文本（样例将另行注入 prompt）
5. 结构清晰，分点列出关键规则

以 JSON 格式输出，不要添加额外文字：
{{"task_description": "完整的 Task Description 文本", "key_rules": ["核心规则1", "核心规则2", ...]}}"""

_REDUCE_USER_TEMPLATE = """各组归纳的规则（共 {total_rules} 条，来自 {num_groups} 组）：

{all_rules_json}"""


def _reduce_merge_rules(
    llm: LLMClient,
    all_rules: list[str],
    task_type: str,
    num_groups: int,
) -> tuple[str, list[str]]:
    """Reduce 阶段：合并所有组规则，生成 Task Description。

    Returns:
        (task_description, key_rules) 元组。
    """

    system_prompt = _REDUCE_SYSTEM_PROMPT.format(num_groups=num_groups)
    user_prompt = _REDUCE_USER_TEMPLATE.format(
        total_rules=len(all_rules),
        num_groups=num_groups,
        all_rules_json=json.dumps(all_rules, ensure_ascii=False, indent=2),
    )

    parsed, _ = llm.invoke_json(
        model_tier="heavy",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.3,
    )

    description = str(parsed.get("task_description", "")).strip()
    if not description:
        logger.error("Reduce 阶段返回空 task_description")
        raise ValueError("Reduce 阶段 LLM 未返回有效 task_description")

    key_rules = parsed.get("key_rules", [])
    if not isinstance(key_rules, list):
        key_rules = []
    key_rules = [str(r).strip() for r in key_rules if str(r).strip()]

    return description, key_rules


# ----------------------------------------------------------------------
# 版本号管理
# ----------------------------------------------------------------------

def _increment_version(current: str) -> str:
    """递增次版本号：v0.1.0 → v0.2.0。

    格式：v{major}.{minor}.{patch}，只递增 minor。
    """
    match = re.match(r"v(\d+)\.(\d+)\.(\d+)", current)
    if not match:
        logger.warning("无法解析版本号 '%s'，默认返回 v0.2.0", current)
        return "v0.2.0"

    major, minor, patch = int(match.group(1)), int(match.group(2)), int(match.group(3))
    return f"v{major}.{minor + 1}.{patch}"
