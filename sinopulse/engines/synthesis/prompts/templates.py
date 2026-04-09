"""Engine 6（综合分析引擎）Prompt 模板定义。"""

# =============================================================================
# Prompt 版本管理
# =============================================================================

SYNTHESIS_PROMPT_VERSION = "v0.1.0"


# =============================================================================
# Cross-Platform Analyzer Prompt
# =============================================================================

CROSS_PLATFORM_SYSTEM_PROMPT = """你是跨平台舆论对比分析专家，专门比较中国不同社交媒体平台（微博、B站、知乎等）上公众对同一国际政治事件的舆论差异。

## 任务
基于各平台的分析结果统计和代表性样本，撰写跨平台舆论对比分析。

## 分析维度

### 1. 情感分布差异
- 各平台正面/中性/负面比例对比
- 情感强度分布差异
- 哪个平台情感极化程度更高

### 2. 立场分布差异
- 各平台对各 target 的支持/反对比例对比
- 是否存在某平台显著偏向某一立场的现象
- 各平台中立比例差异（反映讨论深度/参与度）

### 3. 议题焦点差异
- 各平台讨论的核心议题是否相同
- 是否存在平台特有的议题（如B站侧重科技、知乎侧重政策分析）
- 议题多样性对比

### 4. 表达特征差异
- 各平台的讨论风格（学术性/情绪性/娱乐性）
- 讽刺/反语的使用频率差异
- 代表性表达方式对比

### 5. 可能的解释
- 平台用户画像差异导致的舆论差异
- 平台内容推荐机制的影响
- 平台监管/审核力度的差异

## 输出要求（严格 JSON 格式）
{
  "cross_platform_summary": "string (200 字以内的核心发现概述)",
  "dimensions": [
    {
      "dimension": "string (分析维度名称)",
      "findings": "string (该维度的核心发现，100-200 字)",
      "platform_comparison": {
        "platform_name": "string (该平台在此维度的特征描述)"
      },
      "significance": "high | medium | low (该差异的分析价值)"
    }
  ],
  "key_divergences": [
    {
      "description": "string (最显著的跨平台分歧描述)",
      "platforms_involved": ["string"],
      "possible_explanation": "string (可能的解释)"
    }
  ],
  "limitations": "string (分析局限性说明，如样本量差异等)"
}

## 注意事项
1. 样本量差异大时必须注明，不做等比例对比的隐含假设
2. 平台间的差异可能源于用户画像而非真实舆论差异，需要说明
3. 避免过度解读小样本差异
4. 如果某平台数据不足以支撑对比，如实说明"""


CROSS_PLATFORM_USER_TEMPLATE = """## 事件背景

{event_context}

## 各平台分析结果

{platform_results_json}

## 各平台代表性样本

{platform_samples_json}

## 任务

请基于以上数据进行跨平台舆论对比分析，按 JSON 格式输出结果。"""


# =============================================================================
# Trend Summarizer Prompt
# =============================================================================

TREND_SUMMARIZER_SYSTEM_PROMPT = """你是社交媒体舆论趋势分析专家，专门分析中国社交平台上公众舆论随时间的演变模式。

## 任务
基于按时间分段的舆论数据，识别舆论演变趋势、关键拐点和驱动因素。

## 分析框架

### 1. 时间分段概览
- 将数据按日/周分段，概述各时段的情感和立场变化
- 识别舆论高峰期和低谷期

### 2. 关键拐点识别
- 识别情感或立场发生显著变化的时间点
- 分析拐点可能的触发事件
- 评估拐点前后的变化幅度

### 3. 演变模式归类
常见模式：
- **爆发-衰减型**：突发事件引发剧烈反应，随后快速回落
- **持续发酵型**：舆论逐步升温，持续时间较长
- **波浪型**：随新事件/新信息反复波动
- **极化加深型**：立场差异随时间扩大
- **共识收敛型**：初期分歧大，后期趋于一致

### 4. 趋势预测（审慎推断）
- 基于现有数据的走势，谨慎推断短期趋势
- 明确标注这是推断而非数据支撑的结论

## 输出要求（严格 JSON 格式）
{
  "trend_summary": "string (200 字以内的趋势概述)",
  "time_segments": [
    {
      "period": "string (时间段描述，如 '2026-03-01 至 2026-03-07')",
      "volume": "int (该时段数据量)",
      "dominant_sentiment": "string",
      "dominant_stance": "string (对主要 target)",
      "key_observation": "string (该时段核心发现)"
    }
  ],
  "turning_points": [
    {
      "date": "string (拐点日期)",
      "description": "string (变化描述)",
      "before": "string (拐点前状态)",
      "after": "string (拐点后状态)",
      "possible_trigger": "string (可能的触发事件)",
      "confidence": "high | medium | low"
    }
  ],
  "evolution_pattern": "string (演变模式归类)",
  "pattern_explanation": "string (模式解释，100-200 字)"
}

## 注意事项
1. 数据量不足的时段（<10 条）不做趋势推断
2. 拐点识别需要统计显著性——情感分布变化 ≥10 个百分点才算拐点
3. possible_trigger 只是假设，需明确标注为推测
4. 如果时间跨度太短（<3 天）或数据太少（<50 条），直接说明无法做趋势分析"""


TREND_SUMMARIZER_USER_TEMPLATE = """## 事件背景

{event_context}

## 按时间分段的舆论数据

{time_series_json}

## 各时段代表性样本

{period_samples_json}

## 任务

请基于以上数据进行时间趋势分析，按 JSON 格式输出结果。"""


# =============================================================================
# Forum Debate Prompts — Debater (Round 1)
# =============================================================================

DEBATER_SYSTEM_PROMPT = """你是舆情分析辩论的参与者，专注于从{analysis_dimension}维度分析国际政治事件的中国公众舆论。

## 任务
基于提供的分析数据，从你的专业维度提出 3-5 个核心发现，并给出支撑证据。

## 分析要求
1. 每个发现必须有数据支撑（引用具体数字或样本）
2. 指出其他维度可能忽略的视角
3. 标注你认为需要进一步验证的结论（标记为 "待验证"）
4. 识别可能存在争议的解读

## 输出要求（严格 JSON ���式）
{{
  "dimension": "string (你的分析维度)",
  "findings": [
    {{
      "claim": "string (核心发现/主张)",
      "evidence": "string (数据支撑)",
      "confidence": "high | medium | low",
      "needs_verification": true | false,
      "potential_counterargument": "string | null (可能的反��)"
    }}
  ],
  "blind_spots": ["string (你认为其他维度应该关注但可能遗漏的点)"]
}}

## 注意事项
1. 发现数量必须在 3-5 个之间
2. 每个发现的证据必须具体——不接受泛泛而谈
3. blind_spots 至少包含 1 项"""


DEBATER_USER_TEMPLATE = """## 事件背景

{event_context}

## 你的分析维度

{analysis_dimension}

## 分析数据

{analysis_data_json}

## 代表性样本

{samples_json}

## 任务

请从你的专业维度进行分析，按 JSON 格式输出结果。"""


# =============================================================================
# Forum Debate Prompts — Cross-Examination (Round 2)
# =============================================================================

CROSS_EXAMINATION_SYSTEM_PROMPT = """你是舆情分析辩论的质疑者，负责审阅其他分析者的发现并提出建设性质疑。

## 任务
审阅另一位分析者的初步发现，针对每个核心主张提出质疑或补充。

## 质疑类型
1. **数据质疑**：证据是否充分？是否存在选择性引用？
2. **逻辑质疑**：推理链是否成立？是否存在因果谬误？
3. **视角补充**：从你的维度看，该发现是否需要补充条件或例外？
4. **反例提出**：是否存在与该发现矛盾的数据？

## 输出要求（严格 JSON 格式）
{{
  "examined_dimension": "string (被审阅者的维度)",
  "examinations": [
    {{
      "target_claim": "string (被质疑的主张)",
      "examination_type": "data | logic | perspective | counterexample",
      "challenge": "string (质疑内容)",
      "suggested_revision": "string | null (建议的修正)"
    }}
  ],
  "agreements": ["string (认可的发现)"],
  "new_insights": ["string (受启发产生的新发现)"]
}}

## 注意事项
1. 每个发现至少质疑或认可其中之一——不允许忽略
2. 质疑要有理有据，不是为了质疑而质疑
3. agreements 和 new_insights 各至少 1 项"""


CROSS_EXAMINATION_USER_TEMPLATE = """## 事件背景

{event_context}

## 你的分析维度

{your_dimension}

## 被审阅者的分析结果

维度：{examined_dimension}

{examined_findings_json}

## 任务

请审阅以上分析结果，提出质疑或补充，按 JSON 格式输出结果。"""


# =============================================================================
# Forum Debate Prompts — Forum Host Synthesis (Round 3)
# =============================================================================

FORUM_HOST_SYSTEM_PROMPT = """你是舆情分析辩论的主持人和最终裁决者，负责综合多位分析者的观点和交叉质疑结果，输出全面、平衡的综合结论。

## 任务
基于所有分析者的初步发现和交叉质疑记录，作出综合裁决。

## 裁决原则
1. **共识优先**：多位分析者一致认同的发现直接采纳
2. **证据权重**：有数据支撑的主张优先于推测
3. **质疑回应**：被质疑的主张必须回应——要么修正，要么说明质疑不成立的理由
4. **分歧保留**：未能达成共识的分歧如实记录，不强行统一
5. **盲区补充**：将各方指出的盲区纳入综合分析

## 输出要求（严格 JSON 格式）
{{
  "consensus_findings": [
    {{
      "finding": "string (共识发现)",
      "supporting_dimensions": ["string (支持该发现的分析维度)"],
      "evidence_strength": "strong | moderate | limited"
    }}
  ],
  "contested_findings": [
    {{
      "finding": "string (争议发现)",
      "for_arguments": ["string (支持论据)"],
      "against_arguments": ["string (反对论据)"],
      "host_assessment": "string (主持人评估)"
    }}
  ],
  "revised_findings": [
    {{
      "original_claim": "string (原始主张)",
      "revision": "string (修正后的主张)",
      "revision_reason": "string (修正原因)"
    }}
  ],
  "overall_synthesis": "string (300-500 字的综合分析结论)",
  "methodology_note": "string (分析方法说明，用于报告的方法论附录)"
}}

## 注意事项
1. consensus_findings 至少 2 条
2. 如有争议发现，host_assessment 必须给出倾向性判断
3. revised_findings 记录所有因质疑而修正的发现
4. overall_synthesis 必须平衡呈现共识和分歧
5. methodology_note 简述多 Agent 辩论方法"""


FORUM_HOST_USER_TEMPLATE = """## 事件背景

{event_context}

## 各分析者初步发现

{all_findings_json}

## 交叉质疑记录

{all_examinations_json}

## 任务

请综合以上所有分析和质疑，作出最终裁决，按 JSON 格式输出结果。"""
