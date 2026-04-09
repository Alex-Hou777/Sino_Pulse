"""
政治分析引擎 Skill 子包（P2 预留）。

包含：
- PoliPromptSkill：政治文本分析增强模块接口，P2 阶段填充实现
"""

from sinopulse.engines.political_analysis.skills.label_sampler import (
    SAMPLING_CONFIG,
    build_review_sample,
    export_review_sample_csv,
    get_latest_human_review_metrics,
    import_human_review_rows,
    import_human_reviews_from_csv,
    label_options,
)
from sinopulse.engines.political_analysis.skills.poliprompt import (
    ACADEMIC_TERMINOLOGY,
    EVENT_TYPE_ENHANCEMENTS,
    IR_THEORY_HINTS,
    enhance_prompt,
)
from sinopulse.engines.political_analysis.skills.label_deriver import (
    derive_country_image,
    derive_policy_attitude,
)

__all__ = [
    "SAMPLING_CONFIG",
    "build_review_sample",
    "export_review_sample_csv",
    "import_human_review_rows",
    "import_human_reviews_from_csv",
    "get_latest_human_review_metrics",
    "label_options",
    "EVENT_TYPE_ENHANCEMENTS",
    "ACADEMIC_TERMINOLOGY",
    "IR_THEORY_HINTS",
    "enhance_prompt",
    "derive_policy_attitude",
    "derive_country_image",
]
