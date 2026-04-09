"""全局配置（Pydantic Settings）。

从 .env 文件和环境变量加载，提供类型安全的配置访问。
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """系统全局配置。

    所有字段均可通过环境变量或 .env 文件覆盖，变量名与字段名一致（大写）。
    """

    # --- 数据库配置 ---
    # SQLite 数据库文件路径，支持相对路径（基于项目根目录）
    db_path: str = "data/sinopulse.db"

    # --- 硅基流动（SiliconFlow）API 配置 ---
    # API 密钥，从 https://siliconflow.cn 获取
    siliconflow_api_key: str = ""
    # API 基础地址，默认使用官方地址
    siliconflow_base_url: str = "https://api.siliconflow.cn/v1"

    # --- Tavily API 配置（事件背景新闻检索） ---
    # API 密钥，从 https://tavily.com 获取；可空（为空时自动降级跳过）
    tavily_api_key: str = ""

    # --- LLM 模型分层配置 ---
    # 重型模型：用于复杂推理任务（如事件解析、情感/立场分析），成本高但精度高
    llm_model_heavy: str = "deepseek-ai/DeepSeek-V3"
    # 报告章节写作专用重型模型：仅作用于 E7 SectionWriter，不影响其他 heavy 任务
    llm_model_report_heavy: str = "Pro/zai-org/GLM-5"
    # 中型模型：用于中等复杂度任务（如查询扩展、报告生成），平衡性能与成本
    llm_model_medium: str = "Qwen/Qwen3-14B"
    # 轻量模型：用于简单任务（如关键词提取、初步过滤），成本低、响应快
    llm_model_light: str = "Qwen/Qwen3-8B"

    # --- 日志配置 ---
    # 日志级别：DEBUG（调试）、INFO（信息）、WARNING（警告）、ERROR（错误）
    log_level: str = "INFO"

    # --- 目录配置 ---
    # 数据目录：存放数据库文件、缓存数据等
    data_dir: str = "data"
    # 报告目录：存放生成的分析报告
    reports_dir: str = "reports"

    # --- MediaCrawler 配置 ---
    # MediaCrawler 项目根目录（相对于 Sino_Pulse 根目录或绝对路径）
    mediacrawler_path: str = "external/MediaCrawler"
    # MediaCrawler 采集输出目录（JSONL 中转存储，已由 data/ 规则覆盖 .gitignore）
    mc_output_dir: str = "data/mc_output"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# 全局配置实例，项目中通过 `from sinopulse.config import settings` 导入使用
settings = Settings()
