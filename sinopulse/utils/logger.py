"""日志配置模块（基于 Loguru）。

提供统一的日志记录能力，支持控制台输出和文件存储（按天轮转）。
"""

import sys
from pathlib import Path

from loguru import logger

from sinopulse.config import settings


def setup_logger(
    log_level: str | None = None,
    log_dir: str | Path = "logs",
    log_filename: str = "sinopulse_{time:YYYY-MM-DD}.log",
    rotation: str = "00:00",
    retention: str = "30 days",
) -> None:
    """配置 Loguru 日志记录器。

    功能特性：
    - 控制台输出：彩色格式化，便于开发调试
    - 文件输出：按天轮转，保留 30 天历史
    - 统一格式：时间、日志级别、模块、消息

    Args:
        log_level: 日志级别，默认从 settings.LOG_LEVEL 读取
        log_dir: 日志文件存放目录，默认 logs/
        log_filename: 日志文件名模板，支持时间格式化
        rotation: 轮转时间，默认每天 00:00
        retention: 保留期限，默认 30 天
    """
    # 确定日志级别
    level = (log_level or settings.log_level).upper()

    # 确保日志目录存在
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    # 移除默认的 stderr 处理器（避免重复）
    logger.remove()

    # 添加控制台输出处理器（彩色）
    logger.add(
        sys.stderr,
        level=level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
        "<level>{message}</level>",
        colorize=True,
        enqueue=True,
    )

    # 添加文件输出处理器（按天轮转）
    logger.add(
        log_path / log_filename,
        level=level,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        rotation=rotation,
        retention=retention,
        encoding="utf-8",
        enqueue=True,
        backtrace=True,
        diagnose=True,
    )

    logger.info(f"日志配置完成：级别={level}，目录={log_path.absolute()}")


# 初始化日志（首次导入时自动执行）
setup_logger()


# 导出 logger 实例供其他模块使用
__all__ = ["logger", "setup_logger"]
