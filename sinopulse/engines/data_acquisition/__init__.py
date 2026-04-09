"""
Engine 2：数据采集引擎（Data Acquisition Engine）。

负责根据 EventConfig 从各平台采集数据，或从 CSV/JSON 导入，
写入数据库。全部确定性模块，无 Agent。
对外暴露 crawl()、crawl_comments()、import_csv() 和 search_background() 接口。
"""

from sinopulse.engines.data_acquisition.engine import (
    DataAcquisitionEngine,
    crawl,
    crawl_comments,
    import_csv,
    search_background,
)

__all__ = [
    "DataAcquisitionEngine",
    "crawl",
    "crawl_comments",
    "import_csv",
    "search_background",
]
