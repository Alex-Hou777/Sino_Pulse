"""
数据采集引擎采集器子包。

包含各平台数据采集适配器：
- MediaCrawlerAdapter：封装 MediaCrawler，支持微博等平台
- BilibiliAdapter：B站适配器
- ZhihuAdapter：知乎适配器
- DouyinAdapter：抖音适配器
- XiaohongshuAdapter：小红书适配器
- KuaishouAdapter：快手适配器
- TiebaAdapter：贴吧适配器
- TavilyAdapter：封装 Tavily API，用于国际新闻背景（P1）
"""

from sinopulse.engines.data_acquisition.collectors.bilibili_adapter import BilibiliAdapter
from sinopulse.engines.data_acquisition.collectors.douyin_adapter import DouyinAdapter
from sinopulse.engines.data_acquisition.collectors.kuaishou_adapter import KuaishouAdapter
from sinopulse.engines.data_acquisition.collectors.mediacrawler_adapter import (
    CrawlError,
    CrawlResult,
    MediaCrawlerAdapter,
)
from sinopulse.engines.data_acquisition.collectors.tavily_adapter import TavilyAdapter
from sinopulse.engines.data_acquisition.collectors.tieba_adapter import TiebaAdapter
from sinopulse.engines.data_acquisition.collectors.xiaohongshu_adapter import (
    XiaohongshuAdapter,
)
from sinopulse.engines.data_acquisition.collectors.zhihu_adapter import ZhihuAdapter

__all__ = [
    "CrawlError",
    "CrawlResult",
    "MediaCrawlerAdapter",
    "BilibiliAdapter",
    "ZhihuAdapter",
    "DouyinAdapter",
    "XiaohongshuAdapter",
    "KuaishouAdapter",
    "TiebaAdapter",
    "TavilyAdapter",
]
