"""Engine 2 数据采集引擎测试。"""

from __future__ import annotations

import threading

from sinopulse.engines.data_acquisition.collectors.mediacrawler_adapter import CrawlResult
from sinopulse.engines.data_acquisition import engine as da_engine


class _FakeDouyinAdapter:
    """用于验证 Engine 调度逻辑的轻量桩适配器。"""

    comment_calls: list[tuple[list[str], int, bool]] = []

    def __init__(self, event_id: int, batch_id: str):
        self.event_id = event_id
        self.batch_id = batch_id

    def crawl(
        self,
        keyword: str,
        max_count: int = 100,
        search_type: str = "real_time",
        headless: bool = True,
    ) -> CrawlResult:
        return CrawlResult(
            batch_id=self.batch_id,
            event_id=self.event_id,
            platform="douyin",
            keyword=keyword,
            total_fetched=3,
            total_stored=2,
            total_skipped=1,
            total_authors=2,
            errors=[],
        )

    def crawl_comments(
        self,
        post_ids: list[str],
        max_per_post: int = 50,
        headless: bool = True,
    ) -> CrawlResult:
        self.comment_calls.append((post_ids, max_per_post, headless))
        return CrawlResult(
            batch_id=self.batch_id,
            event_id=self.event_id,
            platform="douyin",
            keyword="comments",
            total_fetched=9,
            total_stored=7,
            total_skipped=2,
            total_authors=4,
            errors=[],
        )


class _BarrierAdapter:
    """用于验证跨平台并行的同步栅栏桩。"""

    barrier: threading.Barrier | None = None
    call_log: list[tuple[str, str]] = []

    platform = "unknown"
    fetched = 1
    stored = 1

    def __init__(self, event_id: int, batch_id: str):
        self.event_id = event_id
        self.batch_id = batch_id

    def crawl(
        self,
        keyword: str,
        max_count: int = 100,
        search_type: str = "real_time",
        headless: bool = True,
    ) -> CrawlResult:
        _BarrierAdapter.call_log.append((self.platform, keyword))
        assert _BarrierAdapter.barrier is not None
        _BarrierAdapter.barrier.wait(timeout=1.5)
        return CrawlResult(
            batch_id=self.batch_id,
            event_id=self.event_id,
            platform=self.platform,
            keyword=keyword,
            total_fetched=self.fetched,
            total_stored=self.stored,
            total_skipped=0,
            total_authors=1,
            errors=[],
        )


class _ParallelWeiboAdapter(_BarrierAdapter):
    platform = "weibo"
    fetched = 5
    stored = 3


class _ParallelZhihuAdapter(_BarrierAdapter):
    platform = "zhihu"
    fetched = 7
    stored = 4


class _AlwaysFailAdapter:
    platform = "weibo"

    def __init__(self, event_id: int, batch_id: str):
        self.event_id = event_id
        self.batch_id = batch_id

    def crawl(
        self,
        keyword: str,
        max_count: int = 100,
        search_type: str = "real_time",
        headless: bool = True,
    ) -> CrawlResult:
        raise RuntimeError(f"{self.platform}:{keyword}: boom")


class _SuccessTiebaAdapter:
    platform = "tieba"

    def __init__(self, event_id: int, batch_id: str):
        self.event_id = event_id
        self.batch_id = batch_id

    def crawl(
        self,
        keyword: str,
        max_count: int = 100,
        search_type: str = "real_time",
        headless: bool = True,
    ) -> CrawlResult:
        return CrawlResult(
            batch_id=self.batch_id,
            event_id=self.event_id,
            platform=self.platform,
            keyword=keyword,
            total_fetched=4,
            total_stored=2,
            total_skipped=0,
            total_authors=1,
            errors=[],
        )


class _ParallelShortVideoAdapter:
    comment_calls: list[tuple[str, tuple[str, ...], int]] = []

    def __init__(self, event_id: int, batch_id: str):
        self.event_id = event_id
        self.batch_id = batch_id

    def crawl(
        self,
        keyword: str,
        max_count: int = 100,
        search_type: str = "real_time",
        headless: bool = True,
    ) -> CrawlResult:
        return CrawlResult(
            batch_id=self.batch_id,
            event_id=self.event_id,
            platform=self.platform,
            keyword=keyword,
            total_fetched=2,
            total_stored=1,
            total_skipped=0,
            total_authors=1,
            errors=[],
        )

    def crawl_comments(
        self,
        post_ids: list[str],
        max_per_post: int = 50,
        headless: bool = True,
    ) -> CrawlResult:
        self.comment_calls.append((self.platform, tuple(post_ids), max_per_post))
        stored = 3 if self.platform == "douyin" else 5
        return CrawlResult(
            batch_id=self.batch_id,
            event_id=self.event_id,
            platform=self.platform,
            keyword="comments",
            total_fetched=stored + 1,
            total_stored=stored,
            total_skipped=1,
            total_authors=2,
            errors=[],
        )


class _ParallelDouyinAdapter(_ParallelShortVideoAdapter):
    platform = "douyin"


class _ParallelKuaishouAdapter(_ParallelShortVideoAdapter):
    platform = "kuaishou"


def test_crawl_short_video_auto_comments(monkeypatch) -> None:
    _FakeDouyinAdapter.comment_calls = []
    status_updates: list[dict] = []
    monkeypatch.setattr(da_engine, "_PLATFORM_ADAPTERS", {"douyin": _FakeDouyinAdapter})
    monkeypatch.setattr(
        da_engine,
        "_collect_short_video_post_ids",
        lambda **kwargs: ["dy_post_1", "dy_post_2"],
    )

    result = da_engine.DataAcquisitionEngine.crawl(
        event_id=1,
        keywords=["关税"],
        platforms=["douyin"],
        auto_comment_for_short_video=True,
        status_callback=status_updates.append,
    )

    assert _FakeDouyinAdapter.comment_calls == [(["dy_post_1", "dy_post_2"], 50, True)]
    assert result["comment_tasks"] == 1
    assert result["comment_target_posts"] == 2
    assert result["comment_total_fetched"] == 9
    assert result["comment_total_stored"] == 7
    assert result["platform_summary"]["douyin"]["comment_total_stored"] == 7
    assert result["platform_status"]["stats"]["douyin"]["status"] == "completed"
    assert status_updates[-1]["current_platform"] is None
    assert status_updates[-1]["stats"]["douyin"]["total_stored"] == 2


def test_crawl_short_video_auto_comments_disabled(monkeypatch) -> None:
    _FakeDouyinAdapter.comment_calls = []
    monkeypatch.setattr(da_engine, "_PLATFORM_ADAPTERS", {"douyin": _FakeDouyinAdapter})
    monkeypatch.setattr(
        da_engine,
        "_collect_short_video_post_ids",
        lambda **kwargs: ["dy_post_1"],
    )

    result = da_engine.DataAcquisitionEngine.crawl(
        event_id=1,
        keywords=["关税"],
        platforms=["douyin"],
        auto_comment_for_short_video=False,
    )

    assert _FakeDouyinAdapter.comment_calls == []
    assert result["comment_tasks"] == 0
    assert result["comment_target_posts"] == 0
    assert result["comment_total_fetched"] == 0
    assert result["comment_total_stored"] == 0


def test_crawl_parallel_platform_aggregation(monkeypatch) -> None:
    _BarrierAdapter.barrier = threading.Barrier(2)
    _BarrierAdapter.call_log = []
    monkeypatch.setattr(
        da_engine,
        "_PLATFORM_ADAPTERS",
        {
            "weibo": _ParallelWeiboAdapter,
            "zhihu": _ParallelZhihuAdapter,
        },
    )

    result = da_engine.DataAcquisitionEngine.crawl(
        event_id=1,
        keywords=["关税"],
        platforms=["weibo", "zhihu"],
        parallel=True,
        max_platform_workers=2,
        auto_comment_for_short_video=False,
    )

    assert sorted(_BarrierAdapter.call_log) == [("weibo", "关税"), ("zhihu", "关税")]
    assert result["parallel"] is True
    assert result["max_platform_workers"] == 2
    assert result["total_platforms"] == 2
    assert result["total_fetched"] == 12
    assert result["total_stored"] == 7
    assert result["succeeded_keywords"] == 2
    assert result["platform_summary"]["weibo"]["status"] == "completed"
    assert result["platform_summary"]["zhihu"]["status"] == "completed"
    assert result["platform_status"]["completed_platforms"] == ["weibo", "zhihu"]


def test_crawl_parallel_platform_partial_failure(monkeypatch) -> None:
    monkeypatch.setattr(
        da_engine,
        "_PLATFORM_ADAPTERS",
        {
            "weibo": _AlwaysFailAdapter,
            "tieba": _SuccessTiebaAdapter,
        },
    )

    result = da_engine.DataAcquisitionEngine.crawl(
        event_id=1,
        keywords=["关税", "芯片"],
        platforms=["weibo", "tieba"],
        parallel=True,
        max_platform_workers=2,
        auto_comment_for_short_video=False,
    )

    assert result["total_platforms"] == 2
    assert result["succeeded_keywords"] == 2
    assert result["failed_keywords"] == 2
    assert result["total_stored"] == 4
    assert len(result["errors"]) == 2
    assert result["platform_summary"]["weibo"]["status"] == "failed"
    assert result["platform_summary"]["tieba"]["status"] == "completed"
    assert result["platform_status"]["failed_platforms"] == ["weibo"]
    assert result["platform_status"]["completed_platforms"] == ["tieba"]


def test_crawl_parallel_short_video_comment_stats(monkeypatch) -> None:
    _ParallelShortVideoAdapter.comment_calls = []
    monkeypatch.setattr(
        da_engine,
        "_PLATFORM_ADAPTERS",
        {
            "douyin": _ParallelDouyinAdapter,
            "kuaishou": _ParallelKuaishouAdapter,
        },
    )
    monkeypatch.setattr(
        da_engine,
        "_collect_short_video_post_ids",
        lambda **kwargs: [f"{kwargs['platform']}_post_1"],
    )

    result = da_engine.DataAcquisitionEngine.crawl(
        event_id=1,
        keywords=["关税"],
        platforms=["douyin", "kuaishou"],
        parallel=True,
        max_platform_workers=2,
        auto_comment_for_short_video=True,
        comment_max_per_post=20,
    )

    assert sorted(_ParallelShortVideoAdapter.comment_calls) == [
        ("douyin", ("douyin_post_1",), 20),
        ("kuaishou", ("kuaishou_post_1",), 20),
    ]
    assert result["comment_tasks"] == 2
    assert result["comment_target_posts"] == 2
    assert result["comment_total_stored"] == 8
    assert result["platform_summary"]["douyin"]["comment_total_stored"] == 3
    assert result["platform_summary"]["kuaishou"]["comment_total_stored"] == 5
    assert result["platform_status"]["completed_platforms"] == ["douyin", "kuaishou"]


def test_search_background_delegates_to_tavily_adapter(monkeypatch) -> None:
    expected = [
        {
            "title": "测试标题",
            "url": "https://example.com/background",
            "content": "测试内容",
            "published_date": "2026-04-08",
            "source": "Example",
            "relevance_score": 0.9,
        }
    ]
    captured: dict[str, object] = {}

    class _FakeTavilyAdapter:
        def search_background(
            self,
            event_name: str,
            search_terms: list[str],
            max_results: int = 8,
            language: str = "zh",
        ) -> list[dict]:
            captured["event_name"] = event_name
            captured["search_terms"] = search_terms
            captured["max_results"] = max_results
            captured["language"] = language
            return expected

    monkeypatch.setattr(da_engine, "TavilyAdapter", _FakeTavilyAdapter)

    rows = da_engine.DataAcquisitionEngine.search_background(
        event_id=1,
        event_name="中美关系",
        search_terms=["美国", "中国"],
        max_results=3,
        language="zh",
    )

    assert rows == expected
    assert captured == {
        "event_name": "中美关系",
        "search_terms": ["美国", "中国"],
        "max_results": 3,
        "language": "zh",
    }


def test_search_background_function_wrapper_delegates_to_engine(monkeypatch) -> None:
    expected = [{"title": "背景新闻", "url": "https://example.com"}]
    captured: dict[str, object] = {}

    def _fake_search_background(
        event_id: int,
        event_name: str,
        search_terms: list[str],
        max_results: int = 8,
        language: str = "zh",
    ) -> list[dict]:
        captured["event_id"] = event_id
        captured["event_name"] = event_name
        captured["search_terms"] = search_terms
        captured["max_results"] = max_results
        captured["language"] = language
        return expected

    monkeypatch.setattr(
        da_engine.DataAcquisitionEngine,
        "search_background",
        staticmethod(_fake_search_background),
    )

    rows = da_engine.search_background(
        event_id=2,
        event_name="关税战",
        search_terms=["关税", "贸易"],
        max_results=5,
        language="en",
    )

    assert rows == expected
    assert captured == {
        "event_id": 2,
        "event_name": "关税战",
        "search_terms": ["关税", "贸易"],
        "max_results": 5,
        "language": "en",
    }
