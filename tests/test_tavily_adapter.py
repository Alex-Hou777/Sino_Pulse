"""TavilyAdapter 单元测试。"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from sinopulse.engines.data_acquisition.collectors.tavily_adapter import TavilyAdapter


def test_search_background_normalizes_results() -> None:
    """成功调用时应返回规范化字段并去重 URL。"""
    adapter = TavilyAdapter(api_key="test-key")

    mock_client = MagicMock()
    mock_client.search.return_value = {
        "results": [
            {
                "title": "路透：中美贸易谈判出现进展",
                "url": "https://www.reuters.com/world/us-china-trade/",
                "content": "报道提到双方就部分关税议题重启沟通。",
                "published_date": "2026-04-01",
                "source": "Reuters",
                "score": 0.91,
            },
            {
                "title": "重复 URL 将被去重",
                "url": "https://www.reuters.com/world/us-china-trade/",
                "content": "重复条目",
                "published_date": "2026-04-01",
                "source": "Reuters",
            },
            {
                "title": "金融时报：供应链调整持续",
                "url": "https://www.ft.com/content/example-1",
                "content": "企业继续调整全球供应链布局。",
                "publishedDate": "2026-03-31",
            },
        ]
    }

    with patch.object(adapter, "_build_client", return_value=mock_client):
        rows = adapter.search_background(
            event_name="中美贸易战",
            search_terms=["美国对华关税政策", "中美贸易谈判进程"],
            max_results=10,
            language="zh",
        )

    assert len(rows) == 2
    assert rows[0]["title"] == "路透：中美贸易谈判出现进展"
    assert rows[0]["source"] == "Reuters"
    assert rows[0]["published_date"] == "2026-04-01"
    assert isinstance(rows[0]["relevance_score"], float)

    # source 缺失时应回退为域名
    assert rows[1]["source"] == "ft.com"
    assert rows[1]["published_date"] == "2026-03-31"

    kwargs = mock_client.search.call_args.kwargs
    assert kwargs["topic"] == "news"
    assert kwargs["max_results"] == 10
    assert "中美贸易战" in kwargs["query"]


def test_search_background_without_api_key_returns_empty() -> None:
    """未配置 API key 时应直接返回空列表，不抛异常。"""
    adapter = TavilyAdapter(api_key="")
    rows = adapter.search_background(
        event_name="中美贸易战",
        search_terms=["关税政策"],
        max_results=5,
    )
    assert rows == []


def test_search_background_client_error_returns_empty() -> None:
    """API 调用异常时应 graceful 降级为 []。"""
    adapter = TavilyAdapter(api_key="test-key")
    mock_client = MagicMock()
    mock_client.search.side_effect = RuntimeError("network down")

    with patch.object(adapter, "_build_client", return_value=mock_client):
        rows = adapter.search_background(
            event_name="中美贸易战",
            search_terms=["贸易谈判"],
            max_results=5,
        )

    assert rows == []

