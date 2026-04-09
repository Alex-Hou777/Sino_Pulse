"""Tavily API 适配器。

用于采集国际新闻背景信息，供 Report Engine 构建事件上下文时引用。
"""

from __future__ import annotations

from urllib.parse import urlparse

from sinopulse.config import settings
from sinopulse.utils.logger import logger


class TavilyAdapter:
    """Tavily API 封装，用于采集事件背景新闻。"""

    def __init__(self, api_key: str | None = None):
        self.api_key = (api_key or settings.tavily_api_key or "").strip()

    def search_background(
        self,
        event_name: str,
        search_terms: list[str],
        max_results: int = 10,
        language: str = "zh",
    ) -> list[dict]:
        """搜索事件相关的新闻报道和背景资料。"""
        query = self._build_query(event_name=event_name, search_terms=search_terms, language=language)
        if not query:
            return []

        if not self.api_key:
            logger.warning("Tavily API Key 未配置，跳过背景新闻采集")
            return []

        client = self._build_client()
        if client is None:
            return []

        try:
            response = client.search(
                query=query,
                topic="news",
                search_depth="advanced",
                max_results=max(1, int(max_results)),
                include_answer=False,
                include_raw_content=False,
            )
        except Exception as exc:
            logger.warning("Tavily 请求失败，跳过背景新闻采集: {}", exc)
            return []

        rows = response.get("results", []) if isinstance(response, dict) else []
        normalized = self._normalize_results(rows)
        logger.info("Tavily 背景搜索完成: query='{}', results={}", query, len(normalized))
        return normalized[: max(1, int(max_results))]

    def _build_client(self):
        if not self.api_key:
            return None
        try:
            from tavily import TavilyClient
        except ImportError:
            logger.warning("未安装 tavily-python，跳过背景新闻采集")
            return None
        return TavilyClient(api_key=self.api_key)

    @staticmethod
    def _build_query(event_name: str, search_terms: list[str], language: str) -> str:
        terms: list[str] = []
        if str(event_name).strip():
            terms.append(str(event_name).strip())

        seen: set[str] = {terms[0].casefold()} if terms else set()
        for term in search_terms or []:
            text = str(term).strip()
            if not text:
                continue
            key = text.casefold()
            if key in seen:
                continue
            seen.add(key)
            terms.append(text)
            if len(terms) >= 4:
                break

        if not terms:
            return ""

        if str(language).lower().startswith("zh"):
            terms.append("新闻 背景")
        elif str(language).lower().startswith("en"):
            terms.append("news background")

        return " ".join(terms)

    @staticmethod
    def _normalize_results(results: list[dict]) -> list[dict]:
        normalized: list[dict] = []
        seen_urls: set[str] = set()

        for item in results:
            if not isinstance(item, dict):
                continue

            title = str(item.get("title", "")).strip()
            url = str(item.get("url", "")).strip()
            if not title or not url:
                continue
            if url in seen_urls:
                continue
            seen_urls.add(url)

            content = str(item.get("content", "") or "").strip()
            published_date = str(
                item.get("published_date", "") or item.get("publishedDate", "") or ""
            ).strip()
            source = str(item.get("source", "")).strip() or TavilyAdapter._extract_domain(url)

            score_val = item.get("score")
            try:
                relevance_score = float(score_val) if score_val is not None else None
            except (TypeError, ValueError):
                relevance_score = None

            normalized.append(
                {
                    "title": title,
                    "url": url,
                    "content": content,
                    "published_date": published_date,
                    "source": source,
                    "relevance_score": relevance_score,
                }
            )

        return normalized

    @staticmethod
    def _extract_domain(url: str) -> str:
        try:
            parsed = urlparse(url)
        except Exception:
            return ""
        hostname = str(parsed.hostname or "").strip().lower()
        if hostname.startswith("www."):
            hostname = hostname[4:]
        return hostname
