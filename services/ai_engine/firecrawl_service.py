"""Dedicated Firecrawl v2 Service for web search, scraping, caching, and ranking."""
import asyncio
import logging
import time
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx

from services.shared.config import get_settings

logger = logging.getLogger("voicemate.firecrawl")


class FirecrawlService:
    """Rate-limit-aware, caching Firecrawl v2 client."""

    BASE_URL = "https://api.firecrawl.dev/v2"

    def __init__(self, cache_ttl_seconds: int = 300) -> None:
        self._cache_ttl = cache_ttl_seconds
        self._search_cache: Dict[str, Tuple[float, List[Dict]]] = {}
        self._scrape_cache: Dict[str, Tuple[float, Dict]] = {}

    @property
    def is_configured(self) -> bool:
        return bool((get_settings().FIRECRAWL_API_KEY or "").strip())

    def _headers(self) -> Dict[str, str]:
        api_key = (get_settings().FIRECRAWL_API_KEY or "").strip()
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    def _get_cached_search(self, key: str) -> Optional[List[Dict]]:
        entry = self._search_cache.get(key)
        if entry and (time.time() - entry[0]) < self._cache_ttl:
            return [dict(item) for item in entry[1]]
        return None

    def _get_cached_scrape(self, url: str) -> Optional[Dict]:
        entry = self._scrape_cache.get(url)
        if entry and (time.time() - entry[0]) < self._cache_ttl:
            return dict(entry[1])
        return None

    async def _post_with_retry(
        self,
        endpoint: str,
        payload: Dict,
        timeout: float = 15.0,
        max_retries: int = 2,
    ) -> Tuple[Optional[int], Optional[Dict], Optional[str]]:
        url = f"{self.BASE_URL}{endpoint}"
        last_error: Optional[str] = None
        for attempt in range(max_retries + 1):
            try:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    resp = await client.post(url, headers=self._headers(), json=payload)
                if resp.status_code == 200:
                    return 200, resp.json(), None
                if resp.status_code == 429:
                    last_error = "Firecrawl rate limit exceeded (HTTP 429)."
                    logger.warning("Firecrawl rate limited on attempt %d", attempt + 1)
                    if attempt < max_retries:
                        await asyncio.sleep(1.5 * (attempt + 1))
                        continue
                    return 429, None, last_error
                if resp.status_code >= 500 and attempt < max_retries:
                    last_error = f"Firecrawl server error (HTTP {resp.status_code})."
                    await asyncio.sleep(1.0 * (attempt + 1))
                    continue
                last_error = f"Firecrawl returned HTTP {resp.status_code}."
                logger.warning("Firecrawl %s returned HTTP %s", endpoint, resp.status_code)
                return resp.status_code, None, last_error
            except httpx.TimeoutException:
                last_error = f"Firecrawl request timed out after {timeout}s."
                logger.warning("Firecrawl timeout on attempt %d", attempt + 1)
                if attempt < max_retries:
                    await asyncio.sleep(1.0)
                    continue
            except Exception as exc:
                last_error = f"Firecrawl connection error: {type(exc).__name__}"
                logger.warning("Firecrawl error on attempt %d: %s", attempt + 1, type(exc).__name__)
                break
        return None, None, last_error

    async def search(self, query: str, limit: int = 5, use_cache: bool = True) -> List[Dict]:
        """Search the web with Firecrawl v2, deduplicate URLs, and rank by query relevance."""
        if not self.is_configured:
            return []
        cache_key = f"{query.strip().lower()}::{limit}"
        if use_cache:
            cached = self._get_cached_search(cache_key)
            if cached is not None:
                return cached

        status, payload, _ = await self._post_with_retry(
            "/search",
            {
                "query": query,
                "limit": limit,
                "scrapeOptions": {"formats": ["markdown"]},
            },
            timeout=15.0,
        )
        if status != 200 or not payload:
            return []

        raw_data = payload.get("data", [])
        items = raw_data.get("web", []) if isinstance(raw_data, dict) else raw_data

        seen_urls = set()
        results: List[Dict] = []
        for item in items:
            url = (item.get("url") or "").strip()
            if not url.startswith("http"):
                continue
            norm_url = url.rstrip("/")
            if norm_url in seen_urls:
                continue
            seen_urls.add(norm_url)

            domain = urlparse(url).netloc
            markdown = (item.get("markdown") or "").strip()
            desc = (item.get("description") or "").strip()
            snippet = desc or markdown[:320].replace("\n", " ").strip()
            if len(snippet) > 320:
                snippet = snippet[:317] + "..."
            meta = item.get("metadata") or {}
            pub_date = str(meta.get("publishedTime") or meta.get("dc.date") or "")[:10]
            results.append(
                {
                    "title": (item.get("title") or meta.get("title") or domain).strip(),
                    "url": url,
                    "domain": domain,
                    "snippet": snippet,
                    "content": markdown[:1500] if markdown else snippet,
                    "published_date": pub_date,
                    "source_type": "web",
                    "provider": "firecrawl",
                }
            )

        ranked = self.rank_results(query, results)[:limit]
        if use_cache and ranked:
            self._search_cache[cache_key] = (time.time(), [dict(r) for r in ranked])
        return ranked

    async def scrape(self, url: str, use_cache: bool = True) -> Dict:
        """Extract clean markdown and metadata from a URL."""
        if not self.is_configured or not url.startswith("http"):
            return {"status": "unavailable", "url": url, "markdown": "", "title": "", "published_date": ""}
        if use_cache:
            cached = self._get_cached_scrape(url)
            if cached is not None:
                return cached

        status, payload, err = await self._post_with_retry(
            "/scrape",
            {"url": url, "formats": ["markdown"], "onlyMainContent": True},
            timeout=20.0,
        )
        if status != 200 or not payload:
            return {"status": "error", "url": url, "markdown": "", "title": "", "published_date": "", "error": err}

        data = payload.get("data") or {}
        meta = data.get("metadata") or {}
        res = {
            "status": "ok",
            "url": url,
            "domain": urlparse(url).netloc,
            "title": (meta.get("title") or urlparse(url).netloc).strip(),
            "published_date": str(meta.get("publishedTime") or meta.get("dc.date") or "")[:10],
            "markdown": data.get("markdown", ""),
        }
        if use_cache and res["markdown"]:
            self._scrape_cache[url] = (time.time(), dict(res))
        return res

    @staticmethod
    def rank_results(query: str, results: List[Dict]) -> List[Dict]:
        """Rank search results by query-term overlap in title, snippet, and content."""
        terms = {w.lower() for w in query.split() if len(w) > 2}
        if not terms:
            return results

        def _score(item: Dict) -> float:
            title_l = (item.get("title") or "").lower()
            snip_l = (item.get("snippet") or "").lower()
            score = 0.0
            for t in terms:
                if t in title_l:
                    score += 2.0
                if t in snip_l:
                    score += 1.0
            if item.get("provider") == "firecrawl":
                score += 0.5
            if item.get("published_date"):
                score += 0.25
            return score

        return sorted(results, key=_score, reverse=True)

    async def check_health(self) -> Dict:
        if not self.is_configured:
            return {"configured": False, "status": "not_configured"}
        res = await self.search("VoiceMate AI accessibility", limit=1, use_cache=False)
        return {
            "configured": True,
            "status": "healthy" if res else "degraded",
            "sample_count": len(res),
        }


firecrawl_service = FirecrawlService()
