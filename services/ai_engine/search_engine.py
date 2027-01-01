"""Universal AI Search Engine: Live Web Search, Academic (arXiv), and Deep Research."""
import html
import logging
import re
from typing import Dict, List
from urllib.parse import urlparse
import xml.etree.ElementTree as ET

import httpx

from services.ai_engine.firecrawl_service import firecrawl_service

logger = logging.getLogger("voicemate.search_engine")

HEADERS = {
    "User-Agent": "VoiceMateAI-ResearchBot/1.0 (+https://github.com/satyamkumarkapri/VoiceMate-Ai)"
}


async def search_wikipedia(query: str, limit: int = 3) -> List[Dict]:
    results: List[Dict] = []
    try:
        async with httpx.AsyncClient(timeout=8.0, headers=HEADERS) as client:
            resp = await client.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "format": "json",
                    "srlimit": limit,
                },
            )
            if resp.status_code != 200:
                return results
            items = resp.json().get("query", {}).get("search", [])
            for it in items:
                title = it.get("title", "")
                raw_snip = it.get("snippet", "")
                try:
                    from bs4 import BeautifulSoup
                    snippet = BeautifulSoup(raw_snip, "html.parser").get_text(" ", strip=True)
                except ImportError:
                    snippet = html.unescape(re.sub(r"<[^>]+>", " ", raw_snip)).strip()
                url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
                results.append(
                    {
                        "title": title,
                        "url": url,
                        "domain": "en.wikipedia.org",
                        "snippet": snippet,
                        "published_date": it.get("timestamp", "")[:10],
                        "source_type": "web",
                    }
                )
    except Exception as exc:
        logger.warning("Wikipedia search failed: %s", exc)
    return results


async def search_duckduckgo(query: str, limit: int = 5) -> List[Dict]:
    results: List[Dict] = []
    try:
        async with httpx.AsyncClient(timeout=8.0, headers=HEADERS, follow_redirects=True) as client:
            resp = await client.post("https://html.duckduckgo.com/html/", data={"q": query})
            if resp.status_code != 200:
                return results
            try:
                from bs4 import BeautifulSoup
            except ImportError:
                logger.warning("beautifulsoup4 not installed; skipping DuckDuckGo HTML scraping.")
                return results
            soup = BeautifulSoup(resp.text, "html.parser")
            for block in soup.select(".result")[: limit + 2]:
                a = block.select_one(".result__a")
                snip_el = block.select_one(".result__snippet")
                if not a:
                    continue
                href = a.get("href", "")
                if not href.startswith("http"):
                    continue
                domain = urlparse(href).netloc
                results.append(
                    {
                        "title": a.get_text(" ", strip=True),
                        "url": href,
                        "domain": domain,
                        "snippet": snip_el.get_text(" ", strip=True) if snip_el else "",
                        "published_date": "",
                        "source_type": "web",
                    }
                )
                if len(results) >= limit:
                    break
    except Exception as exc:
        logger.warning("DuckDuckGo search failed: %s", exc)
    return results


async def search_arxiv(query: str, limit: int = 4) -> List[Dict]:
    results: List[Dict] = []
    try:
        async with httpx.AsyncClient(timeout=10.0, headers=HEADERS) as client:
            resp = await client.get(
                "https://export.arxiv.org/api/query",
                params={"search_query": f"all:{query}", "start": 0, "max_results": limit},
            )
            if resp.status_code != 200:
                return results
            root = ET.fromstring(resp.text)
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            for entry in root.findall("atom:entry", ns):
                title = (entry.findtext("atom:title", "", ns) or "").replace("\n", " ").strip()
                summary = (entry.findtext("atom:summary", "", ns) or "").replace("\n", " ").strip()
                published = (entry.findtext("atom:published", "", ns) or "")[:10]
                link = entry.findtext("atom:id", "", ns) or ""
                authors = [a.findtext("atom:name", "", ns) for a in entry.findall("atom:author", ns)]
                if title and link:
                    results.append(
                        {
                            "title": title,
                            "url": link,
                            "domain": "arxiv.org",
                            "snippet": summary[:320] + ("..." if len(summary) > 320 else ""),
                            "published_date": published,
                            "authors": authors[:3],
                            "source_type": "academic",
                        }
                    )
    except Exception as exc:
        logger.warning("arXiv academic search failed: %s", exc)
    return results


async def search_firecrawl(query: str, limit: int = 5) -> List[Dict]:
    """Delegate live web search + markdown extraction to FirecrawlService."""
    return await firecrawl_service.search(query, limit=limit)


async def scrape_url_firecrawl(url: str) -> Dict:
    """Delegate single-URL markdown extraction to FirecrawlService."""
    return await firecrawl_service.scrape(url)


async def universal_web_search(query: str, include_academic: bool = True, limit: int = 6) -> Dict:
    """Run Firecrawl + Wikipedia + DuckDuckGo + optional arXiv academic search with deduplication & ranking."""
    fc_results = await search_firecrawl(query, limit=limit)
    wiki = await search_wikipedia(query, limit=3) if len(fc_results) < limit else []
    ddg = await search_duckduckgo(query, limit=limit) if len(fc_results) < 2 else []
    academic = await search_arxiv(query, limit=4) if include_academic else []

    seen_urls = set()
    web_results = []
    for item in fc_results + wiki + ddg:
        u = item["url"].rstrip("/")
        if u not in seen_urls:
            seen_urls.add(u)
            web_results.append(item)

    ranked_web = firecrawl_service.rank_results(query, web_results)
    ranked_web.sort(key=_education_domain_boost, reverse=True)
    ranked_web = ranked_web[:limit]
    status = "ok" if (ranked_web or academic) else "unavailable"
    return {
        "status": status,
        "web_results": ranked_web,
        "academic_results": academic,
    }


def build_education_search_queries(query: str, category: str, edu_ctx: Dict) -> List[str]:
    """Strip conversational fluff and build targeted official-source search queries."""
    cleaned = re.sub(
        r"^(?:give me details about|tell me about|explain|what is the|what are the|describe|compare)\s+",
        "",
        query.strip().rstrip("?.!"),
        flags=re.I,
    ).strip()
    queries: List[str] = []
    inst = edu_ctx.get("institution")
    if inst:
        queries.append(inst)
        if category == "syllabus_curriculum":
            parts = [inst, edu_ctx.get("programme") or "", edu_ctx.get("branch") or "", "syllabus official"]
            queries.append(" ".join(p for p in parts if p).strip())
        else:
            queries.append(f"{inst} official website")
    if cleaned and cleaned not in queries:
        queries.append(cleaned)
    return queries[:3]


def _education_domain_boost(item: Dict) -> int:
    d = (item.get("domain") or "").lower()
    if any(d.endswith(sfx) for sfx in (".edu", ".ac.in", ".gov", ".gov.in", ".nic.in")):
        return 3
    if d.endswith(".org") or "wikipedia.org" in d:
        return 2
    return 0


def decompose_research_query(query: str) -> List[str]:
    """Break a complex research question into focused subquestions."""
    clean = query.strip().rstrip("?")
    return [
        f"{clean} definition and core concepts",
        f"{clean} recent research evidence and applications",
        f"{clean} advantages limitations and comparisons",
    ]
