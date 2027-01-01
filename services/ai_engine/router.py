"""Intelligent Answer Engine & Tool Router."""
import logging
import re
from typing import Dict, List, Optional

import httpx

from services.ai_engine.calculator import try_evaluate_math
from services.ai_engine.llm_provider import llm_provider
from services.ai_engine.search_engine import decompose_research_query, universal_web_search
from services.shared.config import get_settings

logger = logging.getLogger("voicemate.router")


def classify_route(query: str, mode: str = "auto") -> str:
    if mode in ("web", "deep_research", "documents", "general"):
        return mode
    q = query.lower()
    if try_evaluate_math(query) is not None:
        return "math"
    if any(w in q for w in ("latest", "current", "today", "2025", "2026", "news", "recent", "who is", "price of")):
        return "web"
    if any(w in q for w in ("research paper", "arxiv", "deep research", "compare evidence", "literature review")):
        return "deep_research"
    if any(w in q for w in ("my document", "my notes", "uploaded pdf", "uploaded file", "in my notes")):
        return "documents"
    return "general"


async def query_user_documents(query: str, auth_header: Optional[str]) -> List[Dict]:
    if not auth_header:
        return []
    settings = get_settings()
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{settings.MODULE3_SERVICE_URL}/api/v1/module3/query",
                headers={"Authorization": auth_header},
                json={"question": query, "top_k": 5, "similarity_threshold": 0.2},
            )
            if resp.status_code == 200:
                return resp.json().get("sources", [])
    except Exception as exc:
        logger.warning("Document RAG lookup failed: %s", exc)
    return []


async def classify_intent_with_encoder(query: str, auth_header: Optional[str]) -> Optional[str]:
    if not auth_header:
        return None
    settings = get_settings()
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(
                f"{settings.MODULE2_SERVICE_URL}/api/v1/module2/classify",
                headers={"Authorization": auth_header},
                json={"text": query},
            )
            if resp.status_code == 200:
                return resp.json().get("predicted_class")
    except Exception:
        return None
    return None


def validate_citations(answer: str, num_citations: int) -> str:
    """Remove out-of-range [n] citation markers so answers never reference non-existent sources."""
    def _repl(match: re.Match) -> str:
        idx = int(match.group(1))
        if 1 <= idx <= num_citations:
            return match.group(0)
        return ""

    cleaned = re.sub(r"\[(\d+)\]", _repl, answer)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


async def run_intelligent_answer(
    query: str,
    mode: str = "auto",
    concise: bool = False,
    history: Optional[List[Dict]] = None,
    auth_header: Optional[str] = None,
) -> Dict:
    route = classify_route(query, mode)
    intent = await classify_intent_with_encoder(query, auth_header)
    tools_used: List[str] = []
    citations: List[Dict] = []

    # 1. Exact Math Computation
    if route == "math":
        val = try_evaluate_math(query)
        if val is not None:
            tools_used.append("calculator")
            return {
                "answer": f"The exact calculated result is **{val}**.",
                "route": "math",
                "intent": intent or "Mathematical question",
                "tools_used": tools_used,
                "citations": [],
                "model_used": "ast_calculator",
            }

    # 2. Gather grounded context based on route
    context_parts: List[str] = []
    if route in ("documents", "auto"):
        doc_sources = await query_user_documents(query, auth_header)
        if doc_sources:
            tools_used.append("document_rag")
            for idx, s in enumerate(doc_sources, start=1):
                citations.append(
                    {
                        "index": len(citations) + 1,
                        "title": f"{s['document']} (Page {s['page']})",
                        "url": "",
                        "domain": "Private Document",
                        "snippet": s["content"][:240],
                        "source_type": "document",
                    }
                )
                context_parts.append(f"[{len(citations)}] {s['document']} p.{s['page']}: {s['content']}")

    if route == "documents" and not context_parts:
        return {
            "answer": "Your uploaded documents do not contain enough information to answer this question. Try uploading relevant study files or switching to Web Research mode.",
            "route": "documents",
            "intent": intent,
            "tools_used": ["document_rag"],
            "citations": [],
            "model_used": "rag_grounding_guard",
        }

    if route in ("web", "deep_research"):
        subqs = decompose_research_query(query) if route == "deep_research" else [query]
        tools_used.append("deep_research" if route == "deep_research" else "web_search")
        seen_urls = set()
        for sq in subqs[:2]:
            sr = await universal_web_search(sq, include_academic=(route == "deep_research"), limit=4)
            for item in sr["web_results"] + sr["academic_results"]:
                u = (item.get("url") or "").rstrip("/")
                if u and u in seen_urls:
                    continue
                if u:
                    seen_urls.add(u)
                if len(citations) >= 8:
                    break
                citations.append(
                    {
                        "index": len(citations) + 1,
                        "title": item["title"],
                        "url": item["url"],
                        "domain": item["domain"],
                        "published_date": item.get("published_date", ""),
                        "snippet": item["snippet"],
                        "source_type": item["source_type"],
                    }
                )
                body_text = item.get("content") or item["snippet"]
                context_parts.append(f"[{len(citations)}] {item['title']} ({item['domain']}): {body_text[:500]}")

        if not context_parts:
            return {
                "answer": "Live web search is currently unavailable or returned no results (network/rate-limit restriction). Please check your connection or try General AI mode.",
                "route": route,
                "intent": intent,
                "tools_used": tools_used,
                "citations": [],
                "model_used": "search_unavailable",
            }

    # 3. Generate grounded response with Foundation LLM
    tools_used.append("foundation_llm")
    context_str = "\n".join(context_parts)
    answer, model_used = await llm_provider.generate(
        query=query,
        context=context_str,
        concise=concise,
        history=history,
    )
    answer = validate_citations(answer, len(citations))

    return {
        "answer": answer,
        "route": route,
        "intent": intent,
        "tools_used": tools_used,
        "citations": citations,
        "model_used": model_used,
    }
