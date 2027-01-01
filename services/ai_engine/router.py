"""Intelligent Answer Engine & Verified Tool Router."""
import logging
from typing import Dict, List, Optional

import httpx

from services.ai_engine.calculator import try_evaluate_math
from services.ai_engine.classifier import classify_question, extract_education_context
from services.ai_engine.llm_provider import llm_provider
from services.ai_engine.search_engine import (
    build_education_search_queries,
    decompose_research_query,
    universal_web_search,
)
from services.ai_engine.verifier import (
    ABSTENTION_MESSAGE,
    assess_evidence,
    filter_sources_for_entity,
    validate_citations_strict,
)
from services.shared.config import get_settings

logger = logging.getLogger("voicemate.router")


def classify_route(query: str, mode: str = "auto") -> str:
    """Backward-compatible route classifier returning the selected execution route."""
    return classify_question(query, mode)["route"] or "general"


def validate_citations(answer: str, num_citations: int) -> str:
    """Backward-compatible citation marker validator."""
    dummy = [{"index": i + 1, "source_type": "document", "url": ""} for i in range(num_citations)]
    cleaned, _ = validate_citations_strict(answer, dummy)
    return cleaned


async def query_user_documents(query: str, auth_header: Optional[str]) -> List[Dict]:
    if not auth_header:
        return []
    settings = get_settings()
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{settings.MODULE3_SERVICE_URL}/api/v1/module3/query",
                headers={"Authorization": auth_header},
                json={"question": query, "top_k": 5, "similarity_threshold": 0.25},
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


async def _fetch_verified_profile(auth_header: Optional[str]) -> Optional[Dict]:
    if not auth_header:
        return None
    settings = get_settings()
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(
                f"{settings.AUTH_SERVICE_URL}/api/v1/auth/me",
                headers={"Authorization": auth_header},
            )
            if resp.status_code == 200:
                return resp.json()
    except Exception:
        return None
    return None


async def run_intelligent_answer(
    query: str,
    mode: str = "auto",
    concise: bool = False,
    history: Optional[List[Dict]] = None,
    auth_header: Optional[str] = None,
    selected_model: str = "auto",
) -> Dict:
    cls = classify_question(query, mode, history=history, concise=concise)
    route = cls["route"] or "general"
    category = cls["category"] or "general_knowledge"
    entity_name = cls.get("entity")
    response_format = cls.get("response_format") or "ordinary"
    depth = cls.get("depth") or "balanced"
    is_followup = cls.get("is_followup") == "true"
    effective_query = cls.get("effective_query") or query
    intent = await classify_intent_with_encoder(query, auth_header)

    tools_used: List[str] = []
    citations: List[Dict] = []

    # 1. Exact Math Computation
    if route == "math":
        val = try_evaluate_math(query)
        if val is not None:
            tools_used.append("calculator")
            ev = assess_evidence("mathematical", None, [])
            return {
                "answer": f"The exact calculated result is **{val}**.",
                "route": "math",
                "question_category": category,
                "intent": intent or "Mathematical question",
                "tools_used": tools_used,
                "citations": [],
                "evidence_assessment": ev,
                "uncertainty_notice": None,
                "model_used": "ast_calculator",
            }

    # 2. Private Authenticated Profile (never leaked to web search)
    if route == "profile":
        profile = await _fetch_verified_profile(auth_header)
        tools_used.append("private_profile")
        if profile:
            ans = (
                f"**Private Account Profile:** You are signed in as **{profile.get('full_name', 'User')}** "
                f"(`{profile.get('email', '')}`, role: `{profile.get('role', 'student')}`)."
            )
        else:
            ans = "Please sign in to view your private account profile."
        ev = assess_evidence("personal_profile", None, [])
        return {
            "answer": ans,
            "route": "profile",
            "question_category": category,
            "intent": intent,
            "tools_used": tools_used,
            "citations": [],
            "evidence_assessment": ev,
            "uncertainty_notice": "Private authenticated account information (not from public web sources).",
            "model_used": "auth_profile_store",
        }

    # 3. Document RAG (user-scoped, including uploaded syllabi and auto-mode document relevance)
    context_parts: List[str] = []
    edu_ctx = extract_education_context(effective_query) if category in ("syllabus_curriculum", "educational_institution") else {}
    if route == "documents" or mode == "auto" or category in ("syllabus_curriculum", "educational_institution"):
        doc_sources = await query_user_documents(effective_query, auth_header)
        if doc_sources:
            tools_used.append("document_rag")
            for s in doc_sources:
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
                context_parts.append(f"[{len(citations)}] [Uploaded Document] {s['document']} p.{s['page']}: {s['content']}")

    if route == "documents" and not context_parts:
        ev = assess_evidence("uploaded_documents", None, [])
        return {
            "answer": "Your uploaded documents do not contain enough information to answer this question. Try uploading relevant study files or switching to Web Research mode.",
            "route": "documents",
            "question_category": category,
            "intent": intent,
            "tools_used": ["document_rag"],
            "citations": [],
            "evidence_assessment": ev,
            "uncertainty_notice": ev["uncertainty_notice"],
            "model_used": "rag_grounding_guard",
        }

    # 4. Verified Web Search & Entity Disambiguation
    disambig_meta: Dict = {}
    need_web = route in ("web", "deep_research") and not (
        category == "syllabus_curriculum" and not edu_ctx.get("institution") and route == "web"
    )
    if need_web:
        if route == "deep_research":
            subqs = decompose_research_query(effective_query)[:2]
        elif entity_name:
            subqs = [f'"{entity_name}"', entity_name]
        elif category in ("syllabus_curriculum", "educational_institution"):
            subqs = build_education_search_queries(effective_query, category, edu_ctx)
        else:
            subqs = [effective_query]

        tools_used.append("deep_research" if route == "deep_research" else "web_search")
        raw_items: List[Dict] = []
        seen_urls = set()
        for sq in subqs:
            sr = await universal_web_search(sq, include_academic=(route == "deep_research"), limit=5)
            for item in sr["web_results"] + sr["academic_results"]:
                u = (item.get("url") or "").rstrip("/")
                if u and u in seen_urls:
                    continue
                if u:
                    seen_urls.add(u)
                raw_items.append(item)

        # Enforce exact entity disambiguation for person queries, and institution-token filtering for institution queries
        if entity_name:
            verified_items, disambig_meta = filter_sources_for_entity(entity_name, raw_items)
        elif edu_ctx.get("institution"):
            verified_items, disambig_meta = filter_sources_for_entity(edu_ctx["institution"], raw_items)
        else:
            verified_items, disambig_meta = raw_items, {"entity_disambiguation": "not_applicable", "rejected_count": 0}
        ev = assess_evidence(category, entity_name, verified_items)

        # Never invent obscure people; abstain if person identity unverified.
        # For educational institutions & syllabi, fall back to clearly-labeled general academic guidance if web search returned 0 sources.
        if not ev["sufficient"] and category not in ("syllabus_curriculum", "educational_institution"):
            return {
                "answer": ABSTENTION_MESSAGE,
                "route": route,
                "question_category": category,
                "intent": intent,
                "tools_used": tools_used,
                "citations": [],
                "evidence_assessment": {**ev, **disambig_meta},
                "uncertainty_notice": ev["uncertainty_notice"],
                "model_used": "evidence_abstention_guard",
            }

        for item in verified_items[:6]:
            citations.append(
                {
                    "index": len(citations) + 1,
                    "title": item["title"],
                    "url": item["url"],
                    "domain": item["domain"],
                    "published_date": item.get("published_date", ""),
                    "reliability_tier": item.get("reliability_tier", "general_web"),
                    "snippet": item["snippet"],
                    "source_type": item["source_type"],
                }
            )
            body_text = item.get("content") or item["snippet"]
            context_parts.append(f"[{len(citations)}] [Web Source] {item['title']} ({item['domain']}): {body_text[:600]}")

        if not verified_items and category in ("syllabus_curriculum", "educational_institution"):
            ev = {
                **ev,
                "sufficient": True,
                "evidence_level": "general_educational_fallback",
                "uncertainty_notice": (
                    "Live official portal retrieval was unavailable; providing general educational context "
                    "without fabricating institution-specific fees, dates, or regulation-specific claims."
                ),
            }
            if category == "syllabus_curriculum":
                context_parts.append(
                    "[General Academic Guidance] No official university syllabus page or uploaded syllabus PDF matched. "
                    "Provide a clearly labeled Standard Academic Curriculum (unit-by-unit topics) and note that exact "
                    "units/credits vary by university, branch, semester, and regulation (e.g., R20/R22)."
                )
            else:
                context_parts.append(
                    "[General Educational Guidance] No live official portal page was retrieved for this institution. "
                    "Share only well-established general facts if certain, clearly state which specific details (fees, "
                    "current admission dates, faculty, placements) could not be verified live, and never invent them."
                )
    else:
        if category == "syllabus_curriculum" and not context_parts:
            context_parts.append(
                "[General Academic Guidance] No specific university regulation or uploaded syllabus PDF was provided. "
                "Present the Standard Academic Curriculum unit-by-unit and clearly note that exact units/credits vary by university, branch, semester, and regulation."
            )
            ev = {
                "sufficient": True,
                "evidence_level": "general_educational_fallback",
                "source_count": 0,
                "identity_match": "not_applicable",
                "uncertainty_notice": "Standard academic curriculum shown (no university-specific syllabus PDF uploaded).",
            }
        else:
            ev = assess_evidence(category, entity_name, citations)

    # 5. Grounded Generation (keep history for follow-ups & educational queries; isolate unrelated web queries)
    tools_used.append("foundation_llm")
    context_str = "\n".join(context_parts)
    safe_history = (
        None
        if (route in ("web", "deep_research") and not is_followup and category not in ("syllabus_curriculum", "educational_institution"))
        else history
    )
    answer, model_used = await llm_provider.generate(
        query=query,
        context=context_str,
        concise=concise,
        history=safe_history,
        category=category,
        selected_model=selected_model,
        response_format=response_format,
        depth=depth,
    )
    answer, valid_citations = validate_citations_strict(answer, citations)

    return {
        "answer": answer,
        "route": route,
        "question_category": category,
        "response_format": response_format,
        "depth": depth,
        "is_followup": is_followup,
        "intent": intent,
        "tools_used": tools_used,
        "citations": valid_citations,
        "evidence_assessment": {**ev, **disambig_meta},
        "uncertainty_notice": ev.get("uncertainty_notice"),
        "model_used": model_used,
    }
