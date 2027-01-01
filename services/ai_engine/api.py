"""Unified API Router for AI Chat, Conversations, Streaming, Universal Search, and Deep Research."""
from datetime import datetime, timezone
import json
import re
from typing import Dict, List, Optional
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend.app.ai import provider_health_service, unified_model_registry
from services.ai_engine.classifier import classify_question
from services.ai_engine.firecrawl_service import firecrawl_service
from services.ai_engine.gemini_provider import gemini_provider
from services.ai_engine.llm_provider import llm_provider
from services.ai_engine.router import (
    query_user_documents,
    run_intelligent_answer,
    validate_citations,
)
from services.ai_engine.search_engine import decompose_research_query, universal_web_search
from services.shared.database import get_database
from services.shared.schemas import TokenUser
from services.shared.security import get_current_user

router = APIRouter(prefix="/api", tags=["AI Platform"])


class ConversationCreate(BaseModel):
    title: str = Field(default="New Conversation", max_length=160)
    mode: str = Field(default="auto")


class ConversationUpdate(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=160)
    pinned: Optional[bool] = None


class ChatRequest(BaseModel):
    conversation_id: Optional[str] = None
    message: str = Field(..., min_length=1, max_length=4000)
    mode: str = Field(default="auto")  # auto | general | web | deep_research | documents
    selected_model: str = Field(default="auto", max_length=120)
    concise: bool = False
    edit_message_id: Optional[str] = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    include_academic: bool = True
    include_documents: bool = True
    limit: int = Field(default=6, ge=1, le=15)


class ResearchRequest(BaseModel):
    topic: str = Field(..., min_length=3, max_length=1000)


@router.get("/conversations")
async def list_conversations(
    q: str = "",
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    db = get_database()
    filt: Dict = {"user_id": current_user.user_id}
    if q.strip():
        filt["title"] = {"$regex": re.escape(q.strip()), "$options": "i"}
    cursor = db["conversations"].find(filt).sort([("pinned", -1), ("updated_at", -1)]).limit(50)
    items = []
    async for doc in cursor:
        doc["id"] = str(doc.pop("_id"))
        items.append(
            {
                "id": doc["id"],
                "title": doc.get("title", "Conversation"),
                "pinned": doc.get("pinned", False),
                "mode": doc.get("mode", "auto"),
                "message_count": len(doc.get("messages", [])),
                "updated_at": doc.get("updated_at"),
            }
        )
    return {"conversations": items}


@router.post("/conversations", status_code=201)
async def create_conversation(
    payload: ConversationCreate,
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    db = get_database()
    now = datetime.now(timezone.utc)
    cid = str(uuid.uuid4())
    doc = {
        "_id": cid,
        "user_id": current_user.user_id,
        "title": payload.title.strip() or "New Conversation",
        "pinned": False,
        "mode": payload.mode,
        "messages": [],
        "created_at": now,
        "updated_at": now,
    }
    await db["conversations"].insert_one(doc)
    return {"id": cid, "title": doc["title"], "pinned": False, "mode": doc["mode"], "messages": []}


@router.get("/conversations/{conv_id}")
async def get_conversation(
    conv_id: str,
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    db = get_database()
    doc = await db["conversations"].find_one({"_id": conv_id, "user_id": current_user.user_id})
    if not doc:
        raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": "Conversation not found."})
    doc["id"] = str(doc.pop("_id"))
    return doc


@router.patch("/conversations/{conv_id}")
async def update_conversation(
    conv_id: str,
    payload: ConversationUpdate,
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    db = get_database()
    updates: Dict = {"updated_at": datetime.now(timezone.utc)}
    if payload.title is not None:
        updates["title"] = payload.title.strip()
    if payload.pinned is not None:
        updates["pinned"] = payload.pinned
    res = await db["conversations"].update_one({"_id": conv_id, "user_id": current_user.user_id}, {"$set": updates})
    if res.matched_count == 0:
        raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": "Conversation not found."})
    return {"id": conv_id, **{k: v for k, v in updates.items() if k != "updated_at"}}


@router.delete("/conversations/{conv_id}")
async def delete_conversation(
    conv_id: str,
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    db = get_database()
    res = await db["conversations"].delete_one({"_id": conv_id, "user_id": current_user.user_id})
    if res.deleted_count == 0:
        raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": "Conversation not found."})
    return {"deleted": True}


@router.get("/conversations/{conv_id}/export")
async def export_conversation(
    conv_id: str,
    current_user: TokenUser = Depends(get_current_user),
) -> PlainTextResponse:
    db = get_database()
    doc = await db["conversations"].find_one({"_id": conv_id, "user_id": current_user.user_id})
    if not doc:
        raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": "Conversation not found."})
    lines = [f"# {doc.get('title', 'VoiceMate AI Conversation')}\n"]
    for m in doc.get("messages", []):
        role = "User" if m.get("role") == "user" else "VoiceMate AI"
        lines.append(f"## {role}\n{m.get('content', '')}\n")
    return PlainTextResponse("\n".join(lines), media_type="text/markdown")


async def _ensure_conversation(db, user_id: str, conv_id: Optional[str], title_seed: str, mode: str):
    now = datetime.now(timezone.utc)
    if conv_id:
        doc = await db["conversations"].find_one({"_id": conv_id, "user_id": user_id})
        if doc:
            return doc
    new_id = conv_id or str(uuid.uuid4())
    doc = {
        "_id": new_id,
        "user_id": user_id,
        "title": title_seed[:52].strip() or "New Conversation",
        "pinned": False,
        "mode": mode,
        "messages": [],
        "created_at": now,
        "updated_at": now,
    }
    await db["conversations"].insert_one(doc)
    return doc


@router.post("/chat")
async def chat_endpoint(
    payload: ChatRequest,
    request: Request,
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    db = get_database()
    conv = await _ensure_conversation(db, current_user.user_id, payload.conversation_id, payload.message, payload.mode)
    messages = list(conv.get("messages", []))

    if payload.edit_message_id:
        idx = next((i for i, m in enumerate(messages) if m.get("id") == payload.edit_message_id), None)
        if idx is not None:
            messages = messages[:idx]

    auth_header = request.headers.get("Authorization")
    result = await run_intelligent_answer(
        query=payload.message,
        mode=payload.mode,
        concise=payload.concise,
        history=messages,
        auth_header=auth_header,
        selected_model=payload.selected_model,
    )

    now_iso = datetime.now(timezone.utc).isoformat()
    user_msg = {"id": str(uuid.uuid4())[:8], "role": "user", "content": payload.message, "created_at": now_iso}
    asst_msg = {
        "id": str(uuid.uuid4())[:8],
        "role": "assistant",
        "content": result["answer"],
        "citations": result["citations"],
        "tools_used": result["tools_used"],
        "route": result["route"],
        "question_category": result.get("question_category"),
        "evidence_assessment": result.get("evidence_assessment"),
        "uncertainty_notice": result.get("uncertainty_notice"),
        "model_used": result["model_used"],
        "created_at": now_iso,
    }
    messages.extend([user_msg, asst_msg])

    await db["conversations"].update_one(
        {"_id": conv["_id"]},
        {"$set": {"messages": messages, "updated_at": datetime.now(timezone.utc)}},
    )
    return {"conversation_id": str(conv["_id"]), "message": asst_msg, "user_message": user_msg}


@router.post("/chat/stream")
async def chat_stream_endpoint(
    payload: ChatRequest,
    request: Request,
    current_user: TokenUser = Depends(get_current_user),
):
    """Server-Sent Events (SSE) streaming chat endpoint."""
    db = get_database()
    conv = await _ensure_conversation(db, current_user.user_id, payload.conversation_id, payload.message, payload.mode)
    messages = list(conv.get("messages", []))
    if payload.edit_message_id:
        idx = next((i for i, m in enumerate(messages) if m.get("id") == payload.edit_message_id), None)
        if idx is not None:
            messages = messages[:idx]

    auth_header = request.headers.get("Authorization")
    q_cls = classify_question(payload.message, payload.mode, history=messages, concise=payload.concise)
    route = q_cls["route"] or "general"
    q_category = q_cls["category"] or "general_knowledge"
    q_format = q_cls.get("response_format") or "ordinary"
    q_depth = q_cls.get("depth") or "balanced"

    async def event_generator():
        yield f"data: {json.dumps({'type': 'meta', 'conversation_id': str(conv['_id']), 'route': route})}\n\n"

        # For math, web, deep_research, or document-only, use run_intelligent_answer for guaranteed grounding
        if route in ("math", "web", "deep_research", "documents", "profile"):
            res = await run_intelligent_answer(
                query=payload.message,
                mode=payload.mode,
                concise=payload.concise,
                history=messages,
                auth_header=auth_header,
                selected_model=payload.selected_model,
            )
            full_text = res["answer"]
            for word in full_text.split(" "):
                yield f"data: {json.dumps({'type': 'token', 'text': word + ' '})}\n\n"
            citations = res["citations"]
            tools_used = res["tools_used"]
            model_used = res["model_used"]
        else:
            full_parts = []
            model_used = "provider_unconfigured"
            async for tok, used in llm_provider.stream_generate_with_meta(
                query=payload.message,
                concise=payload.concise,
                history=messages,
                category=q_category,
                selected_model=payload.selected_model,
                response_format=q_format,
                depth=q_depth,
            ):
                full_parts.append(tok)
                model_used = used
                yield f"data: {json.dumps({'type': 'token', 'text': tok})}\n\n"
            full_text = "".join(full_parts).strip()
            citations = []
            tools_used = ["foundation_llm"]

        now_iso = datetime.now(timezone.utc).isoformat()
        u_msg = {"id": str(uuid.uuid4())[:8], "role": "user", "content": payload.message, "created_at": now_iso}
        a_msg = {
            "id": str(uuid.uuid4())[:8],
            "role": "assistant",
            "content": full_text,
            "citations": citations,
            "tools_used": tools_used,
            "route": route,
            "model_used": model_used,
            "created_at": now_iso,
        }
        messages.extend([u_msg, a_msg])
        await db["conversations"].update_one(
            {"_id": conv["_id"]},
            {"$set": {"messages": messages, "updated_at": datetime.now(timezone.utc)}},
        )
        yield f"data: {json.dumps({'type': 'done', 'message': a_msg, 'conversation_id': str(conv['_id'])})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


class ChatFeedbackRequest(BaseModel):
    conversation_id: str
    message_id: str
    rating: str = Field(..., pattern="^(up|down)$")
    comment: str = Field(default="", max_length=500)


@router.post("/chat/vision")
async def chat_vision_endpoint(
    file: UploadFile = File(...),
    message: str = Form(default="Describe this image clearly and answer any visible questions."),
    conversation_id: Optional[str] = Form(default=None),
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    """Multimodal image chat using Gemini Vision, persisted to conversation history."""
    import os

    ext = os.path.splitext(file.filename or "")[1].lower()
    mime_map = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
    if ext not in mime_map:
        raise HTTPException(status_code=400, detail={"code": "INVALID_IMAGE", "message": "Supported images: PNG, JPG, JPEG, WEBP."})
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail={"code": "EMPTY_FILE", "message": "Uploaded image is empty."})

    answer, err = await gemini_provider.generate_with_image(message, raw, mime_type=mime_map[ext])
    if not answer:
        raise HTTPException(
            status_code=503,
            detail={"code": "VISION_UNAVAILABLE", "message": err or "Multimodal vision model is unavailable."},
        )

    db = get_database()
    conv = await _ensure_conversation(db, current_user.user_id, conversation_id, f"[Image] {message}", "general")
    messages = list(conv.get("messages", []))
    now_iso = datetime.now(timezone.utc).isoformat()
    u_msg = {"id": str(uuid.uuid4())[:8], "role": "user", "content": f"[Attached image: {file.filename}]\n{message}", "created_at": now_iso}
    a_msg = {
        "id": str(uuid.uuid4())[:8],
        "role": "assistant",
        "content": answer,
        "citations": [],
        "tools_used": ["gemini_vision"],
        "route": "vision",
        "model_used": f"google/{gemini_provider.model_name}",
        "created_at": now_iso,
    }
    messages.extend([u_msg, a_msg])
    await db["conversations"].update_one(
        {"_id": conv["_id"]},
        {"$set": {"messages": messages, "updated_at": datetime.now(timezone.utc)}},
    )
    return {"conversation_id": str(conv["_id"]), "message": a_msg, "user_message": u_msg}


@router.post("/chat/feedback")
async def chat_feedback_endpoint(
    payload: ChatFeedbackRequest,
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    db = get_database()
    await db["feedback"].insert_one(
        {
            "_id": str(uuid.uuid4()),
            "user_id": current_user.user_id,
            "conversation_id": payload.conversation_id,
            "message_id": payload.message_id,
            "rating": payload.rating,
            "comment": payload.comment,
            "created_at": datetime.now(timezone.utc),
        }
    )
    return {"status": "recorded"}


@router.post("/search")
async def universal_search(
    payload: SearchRequest,
    request: Request,
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    auth_header = request.headers.get("Authorization")
    web_data = await universal_web_search(
        payload.query, include_academic=payload.include_academic, limit=payload.limit
    )
    doc_results = await query_user_documents(payload.query, auth_header) if payload.include_documents else []

    context_lines = []
    for idx, r in enumerate(web_data["web_results"][:4] + web_data["academic_results"][:2], start=1):
        context_lines.append(f"[{idx}] {r['title']} ({r['domain']}): {r['snippet']}")
    for d in doc_results[:2]:
        context_lines.append(f"[Doc: {d['document']} p.{d['page']}]: {d['content']}")

    if context_lines:
        overview, model_used = await llm_provider.generate(
            query=f"Provide a clear, cited overview answering: {payload.query}",
            context="\n".join(context_lines),
            concise=False,
        )
    else:
        overview = "Live search returned no results or is currently unreachable."
        model_used = "search_unavailable"

    related_questions = [
        f"How does {payload.query} work step by step?",
        f"What are recent research findings on {payload.query}?",
        f"Explain {payload.query} in simple beginner-friendly terms.",
    ]

    try:
        db = get_database()
        await db["search_history"].insert_one(
            {
                "_id": str(uuid.uuid4()),
                "user_id": current_user.user_id,
                "query": payload.query,
                "web_count": len(web_data["web_results"]),
                "academic_count": len(web_data["academic_results"]),
                "doc_count": len(doc_results),
                "created_at": datetime.now(timezone.utc),
            }
        )
    except Exception:
        pass

    return {
        "query": payload.query,
        "status": web_data["status"],
        "overview": overview,
        "model_used": model_used,
        "web_results": web_data["web_results"],
        "academic_results": web_data["academic_results"],
        "document_results": doc_results,
        "related_questions": related_questions,
    }


@router.get("/search/history")
async def get_search_history(current_user: TokenUser = Depends(get_current_user)) -> dict:
    db = get_database()
    cursor = db["search_history"].find({"user_id": current_user.user_id}).sort("created_at", -1).limit(20)
    items = []
    async for doc in cursor:
        items.append({"id": str(doc["_id"]), "query": doc["query"], "created_at": doc["created_at"]})
    return {"history": items}


@router.post("/research")
async def deep_research(
    payload: ResearchRequest,
    request: Request,
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    auth_header = request.headers.get("Authorization")
    subquestions = decompose_research_query(payload.topic)
    all_sources: List[Dict] = []
    seen_urls = set()

    for sq in subquestions:
        sr = await universal_web_search(sq, include_academic=True, limit=3)
        for item in sr["web_results"] + sr["academic_results"]:
            u = item["url"].rstrip("/")
            if u not in seen_urls:
                seen_urls.add(u)
                all_sources.append({**item, "subquestion": sq})

    doc_sources = await query_user_documents(payload.topic, auth_header)
    for d in doc_sources[:3]:
        all_sources.append(
            {
                "title": f"{d['document']} (Page {d['page']})",
                "url": "",
                "domain": "Private Document",
                "snippet": d["content"][:300],
                "published_date": "",
                "source_type": "document",
                "subquestion": payload.topic,
            }
        )

    if not all_sources:
        return {
            "topic": payload.topic,
            "subquestions": subquestions,
            "report": "Deep research could not retrieve external or document sources at this time.",
            "sources": [],
            "status": "unavailable",
        }

    ctx = "\n".join(
        f"[{i+1}] {s['title']} ({s['domain']}, {s.get('published_date', 'n/a')}): {s['snippet']}"
        for i, s in enumerate(all_sources[:10])
    )
    report, model_used = await llm_provider.generate(
        query=(
            f"Write a structured research report on '{payload.topic}' covering: "
            "1) Overview, 2) Key Findings & Evidence, 3) Agreements or Limitations, 4) Conclusion. "
            "Cite sources using [1], [2]."
        ),
        context=ctx,
        concise=False,
        max_new_tokens=512,
    )
    report = validate_citations(report, len(all_sources[:10]))
    return {
        "topic": payload.topic,
        "subquestions": subquestions,
        "report": report,
        "sources": all_sources[:10],
        "model_used": model_used,
        "status": "ok",
    }


@router.get("/chat/models")
async def list_chat_models(current_user: TokenUser = Depends(get_current_user)) -> dict:
    """Return live model capability registry for the Chat Model Selector."""
    return {
        "models": unified_model_registry.list_selectable_models(),
    }


@router.get("/providers/health")
async def providers_health(current_user: TokenUser = Depends(get_current_user)) -> dict:
    """Return live health status for Firecrawl, Gemini, NVIDIA, Groq, Cloudflare, and Local providers without exposing credentials."""
    fc_health = await firecrawl_service.check_health()
    llm_health = await provider_health_service.check_all()
    return {"firecrawl": fc_health, **llm_health}
