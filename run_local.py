"""Unified single-process local server for VoiceMate AI (ideal for CPU-only Windows laptops).

Mounts:
- Auth & Model Registry (`/api/v1/auth/*`, `/api/v1/models/registry`, `/api/v1/documents`, `/api/v1/history`, `/api/v1/admin/analytics`)
- All Six-Module GenAI & Platform Labs (`/api/v1/module1-lab/*` .. `/api/v1/platform/*`)
- Module 2 Custom PyTorch Transformer inference (`/api/v1/module2/*`)
- Module 3 Local RAG compatibility endpoints (`/api/v1/module3/*`)
- Unified AI Chat / Search / Deep Research (`/api/*`)
- Health & Database honesty probe (`/health`, `/api/v1/health`, `/api/v1/health/database`)

NOTE: The original 6-microservice architecture in `services/*` & `docker-compose.yml` remains intact.
Run locally via:
    .venv\\Scripts\\python.exe run_local.py
"""
from __future__ import annotations

from collections import defaultdict, deque
from contextlib import asynccontextmanager
import os
import time
import uuid
from typing import Dict

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import torch
import torch.nn.functional as F
import uvicorn

from services.ai_engine.api import router as ai_platform_router
from services.auth_service.main import (
    admin_analytics,
    admin_list_users,
    admin_update_user,
    confirm_password_reset,
    forgot_password,
    get_history,
    get_me,
    get_model_registry,
    list_user_documents,
    login,
    logout,
    mentor_students,
    record_history,
    refresh_tokens,
    register,
    request_password_reset,
    seed_demo_users,
    update_profile,
)
from services.labs_service import module2_lab
from services.labs_service.module3_lab import rag_platform
from services.labs_service.router import router as labs_router
from services.platform_ops import observability
from services.shared.config import get_settings
from services.shared.database import check_mongodb_health, close_mongodb, init_mongodb
from services.shared.logging_utils import configure_logging, register_exception_handlers
from services.shared.schemas import HealthResponse, TokenUser
from services.shared.security import get_current_user

logger = configure_logging("voicemate_local")
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        db_info = await init_mongodb()
        logger.info("DB initialized: backend=%s", db_info.get("active_backend"))
        await seed_demo_users()
        rag_platform.ensure_default_corpus_indexed()
    except Exception as exc:
        logger.warning("Startup initialization note: %s", exc)
    yield
    await close_mongodb()


app = FastAPI(
    title="VoiceMate AI — Six-Module Generative AI Platform (Local Unified Server)",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
register_exception_handlers(app)

_rate_buckets: Dict[str, deque] = defaultdict(deque)


@app.middleware("http")
async def correlation_and_rate_limit(request: Request, call_next):
    cid = request.headers.get("X-Correlation-ID") or uuid.uuid4().hex[:12]
    if request.url.path not in ("/health", "/api/v1/health", "/docs", "/openapi.json"):
        client_ip = request.client.host if request.client else "unknown"
        now = time.time()
        bucket = _rate_buckets[client_ip]
        while bucket and now - bucket[0] > 60.0:
            bucket.popleft()
        if len(bucket) >= settings.RATE_LIMIT_REQUESTS_PER_MINUTE:
            return JSONResponse(status_code=429, content={"error": {"code": "RATE_LIMITED", "message": "Too many requests."}})
        bucket.append(now)

    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Correlation-ID"] = cid
    if request.url.path.startswith("/api/"):
        observability.record_trace(
            route=request.url.path,
            provider="voicemate_unified",
            model="http_gateway",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            status="ok" if response.status_code < 400 else "error",
            error_type=None if response.status_code < 400 else f"HTTP_{response.status_code}",
            correlation_id=cid,
        )
    return response


app.include_router(labs_router)
app.include_router(ai_platform_router)

# Auth & Registry routes directly mounted under /api/v1/*
app.post("/api/v1/auth/register", status_code=201)(register)
app.post("/api/v1/auth/login")(login)
app.post("/api/v1/auth/refresh")(refresh_tokens)
app.post("/api/v1/auth/logout")(logout)
app.get("/api/v1/auth/me")(get_me)
app.put("/api/v1/auth/profile")(update_profile)
app.post("/api/v1/auth/history", status_code=201)(record_history)
app.get("/api/v1/auth/history")(get_history)
app.get("/api/v1/history")(get_history)
app.get("/api/v1/documents")(list_user_documents)
app.get("/api/v1/auth/mentor/students")(mentor_students)
app.get("/api/v1/auth/admin/users")(admin_list_users)
app.patch("/api/v1/auth/admin/users/{user_id}")(admin_update_user)
app.post("/api/v1/auth/forgot-password/request")(request_password_reset)
app.post("/api/v1/auth/forgot-password/confirm")(confirm_password_reset)
app.post("/api/v1/auth/forgot-password")(forgot_password)
app.get("/api/v1/models/registry")(get_model_registry)
app.get("/api/v1/admin/analytics")(admin_analytics)


@app.get("/health", response_model=HealthResponse)
@app.get("/api/v1/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    db_h = await check_mongodb_health()
    return HealthResponse(
        status="ok" if db_h["active_backend"] else "degraded",
        service="voicemate_unified_local",
        dependencies={
            "active_backend": db_h["active_backend"],
            "mongodb": db_h["mongodb_status"],
            "encoder_ckpt": "ready" if os.path.exists("checkpoints/encoder_best.pt") else "missing",
            "decoder_ckpt": "ready" if os.path.exists("checkpoints/decoder_best.pt") else "missing",
            "seq2seq_ckpt": "ready" if os.path.exists("checkpoints/seq2seq_best.pt") else "missing",
            "vector_store": rag_platform.store.backend_id,
        },
    )


@app.get("/api/v1/health/database")
async def db_health() -> dict:
    return await check_mongodb_health()


# Legacy /api/v1/module2/* endpoints backed by real PyTorch checkpoints
class _M2Text(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


class _M2Gen(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=500)
    max_new_tokens: int = Field(default=32, ge=1, le=128)
    temperature: float = Field(default=0.8, ge=0.05, le=2.0)
    top_k: int = Field(default=20, ge=0, le=100)
    top_p: float = Field(default=0.9, ge=0.1, le=1.0)


@app.post("/api/v1/module2/classify")
@app.post("/api/ai/classify")
async def m2_classify(payload: _M2Text, current_user: TokenUser = Depends(get_current_user)) -> dict:
    models = module2_lab._load_models()
    if "encoder" not in models:
        raise HTTPException(status_code=503, detail={"code": "MODEL_MISSING", "message": "Encoder checkpoint missing."})
    model, tok, classes, cfg = models["encoder"]
    ml = int(cfg.get("max_len", 48))
    ids = torch.tensor([tok.pad(tok.encode(payload.text, max_len=ml), ml)], dtype=torch.long)
    with torch.no_grad():
        probs = F.softmax(model(ids), dim=-1)[0]
    idx = int(probs.argmax().item())
    return {
        "predicted_class": classes[idx],
        "confidence": float(probs[idx].item()),
        "probabilities": {c: float(probs[i].item()) for i, c in enumerate(classes)},
    }


@app.post("/api/v1/module2/generate")
async def m2_generate(payload: _M2Gen, current_user: TokenUser = Depends(get_current_user)) -> dict:
    models = module2_lab._load_models()
    if "decoder" not in models:
        raise HTTPException(status_code=503, detail={"code": "MODEL_MISSING", "message": "Decoder checkpoint missing."})
    model, tok, _ = models["decoder"]
    ids = torch.tensor([tok.encode(payload.prompt, max_len=model.max_len, add_eos=False)], dtype=torch.long)
    out = model.generate(ids, max_new_tokens=payload.max_new_tokens, temperature=payload.temperature, top_k=payload.top_k, top_p=payload.top_p)
    return {"generated_text": tok.decode(out[0].tolist())}


@app.post("/api/v1/module2/simplify")
@app.post("/api/ai/simplify")
async def m2_simplify(payload: _M2Text, current_user: TokenUser = Depends(get_current_user)) -> dict:
    models = module2_lab._load_models()
    if "seq2seq" not in models:
        raise HTTPException(status_code=503, detail={"code": "MODEL_MISSING", "message": "Seq2Seq checkpoint missing."})
    model, tok, _ = models["seq2seq"]
    ids = torch.tensor([tok.pad(tok.encode(payload.text, max_len=model.max_len), model.max_len)], dtype=torch.long)
    out = model.simplify(ids, max_new_tokens=36)
    return {"simplified_text": tok.decode(out[0].tolist())}


@app.get("/api/v1/module2/metrics")
async def m2_metrics(current_user: TokenUser = Depends(get_current_user)) -> dict:
    return module2_lab.get_training_lifecycle()["real_training_curves"]


# Legacy /api/v1/module3/* compatibility routed to LocalRAGPlatform
class _RAGReq(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=15)
    similarity_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    document_filter: str = ""


@app.get("/api/v1/module3/documents")
async def m3_compat_docs(current_user: TokenUser = Depends(get_current_user)) -> dict:
    rag_platform.ensure_default_corpus_indexed()
    return {"documents": rag_platform.store.list_documents("default", owner_id=current_user.user_id)}


@app.post("/api/v1/module3/upload")
@app.post("/api/rag/upload")
async def m3_compat_upload(
    file: UploadFile = File(...),
    chunk_size: int = Form(default=500),
    chunk_overlap: int = Form(default=80),
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    raw = await file.read()
    try:
        return rag_platform.ingest_document(
            os.path.basename(file.filename or "doc.txt"), raw, current_user.user_id, "default", chunk_size, chunk_overlap
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"code": "INGEST_ERROR", "message": str(exc)})


@app.post("/api/v1/module3/query")
@app.post("/api/rag/query")
async def m3_compat_query(payload: _RAGReq, current_user: TokenUser = Depends(get_current_user)) -> dict:
    return rag_platform.rag_query(
        payload.question, "default", payload.top_k, payload.similarity_threshold, payload.document_filter, current_user.user_id
    )


@app.get("/api/v1/module3/evaluation")
async def m3_compat_eval(current_user: TokenUser = Depends(get_current_user)) -> dict:
    return rag_platform.run_evaluation(top_k=5)


@app.get("/api/v1/module4/metrics")
async def m4_compat_metrics(current_user: TokenUser = Depends(get_current_user)) -> dict:
    import json
    p = "evaluation/model_comparison.json"
    if not os.path.exists(p):
        raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": "Comparison JSON missing."})
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/v1/module4/comparisons")
async def m4_compat_comparisons(current_user: TokenUser = Depends(get_current_user)) -> dict:
    import json
    p = "data/results/module4_heldout_comparisons.json"
    if not os.path.exists(p):
        return {"examples": []}
    with open(p, "r", encoding="utf-8") as f:
        return {"examples": json.load(f)}


if __name__ == "__main__":
    uvicorn.run("run_local:app", host="127.0.0.1", port=8000, reload=False)
