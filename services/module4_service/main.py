"""Module 4 FastAPI Microservice: Offline Open-Source Inference, Held-Out Comparisons & Real Listener Ratings."""
import json
import os
from datetime import datetime, timezone
from typing import Dict

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from ml.module4.download_model import (
    get_module4_environment_status,
    validate_lora_adapter,
    validate_offline_model,
)

from backend.app.providers import provider_registry
from services.shared.config import get_settings
from services.shared.database import get_database
from services.shared.logging_utils import configure_logging, register_exception_handlers
from services.shared.schemas import HealthResponse, TokenUser
from services.shared.security import get_current_user

logger = configure_logging("module4_service")
settings = get_settings()

app = FastAPI(title="VoiceMate AI - Module 4 Offline AI Service", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
register_exception_handlers(app)

COMPARISONS_PATH = "data/results/module4_heldout_comparisons.json"
METRICS_PATH = "data/results/module4_training_metrics.json"


class ExplainRequest(BaseModel):
    text: str = Field(..., min_length=5, max_length=2000)
    use_finetuned: bool = True
    allow_cloud_fallback: bool = False


SPOKEN_SIMPLIFICATION_SYSTEM_PROMPT = (
    "You are VoiceMate AI's Accessibility Spoken Simplifier for visually impaired learners. "
    "Rewrite or explain the user's input in clear, natural, spoken-friendly language suited for screen readers and text-to-speech. "
    "Rules: "
    "1) Preserve the exact meaning, factual accuracy, and important technical terminology (briefly define complex terms in plain words instead of omitting them). "
    "2) Use short, well-paced sentences with no markdown tables, emojis, ASCII diagrams, or raw formatting symbols. "
    "3) If the input is a short question, answer it clearly in 2 to 4 spoken sentences; if it is a dense passage, turn it into an intuitive spoken explanation."
)


class RatingRequest(BaseModel):
    example_id: int = Field(..., ge=1)
    base_clarity_rating: int = Field(..., ge=1, le=5)
    finetuned_clarity_rating: int = Field(..., ge=1, le=5)


_model_cache: Dict[str, object] = {}


def _load_offline_model(use_finetuned: bool):
    local_dir = settings.OFFLINE_MODEL_LOCAL_DIR
    adapter_dir = settings.OFFLINE_ADAPTER_DIR
    model_check = validate_offline_model(local_dir)
    if not model_check["available"]:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "OFFLINE_MODEL_MISSING",
                "message": get_module4_environment_status()["message"],
            },
        )

    adapter_check = validate_lora_adapter(adapter_dir, settings.OFFLINE_MODEL_ID)
    use_adapter = bool(use_finetuned and adapter_check["available"] and adapter_check["compatible"])
    cache_key = "finetuned" if use_adapter else "base"
    if cache_key not in _model_cache:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise HTTPException(
                status_code=503,
                detail={"code": "DEPENDENCY_MISSING", "message": "transformers is not installed in this environment."},
            ) from exc
        tok = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        base = AutoModelForCausalLM.from_pretrained(local_dir, local_files_only=True)
        if cache_key == "finetuned":
            from peft import PeftModel
            model = PeftModel.from_pretrained(base, adapter_dir, local_files_only=True)
        else:
            model = base
        model.eval()
        _model_cache[cache_key] = (tok, model, cache_key == "finetuned")
    return _model_cache[cache_key]


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="module4_service",
        dependencies={
            "offline_model_local": "ready" if os.path.exists(settings.OFFLINE_MODEL_LOCAL_DIR) else "missing",
            "lora_adapter": "ready" if os.path.exists(settings.OFFLINE_ADAPTER_DIR) else "missing",
        },
    )


@app.get("/api/v1/module4/status")
async def module4_status(current_user: TokenUser = Depends(get_current_user)) -> dict:
    return get_module4_environment_status()


def _simplify_locally(text: str, use_finetuned: bool) -> dict:
    tok, model, adapter_loaded = _load_offline_model(use_finetuned)
    prompt = f"Simplify for a visually impaired student to listen to:\n{text}\nSimple spoken explanation: "
    inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
    simplified = tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    return {
        "original_text": text,
        "simplified_explanation": simplified or text,
        "model_used": settings.OFFLINE_MODEL_ID,
        "provider_used": "local",
        "offline_mode": True,
        "adapter_loaded": adapter_loaded,
        "tts_audio_ready": True,
        "latency_ms": None,
    }


async def _simplify_via_cloud_fallback(text: str) -> dict:
    """Run spoken simplification via configured cloud providers (Groq -> Gemini -> Cloudflare)."""
    candidates = [
        ("groq", provider_registry.groq, settings.GROQ_DEFAULT_MODEL),
        ("gemini", provider_registry.gemini, settings.GEMINI_FAST_MODEL),
        ("cloudflare", provider_registry.cloudflare, settings.CLOUDFLARE_DEFAULT_MODEL),
    ]
    messages = [
        {"role": "system", "content": SPOKEN_SIMPLIFICATION_SYSTEM_PROMPT},
        {"role": "user", "content": f"Simplify or explain this for spoken audio:\n\n{text}"},
    ]
    errors = []
    for name, provider, model_id in candidates:
        if not getattr(provider, "is_configured", False):
            errors.append(f"{name}: not configured")
            continue
        try:
            resp = await provider.generate(
                messages=messages,
                model_id=model_id,
                max_tokens=320,
                temperature=0.25,
            )
            cleaned = (resp.content or "").strip()
            if resp.error or not cleaned:
                err_reason = resp.error or "empty response"
                logger.warning("Module 4 cloud fallback provider=%s failed: %s", name, err_reason)
                errors.append(f"{name}: {err_reason}")
                continue
            return {
                "original_text": text,
                "simplified_explanation": cleaned,
                "model_used": resp.model_id or model_id,
                "provider_used": resp.provider or name,
                "offline_mode": False,
                "adapter_loaded": False,
                "tts_audio_ready": True,
                "latency_ms": resp.latency_ms,
            }
        except Exception as exc:
            logger.warning("Module 4 cloud fallback provider=%s exception: %s", name, type(exc).__name__)
            errors.append(f"{name}: {type(exc).__name__}")

    raise HTTPException(
        status_code=503,
        detail={
            "code": "CLOUD_FALLBACK_UNAVAILABLE",
            "message": "No configured cloud fallback provider succeeded. Check provider API keys or quotas.",
            "provider_errors": errors,
        },
    )


async def _run_unified_simplification(text: str, use_finetuned: bool, allow_cloud_fallback: bool) -> dict:
    env = get_module4_environment_status()
    local_ready = bool(env["model_available"] and env["runtime_available"] and torch is not None)
    if local_ready:
        return _simplify_locally(text, use_finetuned)
    if allow_cloud_fallback:
        return await _simplify_via_cloud_fallback(text)
    raise HTTPException(
        status_code=503,
        detail={
            "code": "OFFLINE_MODEL_MISSING",
            "message": env["message"],
        },
    )


@app.post("/api/v1/module4/explain")
async def explain_offline(
    payload: ExplainRequest,
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    return await _run_unified_simplification(
        text=payload.text,
        use_finetuned=payload.use_finetuned,
        allow_cloud_fallback=payload.allow_cloud_fallback,
    )


@app.get("/api/v1/module4/comparisons")
async def get_comparisons(current_user: TokenUser = Depends(get_current_user)) -> dict:
    if not os.path.exists(COMPARISONS_PATH):
        return {"examples": []}
    with open(COMPARISONS_PATH, "r", encoding="utf-8") as f:
        examples = json.load(f)

    # Aggregate real listener ratings from MongoDB (never fabricate ratings)
    ratings_by_id: Dict[int, list] = {}
    try:
        db = get_database()
        async for doc in db["module4_ratings"].find():
            ex_id = int(doc["example_id"])
            ratings_by_id.setdefault(ex_id, []).append(doc)
    except Exception:
        pass

    enriched = []
    for ex in examples:
        ex_ratings = ratings_by_id.get(ex["id"], [])
        count = len(ex_ratings)
        avg_base = sum(r["base_clarity_rating"] for r in ex_ratings) / count if count else None
        avg_ft = sum(r["finetuned_clarity_rating"] for r in ex_ratings) / count if count else None
        enriched.append(
            {
                **ex,
                "avg_base_clarity": avg_base,
                "avg_finetuned_clarity": avg_ft,
                "rating_count": count,
            }
        )
    return {"examples": enriched}


@app.post("/api/v1/module4/ratings", status_code=201)
async def submit_rating(
    payload: RatingRequest,
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    db = get_database()
    await db["module4_ratings"].insert_one(
        {
            "example_id": payload.example_id,
            "user_id": current_user.user_id,
            "base_clarity_rating": payload.base_clarity_rating,
            "finetuned_clarity_rating": payload.finetuned_clarity_rating,
            "created_at": datetime.now(timezone.utc),
        }
    )
    return {"message": "Rating recorded."}


@app.get("/api/v1/module4/metrics")
async def get_metrics(current_user: TokenUser = Depends(get_current_user)) -> dict:
    path = "experiments/module4_comparison.json" if os.path.exists("experiments/module4_comparison.json") else METRICS_PATH
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail={"code": "METRICS_NOT_FOUND", "message": "Module 4 training metrics not found."})
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    try:
        db = get_database()
        now = datetime.now(timezone.utc)
        await db["model_registry"].update_one(
            {"version": "module4_offline_lora_best"},
            {"$set": {"module": "module4", "model": settings.OFFLINE_MODEL_ID, "status": "active", "updated_at": now}, "$setOnInsert": {"created_at": now}},
            upsert=True,
        )
        await db["training_experiments"].update_one(
            {"architecture": "Qwen2.5-0.5B-LoRA"},
            {"$set": {**{k: v for k, v in data.items() if k != "examples"}, "updated_at": now}, "$setOnInsert": {"created_at": now}},
            upsert=True,
        )
    except Exception:
        pass
    return data
