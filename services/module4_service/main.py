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


@app.post("/api/v1/module4/explain")
async def explain_offline(
    payload: ExplainRequest,
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    tok, model, adapter_loaded = _load_offline_model(payload.use_finetuned)
    prompt = f"Simplify for a visually impaired student to listen to:\n{payload.text}\nSimple spoken explanation: "
    inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
    simplified = tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    return {
        "original_text": payload.text,
        "simplified_explanation": simplified or payload.text,
        "model_used": settings.OFFLINE_MODEL_ID,
        "offline_mode": True,
        "adapter_loaded": adapter_loaded,
        "tts_audio_ready": True,
    }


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
