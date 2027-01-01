"""Module 2 FastAPI Microservice: Custom PyTorch Transformers Inference & Metrics."""
from datetime import datetime, timezone
import json
import os
from typing import Dict

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
try:
    import torch
    import torch.nn.functional as F
    from ml.module2.models import (
        DecoderLMTransformer,
        EncoderClassifierTransformer,
        EncoderDecoderSimplifier,
    )
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    DecoderLMTransformer = None  # type: ignore[assignment,misc]
    EncoderClassifierTransformer = None  # type: ignore[assignment,misc]
    EncoderDecoderSimplifier = None  # type: ignore[assignment,misc]
from ml.module2.tokenizer import EducationalTokenizer
from services.shared.config import get_settings
from services.shared.database import get_database
from services.shared.logging_utils import configure_logging, register_exception_handlers
from services.shared.schemas import HealthResponse, TokenUser, UserRole
from services.shared.security import get_current_user, require_roles
from training.continuous_improvement import approve_feedback, submit_feedback

logger = configure_logging("module2_service")
settings = get_settings()

app = FastAPI(title="VoiceMate AI - Module 2 Custom Transformers", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
register_exception_handlers(app)

CKPT_DIR = "checkpoints" if os.path.exists("checkpoints/encoder_best.pt") else "data/models/module2"
RESULTS_DIR = "data/results"


def _resolve_ckpt(best_name: str, legacy_name: str) -> str:
    best_path = os.path.join("checkpoints", best_name)
    if os.path.exists(best_path):
        return best_path
    return os.path.join("data/models/module2", legacy_name)


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=1000)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=500)
    max_new_tokens: int = Field(default=32, ge=1, le=128)
    temperature: float = Field(default=0.8, ge=0.1, le=2.0)
    top_k: int = Field(default=20, ge=0, le=100)
    top_p: float = Field(default=0.9, ge=0.1, le=1.0)


class SimplifyRequest(BaseModel):
    text: str = Field(..., min_length=5, max_length=2000)


_cache: Dict[str, object] = {}


def _load_encoder():
    if "encoder" not in _cache:
        ckpt_path = _resolve_ckpt("encoder_best.pt", "encoder_classifier.pt")
        tok_path = _resolve_ckpt("encoder_tokenizer.json", "encoder_tokenizer.json")
        if not os.path.exists(ckpt_path) or not os.path.exists(tok_path):
            raise HTTPException(
                status_code=503,
                detail={"code": "MODEL_NOT_TRAINED", "message": "Encoder classifier checkpoint not found."},
            )
        ckpt = torch.load(ckpt_path, map_location="cpu")
        tok = EducationalTokenizer.load(tok_path)
        model = EncoderClassifierTransformer(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        _cache["encoder"] = (model, tok, ckpt["classes"])
    return _cache["encoder"]


def _load_decoder():
    if "decoder" not in _cache:
        ckpt_path = _resolve_ckpt("decoder_best.pt", "decoder_lm.pt")
        tok_path = _resolve_ckpt("decoder_tokenizer.json", "decoder_tokenizer.json")
        if not os.path.exists(ckpt_path) or not os.path.exists(tok_path):
            raise HTTPException(
                status_code=503,
                detail={"code": "MODEL_NOT_TRAINED", "message": "Decoder LM checkpoint not found."},
            )
        ckpt = torch.load(ckpt_path, map_location="cpu")
        tok = EducationalTokenizer.load(tok_path)
        model = DecoderLMTransformer(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        _cache["decoder"] = (model, tok)
    return _cache["decoder"]


def _load_seq2seq():
    if "seq2seq" not in _cache:
        ckpt_path = _resolve_ckpt("seq2seq_best.pt", "seq2seq_simplifier.pt")
        tok_path = _resolve_ckpt("seq2seq_tokenizer.json", "seq2seq_tokenizer.json")
        if not os.path.exists(ckpt_path) or not os.path.exists(tok_path):
            raise HTTPException(
                status_code=503,
                detail={"code": "MODEL_NOT_TRAINED", "message": "Seq2Seq checkpoint not found."},
            )
        ckpt = torch.load(ckpt_path, map_location="cpu")
        tok = EducationalTokenizer.load(tok_path)
        model = EncoderDecoderSimplifier(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        _cache["seq2seq"] = (model, tok)
    return _cache["seq2seq"]


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="module2_service",
        dependencies={
            "encoder_ckpt": "ready" if os.path.exists(_resolve_ckpt("encoder_best.pt", "encoder_classifier.pt")) else "missing",
            "decoder_ckpt": "ready" if os.path.exists(_resolve_ckpt("decoder_best.pt", "decoder_lm.pt")) else "missing",
            "seq2seq_ckpt": "ready" if os.path.exists(_resolve_ckpt("seq2seq_best.pt", "seq2seq_simplifier.pt")) else "missing",
        },
    )


@app.post("/api/v1/module2/classify")
async def classify_query(
    payload: ClassifyRequest,
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    model, tok, classes = _load_encoder()
    max_len = model.pos_enc.pe.size(1)
    ids = torch.tensor([tok.pad(tok.encode(payload.text, max_len=max_len), max_len)], dtype=torch.long)
    with torch.no_grad():
        probs = F.softmax(model(ids), dim=-1)[0]
    idx = int(probs.argmax().item())
    return {
        "predicted_class": classes[idx],
        "confidence": float(probs[idx].item()),
        "probabilities": {c: float(probs[i].item()) for i, c in enumerate(classes)},
    }


@app.post("/api/v1/module2/generate")
async def generate_explanation(
    payload: GenerateRequest,
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    model, tok = _load_decoder()
    ids = torch.tensor([tok.encode(payload.prompt, max_len=model.max_len, add_eos=False)], dtype=torch.long)
    out_ids = model.generate(
        ids,
        max_new_tokens=payload.max_new_tokens,
        temperature=payload.temperature,
        top_k=payload.top_k,
        top_p=payload.top_p,
    )
    return {"generated_text": tok.decode(out_ids[0].tolist())}


@app.post("/api/v1/module2/simplify")
async def simplify_text(
    payload: SimplifyRequest,
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    model, tok = _load_seq2seq()
    ids = torch.tensor([tok.pad(tok.encode(payload.text, max_len=model.max_len), model.max_len)], dtype=torch.long)
    out_ids = model.simplify(ids, max_new_tokens=36)
    return {"simplified_text": tok.decode(out_ids[0].tolist())}


@app.get("/api/v1/module2/metrics")
async def get_metrics(current_user: TokenUser = Depends(get_current_user)) -> dict:
    out = {}
    for key, opt_path, leg_name in [
        ("encoder_only", "experiments/encoder_optimized.json", "module2_encoder_metrics.json"),
        ("decoder_only", "experiments/decoder_optimized.json", "module2_decoder_metrics.json"),
        ("encoder_decoder", "experiments/seq2seq_optimized.json", "module2_seq2seq_metrics.json"),
    ]:
        fpath = opt_path if os.path.exists(opt_path) else os.path.join(RESULTS_DIR, leg_name)
        if os.path.exists(fpath):
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
                out[key] = data
                # Sync experiment summary to MongoDB training_experiments & model_registry
                try:
                    db = get_database()
                    now = datetime.now(timezone.utc)
                    await db["training_experiments"].update_one(
                        {"architecture": data.get("architecture", key), "run_name": data.get("run_name", "optimized")},
                        {"$set": {**{k: v for k, v in data.items() if k != "confusion_matrix"}, "updated_at": now}, "$setOnInsert": {"created_at": now}},
                        upsert=True,
                    )
                    await db["model_registry"].update_one(
                        {"version": f"{key}_best"},
                        {"$set": {"module": "module2", "architecture": data.get("architecture", key), "status": "active", "updated_at": now}, "$setOnInsert": {"created_at": now}},
                        upsert=True,
                    )
                except Exception:
                    pass
        else:
            out[key] = None
    return out


class FeedbackRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    model_output: str = Field(..., min_length=1, max_length=1000)
    expected_label: str = Field(default="Explanation")
    notes: str = ""


@app.get("/api/v1/module2/experiments")
async def get_experiments(current_user: TokenUser = Depends(get_current_user)) -> dict:
    res = {}
    for name, path in [
        ("comparison", "evaluation/model_comparison.json"),
        ("accessibility", "evaluation/accessibility_eval_results.json"),
        ("optuna_encoder", "experiments/optuna_encoder.json"),
    ]:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                res[name] = json.load(f)
        else:
            res[name] = None
    return res


@app.get("/api/v1/module2/feedback")
async def list_feedback(current_user: TokenUser = Depends(require_roles([UserRole.MENTOR, UserRole.ADMIN]))) -> dict:
    path = "evaluation/feedback_queue.json"
    if not os.path.exists(path):
        return {"items": []}
    with open(path, "r", encoding="utf-8") as f:
        return {"items": json.load(f)}


@app.post("/api/v1/module2/feedback", status_code=201)
async def create_feedback(
    payload: FeedbackRequest,
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    item = submit_feedback(payload.question, payload.model_output, payload.expected_label, payload.notes)
    try:
        db = get_database()
        now = datetime.now(timezone.utc)
        await db["feedback"].insert_one({**item, "user_id": current_user.user_id, "updated_at": now})
    except Exception:
        pass
    return item


@app.post("/api/v1/module2/feedback/{feedback_id}/approve")
async def approve_feedback_item(
    feedback_id: str,
    current_user: TokenUser = Depends(require_roles([UserRole.MENTOR, UserRole.ADMIN])),
) -> dict:
    try:
        item = approve_feedback(feedback_id, approved_by=current_user.email)
        try:
            db = get_database()
            await db["feedback"].update_one(
                {"id": feedback_id},
                {"$set": {"status": "approved", "approved_by": current_user.email, "updated_at": datetime.now(timezone.utc)}},
            )
        except Exception:
            pass
        return item
    except KeyError:
        raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": "Feedback item not found."})
