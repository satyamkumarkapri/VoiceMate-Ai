"""Authentication, Role Management, Profile, Model Registry, and Learning History Service."""
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
import os
import secrets
from typing import Any, Dict, List, Optional
import uuid

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from services.auth_service.schemas import (
    AccessibilityPreferences,
    AuthResponse,
    LearningHistoryItem,
    LoginRequest,
    ProfileUpdateRequest,
    RefreshRequest,
    RegisterRequest,
    RoleUpdateRequest,
    UserPublic,
)
from services.shared.config import get_settings
from services.shared.database import (
    check_mongodb_health,
    close_mongodb,
    ensure_database_ready,
    init_mongodb,
)
from services.shared.logging_utils import configure_logging, register_exception_handlers
from services.shared.schemas import HealthResponse, TokenUser, UserRole
from services.shared.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    get_current_user,
    hash_password,
    require_roles,
    verify_password,
)

logger = configure_logging("auth_service")


def _module_installed(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _read_json_safe(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _hash_reset_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _serialize_user(doc: dict) -> UserPublic:
    return UserPublic(
        id=str(doc["_id"]),
        email=doc["email"],
        full_name=doc["full_name"],
        role=UserRole(doc["role"]),
        is_active=doc.get("is_active", True),
        accessibility=AccessibilityPreferences(**doc.get("accessibility", {})),
        created_at=doc.get("created_at", datetime.now(timezone.utc)),
    )


async def seed_demo_users() -> None:
    settings = get_settings()
    if settings.APP_ENV.lower() == "production" or not settings.SEED_DEMO_USERS:
        return
    db = await ensure_database_ready()
    users = db["users"]
    demo_accounts = [
        (settings.DEMO_STUDENT_EMAIL, settings.DEMO_STUDENT_PASSWORD, "Aarav Sharma (Student)", UserRole.STUDENT),
        (settings.DEMO_MENTOR_EMAIL, settings.DEMO_MENTOR_PASSWORD, "Dr. Meera Nair (Mentor)", UserRole.MENTOR),
        (settings.DEMO_ADMIN_EMAIL, settings.DEMO_ADMIN_PASSWORD, "VoiceMate Admin", UserRole.ADMIN),
    ]
    for email, password, full_name, role in demo_accounts:
        existing = await users.find_one({"email": email.lower()})
        if not existing:
            uid = str(uuid.uuid4())
            now = datetime.now(timezone.utc)
            a11y_dict = AccessibilityPreferences().model_dump()
            await users.insert_one(
                {
                    "_id": uid,
                    "email": email.lower(),
                    "password_hash": hash_password(password),
                    "full_name": full_name,
                    "role": role.value,
                    "is_active": True,
                    "accessibility": a11y_dict,
                    "created_at": now,
                    "updated_at": now,
                }
            )
            await db["user_profiles"].update_one(
                {"user_id": uid},
                {
                    "$setOnInsert": {
                        "user_id": uid,
                        "email": email.lower(),
                        "full_name": full_name,
                        "role": role.value,
                        "accessibility": a11y_dict,
                        "created_at": now,
                        "updated_at": now,
                    }
                },
                upsert=True,
            )
            logger.info("Seeded demo %s account: %s", role.value, email)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await init_mongodb()
        await seed_demo_users()
    except Exception as exc:
        logger.warning("Startup DB initialization warning: %s", exc)
    yield
    await close_mongodb()


app = FastAPI(title="VoiceMate AI - Auth Service", version="2.0.0", lifespan=lifespan)
settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
register_exception_handlers(app)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    db_health = await check_mongodb_health()
    return HealthResponse(
        status="ok" if db_health["status"] in ("healthy", "degraded") else "degraded",
        service="auth_service",
        dependencies={
            "mongodb": db_health["mongodb_status"],
            "active_backend": db_health["active_backend"],
        },
    )


def _set_auth_cookies(response: Response, access_token: str, refresh_token: str) -> None:
    is_prod = settings.is_production
    response.set_cookie(
        key="voicemate_access_token",
        value=access_token,
        httponly=True,
        secure=is_prod,
        samesite="lax",
        max_age=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )
    response.set_cookie(
        key="voicemate_refresh_token",
        value=refresh_token,
        httponly=True,
        secure=is_prod,
        samesite="lax",
        max_age=settings.REFRESH_TOKEN_EXPIRE_DAYS * 86400,
    )


@app.post("/auth/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
async def register(payload: RegisterRequest, response: Response) -> AuthResponse:
    db = await ensure_database_ready()
    email = payload.email.strip().lower()
    if "@" not in email or "." not in email.split("@")[-1]:
        raise HTTPException(status_code=422, detail={"code": "INVALID_EMAIL", "message": "Invalid email address."})

    # SECURITY FIX: prevent unauthenticated self-escalation to mentor/admin
    assigned_role = payload.role if settings.ALLOW_SELF_ROLE_REGISTRATION else UserRole.STUDENT

    existing = await db["users"].find_one({"email": email})
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "EMAIL_EXISTS", "message": "An account with this email already exists."},
        )

    user_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc)
    a11y_dict = AccessibilityPreferences().model_dump()
    user_doc = {
        "_id": user_id,
        "email": email,
        "password_hash": hash_password(payload.password),
        "full_name": payload.full_name.strip(),
        "role": assigned_role.value,
        "is_active": True,
        "accessibility": a11y_dict,
        "created_at": now,
        "updated_at": now,
    }
    await db["users"].insert_one(user_doc)
    await db["user_profiles"].insert_one(
        {
            "user_id": user_id,
            "email": email,
            "full_name": user_doc["full_name"],
            "role": assigned_role.value,
            "accessibility": a11y_dict,
            "created_at": now,
            "updated_at": now,
        }
    )

    access_token = create_access_token(user_id, email, assigned_role, user_doc["full_name"])
    refresh_token = create_refresh_token(user_id, email, assigned_role, user_doc["full_name"])
    await db["refresh_tokens"].insert_one(
        {"token": refresh_token, "user_id": user_id, "revoked": False, "created_at": datetime.now(timezone.utc)}
    )
    _set_auth_cookies(response, access_token, refresh_token)
    logger.info("Registered new user id=%s role=%s", user_id, assigned_role.value)
    return AuthResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_in_minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES,
        user=_serialize_user(user_doc),
    )


@app.post("/auth/login", response_model=AuthResponse)
async def login(payload: LoginRequest, response: Response) -> AuthResponse:
    db = await ensure_database_ready()
    email = payload.email.strip().lower()
    user_doc = await db["users"].find_one({"email": email})
    if not user_doc or not verify_password(payload.password, user_doc["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "INVALID_CREDENTIALS", "message": "Invalid email or password."},
        )
    if not user_doc.get("is_active", True):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"code": "ACCOUNT_DISABLED", "message": "This account is disabled."},
        )

    role = UserRole(user_doc["role"])
    access_token = create_access_token(str(user_doc["_id"]), email, role, user_doc["full_name"])
    refresh_token = create_refresh_token(str(user_doc["_id"]), email, role, user_doc["full_name"])
    await db["refresh_tokens"].insert_one(
        {"token": refresh_token, "user_id": str(user_doc["_id"]), "revoked": False, "created_at": datetime.now(timezone.utc)}
    )
    _set_auth_cookies(response, access_token, refresh_token)
    logger.info("User logged in id=%s role=%s", user_doc["_id"], role.value)
    return AuthResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_in_minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES,
        user=_serialize_user(user_doc),
    )


@app.post("/auth/refresh", response_model=AuthResponse)
async def refresh_tokens(request: Request, response: Response, payload: RefreshRequest = RefreshRequest()) -> AuthResponse:
    token = payload.refresh_token or request.cookies.get("voicemate_refresh_token")
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "REFRESH_REQUIRED", "message": "Refresh token is required."},
        )
    token_user = decode_token(token, expected_type="refresh")
    db = await ensure_database_ready()
    stored = await db["refresh_tokens"].find_one({"token": token, "revoked": False})
    if not stored:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "TOKEN_REVOKED", "message": "Refresh token is invalid or revoked."},
        )
    user_doc = await db["users"].find_one({"_id": token_user.user_id})
    if not user_doc:
        raise HTTPException(status_code=404, detail={"code": "USER_NOT_FOUND", "message": "User not found."})

    # Rotate refresh token
    await db["refresh_tokens"].update_one({"token": token}, {"$set": {"revoked": True}})
    role = UserRole(user_doc["role"])
    new_access = create_access_token(str(user_doc["_id"]), user_doc["email"], role, user_doc["full_name"])
    new_refresh = create_refresh_token(str(user_doc["_id"]), user_doc["email"], role, user_doc["full_name"])
    await db["refresh_tokens"].insert_one(
        {"token": new_refresh, "user_id": str(user_doc["_id"]), "revoked": False, "created_at": datetime.now(timezone.utc)}
    )
    _set_auth_cookies(response, new_access, new_refresh)
    return AuthResponse(
        access_token=new_access,
        refresh_token=new_refresh,
        expires_in_minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES,
        user=_serialize_user(user_doc),
    )


@app.post("/auth/logout")
async def logout(request: Request, response: Response, payload: RefreshRequest = RefreshRequest()) -> dict:
    token = payload.refresh_token or request.cookies.get("voicemate_refresh_token")
    if token:
        db = await ensure_database_ready()
        await db["refresh_tokens"].update_one({"token": token}, {"$set": {"revoked": True}})
    response.delete_cookie("voicemate_access_token")
    response.delete_cookie("voicemate_refresh_token")
    return {"message": "Logged out successfully."}


@app.get("/auth/me", response_model=UserPublic)
@app.get("/users/me", response_model=UserPublic)
async def get_me(current_user: TokenUser = Depends(get_current_user)) -> UserPublic:
    db = await ensure_database_ready()
    user_doc = await db["users"].find_one({"_id": current_user.user_id})
    if not user_doc:
        raise HTTPException(status_code=404, detail={"code": "USER_NOT_FOUND", "message": "User not found."})
    return _serialize_user(user_doc)


@app.put("/auth/profile", response_model=UserPublic)
async def update_profile(
    payload: ProfileUpdateRequest,
    current_user: TokenUser = Depends(get_current_user),
) -> UserPublic:
    db = await ensure_database_ready()
    updates: Dict[str, Any] = {}
    if payload.full_name is not None:
        updates["full_name"] = payload.full_name.strip()
    if payload.accessibility is not None:
        updates["accessibility"] = payload.accessibility.model_dump()
    if updates:
        updates["updated_at"] = datetime.now(timezone.utc)
        await db["users"].update_one({"_id": current_user.user_id}, {"$set": updates})
        await db["user_profiles"].update_one({"user_id": current_user.user_id}, {"$set": updates}, upsert=True)
    user_doc = await db["users"].find_one({"_id": current_user.user_id})
    return _serialize_user(user_doc)


@app.get("/documents")
async def list_user_documents(
    limit: int = 50,
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    db = await ensure_database_ready()
    cursor = db["documents"].find({"user_id": current_user.user_id}).sort("created_at", -1).limit(min(limit, 200))
    docs = []
    async for doc in cursor:
        doc["id"] = str(doc.pop("_id"))
        docs.append(doc)
    return {"documents": docs, "total": len(docs)}


@app.post("/auth/history", response_model=LearningHistoryItem, status_code=201)
async def record_history(
    item: LearningHistoryItem,
    current_user: TokenUser = Depends(get_current_user),
) -> LearningHistoryItem:
    db = await ensure_database_ready()
    doc = item.model_dump()
    doc["_id"] = str(uuid.uuid4())
    doc["user_id"] = current_user.user_id
    doc["created_at"] = datetime.now(timezone.utc)
    await db["learning_history"].insert_one(doc)
    doc["id"] = doc["_id"]
    return LearningHistoryItem(**doc)


@app.get("/auth/history", response_model=List[LearningHistoryItem])
@app.get("/history", response_model=List[LearningHistoryItem])
async def get_history(
    limit: int = 50,
    current_user: TokenUser = Depends(get_current_user),
) -> List[LearningHistoryItem]:
    db = await ensure_database_ready()
    cursor = db["learning_history"].find({"user_id": current_user.user_id}).sort("created_at", -1).limit(min(limit, 200))
    items = []
    async for doc in cursor:
        doc["id"] = str(doc["_id"])
        items.append(LearningHistoryItem(**doc))
    return items


@app.get("/auth/mentor/students")
async def mentor_students(
    current_user: TokenUser = Depends(require_roles([UserRole.MENTOR, UserRole.ADMIN])),
) -> dict:
    db = await ensure_database_ready()
    students = []
    async for doc in db["users"].find({"role": UserRole.STUDENT.value}):
        count = await db["learning_history"].count_documents({"user_id": str(doc["_id"])})
        students.append(
            {
                "id": str(doc["_id"]),
                "email": doc["email"],
                "full_name": doc["full_name"],
                "activity_count": count,
                "created_at": doc.get("created_at"),
            }
        )
    return {"students": students, "total": len(students)}


@app.get("/auth/admin/users")
async def admin_list_users(
    current_user: TokenUser = Depends(require_roles([UserRole.ADMIN])),
) -> dict:
    db = await ensure_database_ready()
    users_list = []
    async for doc in db["users"].find():
        users_list.append(_serialize_user(doc).model_dump())
    return {"users": users_list, "total": len(users_list)}


class ForgotPasswordInitRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=120)


class ForgotPasswordConfirmRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=120)
    reset_token: str = Field(..., min_length=16, max_length=256)
    new_password: str = Field(..., min_length=8, max_length=128)


class ForgotPasswordLegacyRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=120)
    new_password: str = Field(..., min_length=8, max_length=128)
    reset_token: Optional[str] = None


@app.post("/auth/forgot-password/request")
async def request_password_reset(payload: ForgotPasswordInitRequest) -> dict:
    """Issue a single-use expiring password reset token (stored hashed)."""
    db = await ensure_database_ready()
    email = payload.email.strip().lower()
    user_doc = await db["users"].find_one({"email": email})
    resp: Dict[str, Any] = {
        "message": "If an account with that email exists, password reset instructions have been queued."
    }
    if user_doc:
        raw_token = secrets.token_urlsafe(32)
        now = datetime.now(timezone.utc)
        expires_at = now + timedelta(minutes=settings.PASSWORD_RESET_EXPIRE_MINUTES)
        await db["password_reset_tokens"].insert_one(
            {
                "_id": str(uuid.uuid4()),
                "user_id": str(user_doc["_id"]),
                "email": email,
                "token_hash": _hash_reset_token(raw_token),
                "used": False,
                "created_at": now,
                "expires_at": expires_at,
            }
        )
        # Never expose reset token in production or unless explicitly enabled for local dev testing
        if not settings.is_production and settings.DEV_RETURN_RESET_TOKEN:
            resp["dev_reset_token"] = raw_token
            resp["expires_at"] = expires_at.isoformat()
    return resp


@app.post("/auth/forgot-password/confirm")
async def confirm_password_reset(payload: ForgotPasswordConfirmRequest) -> dict:
    """Reset password ONLY when a valid, unused, unexpired token is presented."""
    db = await ensure_database_ready()
    email = payload.email.strip().lower()
    token_hash = _hash_reset_token(payload.reset_token.strip())
    rec = await db["password_reset_tokens"].find_one(
        {"email": email, "token_hash": token_hash, "used": False}
    )
    if not rec:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "INVALID_RESET_TOKEN", "message": "Invalid or already used password reset token."},
        )
    exp = rec.get("expires_at")
    if isinstance(exp, str):
        exp = datetime.fromisoformat(exp)
    if exp and exp.tzinfo is None:
        exp = exp.replace(tzinfo=timezone.utc)
    if not exp or exp < datetime.now(timezone.utc):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "RESET_TOKEN_EXPIRED", "message": "Password reset token has expired."},
        )
    await db["users"].update_one(
        {"_id": rec["user_id"]},
        {"$set": {"password_hash": hash_password(payload.new_password), "updated_at": datetime.now(timezone.utc)}},
    )
    await db["password_reset_tokens"].update_one({"_id": rec["_id"]}, {"$set": {"used": True}})
    await db["refresh_tokens"].delete_many({"user_id": rec["user_id"]})
    return {"message": "Password updated successfully. Please log in with your new password."}


@app.post("/auth/forgot-password")
async def forgot_password(payload: ForgotPasswordLegacyRequest) -> dict:
    """Closed legacy direct reset: requires a verified reset_token."""
    if not payload.reset_token:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "RESET_TOKEN_REQUIRED",
                "message": "Direct unverified password resets are disabled. Use /auth/forgot-password/request and /auth/forgot-password/confirm.",
            },
        )
    return await confirm_password_reset(
        ForgotPasswordConfirmRequest(
            email=payload.email,
            reset_token=payload.reset_token,
            new_password=payload.new_password,
        )
    )


@app.get("/admin/analytics")
async def admin_analytics(
    current_user: TokenUser = Depends(require_roles([UserRole.ADMIN])),
) -> dict:
    db = await ensure_database_ready()
    return {
        "users_count": await db["users"].count_documents({}),
        "documents_count": await db["documents"].count_documents({}),
        "learning_history_count": await db["learning_history"].count_documents({}),
        "voice_sessions_count": await db["voice_sessions"].count_documents({}),
        "feedback_count": await db["feedback"].count_documents({}),
        "experiments_count": await db["training_experiments"].count_documents({}),
        "prompt_versions_count": await db["prompt_versions"].count_documents({}),
    }


@app.get("/models/registry")
async def get_model_registry(current_user: TokenUser = Depends(get_current_user)) -> dict:
    """Return live model availability & metrics read directly from disk artifacts (zero hardcoded metrics)."""
    enc_metrics = _read_json_safe("experiments/encoder_optimized.json") or _read_json_safe("data/results/module2_encoder_metrics.json")
    dec_metrics = _read_json_safe("data/results/module2_decoder_metrics.json")
    s2s_metrics = _read_json_safe("data/results/module2_seq2seq_metrics.json")
    rag_metrics = _read_json_safe("data/results/module3_rag_evaluation.json")
    m4_comp = _read_json_safe("evaluation/model_comparison.json")

    has_transformers = _module_installed("transformers")
    has_ocr = _module_installed("rapidocr_onnxruntime")
    has_chroma = _module_installed("chromadb")
    has_st = _module_installed("sentence_transformers")
    has_peft = _module_installed("peft")

    m1_avail = has_transformers and has_ocr
    enc_avail = os.path.exists("checkpoints/encoder_best.pt")
    dec_avail = os.path.exists("checkpoints/decoder_best.pt")
    s2s_avail = os.path.exists("checkpoints/seq2seq_best.pt")
    local_qwen_avail = os.path.exists(settings.OFFLINE_MODEL_LOCAL_DIR) and has_transformers and has_peft
    gemini_avail = bool(settings.GEMINI_API_KEY)

    def _fmt_enc():
        if not enc_metrics:
            return "No evaluation JSON found on disk"
        acc = enc_metrics.get("test_accuracy")
        f1 = enc_metrics.get("test_f1_macro") or enc_metrics.get("test_f1_weighted")
        return f"Test acc {acc*100:.2f}%, F1 {f1:.4f} (from disk artifact)" if acc is not None else "Metrics file present"

    def _fmt_dec():
        if not dec_metrics:
            return "No evaluation JSON found on disk"
        ppl = dec_metrics.get("test_perplexity")
        return f"Test perplexity {ppl:.2f} (from disk artifact)" if ppl is not None else "Metrics file present"

    def _fmt_s2s():
        if not s2s_metrics:
            return "No evaluation JSON found on disk"
        f1 = s2s_metrics.get("test_unigram_f1")
        return f"Test unigram F1 {f1:.4f} (from disk artifact)" if f1 is not None else "Metrics file present"

    def _fmt_rag():
        if not rag_metrics:
            return "No evaluation JSON found on disk"
        hit = rag_metrics.get("retrieval_hit_rate")
        mrr = rag_metrics.get("mrr")
        nq = rag_metrics.get("total_questions")
        return f"Hit@5 {hit*100:.1f}%, MRR {mrr:.3f} ({nq} Qs, disk artifact)" if hit is not None else "Metrics file present"

    def _fmt_m4():
        if not m4_comp or "module4_offline" not in m4_comp:
            return "No comparison JSON found on disk"
        base_r = m4_comp["module4_offline"]["base"].get("rouge1_accuracy")
        ft_r = m4_comp["module4_offline"]["finetuned"].get("rouge1_accuracy")
        return f"ROUGE-1 {base_r:.4f} -> {ft_r:.4f} (disk artifact)" if base_r is not None and ft_r is not None else "Comparison file present"

    models = [
        {
            "name": "Google Gemini Cloud LLM",
            "version": settings.GEMINI_MODEL,
            "architecture": "Cloud Foundation Model (API)",
            "status": "configured" if gemini_avail else "unconfigured",
            "device": "cloud_api",
            "available": gemini_avail,
            "last_evaluation": "Requires GEMINI_API_KEY & live probe",
            "checkpoint": "External API",
        },
        {
            "name": "Module 1 Multimodal (Flan-T5 + Whisper + BLIP + RapidOCR)",
            "version": "1.0.0",
            "architecture": "Seq2Seq + Whisper-Tiny + BLIP + RapidOCR",
            "status": "ready" if m1_avail else "missing_dependencies",
            "device": "cpu",
            "available": m1_avail,
            "last_evaluation": f"transformers={'ok' if has_transformers else 'missing'}, rapidocr={'ok' if has_ocr else 'missing'}",
            "checkpoint": settings.MODULE1_TEXT_MODEL,
        },
        {
            "name": "Module 2 Encoder-Only Classifier",
            "version": "v2_expanded",
            "architecture": "EncoderClassifierTransformer (PyTorch)",
            "status": "active" if enc_avail else "missing",
            "device": "cpu",
            "available": enc_avail,
            "last_evaluation": _fmt_enc(),
            "checkpoint": "checkpoints/encoder_best.pt",
        },
        {
            "name": "Module 2 Decoder-Only Generator",
            "version": "v2_expanded",
            "architecture": "DecoderLMTransformer (PyTorch)",
            "status": "active" if dec_avail else "missing",
            "device": "cpu",
            "available": dec_avail,
            "last_evaluation": _fmt_dec(),
            "checkpoint": "checkpoints/decoder_best.pt",
        },
        {
            "name": "Module 2 Encoder-Decoder Simplifier",
            "version": "v2_expanded",
            "architecture": "EncoderDecoderSimplifier (PyTorch)",
            "status": "active" if s2s_avail else "missing",
            "device": "cpu",
            "available": s2s_avail,
            "last_evaluation": _fmt_s2s(),
            "checkpoint": "checkpoints/seq2seq_best.pt",
        },
        {
            "name": "Module 3 Grounded RAG",
            "version": "3.0.0",
            "architecture": "Hybrid Sparse (BM25/TF-IDF) + Dense Embeddings + Reranker",
            "status": "active" if (has_chroma and has_st) else "local_sparse_fallback",
            "device": "cpu",
            "available": True,
            "last_evaluation": _fmt_rag(),
            "checkpoint": f"chromadb={'ok' if has_chroma else 'missing'}, st={'ok' if has_st else 'missing'}",
        },
        {
            "name": "Module 4/V Offline Qwen2.5 + LoRA",
            "version": "lora_v1",
            "architecture": "Qwen/Qwen2.5-0.5B-Instruct + PEFT LoRA (r=8)",
            "status": "active" if local_qwen_avail else ("adapter_only" if os.path.exists("checkpoints/offline_lora_best") else "missing"),
            "device": "cpu",
            "available": local_qwen_avail,
            "last_evaluation": _fmt_m4(),
            "checkpoint": "checkpoints/offline_lora_best",
        },
    ]
    return {"models": models}


@app.patch("/auth/admin/users/{user_id}", response_model=UserPublic)
async def admin_update_user(
    user_id: str,
    payload: RoleUpdateRequest,
    current_user: TokenUser = Depends(require_roles([UserRole.ADMIN])),
) -> UserPublic:
    db = await ensure_database_ready()
    updates: Dict[str, Any] = {"role": payload.role.value}
    if payload.is_active is not None:
        updates["is_active"] = payload.is_active
    res = await db["users"].update_one({"_id": user_id}, {"$set": updates})
    if res.matched_count == 0:
        raise HTTPException(status_code=404, detail={"code": "USER_NOT_FOUND", "message": "User not found."})
    user_doc = await db["users"].find_one({"_id": user_id})
    return _serialize_user(user_doc)
