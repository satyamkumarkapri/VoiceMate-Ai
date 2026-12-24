"""Authentication, Role Management, Profile, and Learning History Service."""
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import os
from typing import List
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
from services.shared.database import check_mongo_health, close_mongodb, get_database, init_mongodb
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
    if not settings.SEED_DEMO_USERS:
        return
    db = get_database()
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


app = FastAPI(title="VoiceMate AI - Auth Service", version="1.0.0", lifespan=lifespan)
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
    mongo_status = await check_mongo_health()
    return HealthResponse(
        status="ok" if mongo_status == "healthy" else "degraded",
        service="auth_service",
        dependencies={"mongodb": mongo_status},
    )


def _set_auth_cookies(response: Response, access_token: str, refresh_token: str) -> None:
    is_prod = settings.APP_ENV == "production"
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
    db = get_database()
    email = payload.email.strip().lower()
    if "@" not in email or "." not in email.split("@")[-1]:
        raise HTTPException(status_code=422, detail={"code": "INVALID_EMAIL", "message": "Invalid email address."})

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
        "role": payload.role.value,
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
            "role": payload.role.value,
            "accessibility": a11y_dict,
            "created_at": now,
            "updated_at": now,
        }
    )

    access_token = create_access_token(user_id, email, payload.role, user_doc["full_name"])
    refresh_token = create_refresh_token(user_id, email, payload.role, user_doc["full_name"])
    await db["refresh_tokens"].insert_one(
        {"token": refresh_token, "user_id": user_id, "revoked": False, "created_at": datetime.now(timezone.utc)}
    )
    _set_auth_cookies(response, access_token, refresh_token)
    logger.info("Registered new user id=%s role=%s", user_id, payload.role.value)
    return AuthResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_in_minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES,
        user=_serialize_user(user_doc),
    )


@app.post("/auth/login", response_model=AuthResponse)
async def login(payload: LoginRequest, response: Response) -> AuthResponse:
    db = get_database()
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
    db = get_database()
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
        db = get_database()
        await db["refresh_tokens"].update_one({"token": token}, {"$set": {"revoked": True}})
    response.delete_cookie("voicemate_access_token")
    response.delete_cookie("voicemate_refresh_token")
    return {"message": "Logged out successfully."}


@app.get("/auth/me", response_model=UserPublic)
@app.get("/users/me", response_model=UserPublic)
async def get_me(current_user: TokenUser = Depends(get_current_user)) -> UserPublic:
    db = get_database()
    user_doc = await db["users"].find_one({"_id": current_user.user_id})
    if not user_doc:
        raise HTTPException(status_code=404, detail={"code": "USER_NOT_FOUND", "message": "User not found."})
    return _serialize_user(user_doc)


@app.put("/auth/profile", response_model=UserPublic)
async def update_profile(
    payload: ProfileUpdateRequest,
    current_user: TokenUser = Depends(get_current_user),
) -> UserPublic:
    db = get_database()
    updates = {}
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
    db = get_database()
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
    db = get_database()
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
    db = get_database()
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
    db = get_database()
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
    db = get_database()
    users_list = []
    async for doc in db["users"].find():
        users_list.append(_serialize_user(doc).model_dump())
    return {"users": users_list, "total": len(users_list)}


class ForgotPasswordRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=120)
    new_password: str = Field(..., min_length=8, max_length=128)


@app.post("/auth/forgot-password")
async def forgot_password(payload: ForgotPasswordRequest) -> dict:
    db = get_database()
    email = payload.email.strip().lower()
    user_doc = await db["users"].find_one({"email": email})
    if user_doc:
        await db["users"].update_one(
            {"_id": user_doc["_id"]},
            {"$set": {"password_hash": hash_password(payload.new_password), "updated_at": datetime.now(timezone.utc)}},
        )
    return {"message": "If an account with that email exists, the password has been updated."}


@app.get("/admin/analytics")
async def admin_analytics(
    current_user: TokenUser = Depends(require_roles([UserRole.ADMIN])),
) -> dict:
    db = get_database()
    return {
        "users_count": await db["users"].count_documents({}),
        "documents_count": await db["documents"].count_documents({}),
        "learning_history_count": await db["learning_history"].count_documents({}),
        "voice_sessions_count": await db["voice_sessions"].count_documents({}),
        "feedback_count": await db["feedback"].count_documents({}),
        "experiments_count": await db["training_experiments"].count_documents({}),
    }


@app.get("/models/registry")
async def get_model_registry(current_user: TokenUser = Depends(get_current_user)) -> dict:
    models = [
        {
            "name": "Module 1 Multimodal (Flan-T5 + Whisper + BLIP + RapidOCR)",
            "version": "1.0.0",
            "architecture": "Seq2Seq + Whisper-Tiny + BLIP + RapidOCR",
            "status": "active",
            "device": "cpu",
            "available": True,
            "last_evaluation": "80/80 multimodal cases passed (100% Pydantic valid)",
            "checkpoint": "google/flan-t5-base",
        },
        {
            "name": "Module 2 Encoder-Only Classifier",
            "version": "v2_expanded",
            "architecture": "EncoderClassifierTransformer (3L, d=128, 4H)",
            "status": "active" if os.path.exists("checkpoints/encoder_best.pt") else "missing",
            "device": "cpu",
            "available": os.path.exists("checkpoints/encoder_best.pt"),
            "last_evaluation": "95.63% test accuracy, 0.7755 macro F1",
            "checkpoint": "checkpoints/encoder_best.pt",
        },
        {
            "name": "Module 2 Decoder-Only Generator",
            "version": "v2_expanded",
            "architecture": "DecoderLMTransformer (3L, d=128, 4H)",
            "status": "active" if os.path.exists("checkpoints/decoder_best.pt") else "missing",
            "device": "cpu",
            "available": os.path.exists("checkpoints/decoder_best.pt"),
            "last_evaluation": "90.36 test perplexity",
            "checkpoint": "checkpoints/decoder_best.pt",
        },
        {
            "name": "Module 2 Encoder-Decoder Simplifier",
            "version": "v2_expanded",
            "architecture": "EncoderDecoderSimplifier (2L, d=128, 4H)",
            "status": "active" if os.path.exists("checkpoints/seq2seq_best.pt") else "missing",
            "device": "cpu",
            "available": os.path.exists("checkpoints/seq2seq_best.pt"),
            "last_evaluation": "0.4001 ROUGE-1, 0.3058 semantic similarity",
            "checkpoint": "checkpoints/seq2seq_best.pt",
        },
        {
            "name": "Module 3 Grounded RAG",
            "version": "2.0.0",
            "architecture": "all-MiniLM-L6-v2 + ChromaDB + Hybrid Reranker + Flan-T5",
            "status": "active",
            "device": "cpu",
            "available": True,
            "last_evaluation": "99.0% Recall@5, 0.965 MRR, 89.48% Faithfulness (100 Qs)",
            "checkpoint": "data/chroma_db",
        },
        {
            "name": "Module 4 Offline AI + LoRA",
            "version": "lora_v1",
            "architecture": "Qwen/Qwen2.5-0.5B-Instruct + PEFT LoRA (r=8)",
            "status": "active" if os.path.exists(settings.OFFLINE_MODEL_LOCAL_DIR) else "missing",
            "device": "cpu",
            "available": os.path.exists(settings.OFFLINE_MODEL_LOCAL_DIR),
            "last_evaluation": "0.5358 ROUGE-1 (+148.7% vs base), 0.7463 meaning preservation",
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
    db = get_database()
    updates = {"role": payload.role.value}
    if payload.is_active is not None:
        updates["is_active"] = payload.is_active
    res = await db["users"].update_one({"_id": user_id}, {"$set": updates})
    if res.matched_count == 0:
        raise HTTPException(status_code=404, detail={"code": "USER_NOT_FOUND", "message": "User not found."})
    user_doc = await db["users"].find_one({"_id": user_id})
    return _serialize_user(user_doc)
