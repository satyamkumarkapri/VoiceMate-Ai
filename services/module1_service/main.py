"""Module 1 FastAPI Microservice: Multimodal AI (Text, Audio, Video, Image)."""
from datetime import datetime, timezone
import os
import tempfile
import uuid
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from services.ai_engine.llm_provider import llm_provider
from services.module1_service.pipeline import engine
from services.module1_service.schemas import (
    DiagramFollowupRequest,
    DiagramFollowupResponse,
    Module1AudioResponse,
    Module1ImageResponse,
    Module1TextResponse,
    Module1VideoResponse,
    TextQuestionRequest,
)
from services.module1_service.vision_pipeline import analyze_diagram_multimodal
from services.shared.config import get_settings
from services.shared.database import get_database
from services.shared.logging_utils import configure_logging, register_exception_handlers
from services.shared.schemas import HealthResponse, TokenUser
from services.shared.security import get_current_user

logger = configure_logging("module1_service")
settings = get_settings()

app = FastAPI(title="VoiceMate AI - Module 1 Multimodal Service", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
register_exception_handlers(app)

AUDIO_EXTS = {".wav", ".mp3", ".webm", ".m4a", ".ogg", ".flac"}
VIDEO_EXTS = {".mp4", ".webm", ".mov", ".mkv", ".avi"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


async def _save_validated_upload(file: UploadFile, allowed_exts: set) -> str:
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "INVALID_FILE_TYPE",
                "message": f"Unsupported file extension '{ext}'. Allowed: {sorted(allowed_exts)}",
            },
        )
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail={"code": "EMPTY_FILE", "message": "Uploaded file is empty."})
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail={
                "code": "FILE_TOO_LARGE",
                "message": f"File exceeds maximum size of {settings.MAX_UPLOAD_SIZE_MB} MB.",
            },
        )
    fd, tmp_path = tempfile.mkstemp(suffix=ext)
    with os.fdopen(fd, "wb") as f:
        f.write(content)
    return tmp_path


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="module1_service",
        dependencies={
            "text_model": settings.MODULE1_TEXT_MODEL,
            "asr_model": settings.MODULE1_ASR_MODEL,
            "vision_model": settings.MODULE1_VISION_MODEL,
        },
    )


async def _record_m1_interaction(user_id: str, action: str, inp: str, out: str, meta: dict) -> None:
    try:
        db = get_database()
        now = datetime.now(timezone.utc)
        await db["learning_history"].insert_one(
            {
                "_id": str(uuid.uuid4()),
                "user_id": user_id,
                "module": "module1",
                "action": action,
                "input_summary": inp[:200],
                "output_summary": out[:300],
                "metadata": meta,
                "created_at": now,
                "updated_at": now,
            }
        )
        if action in ("audio_qa", "text_qa"):
            await db["voice_sessions"].insert_one(
                {
                    "_id": str(uuid.uuid4()),
                    "user_id": user_id,
                    "modality": action,
                    "transcript_or_question": inp[:300],
                    "response": out[:500],
                    "created_at": now,
                    "updated_at": now,
                }
            )
    except Exception as exc:
        logger.warning("Non-blocking Atlas log failed: %s", exc)


@app.post("/api/v1/module1/text", response_model=Module1TextResponse)
async def process_text(
    payload: TextQuestionRequest,
    current_user: TokenUser = Depends(get_current_user),
) -> Module1TextResponse:
    answer, structured, model_used = engine.answer_text_question(payload.question)
    await _record_m1_interaction(current_user.user_id, "text_qa", payload.question, answer, {"model": model_used})
    return Module1TextResponse(answer=answer, structured_for_audio=structured, model_used=model_used)


@app.post("/api/v1/module1/audio", response_model=Module1AudioResponse)
async def process_audio(
    file: UploadFile = File(...),
    current_user: TokenUser = Depends(get_current_user),
) -> Module1AudioResponse:
    tmp_path = await _save_validated_upload(file, AUDIO_EXTS)
    try:
        transcript = engine.transcribe_audio_file(tmp_path)
        if not transcript:
            transcript = "No speech detected in audio."
            answer = "Please try speaking clearly closer to the microphone."
            structured = None
        else:
            answer, structured, _ = engine.answer_text_question(transcript)
        await _record_m1_interaction(
            current_user.user_id, "audio_qa", transcript, answer, {"filename": file.filename}
        )
        return Module1AudioResponse(transcript=transcript, answer=answer, structured_for_audio=structured)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/api/v1/module1/video", response_model=Module1VideoResponse)
async def process_video(
    file: UploadFile = File(...),
    current_user: TokenUser = Depends(get_current_user),
) -> Module1VideoResponse:
    tmp_path = await _save_validated_upload(file, VIDEO_EXTS)
    try:
        summary, key_points, transcript, frames_analyzed = engine.summarize_video_file(tmp_path)
        await _record_m1_interaction(
            current_user.user_id,
            "video_summary",
            file.filename or "lecture_video",
            summary,
            {"frames_analyzed": frames_analyzed},
        )
        return Module1VideoResponse(
            summary=summary,
            key_points=key_points,
            transcript=transcript,
            frames_analyzed=frames_analyzed,
        )
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/api/v1/module1/image", response_model=Module1ImageResponse)
async def process_image(
    file: UploadFile = File(...),
    current_user: TokenUser = Depends(get_current_user),
) -> Module1ImageResponse:
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext and ext not in IMAGE_EXTS:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "INVALID_FILE_TYPE",
                "message": f"Unsupported file extension '{ext}'. Allowed: {sorted(IMAGE_EXTS)}",
            },
        )
    raw_bytes = await file.read()
    res = await analyze_diagram_multimodal(
        raw_bytes=raw_bytes,
        filename=file.filename or "diagram.png",
        content_type=file.content_type or "",
        local_fallback_fn=engine.describe_pil_image,
    )
    await _record_m1_interaction(
        current_user.user_id,
        "image_diagram",
        file.filename or "diagram",
        res["description"],
        {
            "labels_count": len(res["labels"]),
            "diagram_type": res["diagram_type"],
            "provider_used": res.get("provider_used", ""),
            "model_used": res.get("model_used", ""),
        },
    )
    return Module1ImageResponse(**res)


@app.post("/api/v1/module1/image/followup", response_model=DiagramFollowupResponse)
async def diagram_followup(
    payload: DiagramFollowupRequest,
    current_user: TokenUser = Depends(get_current_user),
) -> DiagramFollowupResponse:
    ctx = payload.diagram_context or {}
    context_str = (
        f"Uploaded Image Title: {ctx.get('title', 'Diagram')}\n"
        f"Image Type: {ctx.get('diagram_type', 'Educational Diagram')}\n"
        f"Overall Explanation: {ctx.get('overall_explanation') or ctx.get('description', '')}\n"
        f"Recognized Components/Labels: {', '.join(ctx.get('labels') or [])}\n"
        f"Relationships: {', '.join(ctx.get('relationships') or [])}\n"
        f"Reading Order / Steps: {' -> '.join(ctx.get('reading_order') or [])}\n"
        f"Important Observations: {', '.join(ctx.get('important_observations') or [])}\n"
        f"OCR Text: {ctx.get('ocr_text', '')}\n"
        f"Uncertain OCR Notes: {ctx.get('ocr_uncertain_notes', '')}"
    )
    answer, model_used = await llm_provider.generate(
        query=payload.question,
        context=context_str,
        concise=False,
        history=payload.history,
        category="academic",
        response_format="educational",
    )
    return DiagramFollowupResponse(answer=answer, model_used=model_used)
