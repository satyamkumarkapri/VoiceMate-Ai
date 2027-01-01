"""Module 3 FastAPI Microservice: RAG Knowledge Hub."""
from datetime import datetime, timezone
import json
import os
from typing import Optional
import uuid

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from services.module3_service.rag_engine import rag_engine
from services.shared.config import get_settings
from services.shared.database import get_database
from services.shared.logging_utils import configure_logging, register_exception_handlers
from services.shared.schemas import HealthResponse, TokenUser
from services.shared.security import get_current_user

logger = configure_logging("module3_service")
settings = get_settings()

app = FastAPI(title="VoiceMate AI - Module 3 RAG Service", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
register_exception_handlers(app)

ALLOWED_EXTS = {".pdf", ".txt", ".docx", ".csv", ".json"}
EVAL_PATH = "data/results/module3_rag_evaluation.json"


class RAGQueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=15)
    similarity_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    document_filter: str = ""


class CompareDocsRequest(BaseModel):
    doc1: str = Field(..., min_length=1)
    doc2: str = Field(..., min_length=1)


class StudyNotesRequest(BaseModel):
    document: str = Field(..., min_length=1)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="module3_service",
        dependencies={
            "embedding_model": settings.RAG_EMBEDDING_MODEL,
            "generation_model": settings.RAG_GENERATION_MODEL,
        },
    )


@app.post("/api/v1/module3/upload")
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int = Form(default=500),
    chunk_overlap: int = Form(default=80),
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=400,
            detail={"code": "INVALID_FILE_TYPE", "message": f"Unsupported file '{ext}'. Allowed: {sorted(ALLOWED_EXTS)}"},
        )
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail={"code": "EMPTY_FILE", "message": "Uploaded file is empty."})
    if len(raw) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail={"code": "FILE_TOO_LARGE", "message": "File exceeds size limit."})

    count = rag_engine.index_document(
        filename=file.filename or "document.txt",
        raw_bytes=raw,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    # Persist document metadata (never vector embeddings) in MongoDB documents collection
    try:
        db = get_database()
        now = datetime.now(timezone.utc)
        await db["documents"].insert_one(
            {
                "_id": str(uuid.uuid4()),
                "user_id": current_user.user_id,
                "filename": file.filename or "document.txt",
                "size_bytes": len(raw),
                "chunks_indexed": count,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "vector_store": "chromadb",
                "created_at": now,
                "updated_at": now,
            }
        )
    except Exception as exc:
        logger.warning("Non-blocking MongoDB document metadata insert failed: %s", exc)
    return {"filename": file.filename, "chunks_indexed": count}


@app.post("/api/v1/module3/extract-text")
async def extract_text_for_reader(
    file: UploadFile = File(...),
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail={"code": "INVALID_FILE_TYPE", "message": "Unsupported file type."})
    raw = await file.read()
    pages = rag_engine.extract_pages(file.filename or "doc.txt", raw)
    paragraphs = []
    for _, p_text in pages:
        for line in p_text.split("\n"):
            clean = line.strip()
            if clean:
                paragraphs.append(clean)
    return {"filename": file.filename, "paragraphs": paragraphs}


@app.get("/api/v1/module3/documents")
async def list_documents(current_user: TokenUser = Depends(get_current_user)) -> dict:
    return {"documents": rag_engine.list_documents()}


@app.post("/api/v1/module3/query")
async def query_rag(
    payload: RAGQueryRequest,
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    res = rag_engine.query(
        question=payload.question,
        top_k=payload.top_k,
        similarity_threshold=payload.similarity_threshold,
        document_filter=payload.document_filter,
    )
    try:
        db = get_database()
        now = datetime.now(timezone.utc)
        await db["learning_history"].insert_one(
            {
                "_id": str(uuid.uuid4()),
                "user_id": current_user.user_id,
                "module": "module3",
                "action": "rag_query",
                "input_summary": payload.question[:200],
                "output_summary": res["answer"][:300],
                "metadata": {"sources": [s["document"] for s in res.get("sources", [])]},
                "created_at": now,
                "updated_at": now,
            }
        )
    except Exception:
        pass
    return res


@app.post("/api/v1/module3/compare")
async def compare_documents(
    payload: CompareDocsRequest,
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    r1 = rag_engine.query("Main concepts and key facts", top_k=3, similarity_threshold=0.0, document_filter=payload.doc1)
    r2 = rag_engine.query("Main concepts and key facts", top_k=3, similarity_threshold=0.0, document_filter=payload.doc2)
    return {
        "doc1": payload.doc1,
        "doc2": payload.doc2,
        "doc1_summary": r1["answer"],
        "doc2_summary": r2["answer"],
        "doc1_excerpts": r1["retrieved_chunks"],
        "doc2_excerpts": r2["retrieved_chunks"],
    }


@app.post("/api/v1/module3/study-notes")
async def generate_study_notes(
    payload: StudyNotesRequest,
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    res = rag_engine.query(
        "Summarize the key definitions, main concepts, and important takeaways",
        top_k=5,
        similarity_threshold=0.0,
        document_filter=payload.document,
    )
    return {
        "document": payload.document,
        "study_notes": res["answer"],
        "key_excerpts": res["retrieved_chunks"],
        "sources": res["sources"],
    }


@app.get("/api/v1/module3/evaluation")
async def get_rag_evaluation(current_user: TokenUser = Depends(get_current_user)) -> dict:
    if not os.path.exists(EVAL_PATH):
        raise HTTPException(
            status_code=404,
            detail={"code": "EVAL_NOT_FOUND", "message": "RAG evaluation has not been run yet."},
        )
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    try:
        db = get_database()
        now = datetime.now(timezone.utc)
        await db["rag_evaluations"].update_one(
            {"total_questions": data.get("total_questions", 20)},
            {"$set": {**{k: v for k, v in data.items() if k != "details"}, "updated_at": now}, "$setOnInsert": {"created_at": now}},
            upsert=True,
        )
    except Exception:
        pass
    return data
