"""Shared database helpers: MongoDB primary system of record + explicit dev-only SQLite fallback.

NEVER pretends the local dev SQLite fallback is MongoDB.
Health checks explicitly report `active_backend` and `mongodb_status`.
"""
import asyncio
import logging
import os
import time
from typing import Any, Dict, Optional

from backend.app.database.mongodb import (
    REQUIRED_COLLECTIONS,
    close_mongodb as close_mongodb,
    get_async_client,
    get_mongodb_database,
    init_mongodb as _init_mongo_primary,
)
from services.shared.config import get_settings
from services.shared.local_store import get_local_dev_database

logger = logging.getLogger("voicemate.database")

_use_fallback: bool = False
_fallback_reason: str = ""
_mongo_checked: bool = False


def get_mongo_client():
    return get_async_client()


def is_using_local_fallback() -> bool:
    return _use_fallback


def get_active_backend_name() -> str:
    return "local_sqlite_dev_fallback" if _use_fallback else "mongodb"


def get_database():
    """Return MongoDB database handle, or explicit dev SQLite fallback if activated."""
    settings = get_settings()
    if _use_fallback and not settings.is_production and settings.DEV_LOCAL_STORE_FALLBACK:
        return get_local_dev_database(settings.DEV_LOCAL_STORE_PATH)
    return get_mongodb_database()


def enable_local_fallback(reason: str = "manual_dev_activation") -> None:
    """Explicitly activate the dev-only SQLite store (refused in production)."""
    global _use_fallback, _fallback_reason, _mongo_checked
    settings = get_settings()
    if settings.is_production:
        raise RuntimeError("DEV_LOCAL_STORE_FALLBACK cannot be enabled in production.")
    _use_fallback = True
    _fallback_reason = reason
    _mongo_checked = True
    logger.warning("Activated explicit dev fallback store (%s): %s", settings.DEV_LOCAL_STORE_PATH, reason)


async def init_mongodb() -> Dict[str, Any]:
    """Connect to MongoDB primary. In development, fall back explicitly if unreachable."""
    global _use_fallback, _fallback_reason, _mongo_checked
    settings = get_settings()
    try:
        res = await _init_mongo_primary()
        _use_fallback = False
        _fallback_reason = ""
        _mongo_checked = True
        return {**res, "active_backend": "mongodb"}
    except Exception as exc:
        if not settings.is_production and settings.DEV_LOCAL_STORE_FALLBACK:
            enable_local_fallback(f"{type(exc).__name__}")
            db = get_local_dev_database(settings.DEV_LOCAL_STORE_PATH)
            for coll_name in REQUIRED_COLLECTIONS:
                await db.create_collection(coll_name)
            return {
                "database": db.name,
                "collections": REQUIRED_COLLECTIONS,
                "active_backend": db.backend_name,
                "mongodb_error": type(exc).__name__,
            }
        raise


async def ensure_database_ready() -> Any:
    """Ensure either MongoDB or (in dev) the explicit SQLite fallback is ready."""
    global _mongo_checked
    if not _mongo_checked:
        await init_mongodb()
    return get_database()


async def check_mongodb_health() -> Dict[str, Any]:
    """Honest health probe reporting MongoDB connectivity and active backend distinctly."""
    settings = get_settings()
    t0 = time.time()
    mongo_status = "unavailable"
    collections_count = 0
    db_name = settings.MONGODB_DATABASE

    if not _use_fallback:
        try:
            db = get_mongodb_database()
            await asyncio.wait_for(db.command("ping"), timeout=3.0)
            colls = await db.list_collection_names()
            mongo_status = "healthy"
            collections_count = len(colls)
            db_name = db.name
        except Exception as exc:
            mongo_status = f"unhealthy: {type(exc).__name__}"
    else:
        mongo_status = f"unreachable ({_fallback_reason})"
        fb = get_local_dev_database(settings.DEV_LOCAL_STORE_PATH)
        colls = await fb.list_collection_names()
        collections_count = len(colls)
        db_name = fb.name

    return {
        "status": "healthy" if mongo_status == "healthy" else ("degraded" if _use_fallback else "unhealthy"),
        "mongodb_status": mongo_status,
        "active_backend": get_active_backend_name(),
        "is_dev_fallback": _use_fallback,
        "database": db_name,
        "collections_count": collections_count,
        "latency_ms": round((time.time() - t0) * 1000.0, 2),
    }


async def check_mongo_health() -> str:
    res = await check_mongodb_health()
    return res["mongodb_status"]


def get_chroma_client() -> Optional[Any]:
    """Return HTTP Chroma client in server mode, or PersistentClient locally (lazy import)."""
    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError("chromadb is not installed in this Python environment.") from exc

    settings = get_settings()
    if settings.CHROMA_HOST and settings.CHROMA_HOST not in ("local", "embedded", "localhost"):
        return chromadb.HttpClient(host=settings.CHROMA_HOST, port=settings.CHROMA_PORT)
    if os.environ.get("USE_CHROMA_HTTP", "false").lower() == "true":
        return chromadb.HttpClient(host=settings.CHROMA_HOST, port=settings.CHROMA_PORT)
    os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
    return chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
