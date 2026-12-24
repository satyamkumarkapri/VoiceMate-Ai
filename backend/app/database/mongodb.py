"""Shared Async MongoDB Atlas connection manager using PyMongo AsyncMongoClient."""
import asyncio
import logging
import time
from typing import Any, Dict

from pymongo import AsyncMongoClient
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import PyMongoError

from services.shared.config import get_settings

logger = logging.getLogger("voicemate.mongodb")

REQUIRED_COLLECTIONS = [
    "users",
    "user_profiles",
    "refresh_tokens",
    "documents",
    "learning_history",
    "voice_sessions",
    "feedback",
    "model_registry",
    "training_experiments",
    "rag_evaluations",
]

_clients_by_loop: Dict[int, AsyncMongoClient] = {}
_initialized_loops: set[int] = set()


def _current_loop_id() -> int:
    try:
        return id(asyncio.get_running_loop())
    except RuntimeError:
        return 0


def get_async_client() -> AsyncMongoClient:
    """Return a pooled AsyncMongoClient bound to the current event loop."""
    loop_id = _current_loop_id()
    if loop_id not in _clients_by_loop:
        settings = get_settings()
        _clients_by_loop[loop_id] = AsyncMongoClient(
            settings.MONGODB_URI,
            maxPoolSize=50,
            minPoolSize=5,
            serverSelectionTimeoutMS=8000,
            connectTimeoutMS=8000,
        )
    return _clients_by_loop[loop_id]


def get_mongodb_database() -> AsyncDatabase:
    """Return the configured MongoDB database (`voicemate_ai`)."""
    settings = get_settings()
    db_name = settings.MONGODB_DATABASE or settings.MONGODB_DB_NAME or "voicemate_ai"
    return get_async_client()[db_name]


async def get_db() -> AsyncDatabase:
    """Shared FastAPI dependency providing the MongoDB database handle."""
    return get_mongodb_database()


async def init_mongodb() -> Dict[str, Any]:
    """Verify Atlas connectivity, create all 10 collections if missing, and ensure indexes."""
    loop_id = _current_loop_id()
    db = get_mongodb_database()
    await db.command("ping")

    existing = set(await db.list_collection_names())
    for coll_name in REQUIRED_COLLECTIONS:
        if coll_name not in existing:
            try:
                await db.create_collection(coll_name)
            except PyMongoError:
                pass  # May already exist concurrently

    # Ensure unique and query indexes
    await db["users"].create_index("email", unique=True)
    await db["users"].create_index("role")
    await db["user_profiles"].create_index("user_id", unique=True)
    await db["refresh_tokens"].create_index("token", unique=True)
    await db["refresh_tokens"].create_index("user_id")
    await db["documents"].create_index([("user_id", 1), ("created_at", -1)])
    await db["documents"].create_index("filename")
    await db["learning_history"].create_index([("user_id", 1), ("created_at", -1)])
    await db["voice_sessions"].create_index([("user_id", 1), ("created_at", -1)])
    await db["feedback"].create_index([("status", 1), ("created_at", -1)])
    await db["model_registry"].create_index("version", unique=True)
    await db["training_experiments"].create_index([("architecture", 1), ("created_at", -1)])
    await db["rag_evaluations"].create_index([("created_at", -1)])

    _initialized_loops.add(loop_id)
    logger.info("MongoDB Atlas initialized cleanly (database=%s, collections=%d)", db.name, len(REQUIRED_COLLECTIONS))
    return {"database": db.name, "collections": REQUIRED_COLLECTIONS}


async def close_mongodb() -> None:
    """Gracefully close the AsyncMongoClient for the current loop."""
    loop_id = _current_loop_id()
    client = _clients_by_loop.pop(loop_id, None)
    _initialized_loops.discard(loop_id)
    if client is not None:
        await client.close()
        logger.info("MongoDB client closed cleanly.")


async def check_mongodb_health() -> Dict[str, Any]:
    """Perform a live ping and return safe database health metadata (no credentials)."""
    t0 = time.time()
    try:
        db = get_mongodb_database()
        await db.command("ping")
        colls = await db.list_collection_names()
        latency_ms = round((time.time() - t0) * 1000.0, 2)
        return {
            "status": "healthy",
            "database": db.name,
            "collections_count": len(colls),
            "latency_ms": latency_ms,
        }
    except Exception as exc:
        return {
            "status": f"unhealthy: {type(exc).__name__}",
            "database": get_settings().MONGODB_DATABASE,
            "collections_count": 0,
            "latency_ms": round((time.time() - t0) * 1000.0, 2),
        }
