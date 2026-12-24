"""Shared database helpers delegating to backend.app.database.mongodb and ChromaDB."""
import os
import chromadb

from backend.app.database.mongodb import (
    check_mongodb_health,
    close_mongodb,
    get_async_client,
    get_mongodb_database,
    init_mongodb,
)
from services.shared.config import get_settings


def get_mongo_client():
    return get_async_client()


def get_database():
    return get_mongodb_database()


async def check_mongo_health() -> str:
    res = await check_mongodb_health()
    return res["status"]


def get_chroma_client() -> chromadb.ClientAPI:
    """Return HTTP Chroma client in container/server mode, or PersistentClient locally."""
    settings = get_settings()
    if settings.CHROMA_HOST and settings.CHROMA_HOST not in ("local", "embedded", "localhost"):
        return chromadb.HttpClient(host=settings.CHROMA_HOST, port=settings.CHROMA_PORT)
    if os.environ.get("USE_CHROMA_HTTP", "false").lower() == "true":
        return chromadb.HttpClient(host=settings.CHROMA_HOST, port=settings.CHROMA_PORT)
    os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
    return chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
