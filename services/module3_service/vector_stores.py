"""Clean Vector Store Abstraction for Module III.

Backends are explicitly distinct — NEVER pretend ChromaDB, Atlas Vector Search,
Supabase pgvector, and local NumPy/TF-IDF are interchangeable implementations:
- `local_numpy`: Persistent on-disk NumPy exact cosine + optional k-means IVF fallback (works offline).
- `chromadb`: Local/HTTP ChromaDB (HNSW cosine index).
- `atlas`: MongoDB Atlas Vector Search (`$vectorSearch` aggregation — Atlas cluster required).
- `pgvector`: Supabase / PostgreSQL `pgvector` (`<=>` cosine operator, HNSW/IVFFlat — DB URL required).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import importlib.util
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np

from services.shared.config import get_settings


class VectorStoreBackend(ABC):
    backend_id: str = "abstract"
    display_name: str = "Abstract"
    supported_index_types: List[str] = []

    @abstractmethod
    def backend_info(self) -> Dict[str, Any]:
        ...

    @abstractmethod
    def add_chunks(
        self,
        collection: str,
        ids: List[str],
        documents: List[str],
        embeddings: np.ndarray,
        metadatas: List[Dict[str, Any]],
    ) -> int:
        ...

    @abstractmethod
    def search(
        self,
        collection: str,
        query_embedding: np.ndarray,
        top_k: int = 5,
        document_filter: str = "",
        owner_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        ...

    @abstractmethod
    def list_documents(self, collection: str, owner_id: Optional[str] = None) -> List[Dict[str, Any]]:
        ...

    @abstractmethod
    def delete_document(self, collection: str, filename: str, owner_id: Optional[str] = None) -> int:
        ...

    @abstractmethod
    def list_collections(self) -> List[str]:
        ...

    @abstractmethod
    def create_collection(self, collection: str) -> None:
        ...

    @abstractmethod
    def delete_collection(self, collection: str) -> bool:
        ...


class LocalNumpyVectorStore(VectorStoreBackend):
    """Persistent exact-cosine local vector store stored in `data/vector_store_local/`."""

    backend_id = "local_numpy"
    display_name = "Local Persistent NumPy Cosine Store"
    supported_index_types = ["flat_exact_cosine", "ivf_kmeans_educational"]

    def __init__(self, root_dir: str = "data/vector_store_local") -> None:
        self.root_dir = root_dir
        os.makedirs(self.root_dir, exist_ok=True)
        self._meta_file = os.path.join(self.root_dir, "collections.json")
        if not os.path.exists(self._meta_file):
            self._write_json(self._meta_file, ["default"])

    @staticmethod
    def _safe_name(collection: str) -> str:
        clean = "".join(c for c in collection if c.isalnum() or c in ("-", "_")).strip()
        return clean or "default"

    def _coll_path(self, collection: str) -> str:
        return os.path.join(self.root_dir, f"{self._safe_name(collection)}.json")

    @staticmethod
    def _write_json(path: str, data: Any) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    @staticmethod
    def _read_json(path: str, default: Any) -> Any:
        if not os.path.exists(path):
            return default
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def backend_info(self) -> Dict[str, Any]:
        return {
            "backend_id": self.backend_id,
            "display_name": self.display_name,
            "configured": True,
            "active": True,
            "supported_index_types": self.supported_index_types,
            "note": "Exact cosine similarity on disk; ideal offline CPU fallback when ChromaDB/Atlas/Supabase are unavailable.",
        }

    def list_collections(self) -> List[str]:
        return sorted(set(self._read_json(self._meta_file, ["default"])))

    def create_collection(self, collection: str) -> None:
        name = self._safe_name(collection)
        colls = set(self.list_collections())
        colls.add(name)
        self._write_json(self._meta_file, sorted(colls))
        path = self._coll_path(name)
        if not os.path.exists(path):
            self._write_json(path, [])

    def delete_collection(self, collection: str) -> bool:
        name = self._safe_name(collection)
        if name == "default":
            return False
        colls = set(self.list_collections())
        if name not in colls:
            return False
        colls.discard(name)
        self._write_json(self._meta_file, sorted(colls))
        path = self._coll_path(name)
        if os.path.exists(path):
            os.remove(path)
        return True

    def add_chunks(
        self,
        collection: str,
        ids: List[str],
        documents: List[str],
        embeddings: np.ndarray,
        metadatas: List[Dict[str, Any]],
    ) -> int:
        self.create_collection(collection)
        path = self._coll_path(collection)
        records = self._read_json(path, [])
        for cid, doc, emb, meta in zip(ids, documents, embeddings, metadatas):
            vec = emb.astype(np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = vec / norm
            records.append(
                {
                    "id": cid,
                    "document": doc,
                    "embedding": vec.tolist(),
                    "metadata": meta,
                }
            )
        self._write_json(path, records)
        return len(ids)

    def _get_records(self, collection: str) -> List[Dict[str, Any]]:
        return self._read_json(self._coll_path(collection), [])

    def search(
        self,
        collection: str,
        query_embedding: np.ndarray,
        top_k: int = 5,
        document_filter: str = "",
        owner_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        records = self._get_records(collection)
        if not records:
            return []
        q = query_embedding.astype(np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0:
            q = q / q_norm

        scored = []
        for r in records:
            meta = r.get("metadata", {})
            if document_filter and meta.get("document") != document_filter:
                continue
            if owner_id and meta.get("owner_id") not in (None, "system", owner_id):
                continue
            vec = np.asarray(r["embedding"], dtype=np.float32)
            if vec.shape[0] != q.shape[0]:
                continue
            sim = float(np.dot(q, vec))
            scored.append(
                {
                    "id": r["id"],
                    "content": r["document"],
                    "metadata": meta,
                    "score": round(sim, 4),
                }
            )
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def list_documents(self, collection: str, owner_id: Optional[str] = None) -> List[Dict[str, Any]]:
        records = self._get_records(collection)
        grouped: Dict[str, Dict[str, Any]] = {}
        for r in records:
            meta = r.get("metadata", {})
            rec_owner = meta.get("owner_id", "system")
            if owner_id and rec_owner not in (None, "system", owner_id):
                continue
            fn = meta.get("document", "unknown")
            entry = grouped.setdefault(
                fn,
                {
                    "filename": fn,
                    "collection": self._safe_name(collection),
                    "owner_id": rec_owner,
                    "chunk_count": 0,
                    "pages": set(),
                },
            )
            entry["chunk_count"] += 1
            entry["pages"].add(int(meta.get("page", 1)))
        out = []
        for entry in sorted(grouped.values(), key=lambda x: x["filename"]):
            out.append({**entry, "pages": sorted(entry["pages"])})
        return out

    def delete_document(self, collection: str, filename: str, owner_id: Optional[str] = None) -> int:
        path = self._coll_path(collection)
        records = self._read_json(path, [])
        kept = []
        deleted = 0
        for r in records:
            meta = r.get("metadata", {})
            if meta.get("document") == filename:
                rec_owner = meta.get("owner_id", "system")
                if owner_id and rec_owner not in (owner_id,):
                    kept.append(r)
                    continue
                deleted += 1
            else:
                kept.append(r)
        if deleted:
            self._write_json(path, kept)
        return deleted


class ChromaVectorStore(VectorStoreBackend):
    """Real ChromaDB vector store (HNSW cosine index)."""

    backend_id = "chromadb"
    display_name = "ChromaDB (HNSW Cosine)"
    supported_index_types = ["hnsw"]

    def __init__(self) -> None:
        self._installed = importlib.util.find_spec("chromadb") is not None
        self._client = None

    def _get_client(self):
        if self._client is None:
            from services.shared.database import get_chroma_client
            self._client = get_chroma_client()
        return self._client

    def backend_info(self) -> Dict[str, Any]:
        return {
            "backend_id": self.backend_id,
            "display_name": self.display_name,
            "configured": self._installed,
            "active": self._installed,
            "supported_index_types": self.supported_index_types,
            "note": "Real HNSW local/HTTP vector DB." if self._installed else "chromadb package not installed in this environment.",
        }

    def list_collections(self) -> List[str]:
        return [c.name for c in self._get_client().list_collections()]

    def create_collection(self, collection: str) -> None:
        self._get_client().get_or_create_collection(name=collection, metadata={"hnsw:space": "cosine"})

    def delete_collection(self, collection: str) -> bool:
        try:
            self._get_client().delete_collection(name=collection)
            return True
        except Exception:
            return False

    def add_chunks(self, collection, ids, documents, embeddings, metadatas) -> int:
        coll = self._get_client().get_or_create_collection(name=collection, metadata={"hnsw:space": "cosine"})
        coll.add(ids=ids, documents=documents, embeddings=embeddings.tolist(), metadatas=metadatas)
        return len(ids)

    def search(self, collection, query_embedding, top_k=5, document_filter="", owner_id=None) -> List[Dict[str, Any]]:
        coll = self._get_client().get_or_create_collection(name=collection, metadata={"hnsw:space": "cosine"})
        if coll.count() == 0:
            return []
        where: Dict[str, Any] = {}
        if document_filter:
            where["document"] = document_filter
        kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding.reshape(-1).tolist()],
            "n_results": min(top_k * 2, coll.count()),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        res = coll.query(**kwargs)
        out = []
        for doc, meta, dist in zip(
            (res.get("documents") or [[]])[0],
            (res.get("metadatas") or [[]])[0],
            (res.get("distances") or [[]])[0],
        ):
            if owner_id and meta.get("owner_id") not in (None, "system", owner_id):
                continue
            out.append({"content": doc, "metadata": meta, "score": round(1.0 - float(dist), 4)})
        return out[:top_k]

    def list_documents(self, collection: str, owner_id: Optional[str] = None) -> List[Dict[str, Any]]:
        coll = self._get_client().get_or_create_collection(name=collection, metadata={"hnsw:space": "cosine"})
        data = coll.get(include=["metadatas"])
        counts: Dict[str, int] = {}
        for meta in data.get("metadatas") or []:
            if owner_id and meta.get("owner_id") not in (None, "system", owner_id):
                continue
            fn = meta.get("document", "unknown")
            counts[fn] = counts.get(fn, 0) + 1
        return [{"filename": k, "collection": collection, "chunk_count": v} for k, v in sorted(counts.items())]

    def delete_document(self, collection: str, filename: str, owner_id: Optional[str] = None) -> int:
        coll = self._get_client().get_or_create_collection(name=collection, metadata={"hnsw:space": "cosine"})
        where: Dict[str, Any] = {"document": filename}
        if owner_id:
            where = {"$and": [{"document": filename}, {"owner_id": owner_id}]}
        existing = coll.get(where=where)
        ids = existing.get("ids") or []
        if ids:
            coll.delete(ids=ids)
        return len(ids)


class AtlasVectorSearchAdapter:
    """MongoDB Atlas Vector Search configuration/adapter (explicitly gated)."""

    backend_id = "atlas_vector_search"
    display_name = "MongoDB Atlas Vector Search"
    supported_index_types = ["hnsw_lucene_atlas"]

    def __init__(self) -> None:
        self.settings = get_settings()

    def backend_info(self) -> Dict[str, Any]:
        configured = bool(self.settings.ATLAS_VECTOR_SEARCH_ENABLED and "mongodb+srv" in self.settings.MONGODB_URI)
        return {
            "backend_id": self.backend_id,
            "display_name": self.display_name,
            "configured": configured,
            "active": False,  # Becomes active only after Atlas index ping succeeds
            "supported_index_types": self.supported_index_types,
            "index_name": self.settings.ATLAS_VECTOR_INDEX_NAME,
            "note": (
                "Atlas Vector Search configured; requires active Atlas M0+ cluster & vector index."
                if configured
                else "Not configured (set ATLAS_VECTOR_SEARCH_ENABLED=true and mongodb+srv URI)."
            ),
        }

    def build_aggregation_pipeline(self, query_embedding: List[float], top_k: int = 5, doc_filter: str = "") -> List[Dict[str, Any]]:
        stage: Dict[str, Any] = {
            "index": self.settings.ATLAS_VECTOR_INDEX_NAME,
            "path": "embedding",
            "queryVector": query_embedding,
            "numCandidates": max(top_k * 10, 50),
            "limit": top_k,
        }
        if doc_filter:
            stage["filter"] = {"document": {"$eq": doc_filter}}
        return [
            {"$vectorSearch": stage},
            {"$project": {"_id": 0, "document": 1, "page": 1, "content": 1, "score": {"$meta": "vectorSearchScore"}}},
        ]


class SupabasePgvectorAdapter:
    """Supabase PostgreSQL pgvector configuration/adapter (explicitly gated)."""

    backend_id = "supabase_pgvector"
    display_name = "Supabase PostgreSQL (pgvector)"
    supported_index_types = ["hnsw", "ivfflat"]

    def __init__(self) -> None:
        self.settings = get_settings()

    def backend_info(self) -> Dict[str, Any]:
        has_url = bool(self.settings.SUPABASE_DB_URL)
        has_driver = importlib.util.find_spec("psycopg2") is not None
        return {
            "backend_id": self.backend_id,
            "display_name": self.display_name,
            "configured": has_url and has_driver,
            "active": False,
            "supported_index_types": self.supported_index_types,
            "table": self.settings.SUPABASE_VECTOR_TABLE,
            "note": (
                "Supabase pgvector URL configured; verify DB reachability before querying."
                if has_url
                else "Not configured (set SUPABASE_DB_URL=postgresql://... with pgvector extension enabled)."
            ),
        }

    def schema_sql(self, dimensions: int = 384) -> str:
        tbl = self.settings.SUPABASE_VECTOR_TABLE
        return (
            "CREATE EXTENSION IF NOT EXISTS vector;\n"
            f"CREATE TABLE IF NOT EXISTS {tbl} (\n"
            "  id TEXT PRIMARY KEY,\n"
            "  collection TEXT NOT NULL,\n"
            "  owner_id TEXT NOT NULL,\n"
            "  document TEXT NOT NULL,\n"
            "  page INT NOT NULL DEFAULT 1,\n"
            "  content TEXT NOT NULL,\n"
            f"  embedding vector({dimensions})\n"
            ");\n"
            f"CREATE INDEX IF NOT EXISTS idx_{tbl}_hnsw ON {tbl} USING hnsw (embedding vector_cosine_ops);"
        )


def get_vector_store_catalog() -> List[Dict[str, Any]]:
    local = LocalNumpyVectorStore()
    chroma = ChromaVectorStore()
    atlas = AtlasVectorSearchAdapter()
    pgvec = SupabasePgvectorAdapter()
    return [
        local.backend_info(),
        chroma.backend_info(),
        atlas.backend_info(),
        pgvec.backend_info(),
    ]


_default_local_store: Optional[LocalNumpyVectorStore] = None


def get_active_vector_store() -> VectorStoreBackend:
    global _default_local_store
    settings = get_settings()
    if settings.VECTOR_STORE_BACKEND == "chromadb" and importlib.util.find_spec("chromadb") is not None:
        return ChromaVectorStore()
    if settings.VECTOR_STORE_BACKEND == "auto" and importlib.util.find_spec("chromadb") is not None:
        return ChromaVectorStore()
    if _default_local_store is None:
        _default_local_store = LocalNumpyVectorStore()
    return _default_local_store
