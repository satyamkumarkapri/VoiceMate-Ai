"""Configurable Vector Store Interface (ChromaDB local + Supabase pgvector cloud stub)."""
from abc import ABC, abstractmethod
from typing import Dict, List, Optional
import uuid

from services.shared.database import get_chroma_client


class VectorStoreInterface(ABC):
    @abstractmethod
    def add_chunks(self, chunks: List[str], embeddings: List[List[float]], metadatas: List[Dict]) -> int:
        pass

    @abstractmethod
    def query(self, query_embedding: List[float], top_k: int, where: Optional[Dict] = None) -> Dict:
        pass

    @abstractmethod
    def count(self) -> int:
        pass

    @abstractmethod
    def list_documents(self) -> List[Dict]:
        pass


class ChromaVectorStore(VectorStoreInterface):
    def __init__(self, collection_name: str = "voicemate_study_docs") -> None:
        self.client = get_chroma_client()
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: List[str], embeddings: List[List[float]], metadatas: List[Dict]) -> int:
        ids = [f"{m.get('document', 'doc')}_p{m.get('page', 1)}_{m.get('chunk_index', 0)}_{uuid.uuid4().hex[:8]}" for m in metadatas]
        self.collection.add(ids=ids, documents=chunks, embeddings=embeddings, metadatas=metadatas)
        return len(chunks)

    def query(self, query_embedding: List[float], top_k: int, where: Optional[Dict] = None) -> Dict:
        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, max(1, self.collection.count())),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        return self.collection.query(**kwargs)

    def count(self) -> int:
        return self.collection.count()

    def list_documents(self) -> List[Dict]:
        data = self.collection.get(include=["metadatas"])
        counts: Dict[str, int] = {}
        for meta in data.get("metadatas") or []:
            doc = meta.get("document", "unknown")
            counts[doc] = counts.get(doc, 0) + 1
        return [{"filename": k, "chunk_count": v} for k, v in sorted(counts.items())]


class SupabasePgVectorStore(VectorStoreInterface):
    """Cloud pgvector adapter placeholder for Supabase integration."""

    def __init__(self, dsn: str = "") -> None:
        self.dsn = dsn

    def add_chunks(self, chunks: List[str], embeddings: List[List[float]], metadatas: List[Dict]) -> int:
        raise NotImplementedError("Supabase pgvector integration is configured separately.")

    def query(self, query_embedding: List[float], top_k: int, where: Optional[Dict] = None) -> Dict:
        raise NotImplementedError("Supabase pgvector integration is configured separately.")

    def count(self) -> int:
        return 0

    def list_documents(self) -> List[Dict]:
        return []
