"""Module 3 RAG Engine: Document extraction, chunking, ChromaDB indexing, and grounded generation."""
import csv
import io
import json
import logging
import os
import re
from typing import Dict, List, Tuple
import uuid

from docx import Document as DocxDocument
from pypdf import PdfReader
import torch

from services.shared.config import get_settings
from services.shared.database import get_chroma_client

logger = logging.getLogger("module3_service.rag")


class RAGEngine:
    def __init__(self) -> None:
        self.settings = get_settings()
        self._embedder = None
        self._gen_tokenizer = None
        self._gen_model = None
        self._collection = None

    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading embedding model %s", self.settings.RAG_EMBEDDING_MODEL)
            self._embedder = SentenceTransformer(self.settings.RAG_EMBEDDING_MODEL)
        return self._embedder

    def _get_generator(self):
        if self._gen_model is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            model_id = self.settings.RAG_GENERATION_MODEL
            logger.info("Loading RAG generator %s", model_id)
            self._gen_tokenizer = AutoTokenizer.from_pretrained(model_id)
            self._gen_model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
        return self._gen_tokenizer, self._gen_model

    def _get_collection(self):
        if self._collection is None:
            client = get_chroma_client()
            self._collection = client.get_or_create_collection(
                name="voicemate_study_docs",
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    @staticmethod
    def clean_text(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    def extract_pages(self, filename: str, raw_bytes: bytes) -> List[Tuple[int, str]]:
        """Extract (page_number, text) tuples from PDF, TXT, DOCX, CSV, or JSON."""
        ext = os.path.splitext(filename)[1].lower()
        pages: List[Tuple[int, str]] = []

        if ext == ".pdf":
            reader = PdfReader(io.BytesIO(raw_bytes))
            for idx, page in enumerate(reader.pages, start=1):
                txt = self.clean_text(page.extract_text() or "")
                if txt:
                    pages.append((idx, txt))
        elif ext == ".docx":
            doc = DocxDocument(io.BytesIO(raw_bytes))
            full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
            if full_text.strip():
                pages.append((1, full_text))
        elif ext == ".txt":
            txt = raw_bytes.decode("utf-8", errors="replace")
            if txt.strip():
                pages.append((1, txt))
        elif ext == ".csv":
            txt = raw_bytes.decode("utf-8", errors="replace")
            rows = list(csv.reader(io.StringIO(txt)))
            formatted = "\n".join(", ".join(r) for r in rows if any(c.strip() for c in r))
            if formatted.strip():
                pages.append((1, formatted))
        elif ext == ".json":
            data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
            formatted = json.dumps(data, indent=2)
            pages.append((1, formatted))
        else:
            raise ValueError(f"Unsupported file type: {ext}")
        return pages

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 80) -> List[str]:
        clean = re.sub(r"\s+", " ", text).strip()
        if not clean:
            return []
        if len(clean) <= chunk_size:
            return [clean]
        chunks = []
        step = max(50, chunk_size - chunk_overlap)
        for start in range(0, len(clean), step):
            piece = clean[start : start + chunk_size].strip()
            if piece:
                chunks.append(piece)
            if start + chunk_size >= len(clean):
                break
        return chunks

    def index_document(
        self,
        filename: str,
        raw_bytes: bytes,
        chunk_size: int = 500,
        chunk_overlap: int = 80,
    ) -> int:
        pages = self.extract_pages(filename, raw_bytes)
        all_chunks: List[str] = []
        metadatas: List[Dict] = []
        ids: List[str] = []

        for page_num, page_text in pages:
            for idx, chunk in enumerate(self.chunk_text(page_text, chunk_size, chunk_overlap)):
                all_chunks.append(chunk)
                metadatas.append({"document": filename, "page": page_num, "chunk_index": idx})
                ids.append(f"{filename}_p{page_num}_{idx}_{uuid.uuid4().hex[:8]}")

        if not all_chunks:
            return 0

        embedder = self._get_embedder()
        embeddings = embedder.encode(all_chunks, normalize_embeddings=True).tolist()
        collection = self._get_collection()
        collection.add(ids=ids, documents=all_chunks, embeddings=embeddings, metadatas=metadatas)
        return len(all_chunks)

    def list_documents(self) -> List[Dict]:
        collection = self._get_collection()
        data = collection.get(include=["metadatas"])
        counts: Dict[str, int] = {}
        for meta in data.get("metadatas") or []:
            doc = meta.get("document", "unknown")
            counts[doc] = counts.get(doc, 0) + 1
        return [{"filename": k, "chunk_count": v} for k, v in sorted(counts.items())]

    def query(
        self,
        question: str,
        top_k: int = 5,
        similarity_threshold: float = 0.25,
        document_filter: str = "",
    ) -> Dict:
        collection = self._get_collection()
        if collection.count() == 0:
            return {
                "answer": "The uploaded documents do not provide enough information to answer this question. Please upload study materials first.",
                "sources": [],
                "retrieved_chunks": [],
                "confidence": None,
            }

        embedder = self._get_embedder()
        q_emb = embedder.encode([question], normalize_embeddings=True).tolist()
        query_kwargs = {
            "query_embeddings": q_emb,
            "n_results": min(max(top_k * 2, top_k), collection.count()),
            "include": ["documents", "metadatas", "distances"],
        }
        if document_filter:
            query_kwargs["where"] = {"document": document_filter}

        results = collection.query(**query_kwargs)

        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        q_terms = {w for w in re.findall(r"[a-z0-9]+", question.lower()) if len(w) > 2}
        candidates = []
        for doc_text, meta, dist in zip(docs, metas, dists):
            sim = 1.0 - float(dist)
            if sim >= similarity_threshold:
                d_terms = set(re.findall(r"[a-z0-9]+", doc_text.lower()))
                lex_overlap = len(q_terms & d_terms) / max(1, len(q_terms))
                rerank_score = round(0.75 * sim + 0.25 * lex_overlap, 4)
                candidates.append(
                    {
                        "document": meta.get("document", "unknown"),
                        "page": int(meta.get("page", 1)),
                        "chunk_index": int(meta.get("chunk_index", 0)),
                        "content": doc_text,
                        "score": round(sim, 4),
                        "rerank_score": rerank_score,
                    }
                )

        # Hybrid rerank descending
        candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
        sources = candidates[:top_k]
        retrieved_chunks = [s["content"] for s in sources]

        if not retrieved_chunks:
            return {
                "answer": "The uploaded documents do not provide enough information to answer this question.",
                "sources": [],
                "retrieved_chunks": [],
                "confidence": None,
            }

        context_block = "\n".join(
            f"[{s['document']} p.{s['page']}]: {s['content']}" for s in sources[:top_k]
        )
        prompt = (
            "Answer the student's question using ONLY the provided context. "
            "If the context does not contain the answer, say 'The uploaded documents do not provide enough information.'\n"
            f"Context:\n{context_block[:1600]}\n\nQuestion: {question}\nAnswer:"
        )

        tok, model = self._get_generator()
        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
        answer = tok.decode(out[0], skip_special_tokens=True).strip()

        if not answer:
            answer = retrieved_chunks[0]

        return {
            "answer": answer,
            "sources": sources,
            "retrieved_chunks": retrieved_chunks,
            "confidence": None,
        }


rag_engine = RAGEngine()
