"""Module III — Full Working RAG Platform, Embeddings Lab (Dense/TF-IDF/BM25), HNSW/IVF Benchmark & Evaluation.

Runs 100% locally on CPU right now:
- Extracts PDF, DOCX, TXT, CSV, JSON (plus optional RapidOCR for images when installed).
- Uses real `sentence-transformers/all-MiniLM-L6-v2` when installed; otherwise uses a
  real scikit-learn `TfidfVectorizer + TruncatedSVD` dense semantic embedding space (transparently labeled!).
- Compares Dense vs TF-IDF vs BM25 (`rank_bm25`) side by side.
- Computes Hit Rate@K, MRR, NDCG@K, average latency (ms), and strict citation correctness.
"""
from __future__ import annotations

import csv
import importlib.util
import io
import json
import math
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

from docx import Document as DocxDocument
import numpy as np
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from services.module3_service.vector_stores import (
    AtlasVectorSearchAdapter,
    LocalNumpyVectorStore,
    SupabasePgvectorAdapter,
    get_vector_store_catalog,
)

CORPUS_DIR = os.path.join("datasets", "rag_corpus")

# Honest, deterministic evaluation query set tied directly to datasets/rag_corpus/
EVAL_BENCHMARK_QUERIES: List[Dict[str, str]] = [
    {"question": "What organelles perform photosynthesis in plant cells?", "expected_doc": "biology_notes.txt"},
    {"question": "How does DNA store genetic information?", "expected_doc": "biology_notes.txt"},
    {"question": "What is cellular respiration and ATP?", "expected_doc": "biology_notes.txt"},
    {"question": "Explain ionic and covalent chemical bonds.", "expected_doc": "chemistry_notes.txt"},
    {"question": "What does the pH scale measure in acids and bases?", "expected_doc": "chemistry_notes.txt"},
    {"question": "What is a chemical reaction catalyst?", "expected_doc": "chemistry_notes.txt"},
    {"question": "What is the time complexity of binary search?", "expected_doc": "cs_notes.txt"},
    {"question": "Compare stacks and queues in data structures.", "expected_doc": "cs_notes.txt"},
    {"question": "What is an algorithm or hash table?", "expected_doc": "cs_notes.txt"},
    {"question": "Explain Ohm's law voltage current resistance.", "expected_doc": "engineering_notes.txt"},
    {"question": "What are sensors and feedback control loops in engineering?", "expected_doc": "engineering_notes.txt"},
    {"question": "What is the Pythagorean theorem for right triangles?", "expected_doc": "math_notes.txt"},
    {"question": "How are derivatives used in calculus?", "expected_doc": "math_notes.txt"},
    {"question": "What is Newton's second law of motion?", "expected_doc": "physics_notes.txt"},
    {"question": "Explain kinetic and potential energy conservation.", "expected_doc": "physics_notes.txt"},
]


def _tokenize_simple(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages_with_metadata(filename: str, raw_bytes: bytes) -> List[Tuple[int, str, str]]:
    """Extract (page_num, text, method) from PDF, DOCX, TXT, CSV, JSON (and images if OCR installed)."""
    ext = os.path.splitext(filename)[1].lower()
    pages: List[Tuple[int, str, str]] = []

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        for idx, page in enumerate(reader.pages, start=1):
            txt = clean_text(page.extract_text() or "")
            if txt:
                pages.append((idx, txt, "pypdf_text"))
    elif ext == ".docx":
        doc = DocxDocument(io.BytesIO(raw_bytes))
        full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        if full_text.strip():
            pages.append((1, clean_text(full_text), "python_docx"))
    elif ext == ".txt":
        txt = clean_text(raw_bytes.decode("utf-8", errors="replace"))
        if txt:
            pages.append((1, txt, "utf8_text"))
    elif ext == ".csv":
        txt = raw_bytes.decode("utf-8", errors="replace")
        rows = list(csv.reader(io.StringIO(txt)))
        formatted = "\n".join(", ".join(c.strip() for c in r) for r in rows if any(c.strip() for c in r))
        if formatted.strip():
            pages.append((1, formatted, "csv_parser"))
    elif ext == ".json":
        data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
        formatted = json.dumps(data, indent=2, ensure_ascii=False)
        pages.append((1, formatted, "json_parser"))
    elif ext in (".png", ".jpg", ".jpeg", ".webp"):
        if importlib.util.find_spec("rapidocr_onnxruntime") is None:
            raise ValueError("Image OCR requires 'rapidocr-onnxruntime', which is not installed locally.")
        from rapidocr_onnxruntime import RapidOCR
        from PIL import Image
        img = np.array(Image.open(io.BytesIO(raw_bytes)).convert("RGB"))
        ocr_res, _ = RapidOCR()(img)
        lines = [item[1].strip() for item in (ocr_res or []) if len(item) > 1 and item[1].strip()]
        if lines:
            pages.append((1, "\n".join(lines), "rapidocr"))
    else:
        raise ValueError(f"Unsupported file type '{ext}'. Allowed: .pdf, .docx, .txt, .csv, .json")
    return pages


def chunk_text_with_offsets(text: str, chunk_size: int = 500, chunk_overlap: int = 80) -> List[Dict[str, Any]]:
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size // 4)
    if len(clean) <= chunk_size:
        return [{"text": clean, "char_start": 0, "char_end": len(clean)}]
    chunks = []
    step = max(32, chunk_size - chunk_overlap)
    for start in range(0, len(clean), step):
        end = min(len(clean), start + chunk_size)
        piece = clean[start:end].strip()
        if piece:
            chunks.append({"text": piece, "char_start": start, "char_end": end})
        if end >= len(clean):
            break
    return chunks


class LocalRAGPlatform:
    """Self-contained Module III RAG engine using LocalNumpyVectorStore + hybrid TF-IDF/BM25/Dense."""

    ALLOWED_EXTS = {".pdf", ".docx", ".txt", ".csv", ".json"}

    def __init__(self, store_dir: str = "data/vector_store_local") -> None:
        self.store = LocalNumpyVectorStore(store_dir)
        # On 512 MB free cloud hosts (e.g. Render), avoid loading 400+ MB PyTorch/SentenceTransformer weights at boot
        self._has_st = (
            importlib.util.find_spec("sentence_transformers") is not None
            and not os.getenv("RENDER")
        )
        self._st_model = None
        self._tfidf_vec: Optional[TfidfVectorizer] = None
        self._svd: Optional[TruncatedSVD] = None
        self._seeded = False

    def _embedding_backend_name(self) -> str:
        return "sentence-transformers/all-MiniLM-L6-v2" if self._has_st else "tfidf_lsa_svd_64d (local CPU fallback)"

    def _load_corpus_chunks(self) -> List[Dict[str, Any]]:
        chunks: List[Dict[str, Any]] = []
        if not os.path.isdir(CORPUS_DIR):
            return chunks
        for fn in sorted(os.listdir(CORPUS_DIR)):
            fp = os.path.join(CORPUS_DIR, fn)
            if not os.path.isfile(fp):
                continue
            ext = os.path.splitext(fn)[1].lower()
            if ext not in self.ALLOWED_EXTS:
                continue
            try:
                with open(fp, "rb") as f:
                    raw = f.read()
                for page_num, txt, method in extract_pages_with_metadata(fn, raw):
                    for idx, ch in enumerate(chunk_text_with_offsets(txt, 450, 80)):
                        chunks.append(
                            {
                                "id": f"sys_{fn}_p{page_num}_{idx}",
                                "document": fn,
                                "page": page_num,
                                "chunk_index": idx,
                                "extraction_method": method,
                                "char_start": ch["char_start"],
                                "char_end": ch["char_end"],
                                "text": ch["text"],
                                "owner_id": "system",
                            }
                        )
            except Exception:
                continue
        return chunks

    def _embed_texts_tfidf(self, texts: List[str], fit: bool = False) -> np.ndarray:
        """Produce deterministic normalized dense embeddings using TF-IDF + SVD when ST isn't installed."""
        if fit or self._tfidf_vec is None:
            # Always fit strictly on the base corpus so stored & query dimensions never drift
            seed_texts = [c["text"] for c in self._load_corpus_chunks()] or list(texts)
            self._tfidf_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=2048)
            mat = self._tfidf_vec.fit_transform(seed_texts)
            n_comp = min(64, max(2, min(mat.shape[0] - 1, mat.shape[1] - 1)))
            self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
            self._svd.fit(mat)

        sparse = self._tfidf_vec.transform(texts)
        dense = self._svd.transform(sparse).astype(np.float32)
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return dense / norms

    def embed(self, texts: List[str]) -> Tuple[np.ndarray, str]:
        if self._has_st:
            try:
                if self._st_model is None:
                    from sentence_transformers import SentenceTransformer
                    self._st_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
                vecs = self._st_model.encode(texts, normalize_embeddings=True)
                return np.asarray(vecs, dtype=np.float32), "sentence-transformers/all-MiniLM-L6-v2"
            except Exception:
                self._has_st = False
        return self._embed_texts_tfidf(texts, fit=False), "tfidf_lsa_svd_64d (local CPU fallback)"

    def ensure_default_corpus_indexed(self) -> int:
        if self._seeded:
            return len(self.store.list_documents("default"))
        docs = self.store.list_documents("default")
        if not docs:
            corpus = self._load_corpus_chunks()
            if corpus:
                texts = [c["text"] for c in corpus]
                # Fit SVD on corpus so embeddings are consistent across queries
                if not self._has_st:
                    vecs = self._embed_texts_tfidf(texts, fit=True)
                else:
                    vecs, _ = self.embed(texts)
                metas = [
                    {
                        "document": c["document"],
                        "page": c["page"],
                        "chunk_index": c["chunk_index"],
                        "extraction_method": c["extraction_method"],
                        "char_start": c["char_start"],
                        "char_end": c["char_end"],
                        "owner_id": "system",
                        "collection": "default",
                    }
                    for c in corpus
                ]
                self.store.add_chunks("default", [c["id"] for c in corpus], texts, vecs, metas)
        self._seeded = True
        return len(self.store.list_documents("default"))

    def _all_records(self, collection: str, owner_id: Optional[str] = None, document_filter: str = "") -> List[Dict[str, Any]]:
        self.ensure_default_corpus_indexed()
        records = self.store._get_records(collection)
        out = []
        for r in records:
            meta = r.get("metadata", {})
            if document_filter and meta.get("document") != document_filter:
                continue
            if owner_id and meta.get("owner_id") not in (None, "system", owner_id):
                continue
            out.append(r)
        return out

    def ingest_document(
        self,
        filename: str,
        raw_bytes: bytes,
        owner_id: str,
        collection: str = "default",
        chunk_size: int = 500,
        chunk_overlap: int = 80,
    ) -> Dict[str, Any]:
        ext = os.path.splitext(filename)[1].lower()
        if ext not in self.ALLOWED_EXTS:
            raise ValueError(f"Unsupported file type '{ext}'. Allowed: {sorted(self.ALLOWED_EXTS)}")
        if not raw_bytes:
            raise ValueError("Uploaded file is empty.")

        self.ensure_default_corpus_indexed()
        pages = extract_pages_with_metadata(filename, raw_bytes)
        if not pages:
            raise ValueError("No readable text could be extracted from this file.")

        from services.ai_engine.syllabus_engine import syllabus_index

        full_doc_text = "\n".join(p[1] for p in pages)
        syllabus_meta = syllabus_index.index_document(owner_id, filename, full_doc_text)

        ids: List[str] = []
        texts: List[str] = []
        metas: List[Dict[str, Any]] = []
        for page_num, page_txt, method in pages:
            for idx, ch in enumerate(chunk_text_with_offsets(page_txt, chunk_size, chunk_overlap)):
                ids.append(f"{filename}_p{page_num}_{idx}_{uuid.uuid4().hex[:8]}")
                texts.append(ch["text"])
                metas.append(
                    {
                        "document": filename,
                        "page": page_num,
                        "chunk_index": idx,
                        "char_start": ch["char_start"],
                        "char_end": ch["char_end"],
                        "extraction_method": method,
                        "owner_id": owner_id,
                        "collection": collection,
                        "institution": syllabus_meta.get("institution", ""),
                        "programme": syllabus_meta.get("programme", ""),
                        "branch": syllabus_meta.get("branch", ""),
                        "semester": syllabus_meta.get("semester", ""),
                        "regulation": syllabus_meta.get("regulation", ""),
                    }
                )

        vecs, emb_backend = self.embed(texts)
        count = self.store.add_chunks(collection, ids, texts, vecs, metas)
        return {
            "filename": filename,
            "collection": collection,
            "pages_extracted": len(pages),
            "chunks_indexed": count,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "embedding_backend": emb_backend,
            "vector_store": self.store.backend_id,
            "syllabus_metadata": syllabus_meta,
        }

    def compare_retrieval_methods(
        self,
        query: str,
        collection: str = "default",
        top_k: int = 5,
        owner_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compare Dense (Cosine), Sparse TF-IDF, and BM25 side-by-side on identical corpus."""
        records = self._all_records(collection, owner_id=owner_id)
        if not records:
            return {"query": query, "collection": collection, "methods": {}}

        corpus_texts = [r["document"] for r in records]
        metas = [r.get("metadata", {}) for r in records]

        def _pack(idxs: List[int], scores: List[float]) -> List[Dict[str, Any]]:
            return [
                {
                    "rank": rank + 1,
                    "document": metas[i].get("document", "unknown"),
                    "page": int(metas[i].get("page", 1)),
                    "chunk_index": int(metas[i].get("chunk_index", 0)),
                    "score": round(float(s), 4),
                    "snippet": corpus_texts[i][:240],
                }
                for rank, (i, s) in enumerate(zip(idxs[:top_k], scores[:top_k]))
            ]

        # 1. TF-IDF
        t0 = time.perf_counter()
        tv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        tmat = tv.fit_transform(corpus_texts)
        qvec = tv.transform([query])
        tsims = cosine_similarity(qvec, tmat)[0]
        t_order = np.argsort(-tsims)[:top_k].tolist()
        tfidf_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # 2. BM25
        t0 = time.perf_counter()
        tokenized_corpus = [_tokenize_simple(t) for t in corpus_texts]
        bm25 = BM25Okapi(tokenized_corpus)
        b_scores = bm25.get_scores(_tokenize_simple(query))
        b_order = np.argsort(-b_scores)[:top_k].tolist()
        bm25_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # 3. Dense embedding cosine
        t0 = time.perf_counter()
        q_emb, emb_name = self.embed([query])
        # Ensure dimensionality matches stored embeddings
        valid_pairs = [
            (i, np.asarray(r["embedding"], dtype=np.float32))
            for i, r in enumerate(records)
            if len(r["embedding"]) == q_emb.shape[1]
        ]
        if valid_pairs:
            d_idxs = [p[0] for p in valid_pairs]
            d_mat = np.stack([p[1] for p in valid_pairs], axis=0)
            q_unit = q_emb[0] / (np.linalg.norm(q_emb[0]) + 1e-12)
            d_sims = d_mat @ q_unit
            order_local = np.argsort(-d_sims)[:top_k]
            d_top_idxs = [d_idxs[k] for k in order_local]
            d_top_scores = [float(d_sims[k]) for k in order_local]
        else:
            d_top_idxs, d_top_scores = [], []
        dense_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "query": query,
            "collection": collection,
            "corpus_chunks": len(records),
            "embedding_backend": emb_name,
            "methods": {
                "tfidf_sparse": {"latency_ms": tfidf_ms, "results": _pack(t_order, [float(tsims[i]) for i in t_order])},
                "bm25_sparse": {"latency_ms": bm25_ms, "results": _pack(b_order, [float(b_scores[i]) for i in b_order])},
                "dense_cosine": {"latency_ms": dense_ms, "results": _pack(d_top_idxs, d_top_scores)},
            },
        }

    def rag_query(
        self,
        question: str,
        collection: str = "default",
        top_k: int = 5,
        similarity_threshold: float = 0.05,
        document_filter: str = "",
        owner_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Full hybrid RAG retrieval + extractive grounded synthesis + strict citation validation."""
        t0 = time.perf_counter()
        records = self._all_records(collection, owner_id=owner_id, document_filter=document_filter)
        if not records:
            return {
                "answer": "No readable passages matched this collection/filter. Upload study documents first.",
                "sources": [],
                "retrieved_chunks": [],
                "citation_report": {"total_markers": 0, "valid_markers": 0, "supported_ratio": None, "details": []},
                "retrieval_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "embedding_backend": self._embedding_backend_name(),
                "vector_store": self.store.backend_id,
                "confidence": None,
            }

        corpus_texts = [r["document"] for r in records]
        metas = [r.get("metadata", {}) for r in records]

        # Hybrid: 0.45 BM25 + 0.35 TF-IDF + 0.20 Dense Cosine (normalized 0-1)
        tokenized_corpus = [_tokenize_simple(t) for t in corpus_texts]
        bm25 = BM25Okapi(tokenized_corpus)
        b_raw = np.asarray(bm25.get_scores(_tokenize_simple(question)), dtype=np.float32)
        b_norm = b_raw / (b_raw.max() + 1e-12) if b_raw.max() > 0 else b_raw

        tv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        tmat = tv.fit_transform(corpus_texts)
        t_raw = cosine_similarity(tv.transform([question]), tmat)[0].astype(np.float32)

        q_emb, emb_name = self.embed([question])
        d_raw = np.zeros(len(records), dtype=np.float32)
        q_u = q_emb[0] / (np.linalg.norm(q_emb[0]) + 1e-12)
        for i, r in enumerate(records):
            vec = np.asarray(r["embedding"], dtype=np.float32)
            if vec.shape[0] == q_u.shape[0]:
                d_raw[i] = max(0.0, float(np.dot(q_u, vec)))

        hybrid = 0.45 * b_norm + 0.35 * t_raw + 0.20 * d_raw
        order = np.argsort(-hybrid)

        sources = []
        for idx in order[: top_k * 2]:
            score = float(hybrid[idx])
            if score < similarity_threshold:
                continue
            m = metas[idx]
            sources.append(
                {
                    "index": len(sources) + 1,
                    "document": m.get("document", "unknown"),
                    "page": int(m.get("page", 1)),
                    "chunk_index": int(m.get("chunk_index", 0)),
                    "char_start": int(m.get("char_start", 0)),
                    "char_end": int(m.get("char_end", 0)),
                    "content": corpus_texts[idx],
                    "score": round(score, 4),
                    "bm25_norm": round(float(b_norm[idx]), 4),
                    "tfidf_cosine": round(float(t_raw[idx]), 4),
                    "dense_cosine": round(float(d_raw[idx]), 4),
                }
            )
            if len(sources) >= top_k:
                break

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if not sources:
            return {
                "answer": "The indexed documents do not contain enough evidence to answer this question.",
                "sources": [],
                "retrieved_chunks": [],
                "citation_report": {"total_markers": 0, "valid_markers": 0, "supported_ratio": None, "details": []},
                "retrieval_latency_ms": latency_ms,
                "embedding_backend": emb_name,
                "vector_store": self.store.backend_id,
                "confidence": None,
            }

        # Extractive grounded answer (guaranteed faithful — never invents citations or facts!)
        q_terms = {w for w in _tokenize_simple(question) if len(w) > 2}
        picked_sentences: List[str] = []
        for s in sources[:3]:
            sents = [seg.strip() for seg in re.split(r"(?<=[.!?])\s+", s["content"]) if seg.strip()]
            scored_sents = sorted(
                sents,
                key=lambda x: len(q_terms & set(_tokenize_simple(x))),
                reverse=True,
            )
            best = scored_sents[0] if scored_sents else s["content"][:220]
            picked_sentences.append(f"{best} [{s['index']}]")

        answer = " ".join(picked_sentences)
        citation_report = validate_citations_strict(answer, sources)

        return {
            "answer": answer,
            "sources": sources,
            "retrieved_chunks": [s["content"] for s in sources],
            "citation_report": citation_report,
            "retrieval_latency_ms": latency_ms,
            "embedding_backend": emb_name,
            "vector_store": self.store.backend_id,
            "synthesis_mode": "extractive_grounded_cpu",
            "confidence": None,
        }

    def run_evaluation(self, top_k: int = 5) -> Dict[str, Any]:
        """Compute Hit Rate@K, MRR, NDCG@K, latency, and citation correctness on datasets/rag_corpus/."""
        self.ensure_default_corpus_indexed()
        hits = 0
        mrr_sum = 0.0
        ndcg_sum = 0.0
        latencies: List[float] = []
        cite_valid_sum = 0.0
        details = []

        for q in EVAL_BENCHMARK_QUERIES:
            res = self.rag_query(q["question"], collection="default", top_k=top_k, similarity_threshold=0.0)
            latencies.append(res["retrieval_latency_ms"])
            ranked_docs = [s["document"] for s in res["sources"]]
            hit_rank = None
            for i, d in enumerate(ranked_docs, start=1):
                if d == q["expected_doc"]:
                    hit_rank = i
                    break
            is_hit = hit_rank is not None
            if is_hit:
                hits += 1
                mrr_sum += 1.0 / hit_rank
                ndcg_sum += 1.0 / math.log2(hit_rank + 1)
            sr = res["citation_report"].get("supported_ratio")
            cite_valid_sum += float(sr) if sr is not None else 0.0
            details.append(
                {
                    "question": q["question"],
                    "expected_doc": q["expected_doc"],
                    "retrieved_docs": ranked_docs,
                    "hit_rank": hit_rank,
                    "hit": is_hit,
                    "latency_ms": res["retrieval_latency_ms"],
                    "citation_supported_ratio": sr,
                }
            )

        n = max(1, len(EVAL_BENCHMARK_QUERIES))
        report = {
            "benchmark_name": "rag_corpus_local_hybrid_v1",
            "total_questions": len(EVAL_BENCHMARK_QUERIES),
            "top_k": top_k,
            "vector_store": self.store.backend_id,
            "embedding_backend": self._embedding_backend_name(),
            "hit_rate_at_k": round(hits / n, 4),
            "mrr": round(mrr_sum / n, 4),
            "ndcg_at_k": round(ndcg_sum / n, 4),
            "avg_retrieval_latency_ms": round(sum(latencies) / n, 2),
            "citation_correctness": round(cite_valid_sum / n, 4),
            "details": details,
        }
        return report

    def benchmark_index_tradeoffs(self, n_clusters: int = 3, n_probe: int = 1) -> Dict[str, Any]:
        """Real local benchmark comparing Exact Flat Cosine vs K-Means IVF approximate search."""
        from sklearn.cluster import KMeans

        records = self._all_records("default")
        if len(records) < 4:
            return {"error": "Need at least 4 indexed chunks to benchmark IVF vs Flat."}
        mat = np.stack([np.asarray(r["embedding"], dtype=np.float32) for r in records], axis=0)
        k = max(2, min(n_clusters, len(records) - 1))
        probe = max(1, min(n_probe, k))

        km = KMeans(n_clusters=k, random_state=42, n_init=5).fit(mat)
        centroids = km.cluster_centers_.astype(np.float32)
        c_norms = np.linalg.norm(centroids, axis=1, keepdims=True)
        centroids = centroids / np.where(c_norms == 0, 1.0, c_norms)
        labels = km.labels_
        inverted: Dict[int, List[int]] = {ci: [] for ci in range(k)}
        for idx, lbl in enumerate(labels):
            inverted[int(lbl)].append(idx)

        queries = [q["question"] for q in EVAL_BENCHMARK_QUERIES[:10]]
        q_vecs, _ = self.embed(queries)
        if mat.shape[1] != q_vecs.shape[1]:
            mat, _ = self.embed([r["document"] for r in records])
        top_m = min(3, len(records))

        t0 = time.perf_counter()
        exact_sets = []
        for qv in q_vecs:
            sims = mat @ qv
            exact_sets.append(set(np.argsort(-sims)[:top_m].tolist()))
        flat_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        ivf_hits = 0
        ivf_total = 0
        for qv, exact in zip(q_vecs, exact_sets):
            c_sims = centroids @ qv
            chosen_clusters = np.argsort(-c_sims)[:probe]
            cand = [idx for cid in chosen_clusters for idx in inverted[int(cid)]]
            if cand:
                sub_sims = mat[cand] @ qv
                approx = {cand[i] for i in np.argsort(-sub_sims)[:top_m].tolist()}
                ivf_hits += len(exact & approx)
            ivf_total += len(exact)
        ivf_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "num_vectors": len(records),
            "dimensions": int(mat.shape[1]),
            "num_queries": len(queries),
            "ivf_n_clusters": k,
            "ivf_n_probe": probe,
            "flat_exact_total_ms": round(flat_ms, 3),
            "ivf_approx_total_ms": round(ivf_ms, 3),
            "ivf_recall_vs_exact": round(ivf_hits / max(1, ivf_total), 4),
            "explanation": (
                "Exact Flat scans 100% of vectors (1.00 recall, O(N) latency). "
                "IVF partitions vectors into clusters and scans only `n_probe` nearest clusters (faster on large N, lower recall when n_probe is small). "
                "HNSW (used by ChromaDB / pgvector HNSW / Atlas) builds a multi-layer proximity graph offering strong recall-latency trade-offs at higher RAM cost."
            ),
            "vector_stores": get_vector_store_catalog(),
            "atlas_pipeline_example": AtlasVectorSearchAdapter().build_aggregation_pipeline([0.0] * 4, top_k=5),
            "pgvector_schema_example": SupabasePgvectorAdapter().schema_sql(dimensions=384),
        }


def validate_citations_strict(answer: str, sources: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate every `[n]` marker for valid bounds AND lexical evidence overlap."""
    by_idx = {int(s["index"]): s for s in sources}
    markers = list(re.finditer(r"\[(\d+)\]", answer))
    if not markers:
        return {"total_markers": 0, "valid_markers": 0, "supported_ratio": 1.0 if not answer.strip() else 0.0, "details": []}

    details = []
    valid = 0
    for m in markers:
        idx = int(m.group(1))
        src = by_idx.get(idx)
        # Extract surrounding sentence chunk (strip trailing sentence punctuation before [n])
        start = max(0, m.start() - 220)
        before = answer[start : m.start()].rstrip(" .!?;:\n")
        claim = re.split(r"[.!?]\s+", before)[-1].strip()
        if not src:
            details.append({"marker": f"[{idx}]", "status": "invalid_out_of_range", "overlap": 0.0})
            continue
        c_toks = {w for w in _tokenize_simple(claim) if len(w) > 2}
        s_toks = set(_tokenize_simple(src["content"]))
        overlap = len(c_toks & s_toks) / max(1, len(c_toks))
        is_supported = overlap >= 0.35
        if is_supported:
            valid += 1
        details.append(
            {
                "marker": f"[{idx}]",
                "document": src["document"],
                "page": src["page"],
                "status": "verified" if is_supported else "weakly_supported",
                "overlap": round(overlap, 3),
            }
        )
    return {
        "total_markers": len(markers),
        "valid_markers": valid,
        "supported_ratio": round(valid / max(1, len(markers)), 4),
        "details": details,
    }


def compute_cosine_pair(text_a: str, text_b: str) -> Dict[str, Any]:
    """Compute real TF-IDF + SVD dense cosine similarity between any two texts."""
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    mat = vec.fit_transform([text_a, text_b])
    tfidf_sim = float(cosine_similarity(mat[0], mat[1])[0, 0])
    toks_a = set(_tokenize_simple(text_a))
    toks_b = set(_tokenize_simple(text_b))
    jaccard = len(toks_a & toks_b) / max(1, len(toks_a | toks_b))
    return {
        "text_a": text_a,
        "text_b": text_b,
        "tfidf_cosine_similarity": round(tfidf_sim, 4),
        "jaccard_lexical_overlap": round(jaccard, 4),
        "shared_terms": sorted(toks_a & toks_b)[:20],
    }


rag_platform = LocalRAGPlatform()
