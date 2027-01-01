# Module III — Embeddings, Vector Stores & RAG

## 1. Definition
Retrieval-Augmented Generation (RAG) grounds language model responses in external documents by indexing chunked text as searchable vectors/terms, retrieving relevant passages at query time, synthesizing an answer with inline citations, and validating every citation against retrieved evidence.

## 2. Why It Matters
RAG solves knowledge cutoffs, private-document QA, and hallucinations without costly model retraining, and enables visually impaired students to ask questions over their own PDFs/DOCX notes with auditable page references.

## 3. Architecture & Vector-Store Abstraction
- **Vector Store Abstraction:** [vector_stores.py](file:///d:/GenAi%20Project/VoiceMate-Ai/services/module3_service/vector_stores.py)
  - `LocalNumpyVectorStore` (Active offline fallback — exact cosine + IVF k-means benchmark)
  - `ChromaVectorStore` (Real HNSW cosine index — enabled when `chromadb` installed)
  - `AtlasVectorSearchAdapter` (`$vectorSearch` aggregation — Atlas cluster required)
  - `SupabasePgvectorAdapter` (`pgvector` `<=>` SQL + HNSW/IVFFlat schema — `SUPABASE_DB_URL` required)
  - **Key Integrity Rule:** These backends are NEVER misrepresented as interchangeable implementations.
- **RAG Engine & Lab:** [module3_lab.py](file:///d:/GenAi%20Project/VoiceMate-Ai/services/labs_service/module3_lab.py)
- **Pipeline:** Upload (`PDF/DOCX/TXT/CSV/JSON`, plus OCR hook if `rapidocr-onnxruntime` present) → Extraction → Cleaning → Offset-tracked Chunking → Embedding → Indexing → Hybrid Retrieval (`0.45 BM25 + 0.35 TF-IDF + 0.20 Dense`) → Extractive Grounded Synthesis → Strict Citation Validation (`[n]` bounds + token support overlap >= 0.35).
- **Frontend:** [Module3RAGHub.tsx](file:///d:/GenAi%20Project/VoiceMate-Ai/frontend/src/pages/Module3RAGHub.tsx)

## 4. Demonstration Steps
1. Open **Labs → III · RAG & Vectors → RAG Workspace**.
2. Create a collection, upload a `.txt`/`.pdf`/`.docx`/`.csv`/`.json` note with custom chunk size/overlap, verify ownership badge, and test deleting your own file.
3. Ask a question over the pre-seeded 6-subject study corpus (`datasets/rag_corpus/`) and inspect hybrid scores (`BM25`, `TF-IDF`, `Dense`) and citation verification count.
4. Open **Dense vs Sparse Lab** to compare `TF-IDF`, `BM25`, and `Dense` rankings + test pairwise cosine similarity.
5. Open **Evaluation & HNSW/IVF** and click **Run Live Evaluation & IVF Benchmark** to compute real **Hit Rate@5**, **MRR**, **NDCG@5**, **Citation Validity**, **Latency**, and **Flat Exact vs IVF Recall/Latency**.

## 5. Limitations & Viva Q&A
- **Limitation:** When `sentence-transformers` is not installed locally, the dense backend transparently falls back to a 64-dim `TfidfVectorizer + TruncatedSVD` LSA space (explicitly labeled `tfidf_lsa_svd_64d (local CPU fallback)` rather than pretending to be `all-MiniLM-L6-v2`).
- **Q1: Why hybrid retrieval (BM25 + Dense)?**  
  *A:* BM25 nails exact identifiers, formulas, and rare terms; dense embeddings capture paraphrases and conceptual similarity. Combining them improves recall and ranking stability.
- **Q2: Compare HNSW vs IVF indexing.**  
  *A:* Exact Flat scans 100% of vectors (`O(N)`, recall 1.0). IVF clusters vectors via k-means and probes `n_probe` nearest centroids (lower RAM, tunable recall vs latency). HNSW builds a multi-layer proximity graph giving high recall at sub-linear latency with higher RAM overhead.
- **Q3: How does citation validation prevent hallucinated citations?**  
  *A:* It checks both `[n]` index bounds AND lexical evidence overlap between the claim sentence and source passage `n`, flagging out-of-range or weakly supported markers.
