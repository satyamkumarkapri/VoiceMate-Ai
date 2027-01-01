# VoiceMate AI — Missing Features & Bug Log

## Critical Security & Functional Bugs (Fix in Phase 3)

1. **`POST /auth/forgot-password` allows unauthenticated account takeover** (`services/auth_service/main.py`): accepts only `email` + `new_password` and immediately overwrites the password hash without any verification token.
2. **Self-registration role escalation risk**: verify `RegisterRequest` in `services/auth_service/schemas.py` does not permit unauthenticated callers to mint `admin` accounts.
3. **`POST /api/v1/module3/query` drops `document_filter`** (`services/module3_service/main.py`): `RAGQueryRequest` defines `document_filter`, but `rag_engine.query(...)` is called without passing it.
4. **MongoDB `$regex` injection / ReDoS risk** (`services/ai_engine/api.py`): `GET /api/conversations?q=...` passes raw user query into `$regex` without `re.escape()`.
5. **Hardcoded `model_used` in SSE streaming** (`services/ai_engine/api.py`): `/api/chat/stream` always logs `"Qwen/Qwen2.5-0.5B-Instruct"` even when Gemini streamed the response.
6. **Hardcoded active status & stale metrics in `GET /models/registry`** (`services/auth_service/main.py`): reports Module 1 and Module 3 as `available: True` unconditionally and hardcodes evaluation strings instead of checking actual runtime capability & reading JSON result files.
7. **Eager heavy ML imports crash lean environments**: `services/module1_service/pipeline.py`, `services/module3_service/rag_engine.py`, `services/module4_service/main.py`, and `services/ai_engine/llm_provider.py` import `transformers`, `chromadb`, `sentence_transformers`, `peft`, `cv2`, `rapidocr_onnxruntime` at module import time.
8. **No standalone local persistence fallback when MongoDB is unreachable**: this Windows laptop has no local `mongod` and no Atlas network access, so local demo & API tests need an explicit dev SQLite persistence adapter (transparently labeled `"local_sqlite_dev_fallback"`, never `"mongodb"`).

## Missing Features by Module

### Module I — Generative AI & Tokenization
- AI Concepts Explorer with live discriminative vs generative and next-token prediction demos
- Model Comparison Laboratory (verified specs, unverified prices shown honestly as `Unverified / Not configured`)
- Tokenization Laboratory supporting real BPE, WordPiece, and SentencePiece/Unigram across English, Telugu, and Hindi
- Token Economics Calculator with context-limit warnings and cross-model comparisons

### Module II — Foundations of Generative Models
- Real Attention Extraction (`Q`, `K`, `V`, scaled dot-product, causal mask, softmax weights, multi-head averages) from trained PyTorch checkpoints
- Step-by-step Next-Token Prediction API (top logits, softmax probabilities, token selection)
- Greedy decoding mode + side-by-side Temperature / Top-k / Top-p playground
- Interactive Transformer Layer Explorer & BERT vs GPT vs T5 Architecture Comparison using all 3 trained models
- Training Lifecycle & Hallucination educational explorer backed by actual training JSON curves

### Module III — Embeddings, Vectors & RAG
- Vector store abstraction (`ChromaDB`, `Atlas Vector Search` adapter, `Supabase pgvector` adapter, plus `Local Numpy/TF-IDF` dev fallback)
- Sparse vs Dense Retrieval Lab (`TF-IDF`, `BM25`, `Cosine Similarity`, `Dense Embeddings` comparison)
- HNSW vs IVF indexing trade-off explanation & runnable local recall-vs-latency benchmark
- Document collection CRUD, per-user ownership validation, and file deletion (`DELETE /api/v1/module3/documents/{id}`)
- `NDCG@K` metric added to RAG evaluation alongside Hit Rate@K, MRR, latency, and citation correctness
- Strict citation verification returning verified vs unverified citation report
- Optional OCR hook for scanned PDFs/images

### Module IV — Prompt Engineering & In-Context Learning
- Prompt Studio builder + strategy runner (zero-shot, few-shot, role, example selection, context-based, CoT awareness without hidden reasoning exposure)
- Persistent Prompt Version Control (save, edit, history, diff, restore, regression test)
- Structured Output validator using Pydantic schemas with retry loop, safe fallback, and error reporting
- Allow-listed Safe Tool Calling sandbox (calculator, tokenizer, RAG search, unit/date converter — zero shell/code exec)
- Evaluation suite (rubrics, regression tests, LLM-as-judge adapter, human evaluation ratings, Cohen's Kappa agreement)
- Prompt Injection Defense engine (malicious user/doc/web detection, delimiter isolation, leakage guard, tool-misuse guard, red-team test suite)

### Module V — Fine-Tuning & Adaptation
- Adaptation Approaches comparison & RAM/VRAM Estimator (Prompting, RAG, Full FT, PEFT, LoRA, QLoRA, Adapters, Quantization)
- Live Dataset Quality & Provenance Inspector (OpenFrontier-10K manifest/audit + local datasets, duplicates, missing values, domain/difficulty distribution, licences)
- Separate CPU/local vs Google Colab GPU training configs (`training/configs/openfrontier_colab_gpu.yaml`, `training/colab_notebook_guide.md`)
- Alignment Concepts Explorer (RLHF, PPO, DPO, RLAIF — transparent conceptual & interactive DPO-loss math explorer)
- Reproducible Base vs Fine-Tuned Model Comparison API & Report

### Module VI — AI Platform Engineering
- Structured Observability Collector (duration, tokens, provider, errors, latency, retrieval, estimated cost, PII-safe logging) + optional Langfuse/LangSmith exporter
- Reliability controls: retry with exponential backoff, provider fallback, circuit breaker, correlation IDs, per-route rate limit, emergency kill switch (Admin-only), HITL approval queue
- Hardened Dockerfiles (non-root user) + healthchecks + dev/prod compose files
- GitHub Actions CI/CD workflows (`.github/workflows/ci.yml`, `.github/workflows/security.yml` with lint, typecheck, pytest, pip-audit, Trivy, Checkov)
- Modular optional AWS Terraform IaC (`terraform/` — VPC, IAM least privilege, ECR, EC2, cost warning)
- Safe MCP Server (JSON-RPC 2.0 stdio/HTTP wrapper) with tool discovery, schema validation, allow-list, permissions, timeout, and live explorer UI

### Documentation & Viva
- `docs/VIVA_PREPARATION.md`, `docs/PROJECT_ARCHITECTURE.md`, `docs/MODULE_I_EXPLANATION.md` through `docs/MODULE_VI_EXPLANATION.md`, `docs/RUBRIC_EVIDENCE_MATRIX.md`, `docs/DEMO_SCRIPT.md`, updated `README.md`.
