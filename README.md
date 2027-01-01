# VoiceMate AI — Six-Module Generative AI & AI Platform Engineering Project

**Ask clearly. Explore deeply. Engineer real AI.**

VoiceMate AI is an accessibility-first, voice-enabled study companion and full six-module Generative AI workbench built with **React 19, Vite, TypeScript, Tailwind CSS v4, FastAPI, PyTorch, Hugging Face `tokenizers`, `rank-bm25`, scikit-learn, MongoDB (with explicit local dev fallback), ChromaDB, Docker, GitHub Actions, optional AWS Terraform IaC, and MCP**.

---

## Six-Module Syllabus Coverage

| Module | Lab Route | Real Implementation |
|---|---|---|
| **I · GenAI & Tokenization** | `/labs/module1` | AI concepts explorer, live discriminative vs generative PyTorch demo, verified model catalog (zero invented pricing), real multilingual **BPE, WordPiece, SentencePiece Unigram**, and project word tokenizers (**English, Telugu, Hindi**), token economics calculator. |
| **II · Transformer Foundations** | `/labs/module2` | Real `Q, K, V`, dot-product, scaled/masked scores, and softmax attention maps from trained `.pt` checkpoints; next-token logits & entropy; BERT/GPT/T5 live comparison; greedy/temp/top-k/top-p decoding playground; disk training curves. |
| **III · Embeddings & RAG** | `/module3` | Vector store abstraction (`LocalNumpy`, `ChromaDB`, gated `Atlas Vector Search`, gated `Supabase pgvector`), PDF/DOCX/TXT/CSV/JSON ingestion, collections & user-owned delete, `BM25` vs `TF-IDF` vs `Dense`, HNSW/IVF benchmark, strict citation verification, **Hit Rate@K, MRR, NDCG@K**. |
| **IV · Prompt Engineering** | `/labs/module4` | Prompt builder (zero-shot, few-shot, role, dynamic example selection, context isolation, step-summary CoT awareness), version control with unified diffs & restore, regression tests, Pydantic structured outputs with retry/fallback, allow-listed safe tools, human eval + **Cohen's Kappa**, 14-vector injection red-team suite. |
| **V · Fine-Tuning & Adaptation** | `/labs/module5` | Adaptation comparison matrix, RAM/VRAM feasibility estimator (16 GB CPU vs Colab GPU), live dataset & **OpenFrontier-10K** audit, separate local CPU vs Colab QLoRA configs, conceptual alignment + **interactive DPO loss math**, resumable PyTorch LoRA checkpoint smoke proof, base-vs-fine-tuned disk metrics. |
| **VI · AI Platform Engineering** | `/labs/module6` | Policy-based model selector, privacy-first observability (SHA-256 prompt hashing + PII redaction + optional Langfuse/LangSmith hooks), retry/backoff, circuit breakers, Admin kill switch, HITL queue, **MCP JSON-RPC 2.0** server (HTTP + stdio), non-root Dockerfiles, GitHub Actions CI/Security, optional least-privilege AWS Terraform IaC (`enable_ec2=false`). |

---

## Quick Start (Local CPU-Only Laptop)

### Backend (Unified Single-Process Server)
```powershell
python -m venv --system-site-packages .venv
.venv\Scripts\python.exe -m pip install pytest pytest-asyncio pydantic-settings argon2-cffi PyJWT pypdf pymongo motor tiktoken tokenizers rank-bm25
.venv\Scripts\python.exe run_local.py
```
- API Docs: `http://127.0.0.1:8000/docs`
- Health Probe: `http://127.0.0.1:8000/api/v1/health/database` (honestly reports `mongodb` vs `local_sqlite_dev_fallback`)

### Frontend
```powershell
cd frontend
npm install
npm run dev
```
- Open `http://localhost:5173`

### Demo Accounts (Development Only)
- **Student:** `student@voicemate.ai` / `Student@123!`
- **Mentor:** `mentor@voicemate.ai` / `Mentor@123!`
- **Admin:** `admin@voicemate.ai` / `Admin@123!`

*(Disable demo seeding in production via `SEED_DEMO_USERS=false` in `.env.production`.)*

---

## Testing
```powershell
.venv\Scripts\python.exe -m pytest tests/test_six_modules.py -v
cd frontend && npm run build
```

---

## Docker (Non-Root, Healthchecked)
```bash
docker compose -f docker/docker-compose.dev.yml up --build
```
Production template: `docker/docker-compose.prod.yml` + `.env.production.example`.

## Optional Cloud GPU Training & AWS Terraform
- **Colab GPU QLoRA Config:** `training/configs/openfrontier_colab_gpu.yaml` (gated behind `require_cuda: true`).
- **AWS Terraform IaC:** `terraform/` (see `terraform/README_COST_WARNING.md` — **do not apply without reviewing AWS cost estimates**).

---

## Documentation Index
- [Project Audit](docs/PROJECT_AUDIT.md)
- [Syllabus Coverage Matrix](docs/SYLLABUS_COVERAGE_MATRIX.md)
- [Missing Features & Bug Log](docs/MISSING_FEATURES.md)
- [Implementation Roadmap](docs/IMPLEMENTATION_ROADMAP.md)
- [Project Architecture](docs/PROJECT_ARCHITECTURE.md)
- [Viva Preparation & Demo Script](docs/VIVA_PREPARATION.md)
- [Rubric Evidence Matrix](docs/RUBRIC_EVIDENCE_MATRIX.md)
- [Module I](docs/MODULE_I_EXPLANATION.md) · [Module II](docs/MODULE_II_EXPLANATION.md) · [Module III](docs/MODULE_III_EXPLANATION.md) · [Module IV](docs/MODULE_IV_EXPLANATION.md) · [Module V](docs/MODULE_V_EXPLANATION.md) · [Module VI](docs/MODULE_VI_EXPLANATION.md)
