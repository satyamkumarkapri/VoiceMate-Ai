# VoiceMate AI

**Voice-First Study Companion for Visually Impaired Learners: Describing Diagrams, Reading Notes Aloud, and Grounded Research**

*Learn by listening. Understand by speaking. Ask anything. Research deeply.*

[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](services/api_gateway/main.py)
[![React + TypeScript](https://img.shields.io/badge/Frontend-React%2019%20%2B%20TypeScript-0F1E36.svg)](frontend/package.json)
[![PyTorch](https://img.shields.io/badge/AI-PyTorch%20%2B%20Transformers-EE4C2C.svg)](ml/module2/models.py)

---

## Overview & Problem Statement

Visually impaired students face major barriers when studying PDFs, diagrams, lecture videos, and mathematical derivations. VoiceMate AI is an accessibility-first (WCAG 2.2 AA), voice-driven AI learning platform and six-module Generative AI engineering system (**25CS2207E**) combining:

- **Voice Assistant & Document Reader**: Keyboard-accessible TTS, adjustable speech rate, high-contrast theme, and structured audio output.
- **Hybrid AI Brain (`services/ai_engine`)**: Google Gemini (`gemini-3.5-flash-lite`), Firecrawl v2 live web search/scraping, ChromaDB RAG, safe AST math evaluation, and local `Qwen/Qwen2.5-0.5B-Instruct` (+ OpenFrontier-10K LoRA fallback).
- **Six Interactive Academic AI Labs (`services/labs_service`, `services/platform_ops`)**: Live tokenization, Transformer attention inspection, hybrid RAG benchmarks, prompt security & tool calling, LoRA fine-tuning, and MLOps/MCP.

---

## Six Academic Modules (25CS2207E)

| Module | Topic | Key Features | Location |
|---|---|---|---|
| **Module I** | GenAI & Tokenization | Multilingual tokenizers (`Qwen2.5 BPE`, `WordPiece`, `Word`; EN/HI/TE), model catalog, token economics | [module1_lab.py](services/labs_service/module1_lab.py) |
| **Module II** | Foundations of Gen Models | Real `Q/K/V` attention weights on custom PyTorch Encoder, Decoder, and Seq2Seq models + decoding playground | [module2_lab.py](services/labs_service/module2_lab.py), [models.py](ml/module2/models.py) |
| **Module III** | Embeddings, Vectors & RAG | PDF/DOCX/TXT/CSV/JSON ingestion, TF-IDF/BM25 vs dense, Flat vs IVF, ChromaDB/pgvector, Hit@5/MRR/NDCG@5 | [module3_lab.py](services/labs_service/module3_lab.py), [vector_stores.py](services/module3_service/vector_stores.py) |
| **Module IV** | Prompt Engineering & ICL | Versioning diff/restore, Pydantic structured output repair, allow-listed tools, 14-vector injection red-team | [module4_lab.py](services/labs_service/module4_lab.py) |
| **Module V** | Fine-Tuning & Adaptation | OpenFrontier-10K (`10,051` raw / `8,624` clean), MacBook M3 MPS LoRA, Colab GPU config, DPO loss math | [module5_lab.py](services/labs_service/module5_lab.py), [train_openfrontier.py](training/train_openfrontier.py) |
| **Module VI** | AI Platform Engineering | Policy router, PII-safe observability, circuit breakers, Admin kill switch, HITL queue, MCP JSON-RPC 2.0, Docker, CI, Terraform | [reliability.py](services/platform_ops/reliability.py), [mcp_server.py](services/platform_ops/mcp_server.py) |

---

## Project Structure

```text
VoiceMate-Ai/
├── frontend/                  # React 19 + Vite 6 + TypeScript + Tailwind v4 UI
├── services/
│   ├── api_gateway/           # Unified FastAPI gateway, rate limiting, CORS
│   ├── auth_service/          # JWT + Argon2 auth & RBAC (student/mentor/admin)
│   ├── ai_engine/             # Gemini provider, Firecrawl v2, router, AST math, search
│   ├── labs_service/          # Modules I–V interactive lab APIs
│   ├── platform_ops/          # Module VI observability, reliability, MCP server
│   ├── module1_service/       # Multimodal AI (text, Whisper audio, video, BLIP+OCR image)
│   ├── module2_service/       # Custom PyTorch Transformer inference
│   ├── module3_service/       # RAG engine, study notes, document compare, vector stores
│   └── module4_service/       # Offline Qwen2.5-0.5B + LoRA service
├── backend/app/database/      # Async MongoDB driver & health checks
├── ml/ & training/            # Custom Transformers & OpenFrontier-10K training/eval scripts
├── datasets/ & checkpoints/   # Dataset manifests, processed splits, trained weights
├── docker/ & terraform/       # Non-root Dockerfiles, Compose dev/prod, gated AWS IaC
├── .github/                   # CI/security workflows, Issue & PR templates
├── docs/                      # Architecture, module guides, audit, & viva documentation
├── scripts/                   # Safe GitHub sync helper (scripts/sync_github.sh)
├── tests/                     # Automated unit & integration tests (pytest)
└── run_local.py               # Single-process local runner mounting all services
```

---

## Quick Start

### 1. Environment Setup
```bash
cp .env.example .env
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd frontend && npm install && cd ..
```
Configure `.env` with your local `MONGODB_URI` (or local `mongod`), `GEMINI_API_KEY`, `GEMINI_MODEL=gemini-3.5-flash-lite`, and `FIRECRAWL_API_KEY`. Never commit `.env`.

### 2. Run Locally
```bash
# Option A: Unified local backend + Vite frontend
.venv/bin/python run_local.py
cd frontend && npm run dev

# Option B: Docker Compose (dev / prod)
docker compose -f docker/docker-compose.dev.yml up --build
```
- **Frontend**: `http://localhost:5173`
- **API Docs**: `http://localhost:8000/docs`

### Demo Logins (`.env`)
- **Student**: `student@voicemate.ai` / `Student@123!`
- **Mentor**: `mentor@voicemate.ai` / `Mentor@123!`
- **Admin**: `admin@voicemate.ai` / `Admin@123!`

---

## OpenFrontier-10K Training & RAG

```bash
# Download, validate, preprocess, train (MacBook M3 MPS), and evaluate
.venv/bin/python training/download_openfrontier.py
.venv/bin/python training/validate_openfrontier.py
.venv/bin/python training/preprocess_openfrontier.py
.venv/bin/python training/train_openfrontier.py --mode full --resume auto
.venv/bin/python training/evaluate_openfrontier.py --limit 12
```

---

## Testing & Verification

```bash
# Backend & integration test suite (30 passed, 0 failed)
.venv/bin/pytest tests/test_six_modules.py tests/test_ultimate_platform.py tests/test_firecrawl_gemini_integration.py -v

# Frontend TypeScript & Vite production build
cd frontend && npm run build
```

---

## Documentation Index
- [Documentation Hub](docs/README.md)
- [System Architecture](docs/architecture/SYSTEM_ARCHITECTURE.md) & [AI Provider Architecture](docs/architecture/AI_PROVIDER_ARCHITECTURE.md)
- [Local Setup](docs/setup/LOCAL_SETUP.md) & [Deployment Guide](docs/setup/DEPLOYMENT_GUIDE.md)
- [Real AI Transformation Report](reports/REAL_AI_TRANSFORMATION_REPORT.md) & [Cleanup Report](reports/REPOSITORY_CLEANUP_REPORT.md)
- [Demonstration Script](docs/academic/DEMONSTRATION_SCRIPT.md) & [Viva Preparation](docs/academic/VIVA_PREPARATION.md)
- [Final Test Report](reports/FINAL_TEST_REPORT.md) & [Model Evaluation](docs/evaluation/MODEL_EVALUATION.md)
- [GitHub Team Workflow](docs/development/GITHUB_TEAM_WORKFLOW.md) & [Known Limitations](docs/evaluation/KNOWN_LIMITATIONS.md)

## Contributing & License
See [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under the [MIT License](LICENSE).
