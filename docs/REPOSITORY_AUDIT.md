# VoiceMate AI — Repository Audit

**Branch:** `chore/repository-cleanup`  
**Date:** 2027-01-01

## 1. Directory Classification

| Directory / File | Classification | Status / Action |
|---|---|---|
| `frontend/` | Essential Application (React 19 + Vite 6 + TypeScript + Tailwind v4) | **Retain**; untrack `frontend/tsconfig.tsbuildinfo` build cache |
| `services/api_gateway/`, `auth_service/`, `module1..4_service/` | Essential Microservices (FastAPI) | **Retain** |
| `services/ai_engine/` | Hybrid AI Brain (Gemini, Firecrawl, Router, Calculator, Search) | **Retain** |
| `services/labs_service/`, `services/platform_ops/` | Six-Module Academic Labs & MLOps (Observability, Reliability, MCP) | **Retain** |
| `services/labs/`, `services/platform/` | Empty obsolete directories | **Remove** (`rmdir`) |
| `backend/app/database/` | MongoDB Atlas / local MongoDB async driver | **Retain** |
| `ml/`, `training/`, `train_all.py` | Custom Transformers, OpenFrontier-10K pipeline & LoRA training | **Retain** |
| `checkpoints/openfrontier/`, `checkpoints/*.pt` | Active trained checkpoints & resume states | **Retain on disk** (ignored in Git for `openfrontier/`, `*.pt` archives) |
| `datasets/raw/`, `datasets/processed/` | OpenFrontier-10K (`312 MB` raw, `76 MB` SFT, `8.6 MB` eval) & Module 2/3 data | **Retain on disk** (large raw/processed JSONL gitignored) |
| `datasets/versions/`, `datasets/evaluation/` | Empty directories | **Remove** (`rmdir`) |
| `docker/`, `docker-compose.yml`, `terraform/`, `.github/workflows/` | Infrastructure, CI/CD, & Security Workflows | **Retain** + add `.dockerignore` & GitHub templates |
| `docs/`, `documentation/`, `reports/` | Technical, Academic, Viva & Audit Reports | **Retain** |
| `tests/` | Automated unit & integration tests (`pytest`) | **Retain** |
| `.env`, `data/models/`, `data/mongodb_local/`, `data/uploads/` | Sensitive / Local Runtime Artifacts | **Protected via `.gitignore`** (never committed) |

## 2. Secret & Dependency Findings
- **Secret Scan (`git grep`)**: `0` API keys or credentials found in tracked files.
- **Frontend (`frontend/package.json`)**: Lean (`react`, `react-dom`, `react-router-dom`, `react-markdown`, `framer-motion`, `lucide-react`, `tailwindcss`); no unused MUI or Bootstrap packages present.
- **Backend (`requirements.txt`)**: Added missing runtime imports `rank-bm25`, `beautifulsoup4`, `pyyaml`, and `psutil` used by `module3_lab.py`, `search_engine.py`, `train_openfrontier.py`, and `stability.py`.
