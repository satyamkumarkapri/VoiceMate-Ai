# VoiceMate AI — Master Project Audit

**Date:** 2027-01-01  
**Branch:** `main`  
**Hardware:** MacBook Air M3 (16 GB unified memory, 512 GB SSD, macOS)

## 1. Platform Architecture Summary
- **Frontend (`frontend/`)**: React 19 + Vite 6 + TypeScript + Tailwind CSS v4 with cream/navy/teal/olive palette, WCAG 2.2 AA accessibility, `ErrorBoundary`, `CommandPalette` (`Cmd/Ctrl+K`), AI Chat, Universal Search, Deep Research, Document Reader, Voice Assistant, Diagram Explorer, and Six-Module AI Labs.
- **Unified Backend (`run_local.py` & `services/`)**: FastAPI + Pydantic contracts mounting Auth (JWT + Argon2), AI Engine (10-category classifier, entity disambiguation, abstention guard, citation validator, AST math, Gemini `gemini-3.5-flash-lite`, Firecrawl v2), Module 1–4 services, Six-Module Labs (`services/labs_service`), and Platform Ops (`services/platform_ops`: observability, policy router, kill switch, HITL, MCP JSON-RPC 2.0).
- **Training & Evaluation (`ml/`, `training/`, `datasets/`, `checkpoints/`)**: Custom PyTorch Encoder, Decoder, and Seq2Seq Transformers + `aimar00/OpenFrontier-10K` (`10,051` raw / `8,624` clean) Apple Silicon `mps` LoRA pipeline (`val_loss` `2.2579 → 1.9325`).
- **Infrastructure (`docker/`, `.github/workflows/`, `terraform/`)**: Hardened non-root Dockerfiles, Compose dev/prod, green GitHub Actions CI + Security Scans (ruff, pytest, tsc/vite, pip-audit, Trivy `v0.36.0`, Checkov), and gated AWS Terraform IaC (`enable_ec2=false`).
