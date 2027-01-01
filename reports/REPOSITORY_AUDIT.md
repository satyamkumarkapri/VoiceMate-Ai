# Repository Audit (`Phase 0`)

- **Repository Root**: `/Users/satyamkumarkapri/Desktop/ Project/Gen Ai`
- **Backup Branch**: `chore/repository-reorganisation` (plus `backup/pre-cleanup-20270101`, `backup/stage0-audit-20270101`)
- **Current Branch**: `main`

## 1. Current Structure & Reference Analysis
- **Frontend (`frontend/`)**: React + Vite + TypeScript + Tailwind CSS (`framer-motion`, `lucide-react`, `react-markdown`, `react-router-dom` — all actively used; `vitest` in devDependencies).
- **Backend & Microservices (`services/`, `backend/`, `run_local.py`)**:
  - `backend/app/{ai,database,providers}`: Unified multi-provider adapters & orchestration.
  - `services/{ai_engine,api_gateway,auth_service,labs_service,module1_service..module4_service,platform_ops,shared}`: FastAPI microservices + unified `run_local.py` (`106` OpenAPI routes).
- **ML, Datasets & Evaluation (`datasets/`, `training/`, `checkpoints/`, `evaluation/`, `visualizations/`, `train_all.py`)**:
  - Active checkpoints (`encoder_best.pt`, `decoder_best.pt`, `seq2seq_best.pt`, `offline_lora_best/`, `openfrontier/best_adapter/`) and datasets (`all_domain/`, `classification/`, `explanation_generation/`, `text_simplification/`, `rag_corpus/`, `evaluation/`).
- **Infrastructure (`docker/`, `nginx/`, `terraform/`, `docker-compose.yml`, `.github/workflows/`)**:
  - Referenced directly by `ci.yml`, `security.yml`, `docker-compose.yml`, and `tests/test_accessibility_and_docker.py`.

## 2. Findings & Proposed Safe Actions
1. **Intentional Architecture Preservation**: Keep `services/`, `backend/`, `frontend/`, `docker/`, `nginx/`, `terraform/`, `datasets/`, `training/`, `checkpoints/`, and `evaluation/` at their current paths to preserve all Python imports, Docker `COPY` paths, CI workflows, and test discovery.
2. **Documentation Consolidation**:
   - Move top-level report files in `docs/` (`API_COMPLETENESS_REPORT.md`, `BACKEND_AUDIT_REPORT.md`, `DATABASE_INTEGRATION_REPORT.md`, `DEPLOYMENT_READINESS_REPORT.md`, `FINAL_TEST_REPORT.md`, `FULL_STACK_INTEGRATION_REPORT.md`, `REAL_AI_TRANSFORMATION_REPORT.md`, `SECURITY_AUDIT_REPORT.md`) into `reports/` so `docs/` holds clean reference documentation only.
   - Merge `docs/UPDATED_DEPLOYMENT_GUIDE.md` into `docs/setup/DEPLOYMENT_GUIDE.md` and delete the duplicate `UPDATED_DEPLOYMENT_GUIDE.md` (avoiding `UPDATED_*` prefixes per Phase 3).
   - Add `docs/features/ACCESSIBILITY_FEATURES.md` and `docs/training/TRAINING_GUIDE.md` to complete the Phase 2.2 documentation map.
3. **Preserved Files**: All source code, checkpoints, datasets, manifests, Dockerfiles, Terraform configs, GitHub workflows, `.env.example`, `.env.production.example`, `LICENSE`, `CONTRIBUTING.md`, and `README.md`.
