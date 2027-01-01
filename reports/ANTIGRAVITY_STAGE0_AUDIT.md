# Antigravity Stage 0 — Deep Repository, Hardware & Gap Audit

- **Generated At**: `2027-01-01T22:39:00+05:30`
- **Repository**: `VoiceMate-Ai` (MacBook Air M3 local environment)

## 1. Hardware & Compute Audit
- **OS & Architecture**: `macOS-27.3-arm64-arm-64bit-Mach-O`
- **CPU Cores**: `8`
- **Unified Memory**: `17.18 GB` total (`4.12 GB` free)
- **Disk Space**: `89 GiB` free of `460 GiB`
- **PyTorch**: `2.16.0` (`CUDA: False`, `MPS: False`)
- **MLX / MLX-LM**: Not installed (`False`)
- **Implication**: No CUDA/NVIDIA GPU is present; local training must run sequentially with small batches (`batch_size=1`), short sequences (`<=256`), and strict memory guards. Multi-GB raw dataset downloads are blocked locally.

## 2. `backend/` vs. `services/` Architecture Map
- **`backend/app/providers/`**: Unified `BaseLLMProvider` adapters (`gemini_provider.py`, `nvidia_provider.py`, `groq_provider.py`, `cloudflare_workers_ai_provider.py`, `local_provider.py`, `provider_registry.py`).
- **`backend/app/ai/`**: Orchestration layer (`model_capabilities.py`, `model_registry.py`, `model_router.py`, `fallback_manager.py`, `response_normalizer.py`, `context_manager.py`, `conversation_engine.py`, `provider_health.py`).
- **`services/ai_engine/`**: Consumes `backend/app/providers` & `backend/app/ai` to serve `/api/chat`, `/api/chat/stream`, `/api/search`, `/api/research`, `/api/conversations*` with Firecrawl + Wikipedia/DuckDuckGo/arXiv fallback.
- **`services/auth_service/` & `services/shared/`**: JWT + Argon2 auth, role checks (`student`, `mentor`, `admin`), MongoDB Atlas (`voicemate_ai`, healthy `78.59 ms`) + SQLite dev fallback.
- **`services/module1_service/` .. `module4_service/` & `labs_service/`**: Separate microservice FastAPI apps + unified `run_local.py` (`106` OpenAPI paths).
- **Provider Status**:
  - Gemini (`gemini-3.5-flash-lite`), Groq (`gpt-oss-20b`, `gpt-oss-120b`, `qwen3.8-27b`), NVIDIA NIM (`nemotron-3.5-lightning`, `nemotron-3-nano-omni`, `qwen4-35b`): **PASS** (live verified).
  - Cloudflare Workers AI: **PARTIAL** (`CLOUDFLARE_API_TOKEN` valid `200 OK`; `CLOUDFLARE_ACCOUNT_ID` unset).
  - Firecrawl: **PARTIAL** (`HTTP 402` credits exhausted on current key; Wikipedia/DuckDuckGo fallback active).

## 3. Dataset & Checkpoint Audit
- **`datasets/all_domain/`**: `train=6,089`, `val=761`, `test=762` (`7,612` total).
- **`datasets/classification/`**: `train=3,996`, `val=508`, `test=481` (`4,985` total).
- **`datasets/explanation_generation/`**: `train=3,996`, `val=508`, `test=481` (`4,985` total).
- **`datasets/text_simplification/`**: `train=3,996`, `val=508`, `test=481` (`4,985` total).
- **`datasets/question_answering/`**: `qa_pairs.json` (`2.97 MB`).
- **`datasets/diagram_understanding/`**: `ai2d_*.png` images.
- **`datasets/speech/`**: `librispeech_*.wav` audio files.
- **`datasets/rag_corpus/`**: `.txt`, `.docx` (`biology_summary.docx`), `.json` (`cs_highlights.json`).
- **`checkpoints/`**:
  - `encoder_best.pt` (`4.5 MB`), `decoder_best.pt` (`7.5 MB`), `seq2seq_best.pt` (`11 MB`).
  - `offline_lora_best/` (`2.1 MB` adapter) & `openfrontier/best_adapter/` (`4.1 MB` adapter).

## 4. Rubric Gap Table (`PASS / PARTIAL / MISSING`)

| Rubric Criterion | Status | Exact Paths & Notes |
| --- | --- | --- |
| Stage 1: Wide-range datasets & `reports/module2_dataset_card.md` | **PARTIAL** | `datasets/*` populated; `reports/module2_dataset_card.md` missing & `datasets/rag_corpus/` lacks `.csv`/`.md` sample |
| Stage 2: Custom 3 Transformers + `module2_report.md` + `module2_sampling_ablation.md` | **PARTIAL** | `checkpoints/{encoder,decoder,seq2seq}_best.pt` & `visualizations/*` exist; `reports/module2_report.md` & `reports/module2_sampling_ablation.md` missing |
| Stage 3: Offline LLM + TTS + `module4_report.md` + `module4_comparison.md` (20 cases) | **PARTIAL** | `checkpoints/openfrontier/best_adapter` & `services/module4_service/` exist; `reports/module4_report.md` & `reports/module4_comparison.md` missing |
| Stage 4: Module 1 schemas & Module 3 >=25 RAG Qs + `module3_rag_eval.md` | **PARTIAL** | Schemas & RAG exist (`tests/test_module1.py`, `tests/test_module3.py`); `reports/module3_rag_eval.md` missing |
| Stage 5: JWT shared dependency + Accessible React UI + 1-click demo logins | **PASS** | `services/shared/security.py`, `frontend/src/pages/LoginPage.tsx`, `frontend/src/context/AccessibilityContext.tsx` |
| Stage 6: Docker microservices, healthchecks & full test verification | **PARTIAL** | `docker-compose.yml` has separate containers; per-service `healthcheck:` blocks on `module1..4` & `chromadb` should be verified |
