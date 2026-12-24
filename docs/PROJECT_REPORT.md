# VoiceMate AI – Final Project Report

## 1. Executive Summary
**VoiceMate AI** is a voice-first, accessibility-focused study companion for visually impaired learners. It combines four real AI modules, JWT role-based authentication (`student`, `mentor`, `admin`), a 20-page accessible React + TypeScript frontend, MongoDB, ChromaDB, and a Docker Compose + Nginx microservices architecture.

## 2. Implemented Architecture
- **Frontend**: React 19, Vite, TypeScript, Tailwind CSS v4, Framer Motion, Lucide React, Web Speech API (`speechSynthesis` + `SpeechRecognition`), MediaRecorder audio capture, high-contrast mode, adjustable font sizes (`normal`, `large`, `xlarge`), ARIA live regions, and keyboard shortcuts (`Alt+S`, `Alt+R`).
- **Backend Microservices**:
  - `api_gateway` (`:8000`): Unified proxy, CORS, sliding-window rate limiting, and aggregated `/health`.
  - `auth_service` (`:8001`): Argon2id password hashing, JWT access/refresh token rotation, HttpOnly cookies, profile & accessibility persistence, learning history, mentor & admin endpoints.
  - `module1_service` (`:8002`): Multimodal AI (`flan-t5-base` text, `whisper-tiny` audio, `cv2` + `whisper-tiny` + `flan-t5-base` video, `RapidOCR` + `blip-image-captioning-base` diagram/image).
  - `module2_service` (`:8003`): Inference & metrics for three custom PyTorch Transformers.
  - `module3_service` (`:8004`): ChromaDB + `all-MiniLM-L6-v2` + `flan-t5-base` grounded RAG for PDF, DOCX, TXT, CSV, and JSON.
  - `module4_service` (`:8005`): Offline `Qwen/Qwen2.5-0.5B-Instruct` + LoRA adapter inference (`local_files_only=True`) and real listener rating collection in MongoDB.

## 3. Experimental Results (Verified)

### Module 2 – Custom PyTorch Transformers (`allenai/sciq`, 70/15/15 split)
- **Encoder-Only Classifier (6 epochs)**: Train Loss `0.7546 -> 0.1071`, Val Loss `0.3729 -> 0.2511`, Test Accuracy **94.67%**, Weighted F1 **0.9409**.
- **Decoder-Only LM (5 epochs)**: Train Loss `5.9370 -> 4.1815`, Val Loss `4.9098 -> 4.3205`, Test Perplexity **72.76**.
- **Encoder-Decoder Simplifier (5 epochs)**: Train Loss `5.5964 -> 3.2126`, Val Loss `4.6462 -> 3.1475`, Unigram F1 **0.4644**.

### Module 3 – RAG Evaluation (20 Questions)
- Retrieval Hit Rate: **100.0%**
- Recall@5: **100.0%**
- Answer Faithfulness: **85.74%**
- Citation Correctness: **100.0%**

### Module 4 – Offline AI & LoRA Fine-Tuning (`Qwen/Qwen2.5-0.5B-Instruct`, Apache-2.0)
- LoRA (`r=8`, `alpha=16`, `q_proj/v_proj`, 2 epochs on 40 pairs): Train Loss `2.6564 -> 2.2446`.
- 20 held-out base vs. fine-tuned comparisons generated and stored in `data/results/module4_heldout_comparisons.json`.

## 4. Limitations & Future Improvements
- **Hardware Constraints**: Module 4 LoRA fine-tuning was run on CPU with 40 training pairs and 2 epochs due to local memory/time constraints; training on a dedicated GPU with the full SciQ support corpus will further improve simplification fluency.
- **Docker Daemon**: Docker Compose and per-service Dockerfiles are configured and validated structurally; `docker compose up -d --build` should be executed with Docker Desktop / Docker Engine running.
- **Listener Ratings**: Initial held-out examples have no fabricated ratings (`null` until real users submit clarity scores via `/api/v1/module4/ratings`).
