# VoiceMate AI

**Voice-First Study Companion for Visually Impaired Learners: Describing Diagrams and Reading Notes Aloud**

VoiceMate AI:  is a full-stack, microservices-based, accessibility-first educational AI platform built with React, TypeScript, Tailwind CSS, FastAPI, PyTorch, Hugging Face Transformers, ChromaDB, MongoDB, and Docker.

---

## Core Modules

1. **Module 1 – Multimodal AI Service (`services/module1_service`)**
   - **Text**: `POST /api/v1/module1/text` — Generates audio-structured educational answers (`introduction`, `main_points`, `conclusion`) using `google/flan-t5-base`.
   - **Audio**: `POST /api/v1/module1/audio` — Transcribes spoken questions via `openai/whisper-tiny` and answers them.
   - **Video**: `POST /api/v1/module1/video` — Extracts audio + representative frames from lecture videos, transcribes, and summarizes key points.
   - **Image**: `POST /api/v1/module1/image` — Runs `RapidOCR` + `Salesforce/blip-image-captioning-base` to extract labels, establish top-to-bottom/left-to-right reading order, and describe diagrams.
2. **Module 2 – Custom PyTorch Transformers (`ml/module2`, `services/module2_service`)**
   - **Encoder-Only Classifier**: Classifies student queries into 7 educational intents (`Definition`, `Explanation`, `Diagram`, `Example`, `Summary`, `Comparison`, `Procedure`).
   - **Decoder-Only LM**: Autoregressive explanation generator with causal masking and temperature / top-k / top-p sampling.
   - **Encoder-Decoder Simplifier**: Cross-attention seq2seq transformer converting complex text into spoken-friendly explanations.
3. **Module 3 – Grounded RAG Knowledge Hub (`services/module3_service`)**
   - Supports **PDF, DOCX, TXT, CSV, JSON** with configurable chunking, `all-MiniLM-L6-v2` embeddings, ChromaDB vector search, and strict citation-grounded answers (`confidence: null`).
4. **Module 4 – Offline AI & LoRA Fine-Tuning (`ml/module4`, `services/module4_service`)**
   - Runs **`Qwen/Qwen2.5-0.5B-Instruct`** (Apache-2.0) 100% offline (`local_files_only=True`) with PEFT **LoRA** fine-tuning and real listener clarity rating collection.

---

## Quick Start (Local Development)

### 1. Environment Setup
```bash
cp .env.example .env
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Start Databases
Start MongoDB locally (or via Docker):
```bash
mongod --dbpath ./data/mongodb_local --port 27017
```

### 3. Prepare Datasets, Train Module 2 & Download Offline Model
```bash
python -m ml.module2.prepare_dataset
python -m ml.module2.train_encoder
python -m ml.module2.train_decoder
python -m ml.module2.train_seq2seq
python -m services.module3_service.evaluate_rag
python -m ml.module4.download_model
python -m ml.module4.finetune_lora
```

### 4. Start Microservices & Frontend
Run each service in separate terminals (or use Docker Compose below):
```bash
uvicorn services.auth_service.main:app --port 8001
uvicorn services.module1_service.main:app --port 8002
uvicorn services.module2_service.main:app --port 8003
uvicorn services.module3_service.main:app --port 8004
uvicorn services.module4_service.main:app --port 8005
uvicorn services.api_gateway.main:app --port 8000
```
Frontend:
```bash
cd frontend && npm install && npm run dev
```

---

## Quick Start (Docker Compose)
```bash
cp .env.example .env
docker compose up -d --build
```
- **Public Frontend URL**: `http://localhost` (served via Nginx on port 80)
- **API Gateway**: `http://localhost:8000/docs`

### Demo Logins (configured via `.env`)
- **Student**: `student@voicemate.ai` / `Student@123!`
- **Mentor**: `mentor@voicemate.ai` / `Mentor@123!`
- **Admin**: `admin@voicemate.ai` / `Admin@123!`

---

## Documentation Index
- [Architecture](docs/ARCHITECTURE.md)
- [API Documentation](docs/API_DOCUMENTATION.md)
- [Dataset Documentation](docs/DATASET_DOCUMENTATION.md)
- [Model Training](docs/MODEL_TRAINING.md)
- [RAG Evaluation](docs/RAG_EVALUATION.md)
- [Security](docs/SECURITY.md)
- [Deployment](docs/DEPLOYMENT.md)
- [User Guide](docs/USER_GUIDE.md)
- [Project Report](docs/PROJECT_REPORT.md)
- [Ultimate Transformation Audit](documentation/ULTIMATE_TRANSFORMATION_AUDIT.md)

---

## AI Assistant, Universal Search & Deep Research (`services/ai_engine`)

- **AI Chat (`/chat`)**: SSE streaming (`POST /api/chat/stream`), standard chat (`POST /api/chat`), markdown rendering, copy/regenerate/edit/stop, conversation CRUD (`/api/conversations*`), voice input/output, and tool routing (`math`, `web`, `deep_research`, `documents`, `general`).
- **Universal Search (`/search`)**: Live Wikipedia, DuckDuckGo, arXiv academic search, and user document search (`POST /api/search`) with AI overview and search history (`/api/search/history`).
- **Deep Research (`/research`)**: Multi-subquestion decomposition and cited markdown report synthesis (`POST /api/research`) with Read Aloud and Markdown export.
- **Model Lab (`/model-lab`)**: Consolidated hub for Modules 1–4, Training, Evaluation, Diagrams, Document Reader, Lecture Summarizer, and live `/api/v1/models/registry` status.
- **Document Intelligence (`/documents`)**: Generate Study Notes (`POST /api/v1/module3/study-notes`) and Compare Two Documents (`POST /api/v1/module3/compare`).

### Run Platform Tests & Frontend Build
```bash
.venv/bin/pytest tests/test_ultimate_platform.py -v
cd frontend && npm run build
```
