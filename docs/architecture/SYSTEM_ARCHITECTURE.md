# System Architecture

VoiceMate AI is a voice-first, multi-provider conversational AI platform built with React + Vite + TypeScript on the frontend, FastAPI + Python on the backend, and MongoDB + ChromaDB for persistence and local vector retrieval.

```text
Frontend (React + Vite + TypeScript, port 5173)
  ├─ Main Product: AIChatPage (/), SearchPage, DeepResearchPage, Documents, Voice
  └─ Secondary Labs: AI Labs (Modules I–VI)
        │
        ▼
Unified FastAPI Gateway (run_local.py / services/api_gateway/main.py, port 8000)
  ├─ Auth & RBAC (services/auth_service/) — JWT + Argon2
  ├─ AI Engine (services/ai_engine/ + backend/app/ai/)
  ├─ Provider Layer (backend/app/providers/) — Gemini, NVIDIA NIM, Groq, Cloudflare, Local
  └─ Academic Labs (services/labs_service/, module1–4)
        │
        ▼
Data Layer
  ├─ MongoDB (Atlas or local mongod:27017) + SQLite dev fallback
  └─ ChromaDB / LocalNumpyVectorStore (./data/chroma_db)
```
