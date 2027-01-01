# Final Setup Report

## 1. Local Runtime Architecture
- **Backend (`run_local.py`)**: Unified FastAPI server (`106` OpenAPI routes) combining Auth, Unified AI Chatbot, Search, Deep Research, RAG, Multimodal Module 1, Custom Transformers Module 2, Offline Studio Module 4, and all Six Academic Labs (Modules I–VI).
- **Frontend (`frontend/`)**: React + Vite + TypeScript + Tailwind CSS (`npm run build` verified in `1.94s`).
- **AI Orchestration**:
  - `backend/app/providers/`: `GeminiUnifiedProvider`, `NvidiaProvider`, `GroqProvider`, `CloudflareWorkersAIProvider`, `LocalOfflineProvider`, `ProviderRegistry`.
  - `backend/app/ai/`: `model_capabilities.py`, `model_registry.py`, `model_router.py`, `fallback_manager.py`, `response_normalizer.py`, `context_manager.py`, `conversation_engine.py`, `provider_health.py`.

## 2. Service Status Summary
| Service | Status | Notes |
| --- | --- | --- |
| **Google Gemini** | Verified | `gemini-3.5-flash-lite` live `200 OK` |
| **NVIDIA NIM** | Verified | `nemotron-3.5-lightning-30b-a3b`, `nemotron-3-nano-omni-30b-a3b-reasoning`, `qwen/qwen4-35b-a3b` live `200 OK` |
| **Groq** | Verified | `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b` live `200 OK` |
| **Cloudflare Workers AI** | Partially Configured | `CLOUDFLARE_API_TOKEN` valid (`200 OK`); `CLOUDFLARE_ACCOUNT_ID` required |
| **Firecrawl** | Quota Exhausted (`402`) | Live search falls back to Wikipedia/DuckDuckGo |
| **MongoDB** | Local Verified / Atlas Timeout | Local `mongod` on `27017` + SQLite fallback operational; Atlas timed out (`ServerSelectionTimeoutError`) |
| **Supabase** | Not Configured | Optional `SUPABASE_URL` / `SUPABASE_SERVICE_ROLE_KEY` unset |
