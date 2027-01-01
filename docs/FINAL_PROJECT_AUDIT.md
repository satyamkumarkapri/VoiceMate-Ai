# Final Project Audit

- **Audit Date**: 2027-01-01
- **Environment**: MacBook Air M3 (16 GB unified memory, macOS, Apple Silicon), Python 3.14.3 (`.venv`), Node/Vite (`frontend/`)
- **Primary Backend Entrypoint**: `run_local.py` (106 registered OpenAPI routes) + microservice parity in `services/api_gateway/main.py`

## Summary of Findings

### Working Core Systems
- **Unified Chatbot (`AIChatPage.tsx` + `services/ai_engine/api.py`)**: Multi-turn conversations, SSE streaming (`/api/chat/stream`), conversation CRUD/search/export, model selector (`/api/chat/models`), RAG upload (`/api/rag/upload`), vision (`/api/chat/vision`), feedback (`/api/chat/feedback`).
- **Four-Provider Layer (`backend/app/providers/`)**: `GeminiProvider`, `NVIDIAProvider`, `GroqProvider`, `CloudflareWorkersAIProvider`, `LocalFallbackProvider`, and `ProviderRegistry` are implemented.
- **Six Academic Modules (`services/labs_service/` & `frontend/src/pages/`)**: All Module I–VI pages and backend endpoints (`/api/v1/module1-lab/*` .. `/api/v1/module5-lab/*`, `/api/v1/platform/*`) are mounted and wired.
- **Authentication & RBAC (`services/auth_service/`)**: JWT access/refresh tokens, Argon2 password hashing, student/mentor/admin demo seeding, and role-protected endpoints all work (`200 OK`).

### Gaps & Issues Identified During Audit
1. **Missing `backend/app/ai/` Modular Package**: `services/ai_engine/` currently handles routing, context, fallback, and health inline rather than exposing the clean `backend/app/ai/` modules (`model_router.py`, `model_registry.py`, `model_capabilities.py`, `conversation_engine.py`, `context_manager.py`, `fallback_manager.py`, `response_normalizer.py`, `provider_health.py`).
2. **Chatbot UX Gaps**: `AIChatPage.tsx` supports streaming, regenerate, copy, feedback, voice input, TTS, and file/image upload, but lacks **Stop generation** (`AbortController`), **Edit user message**, and **Continue generation** controls.
3. **Firecrawl Credit Exhaustion (`HTTP 402`)**: Live probe of `firecrawl_service.search` returned `HTTP 402` (credits exhausted on current key). Web search needs honest quota/status surfacing and a non-fabricated fallback or clear user notification when Firecrawl returns `402`.
4. **MongoDB Atlas Unreachable (`ServerSelectionTimeoutError`)**: `MONGODB_URI` points to `cluster0.wi1p9bt.mongodb.net` which timed out from the current network; local `mongod` on `127.0.0.1:27017` and SQLite dev fallback (`./data/local_dev_store.sqlite3`) are operational.
5. **Cloudflare `CLOUDFLARE_ACCOUNT_ID` Unset**: `CLOUDFLARE_API_TOKEN` is verified valid (`200 OK`), but `/client/v4/accounts` returned `[]` due to token scope; `CLOUDFLARE_ACCOUNT_ID` must be supplied by the user for Workers AI execution.
6. **Supabase Not Configured**: `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` are not set in `.env`.
7. **Gemini Model Access**: `gemini-3.5-flash-lite` works (`200 OK`), while `gemini-2.5-pro` returned `HTTP 404` on the current API key.
