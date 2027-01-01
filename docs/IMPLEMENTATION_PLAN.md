# Implementation Plan

1. **Create `backend/app/ai/` Modular Package**:
   - `model_capabilities.py`, `model_registry.py`, `model_router.py`, `fallback_manager.py`, `response_normalizer.py`, `context_manager.py`, `conversation_engine.py`, `provider_health.py`.
   - Wire `services/ai_engine/api.py` and `services/ai_engine/llm_provider.py` to use these modules cleanly without breaking existing routes.
2. **Complete Unified Chatbot Controls (`AIChatPage.tsx` + `/api/chat`)**:
   - Add **Stop generation** (`AbortController` on `/api/chat/stream`), **Edit user message** (`edit_message_id` truncation + re-run), and **Continue generation** ("Continue" button on assistant messages).
3. **Resilient Web Search Fallback & Security Hardening**:
   - Ensure `firecrawl_service.py` and `search_engine.py` surface `HTTP 402` quota errors honestly and fall back to Wikipedia/DuckDuckGo instant/HTML search only when safe, without ever fabricating URLs.
   - Add `SUPABASE_URL=` and `SUPABASE_SERVICE_ROLE_KEY=` placeholders to `.env.example` and `services/shared/config.py`.
4. **End-to-End Verification & Final Reports**:
   - Run `ruff`, `pytest`, `npm run build`, live backend & frontend startup checks, and browser verification.
   - Publish `docs/FINAL_SETUP_REPORT.md`, `docs/FINAL_TEST_REPORT.md`, `docs/FINAL_API_INVENTORY.md`, `docs/FINAL_MODEL_REGISTRY.md`, `docs/FINAL_DEPLOYMENT_GUIDE.md`, and `docs/FINAL_KNOWN_LIMITATIONS.md`.
