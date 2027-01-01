# Real AI Transformation Report

## 1. What Was Implemented & Repaired
- **Unified Multi-Provider Engine (`backend/app/providers/` & `backend/app/ai/`)**:
  - Four cloud providers (`GeminiUnifiedProvider`, `NvidiaProvider`, `GroqProvider`, `CloudflareWorkersAIProvider`) plus `LocalOfflineProvider` (`Qwen2.5-0.5B-Instruct` + OpenFrontier LoRA) under one `ProviderRegistry` and `ConversationEngine`.
  - Lazy `transformers` imports in `backend/app/providers/local_provider.py` so lean CI/Docker builds (`docker/requirements-lean.txt`) start cleanly without heavy ML packages.
- **Unified Chatbot (`AIChatPage.tsx` + `services/ai_engine/api.py`)**:
  - Multi-turn conversation history, SSE streaming, Stop (`AbortController`), Regenerate, Edit User Message (`edit_message_id`), Continue, Copy, Markdown, Clickable Citations, Feedback, Model Selector (`Auto` + manual models), Voice Input/TTS, and File/Image Attachments.
- **Education, Syllabus & Hallucination Guard (`services/ai_engine/`)**:
  - Added `educational_institution` and `syllabus_curriculum` categories + `extract_education_context()` in `classifier.py`.
  - Added `SyllabusIndex` & `parse_syllabus_metadata()` in `syllabus_engine.py`, integrated into `module3_lab.py` ingestion.
  - Added institution entity filtering (`filter_sources_for_entity`) and `[General Academic Guidance]` fallback in `router.py` and `llm_provider.py` so syllabus/institution queries give structured, honest answers without inventing fees, dates, or fake URLs, while keeping strict abstention for unverified private individuals.

## 2. Verified Providers & Models
- **Google Gemini**: `gemini-3.5-flash-lite` (`200 OK`); `gemini-2.5-pro` returned `HTTP 404` on current key (auto-falls back to `groq/openai/gpt-oss-120b` in Auto mode).
- **NVIDIA NIM**: `nvidia/nemotron-3.5-lightning-30b-a3b`, `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`, `qwen/qwen4-35b-a3b` (`200 OK`).
- **Groq**: `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b` (`200 OK`).
- **Cloudflare Workers AI**: `CLOUDFLARE_API_TOKEN` valid (`200 OK`); `CLOUDFLARE_ACCOUNT_ID` required for live inference.
- **Firecrawl**: `HTTP 402` (credits exhausted on current key; falls back to Wikipedia/DuckDuckGo/arXiv).
- **Supabase**: Not configured (`SUPABASE_URL` / `SUPABASE_SERVICE_ROLE_KEY` unset).
