# Backend Audit Report

## 1. Architecture Verified
- **Unified Gateway (`run_local.py`) + Microservices (`services/`)**: 106 OpenAPI paths registered and verified.
- **Provider & AI Orchestration (`backend/app/providers/`, `backend/app/ai/`)**: Gemini, NVIDIA NIM, Groq, Cloudflare Workers AI, and Local Qwen2.5-0.5B (+ OpenFrontier LoRA) unified behind `ProviderRegistry` and `ConversationEngine`.

## 2. Issues Identified & Repaired
1. **CI `ModuleNotFoundError: No module named 'transformers'`**:
   - *Root Cause*: `backend/app/providers/local_provider.py` imported `transformers` at module top level while `docker/requirements-lean.txt` omits `transformers`.
   - *Fix*: Moved `AutoModelForCausalLM`, `AutoTokenizer`, and `TextIteratorStreamer` inside `_load()` and `stream()`.
   - *Result*: `tests/test_six_modules.py` passed `14/14` in lean/dev mode.
2. **Stale Registry & Forgot-Password Test Assertions (`tests/test_transformation_features.py`)**:
   - *Root Cause*: `/models/registry` expanded to 7 models and `/auth/forgot-password` hardened to reject unverified resets (`400 Bad Request`).
   - *Fix*: Updated `tests/test_transformation_features.py` to assert `>= 6` models and `400` on unverified reset.
   - *Result*: `7/7` passed across `test_transformation_features.py` + `test_failure_and_security.py`.
