# Final Test Report

## 1. Lint & Frontend Build
- **Ruff (`services backend ml run_local.py tests --select E,F,W --ignore E501`)**: **0 errors** (`All checks passed!`)
- **Frontend Production Build (`cd frontend && npm run build`)**: **Passed** (`tsc -b && vite build`, `1802 modules transformed`, built in `1.94s`)

## 2. Backend & Live Provider Integration Tests
- **Multi-Model + Factual Accuracy + Accessibility/Docker (`tests/test_multi_model_engine.py`, `tests/test_factual_accuracy.py`, `tests/test_accessibility_and_docker.py`)**:
  - **16/16 passed** (run as part of 20-test batch: 19 passed, 1 failed on Atlas timeout).
  - Verified live: NVIDIA NIM generation & streaming, Gemini multi-model roles, Groq models + generation + streaming, Cloudflare `/user/tokens/verify` (`token_valid: True`) + honest `needs_account_id` handling, Auto-mode fallback & strict Manual-mode non-override, `/api/chat/models`, 10-category question classifier, entity disambiguation, citation validation, and accessibility/Docker checks.
- **Auth & Gateway (`tests/test_auth_and_gateway.py`)**:
  - Against `.env` Atlas URI (`cluster0.wi1p9bt.mongodb.net`): `3 passed, 1 failed` (`test_auth_service_register_login_roles_and_history` failed because Atlas returned `ServerSelectionTimeoutError`).
  - Against local `mongod` (`MONGODB_URI=mongodb://localhost:27017`): **4/4 passed in 4.22s**.

## 3. Live Service Probes
- **Gemini**: `gemini-3.5-flash-lite` `200 OK`; `gemini-2.5-pro` `HTTP 404` on current key.
- **NVIDIA NIM**: `nemotron-3.5-lightning-30b-a3b`, `nemotron-3-nano-omni-30b-a3b-reasoning`, `qwen/qwen4-35b-a3b` `200 OK`.
- **Groq**: `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b` `200 OK`.
- **Cloudflare**: Token verified (`200 OK`); Workers AI generation blocked on missing `CLOUDFLARE_ACCOUNT_ID`.
- **Firecrawl**: Returned `HTTP 402` (credits exhausted on current key).
