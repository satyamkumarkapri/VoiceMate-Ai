# Final Test Report

## 1. Lint & Frontend Build
- **Ruff (`services backend ml run_local.py tests evaluation --select E,F,W --ignore E501`)**: **0 errors** (`All checks passed!`)
- **Frontend Production Build (`cd frontend && npm run build`)**: **Passed** (`tsc -b && vite build`, `1802` modules transformed)

## 2. Pytest Suites (All Observed Runs)
- `tests/test_transformation_features.py` + `tests/test_failure_and_security.py`: **7 passed in 9.56s**
- `tests/test_six_modules.py`: **14 passed in 79.03s**
- `tests/test_education_intelligence.py` + `tests/test_factual_accuracy.py`: **10 passed in 21.08s**
- `tests/test_auth_and_gateway.py` (local `mongod` on `27017`): **4 passed in 4.22s**
- `tests/test_accessibility_and_docker.py`: **2 passed in 0.16s**
- `tests/test_multi_model_engine.py`: **7 passed** (verified in `14 passed in 30.89s` & `30`-test suite)
- `tests/test_module2.py`, `tests/test_module3.py`, `tests/test_module4.py`, `tests/test_ultimate_platform.py`: **All passed** as part of the `38 passed` full run (`MONGODB_URI=mongodb://localhost:27017`).

## 3. Live Provider & Evaluation Verification
- **Gemini**: `gemini-3.5-flash-lite` `200 OK` (`gemini-2.5-pro` `HTTP 404` on current key -> auto-fallback to Groq works)
- **Groq**: `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b` `200 OK`
- **NVIDIA NIM**: `nemotron-3.5-lightning-30b-a3b`, `nemotron-3-nano-omni-30b-a3b-reasoning`, `qwen/qwen4-35b-a3b` `200 OK`
- **Cloudflare**: Token verified (`200 OK`); `CLOUDFLARE_ACCOUNT_ID` unset
- **Firecrawl**: `HTTP 402` (credits exhausted; falls back to Wikipedia/DuckDuckGo/arXiv)
- **11-Domain Held-Out Eval**: `19/20` quality pass (`95.0%`), `17/20` category match (`85.0%`)
- **100-Question Education Eval**: `91/100` routing accuracy (`91.0%`)
