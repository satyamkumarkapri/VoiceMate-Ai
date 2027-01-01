# Provider Setup Guide

All provider secrets live exclusively in `.env` (gitignored). Blank placeholders are maintained in `.env.example`.

## Environment Variables

```env
# Google Gemini
GEMINI_API_KEY=
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_FAST_MODEL=gemini-3.5-flash-lite
GEMINI_REASONING_MODEL=gemini-2.5-pro
GEMINI_CODING_MODEL=gemini-2.5-flash
GEMINI_LIGHTWEIGHT_MODEL=gemini-2.5-flash-lite

# NVIDIA NIM
NVIDIA_API_KEY=
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_DEFAULT_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b

# Groq
GROQ_API_KEY=
GROQ_DEFAULT_MODEL=openai/gpt-oss-20b

# Cloudflare Workers AI & AI Gateway
CLOUDFLARE_API_TOKEN=
CLOUDFLARE_ACCOUNT_ID=
CLOUDFLARE_DEFAULT_MODEL=@cf/meta/llama-3.1-8b-instruct
CLOUDFLARE_AI_GATEWAY_ENABLED=false
CLOUDFLARE_AI_GATEWAY_BASE_URL=
```

## Verification Commands
- Lint: `.venv/bin/ruff check services backend ml run_local.py tests --select E,F,W --ignore E501`
- Tests: `.venv/bin/pytest tests/test_multi_model_engine.py tests/test_factual_accuracy.py -v`
- Benchmark: `.venv/bin/python training/benchmark_multi_model.py`
- Frontend build: `cd frontend && npm run build`
