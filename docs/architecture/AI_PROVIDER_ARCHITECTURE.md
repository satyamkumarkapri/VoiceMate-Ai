# AI Provider Architecture

All cloud and local models are accessed through `BaseLLMProvider` (`backend/app/providers/base.py`) and orchestrated by `ProviderRegistry` (`backend/app/providers/provider_registry.py`) and `backend/app/ai/`.

| Provider | Adapter | Verified Models | Status |
| --- | --- | --- | --- |
| Google Gemini | `gemini_provider.py` | `gemini-3.5-flash-lite` | Verified (`200 OK`); `gemini-2.5-pro` returned `404` on current key |
| NVIDIA NIM | `nvidia_provider.py` | `nemotron-3.5-lightning-30b-a3b`, `nemotron-3-nano-omni-30b-a3b-reasoning`, `qwen/qwen4-35b-a3b` | Verified (`200 OK`) |
| Groq | `groq_provider.py` | `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b` | Verified (`200 OK`) |
| Cloudflare Workers AI | `cloudflare_workers_ai_provider.py` | `@cf/meta/llama-3.1-8b-instruct` | Token valid (`200 OK`); needs `CLOUDFLARE_ACCOUNT_ID` |
| Local Offline | `local_provider.py` | `Qwen/Qwen2.5-0.5B-Instruct` (+ OpenFrontier LoRA) | Local CPU/MPS fallback |
