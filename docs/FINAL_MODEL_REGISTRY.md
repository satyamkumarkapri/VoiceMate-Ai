# Final Model Registry

Live models exposed via `GET /api/chat/models` (`backend/app/ai/model_registry.py`):

| Selector ID | Provider | Role | Status |
| --- | --- | --- | --- |
| `auto` | `auto` | Intelligent Router | Active |
| `gemini:gemini-3.5-flash-lite` | `gemini` | Fast Chat | Live Verified (`200 OK`) |
| `gemini:gemini-2.5-pro` | `gemini` | Reasoning | `HTTP 404` on current key |
| `gemini:gemini-2.5-flash` | `gemini` | Coding / Multimodal | Configured |
| `gemini:gemini-2.5-flash-lite` | `gemini` | Lightweight | Configured |
| `nvidia:nvidia/nemotron-3.5-lightning-30b-a3b` | `nvidia` | Fast Chat | Live Verified (`200 OK`) |
| `nvidia:nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | `nvidia` | Reasoning | Live Verified (`200 OK`) |
| `nvidia:qwen/qwen4-35b-a3b` | `nvidia` | Coding | Live Verified (`200 OK`) |
| `groq:openai/gpt-oss-20b` | `groq` | Fast General Chat | Live Verified (`200 OK`) |
| `groq:openai/gpt-oss-120b` | `groq` | Reasoning | Live Verified (`200 OK`) |
| `groq:qwen/qwen3.8-27b` | `groq` | Coding / Low Latency | Live Verified (`200 OK`) |
| `cloudflare:@cf/meta/llama-3.1-8b-instruct` | `cloudflare` | Workers AI | Needs `CLOUDFLARE_ACCOUNT_ID` |
| `local:Qwen/Qwen2.5-0.5B-Instruct` | `local` | Offline Fallback | Local CPU/MPS |
