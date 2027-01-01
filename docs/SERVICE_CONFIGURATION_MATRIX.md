# Service Configuration Matrix

| Service | Classification | Verified Evidence | Blocker / Notes |
| --- | --- | --- | --- |
| **Google Gemini (`GEMINI_API_KEY`)** | **Configured and verified** (with model note) | `gemini-3.5-flash-lite` verified `200 OK` (750–1129 ms) | `gemini-2.5-pro` returned `HTTP 404` on this key |
| **NVIDIA NIM (`NVIDIA_API_KEY`)** | **Configured and verified** | `nemotron-3.5-lightning-30b-a3b`, `nemotron-3-nano-omni-30b-a3b-reasoning`, `qwen/qwen4-35b-a3b` verified `200 OK` | Reasoning models require `max_tokens >= 1024` for non-empty `content` |
| **Groq (`GROQ_API_KEY`)** | **Configured and verified** | `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b` verified `200 OK` (220–875 ms) | Streaming + non-streaming verified |
| **Cloudflare Workers AI (`CLOUDFLARE_API_TOKEN`)** | **Partially configured** | `/user/tokens/verify` returned `200 OK` (`token_valid: True`) | Missing `CLOUDFLARE_ACCOUNT_ID` (`/accounts` returned `[]` due to token scope) |
| **Cloudflare AI Gateway** | **Partially configured** | Config flags in `.env` (`CLOUDFLARE_AI_GATEWAY_ENABLED=false`) | Disabled by default; optional |
| **Firecrawl (`FIRECRAWL_API_KEY`)** | **Configured but failing (Quota/Billing)** | Key present; live `/search` returned `HTTP 402` | Free-tier credits exhausted or payment required on Firecrawl account |
| **MongoDB Atlas (`MONGODB_URI`)** | **Configured but failing (Network/IP)** | `mongodb+srv://...` set in `.env`; `ServerSelectionTimeoutError` on live connect | Local `mongod` (`127.0.0.1:27017`) and SQLite dev fallback work |
| **Local MongoDB (`127.0.0.1:27017`)** | **Configured and verified** | Running `mongod` PID 19724 on `27017` | Used when `MONGODB_URI=mongodb://localhost:27017` |
| **ChromaDB** | **Configured and verified** | Local persistent directory `./data/chroma` / `CHROMA_PERSIST_DIR` | Used by Module 3 RAG |
| **Supabase (`SUPABASE_URL`)** | **Missing credentials** | Not present in `.env` | Optional cloud pgvector/object storage |
| **Local Qwen / OpenFrontier LoRA** | **Configured and verified** | `checkpoints/` & `training/` preserved | CPU/MPS fallback available |
