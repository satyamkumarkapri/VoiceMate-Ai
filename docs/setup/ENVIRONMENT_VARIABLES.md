# Environment Variables

All secrets are stored exclusively in `.env` (gitignored). Blank placeholders live in `.env.example`.

| Variable | Purpose | Required? |
| --- | --- | --- |
| `JWT_SECRET_KEY` | JWT signing secret | Yes |
| `MONGODB_URI` / `MONGODB_DATABASE` | MongoDB Atlas or local `mongodb://localhost:27017` | Yes (or SQLite dev fallback) |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | Google Gemini Developer API | Recommended |
| `NVIDIA_API_KEY`, `NVIDIA_BASE_URL`, `NVIDIA_DEFAULT_MODEL` | NVIDIA NIM API Catalog | Optional |
| `GROQ_API_KEY`, `GROQ_DEFAULT_MODEL` | Groq OpenAI-compatible inference | Optional |
| `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_DEFAULT_MODEL` | Cloudflare Workers AI | Optional (`ACCOUNT_ID` required for inference) |
| `CLOUDFLARE_AI_GATEWAY_ENABLED`, `CLOUDFLARE_AI_GATEWAY_BASE_URL` | Optional Cloudflare AI Gateway | Optional |
| `FIRECRAWL_API_KEY` | Firecrawl web search & scraping | Optional (falls back to Wikipedia/DuckDuckGo) |
| `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `SUPABASE_DB_URL` | Optional Supabase pgvector / storage | Optional |
