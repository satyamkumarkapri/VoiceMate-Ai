# Known Limitations

1. **Firecrawl Credits (`HTTP 402`)**: Live Firecrawl `/search` returned `HTTP 402` (credits exhausted on current key); web search falls back to Wikipedia, DuckDuckGo, and arXiv.
2. **Cloudflare Workers AI (`CLOUDFLARE_ACCOUNT_ID`)**: `CLOUDFLARE_API_TOKEN` is valid (`200 OK`), but `/client/v4/accounts` returned `[]` due to token scope; set `CLOUDFLARE_ACCOUNT_ID` in `.env` for Workers AI generation.
3. **MongoDB Atlas Network Access**: `cluster0.wi1p9bt.mongodb.net` timed out (`ServerSelectionTimeoutError`) from the current network; local `mongod` (`27017`) and SQLite dev fallback work.
4. **Gemini `gemini-2.5-pro`**: Returned `HTTP 404` on the current API key; `gemini-3.5-flash-lite` is verified active.
5. **Supabase**: `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` are not configured in `.env`.
