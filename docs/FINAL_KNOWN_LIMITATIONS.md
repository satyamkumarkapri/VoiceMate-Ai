# Final Known Limitations

1. **Cloudflare Workers AI Inference**: `CLOUDFLARE_API_TOKEN` is verified valid, but `/client/v4/accounts` returned `[]` (scoped token lacks `Account:Read`). Set `CLOUDFLARE_ACCOUNT_ID` in `.env` to enable Workers AI generation.
2. **Firecrawl Credits (`HTTP 402`)**: Live Firecrawl `/search` returned `HTTP 402` (credits exhausted on the current key). Web search falls back to Wikipedia/DuckDuckGo until Firecrawl credits are replenished.
3. **MongoDB Atlas Network Access**: `cluster0.wi1p9bt.mongodb.net` timed out (`ServerSelectionTimeoutError`) from the current network; whitelist the current IP in MongoDB Atlas Network Access or run with local `mongod` (`mongodb://localhost:27017`).
4. **Gemini `gemini-2.5-pro`**: Returned `HTTP 404` on the current API key; `gemini-3.5-flash-lite` is verified active.
5. **Supabase**: Not configured (`SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` are unset).
