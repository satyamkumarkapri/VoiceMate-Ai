# Final Deployment Guide

## Local Development (MacBook M3)
1. Start local MongoDB (if Atlas IP is not whitelisted):
   `mongod --dbpath ./data/mongodb_local --port 27017 --bind_ip 127.0.0.1`
2. Start unified backend:
   `MONGODB_URI=mongodb://localhost:27017 DEV_LOCAL_STORE_FALLBACK=true .venv/bin/uvicorn run_local:app --host 0.0.0.0 --port 8000`
3. Start frontend:
   `cd frontend && npm run dev -- --host 127.0.0.1 --port 5173`

## Production (Vercel + Render / Docker)
- **Frontend (Vercel)**: Set `VITE_API_BASE_URL=https://<your-backend-host>/api/v1`, build command `npm run build`, output `dist`.
- **Backend (Render / Docker)**: Set all secrets from `.env.example` in the platform environment dashboard (never commit `.env`), configure `CORS_ORIGINS` to include your Vercel domain, and use `/api/v1/health` as the health check path.
- **Free-Tier Note**: Ephemeral Render containers do not persist local `./data/chroma_db` or uploaded files across restarts; configure `SUPABASE_URL` / `SUPABASE_DB_URL` or persistent disk if cloud persistence is required.
