# Deployment Readiness Report

- **Frontend (Vercel)**: Deploy `frontend/` (`npm run build` -> `dist/`), set `VITE_API_BASE_URL=https://<backend-host>/api/v1`. Keep all AI/DB keys out of Vercel env vars.
- **Backend (Render / Docker)**: Deploy `run_local:app` or `docker-compose.yml` (`docker/requirements-lean.txt` verified in CI). Set `CORS_ORIGINS`, `JWT_SECRET_KEY`, `MONGODB_URI`, and AI provider keys in the backend environment dashboard; use `/api/v1/health` as the health check.
- **Free-Tier Limitations**: Ephemeral containers reset local `./data/chroma_db` and uploads on restart; configure MongoDB Atlas IP allowlist + optional Supabase pgvector for persistent cloud storage.
