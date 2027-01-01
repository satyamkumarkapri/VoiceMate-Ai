# Deployment Guide

- **Frontend (Vercel)**: Root `frontend/`, build `npm run build`, output `dist`, env `VITE_API_BASE_URL=https://<backend-host>/api/v1`.
- **Backend (Render / Docker)**: Deploy `run_local:app` or `docker-compose.yml`, set `CORS_ORIGINS` to your frontend origin, and configure `/api/v1/health` as the health check.
- **Free-Tier Notes**: Ephemeral containers do not persist `./data/chroma_db` or uploaded files across restarts; use MongoDB Atlas + Supabase pgvector or persistent disk for cloud durability.
