# Deployment Guide

## 1. Local Docker Compose Deployment
```bash
cp .env.example .env
# Update JWT_SECRET_KEY and demo passwords in .env
docker compose up -d --build
```
Verify health:
```bash
curl http://localhost/health
```

## 2. Cloud VM Deployment (Ubuntu 22.04+ / 24.04)
1. Provision a VM with at least 8 GB RAM (16 GB recommended for running all AI models simultaneously) and open ports `80` and `443`.
2. Install Docker Engine & Docker Compose plugin.
3. Clone the repository, copy `.env.example` to `.env`, set `APP_ENV=production`, generate a 64-char `JWT_SECRET_KEY`, and set `CORS_ORIGINS=https://your-domain.com`.
4. Pre-download offline model weights if deploying in an air-gapped environment:
   ```bash
   python3 -m ml.module4.download_model
   ```
5. Start the stack:
   ```bash
   docker compose up -d --build
   ```
6. Configure TLS termination (e.g., Certbot / Caddy / Cloud Load Balancer) in front of Nginx port 80.
