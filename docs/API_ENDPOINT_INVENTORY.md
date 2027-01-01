# VoiceMate AI — API Endpoint Inventory

All routes verified against live `http://127.0.0.1:8000/openapi.json` (`0` missing frontend routes).

## Core, Auth & Health
- `GET /health`, `GET /api/v1/health`, `GET /api/v1/health/database`
- `POST /api/v1/auth/register`, `POST /api/v1/auth/login`, `POST /api/v1/auth/refresh`, `POST /api/v1/auth/logout`
- `GET /api/v1/auth/me`, `PUT /api/v1/auth/profile`
- `GET/POST /api/v1/auth/history`, `GET /api/v1/history`, `GET /api/v1/documents`
- `GET /api/v1/auth/mentor/students`, `GET /api/v1/auth/admin/users`, `PATCH /api/v1/auth/admin/users/{user_id}`
- `GET /api/v1/models/registry`, `GET /api/v1/admin/analytics`

## Unified AI Chat, Search & Deep Research (`services/ai_engine`)
- `GET/POST /api/conversations`, `GET/PATCH/DELETE /api/conversations/{conv_id}`, `GET /api/conversations/{conv_id}/export`
- `POST /api/chat`, `POST /api/chat/stream`
- `POST /api/search`, `GET /api/search/history`, `POST /api/research`
- `GET /api/providers/health`

## Module 1 (Multimodal), Module 2 (Transformers), Module 3 (RAG), Module 4 (Offline AI)
- `POST /api/v1/module1/text`, `POST /api/v1/module1/audio`, `POST /api/v1/module1/video`, `POST /api/v1/module1/image`
- `POST /api/v1/module2/classify`, `POST /api/v1/module2/generate`, `POST /api/v1/module2/simplify`, `GET /api/v1/module2/metrics`
- `GET/POST /api/v1/module2/feedback`, `POST /api/v1/module2/feedback/{feedback_id}/approve`
- `GET /api/v1/module3/documents`, `POST /api/v1/module3/upload`, `POST /api/v1/module3/extract-text`, `POST /api/v1/module3/query`, `POST /api/v1/module3/study-notes`, `POST /api/v1/module3/compare`, `GET /api/v1/module3/evaluation`
- `POST /api/v1/module4/explain`, `GET /api/v1/module4/comparisons`, `POST /api/v1/module4/ratings`, `GET /api/v1/module4/metrics`

## Six-Module Academic Labs & Platform Ops
- Module I Labs: `/api/v1/module1-lab/*`
- Module II Labs: `/api/v1/module2-lab/*`
- Module III Labs: `/api/v1/module3-lab/*`
- Module IV Labs: `/api/v1/module4-lab/*`
- Module V Labs: `/api/v1/module5-lab/*`
- Module VI Platform & MCP: `/api/v1/platform/*`
