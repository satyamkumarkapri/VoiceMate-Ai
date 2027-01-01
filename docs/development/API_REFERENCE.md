# API Reference

Total OpenAPI routes in `run_local.py`: **106**

## Unified Chatbot, Search & Research (`/api/*`)
- `GET /api/conversations`, `POST /api/conversations`, `GET/PATCH/DELETE /api/conversations/{conv_id}`, `GET /api/conversations/{conv_id}/export`
- `POST /api/chat`, `POST /api/chat/stream`, `POST /api/chat/vision`, `POST /api/chat/feedback`
- `GET /api/chat/models`, `GET /api/providers/health`
- `POST /api/search`, `GET /api/search/history`, `POST /api/research`

## Auth, Users & Health (`/api/v1/*`)
- `POST /api/v1/auth/{register,login,refresh,logout,forgot-password,forgot-password/request,forgot-password/confirm}`
- `GET /api/v1/auth/me`, `PATCH /api/v1/auth/profile`, `GET /api/v1/auth/history`, `GET /api/v1/documents`, `GET /api/v1/history`
- `GET /health`, `GET /api/v1/health`, `GET /api/v1/health/database`, `GET /api/v1/models/registry`

## Academic Modules I–VI (`/api/v1/module1*` .. `/api/v1/platform/*`)
- Module I: `/api/v1/module1/{text,image,audio,video}`, `/api/v1/module1-lab/*`
- Module II: `/api/v1/module2/{classify,generate,simplify,metrics,feedback}`, `/api/v1/module2-lab/*`
- Module III: `/api/v1/module3/*`, `/api/v1/module3-lab/*`, `/api/rag/{upload,query}`
- Module IV: `/api/v1/module4/*`, `/api/v1/module4-lab/*`
- Module V: `/api/v1/module5-lab/*`
- Module VI: `/api/v1/platform/*`
