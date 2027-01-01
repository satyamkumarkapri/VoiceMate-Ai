# API Endpoint Inventory

Total OpenAPI paths registered in `run_local.py`: **106**

## Core Chatbot, Search & Research (`/api/*`)
- `GET /api/conversations` — List & search user conversations
- `POST /api/conversations` — Create conversation
- `GET /api/conversations/{conv_id}` — Get conversation + messages
- `PATCH /api/conversations/{conv_id}` — Rename / pin conversation
- `DELETE /api/conversations/{conv_id}` — Delete conversation
- `GET /api/conversations/{conv_id}/export` — Export conversation
- `POST /api/chat` — Unified multi-provider chat completion
- `POST /api/chat/stream` — Unified SSE streaming chat
- `POST /api/chat/vision` — Multimodal image/diagram analysis
- `POST /api/chat/feedback` — Store answer thumbs-up/down feedback
- `GET /api/chat/models` — List Auto + verified provider models
- `GET /api/providers/health` — Live provider configuration & health status
- `POST /api/search` — Universal web + document + academic search
- `GET /api/search/history` — User search history
- `POST /api/research` — Multi-step Deep Research synthesis

## Auth & User Management (`/api/v1/auth/*`, `/api/v1/users/*`)
- `POST /api/v1/auth/register`, `/login`, `/refresh`, `/logout`
- `POST /api/v1/auth/forgot-password`, `/forgot-password/request`, `/forgot-password/confirm`
- `GET /api/v1/auth/me`, `PATCH /api/v1/auth/profile`
- `GET /api/v1/auth/history`, `GET /api/v1/history`, `GET /api/v1/documents`
- `GET /api/v1/auth/mentor/students`, `/api/v1/auth/admin/users`, `/api/v1/admin/analytics`

## Health & Registry
- `GET /health`, `GET /api/v1/health`, `GET /api/v1/health/database`, `GET /api/v1/models/registry`

## Six Academic Modules (`/api/v1/module1*` .. `/api/v1/platform/*`)
- Module 1: `/api/v1/module1/{text,image,audio,video}`, `/api/v1/module1-lab/{concepts,models,disc-vs-gen,economics,tokenize,tokenize/compare}`
- Module 2: `/api/v1/module2/{classify,generate,simplify,metrics,feedback}`, `/api/v1/module2-lab/{attention,next-token,compare-architectures,architecture-trace,decoding-playground,lifecycle}`
- Module 3: `/api/v1/module3/{upload,query,documents,extract-text,study-notes,compare,evaluation}`, `/api/v1/module3-lab/{collections,documents,upload,query,compare-retrieval,cosine,evaluate,index-benchmark,vector-stores}`, `/api/rag/{upload,query}`
- Module 4: `/api/v1/module4/{explain,metrics,comparisons,ratings}`, `/api/v1/module4-lab/{prompts,strategies,build,structured/validate,tools/execute,injection/check,injection/red-team,evaluations/human,evaluations/agreement}`
- Module 5: `/api/v1/module5-lab/{approaches,datasets,comparison,memory-estimate,dpo-loss,lora-smoke-run}`
- Module 6: `/api/v1/platform/{status,observability,select-model,mcp,kill-switch,hitl}`
