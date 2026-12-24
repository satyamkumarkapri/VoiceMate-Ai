# VoiceMate AI – API Documentation

All Module 1–4 endpoints require a valid JWT access token via `Authorization: Bearer <token>` or HttpOnly cookie `voicemate_access_token`.

## Authentication (`/api/v1/auth`)
- `POST /api/v1/auth/register` — Register a new user (`student`, `mentor`, or `admin`).
- `POST /api/v1/auth/login` — Authenticate and receive access + refresh tokens.
- `POST /api/v1/auth/refresh` — Rotate refresh token and issue new access token.
- `POST /api/v1/auth/logout` — Revoke refresh token and clear cookies.
- `GET /api/v1/auth/me` — Get current user profile.
- `PUT /api/v1/auth/profile` — Update `full_name` and `accessibility` preferences.
- `POST /api/v1/auth/history` / `GET /api/v1/auth/history` — Log & retrieve learning history.
- `GET /api/v1/auth/mentor/students` — Mentor/Admin only: view student activity counts.
- `GET /api/v1/auth/admin/users` / `PATCH /api/v1/auth/admin/users/{id}` — Admin only: manage users & roles.

## Module 1 – Multimodal AI (`/api/v1/module1`)
- `POST /api/v1/module1/text`
  - Request: `{"question": "What is photosynthesis?"}`
  - Response: `{"answer": "...", "structured_for_audio": {"introduction": "...", "main_points": [...], "conclusion": "..."}, "model_used": "google/flan-t5-base"}`
- `POST /api/v1/module1/audio` (`multipart/form-data` `file`) -> `{"transcript": "...", "answer": "..."}`
- `POST /api/v1/module1/video` (`multipart/form-data` `file`) -> `{"summary": "...", "key_points": [...]}`
- `POST /api/v1/module1/image` (`multipart/form-data` `file`) -> `{"description": "...", "labels": [...], "reading_order": [...]}`

## Module 2 – Custom PyTorch Transformers (`/api/v1/module2`)
- `POST /api/v1/module2/classify` -> `{"predicted_class": "...", "confidence": 0.92, "probabilities": {...}}`
- `POST /api/v1/module2/generate` -> `{"generated_text": "..."}`
- `POST /api/v1/module2/simplify` -> `{"simplified_text": "..."}`
- `GET /api/v1/module2/metrics` -> Real training & test evaluation JSON.

## Module 3 – RAG Knowledge Hub (`/api/v1/module3`)
- `POST /api/v1/module3/upload` (`file`, `chunk_size`, `chunk_overlap`) -> `{"filename": "...", "chunks_indexed": 12}`
- `POST /api/v1/module3/query` -> `{"answer": "...", "sources": [{"document": "...", "page": 1, "content": "..."}], "retrieved_chunks": [...], "confidence": null}`
- `GET /api/v1/module3/documents` -> List indexed files.
- `GET /api/v1/module3/evaluation` -> 20-question RAG evaluation results.

## Module 4 – Offline AI & Fine-Tuning (`/api/v1/module4`)
- `POST /api/v1/module4/explain` -> `{"original_text": "...", "simplified_explanation": "...", "offline_mode": true, "adapter_loaded": true}`
- `GET /api/v1/module4/comparisons` -> 20 held-out examples + aggregated listener ratings.
- `POST /api/v1/module4/ratings` -> Submit real listener clarity ratings (1–5).
- `GET /api/v1/module4/metrics` -> LoRA training curve.
