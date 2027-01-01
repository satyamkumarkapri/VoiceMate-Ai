# VoiceMate AI — Error Audit

**Date:** 2027-01-01  
**Target Server:** `run_local.py` (`http://127.0.0.1:8000`) + Vite Frontend (`http://127.0.0.1:5173`)

## Discovered Root Causes

1. **HTTP 404 on Accessible Document Reader (`DocumentReaderPage.tsx`)**:
   - Frontend called `POST /api/v1/module3/extract-text`, `POST /api/v1/module1/image`, `POST /api/v1/module1/text`, and `POST /api/v1/module4/explain`, none of which were mounted in `run_local.py`.
2. **HTTP 404 on Voice-First Study Assistant (`VoiceAssistantPage.tsx`)**:
   - Frontend called `POST /api/v1/module1/text`, `POST /api/v1/module1/audio`, and `POST /api/v1/module4/explain`, which were missing from `run_local.py`.
3. **HTTP 404 on Diagram & Handwritten Notes Explorer (`DiagramDescriptionPage.tsx`)**:
   - Frontend called `POST /api/v1/module1/image` and `POST /api/v1/module1/text`, which were missing from `run_local.py`.
4. **HTTP 404 on Lecture Summarizer, Document Study Notes/Compare, Module 4 Ratings, & Feedback**:
   - Missing routes in `run_local.py`: `POST /api/v1/module1/video`, `POST /api/v1/module3/study-notes`, `POST /api/v1/module3/compare`, `POST /api/v1/module4/ratings`, and `GET/POST /api/v1/module2/feedback`.
5. **Initial HTTP 500 on `/api/v1/module3/extract-text`**:
   - First draft of `m3_compat_extract_text` imported `extract_text_from_bytes` instead of `extract_pages_with_metadata` from `services.labs_service.module3_lab`. Fixed immediately and verified `200 OK`.
