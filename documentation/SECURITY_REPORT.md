# VoiceMate AI – Security Report

- **Password Security**: Argon2id hashing (`argon2-cffi`); passwords are never logged or returned.
- **JWT & Sessions**: Short-lived access tokens (`30 min`), rotating refresh tokens (`7 days`), HttpOnly cookies, `POST /api/v1/auth/logout` revocation, `POST /api/v1/auth/forgot-password`.
- **Authorization**: Shared `get_current_user` and `require_roles` across all Module 1–4, Mentor, and Admin endpoints.
- **Gateway & Data**: Per-IP sliding-window rate limiting, strict CORS, upload extension/size validation (`50 MB`), `.env` & `backend/.env` gitignored.
