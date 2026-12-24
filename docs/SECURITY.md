# Security Architecture

- **Password Hashing**: Argon2id via `argon2-cffi` (`PasswordHasher`). Passwords are never logged or returned in API responses.
- **JWT Authentication**: Short-lived access tokens (`ACCESS_TOKEN_EXPIRE_MINUTES=30`) and rotating refresh tokens (`REFRESH_TOKEN_EXPIRE_DAYS=7`) signed with `HS256` and `JWT_SECRET_KEY` from `.env`.
- **HttpOnly Cookies**: `voicemate_access_token` and `voicemate_refresh_token` are set with `httponly=True`, `samesite="lax"`, and `secure=True` in production.
- **Shared Auth Dependency**: Every Module 1–4 endpoint imports `get_current_user` from `services/shared/security.py`.
- **Role-Based Authorization**: `student`, `mentor`, and `admin` roles enforced via `require_roles(...)`.
- **Network Isolation**: MongoDB and ChromaDB have no public host ports in `docker-compose.yml` and communicate only on the internal `voicemate_net` bridge network.
- **Rate Limiting & Upload Validation**: API Gateway enforces per-IP sliding-window rate limiting (`RATE_LIMIT_REQUESTS_PER_MINUTE`) and upload services enforce extension whitelists + `MAX_UPLOAD_SIZE_MB`.
