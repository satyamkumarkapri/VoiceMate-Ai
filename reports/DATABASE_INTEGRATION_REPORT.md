# Database Integration Report

- **MongoDB (Local & Atlas)**:
  - Local `mongod` (`mongodb://localhost:27017`): Verified `4/4` passing in `tests/test_auth_and_gateway.py` (user registration, Argon2 hashing, JWT login/refresh, history, health check).
  - MongoDB Atlas (`cluster0.wi1p9bt.mongodb.net`): Timed out (`ServerSelectionTimeoutError`) from current host IP; IP whitelisting in Atlas Network Access is required for cloud connectivity.
  - Explicit Dev Fallback (`./data/local_dev_store.sqlite3`): Activated only when `DEV_LOCAL_STORE_FALLBACK=true` and honestly reports `"active_backend": "local_sqlite_dev_fallback"` in `/api/v1/health/database`.
- **ChromaDB / Local Vector Store**: Verified working with per-user `owner_id` isolation (`test_cross_user_document_isolation` passed).
- **Supabase**: `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, and `SUPABASE_DB_URL` are optional and currently unset in `.env`.
