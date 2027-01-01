# Local Setup (MacBook Air M3 / macOS / Linux)

1. **Python Environment**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Environment File**: Copy `.env.example` to `.env` and populate your backend-only keys.
3. **MongoDB (Local or Atlas)**:
   - Local: `mongod --dbpath ./data/mongodb_local --port 27017 --bind_ip 127.0.0.1`
   - Start Backend: `MONGODB_URI=mongodb://localhost:27017 DEV_LOCAL_STORE_FALLBACK=true .venv/bin/uvicorn run_local:app --host 0.0.0.0 --port 8000`
4. **Frontend**:
   ```bash
   cd frontend
   npm install
   npm run dev -- --host 127.0.0.1 --port 5173
   ```
