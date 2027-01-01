# Testing Guide

- **Lint**: `.venv/bin/ruff check services backend ml run_local.py tests evaluation --select E,F,W --ignore E501`
- **Frontend Build & Typecheck**: `cd frontend && npm run build`
- **CI Six-Module Suite (no external API keys required)**:
  `APP_ENV=development DEV_LOCAL_STORE_FALLBACK=true DEV_RETURN_RESET_TOKEN=true MONGODB_URI="" .venv/bin/pytest tests/test_six_modules.py -v`
- **Multi-Model, Education & Factual Accuracy Live Suite**:
  `.venv/bin/pytest tests/test_multi_model_engine.py tests/test_education_intelligence.py tests/test_factual_accuracy.py -v`
- **Auth & Gateway (against local `mongod`)**:
  `MONGODB_URI=mongodb://localhost:27017 .venv/bin/pytest tests/test_auth_and_gateway.py -v`
- **100-Question Education & General Eval**:
  `.venv/bin/python evaluation/run_education_eval.py`
