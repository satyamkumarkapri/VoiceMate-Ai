# Google Gemini Integration

## Overview
`GeminiProvider` (`backend/app/providers/gemini_provider.py`) connects to the Google Gemini Developer API using `GEMINI_API_KEY` from `.env` (backend-only).

## Configured Model Roles
- **Fast Chat (`GEMINI_FAST_MODEL`)**: `gemini-3.5-flash-lite` (verified live `200 OK`, 750–1129 ms in benchmark)
- **Reasoning (`GEMINI_REASONING_MODEL`)**: `gemini-2.5-pro` (note: returned `HTTP 404` on the current API key during live benchmark; `gemini-3.5-flash-lite` / `gemini-2.5-flash` are available)
- **Coding (`GEMINI_CODING_MODEL`)**: `gemini-2.5-flash`
- **Lightweight (`GEMINI_LIGHTWEIGHT_MODEL`)**: `gemini-2.5-flash-lite`

## Security
- `GEMINI_API_KEY` is read exclusively by `services/shared/config.py` on the backend.
- Never exposed in `frontend/` or API responses.
