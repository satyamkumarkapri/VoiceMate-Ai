# Cloudflare Integration (Workers AI + AI Gateway)

## Overview
`CloudflareWorkersAIProvider` (`backend/app/providers/cloudflare_workers_ai_provider.py`) separates **Cloudflare Workers AI** inference from optional **Cloudflare AI Gateway** configuration.

## Token Verification
- `CLOUDFLARE_API_TOKEN` was verified live against `GET https://api.cloudflare.com/client/v4/user/tokens/verify` (`200 OK`, `"This API Token is valid and active"`).
- `GET /client/v4/accounts` returned `[]` because the scoped token does not include `Account:Read`.

## Required Configuration for Live Inference
Workers AI execution (`POST /accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/run/{model}`) requires `CLOUDFLARE_ACCOUNT_ID` in `.env`.
- Until `CLOUDFLARE_ACCOUNT_ID` is set, `health_check()` honestly reports `status: "needs_account_id"` with `token_valid: True`, and `generate()` returns a clear configuration error rather than fabricating output.

## Optional Cloudflare AI Gateway
`get_ai_gateway_config()` reads:
- `CLOUDFLARE_AI_GATEWAY_ENABLED` (`false` by default)
- `CLOUDFLARE_AI_GATEWAY_BASE_URL`
