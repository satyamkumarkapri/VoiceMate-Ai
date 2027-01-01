# Module VI — AI Platform Engineering

## 1. Definition
Module VI bridges notebook prototypes and production AI platforms: layered clean architecture, FastAPI typed contracts, 12-factor configuration, policy-based model routing, privacy-first observability, reliability controls (retries, backoff, circuit breakers, rate limits, kill switch, HITL), hardened Docker containers, GitHub Actions CI/CD & security scanning, least-privilege AWS Terraform IaC, and safe MCP (Model Context Protocol) tool integration.

## 2. Implementation Architecture
- **Observability:** [observability.py](file:///d:/GenAi%20Project/VoiceMate-Ai/services/platform_ops/observability.py) — ring-buffered + JSONL trace logger with PII redaction (`redact_pii`), SHA-256 prompt hashing (never storing raw prompts unless `STORE_PROMPT_CONTENT_IN_LOGS=true`), and optional Langfuse/LangSmith exporter status checks.
- **Reliability & Routing:** [reliability.py](file:///d:/GenAi%20Project/VoiceMate-Ai/services/platform_ops/reliability.py) — `retry_async` (exponential backoff + timeout), `CircuitBreaker`, `select_optimal_model` (policy scoring across task, language, privacy, context, latency, cost, availability), admin-only emergency **Kill Switch**, and **HITL review queue**.
- **MCP JSON-RPC 2.0 Server:** [mcp_server.py](file:///d:/GenAi%20Project/VoiceMate-Ai/services/platform_ops/mcp_server.py) — supports `initialize`, `tools/list`, and `tools/call` over both HTTP (`/api/v1/platform/mcp`) and stdio (`python -m services.platform_ops.mcp_server`), strictly allow-listed with RBAC and kill-switch enforcement.
- **Frontend Console:** [PlatformOpsPage.tsx](file:///d:/GenAi%20Project/VoiceMate-Ai/frontend/src/pages/PlatformOpsPage.tsx)
- **Docker:** [Dockerfile.unified](file:///d:/GenAi%20Project/VoiceMate-Ai/docker/Dockerfile.unified) (non-root user `voicemate`, `HEALTHCHECK`), [docker-compose.dev.yml](file:///d:/GenAi%20Project/VoiceMate-Ai/docker/docker-compose.dev.yml), [docker-compose.prod.yml](file:///d:/GenAi%20Project/VoiceMate-Ai/docker/docker-compose.prod.yml) (`cap_drop: ALL`, `no-new-privileges:true`, memory/CPU limits).
- **CI/CD & Security Workflows:** [ci.yml](file:///d:/GenAi%20Project/VoiceMate-Ai/.github/workflows/ci.yml) (`ruff`, `pytest`, `npm run build`), [security.yml](file:///d:/GenAi%20Project/VoiceMate-Ai/.github/workflows/security.yml) (`pip-audit`, `npm audit`, Trivy, Checkov). *(Status note: authored on disk; workflows execute once pushed to GitHub — not falsely claimed as already executed.)*
- **Optional AWS Terraform IaC:** [terraform/main.tf](file:///d:/GenAi%20Project/VoiceMate-Ai/terraform/main.tf) + `modules/vpc`, `modules/iam` (least-privilege ECR pull-only), `modules/ecr` (encrypted, scan on push), `modules/ec2` (IMDSv2 required, encrypted `gp3`, gated behind `enable_ec2 = false` by default). See [README_COST_WARNING.md](file:///d:/GenAi%20Project/VoiceMate-Ai/terraform/README_COST_WARNING.md).

## 3. Demonstration Steps & Viva Q&A
1. Open **Labs → VI · Platform & MCP**.
2. Test **Policy-Based Model Selector** with `privacy_required=true`, `classification` → selects `VoiceMate EncoderClassifierTransformer` and explains why cloud APIs are disqualified.
3. Click `initialize`, `tools/list`, and `tools/call` (`calculator`) in the **Safe MCP JSON-RPC 2.0 Explorer**.
4. Sign in as **Admin** (`admin@voicemate.ai`) and toggle the **Emergency Kill Switch**, verify MCP tool calls return `-32001` paused error, then turn it back off.
5. Submit a review to the **HITL Queue** and inspect **Recent Privacy-Safe Request Traces**.
- **Q1: Why hash prompts instead of logging raw text?**  
  *A:* User study notes and prompts can contain PII or confidential content. Logging `prompt_sha256_prefix`, length, tokens, and latency gives full operational observability without leaking sensitive data.
- **Q2: Why is `enable_ec2` set to `false` by default in Terraform?**  
  *A:* Safety-first FinOps practice: prevents accidental provisioning of paid cloud compute before budget review and explicit operator approval.
- **Q3: What makes your MCP integration safe?**  
  *A:* Explicit JSON-RPC 2.0 validation, strict tool allow-list (zero shell execution), RBAC role checks, per-call timeout, and kill-switch gating.
