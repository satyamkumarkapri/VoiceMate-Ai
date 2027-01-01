# Four-Provider Multi-Model AI Architecture

VoiceMate AI unifies four cloud AI providers and one local fallback into a single conversational chatbot (`AIChatPage.tsx`) backed by one conversation history, one SSE streaming contract, and one normalized `ProviderResponse` schema.

## Unified Architecture

```text
Frontend (AIChatPage.tsx)
  └─ POST /api/chat  |  POST /api/chat/stream  |  GET /api/chat/models
        │
        ▼
API Gateway (services/api_gateway/main.py)
        │
        ▼
AI Engine (services/ai_engine/llm_provider.py -> FoundationLLMProvider)
        │
        ▼
ProviderRegistry (backend/app/providers/provider_registry.py)
  ├─ GeminiProvider               (backend/app/providers/gemini_provider.py)
  ├─ NVIDIAProvider               (backend/app/providers/nvidia_provider.py)
  ├─ GroqProvider                 (backend/app/providers/groq_provider.py)
  ├─ CloudflareWorkersAIProvider  (backend/app/providers/cloudflare_workers_ai_provider.py)
  └─ LocalFallbackProvider        (backend/app/providers/local_provider.py)
```

## Normalized Response & Capability Contract

Every provider implements `BaseLLMProvider` (`backend/app/providers/base.py`) returning `ProviderResponse`:
- `content`: Generated text
- `provider`: `"gemini" | "nvidia" | "groq" | "cloudflare" | "local"`
- `model_id`: Provider model identifier
- `latency_ms`: End-to-end request latency
- `usage`: Token usage metadata (`prompt_tokens`, `completion_tokens`, `total_tokens`) when reported
- `finish_reason`: Stop reason
- `error`: Non-empty error message if failed (never silently swallowed)

## Auto vs. Manual Model Selection

- **Manual Mode (`provider:model_id`)**: Dispatches strictly to the chosen provider and model. If that provider fails or is unconfigured (e.g., Cloudflare missing `CLOUDFLARE_ACCOUNT_ID`), the exact error is returned to the user without silently switching providers.
- **Auto Mode (`selected_model="auto"`)**: `ProviderRegistry.select_for_task(category)` selects a primary provider/model based on question category and configured availability, and falls back along an ordered fallback chain if the primary fails.
