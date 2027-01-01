# VoiceMate AI — Multi-Model Intelligence Architecture

```text
User Message (AI Chat / Voice Assistant / Search)
  │  selected_model: "auto" | "gemini:<id>" | "nvidia:<id>" | "local:<id>"
  ▼
[10-Category Classifier + Modality Check]
  ├─ math / profile / documents / web / deep_research ──► Tool Execution (AST / Auth / RAG / Firecrawl)
  └─ Provider Registry (`backend/app/providers/provider_registry.py`)
       ├─ Auto Mode   ──► Task-aware selection + safe fallback (Gemini ⇄ NVIDIA ⇄ Local Qwen2.5)
       └─ Manual Mode ──► Strict execution on user-selected provider/model (never silently overridden)
```

## Unified Provider Package (`backend/app/providers/`)
- `base.py`: `BaseLLMProvider`, `ModelCapabilities`, `ProviderResponse` (normalized `content`, `provider`, `model_id`, `finish_reason`, `usage`, `tool_calls`, `error`, `latency_ms`).
- `gemini_provider.py`: Multi-model Gemini adapter (`gemini-3.5-flash-lite`, `gemini-2.5-pro`, `gemini-2.5-flash`, `gemini-2.5-flash-lite`).
- `nvidia_provider.py`: OpenAI-compatible NVIDIA NIM adapter (`https://integrate.api.nvidia.com/v1/chat/completions`).
- `local_provider.py`: Local offline `Qwen/Qwen2.5-0.5B-Instruct` (+ OpenFrontier LoRA adapter).
- `provider_registry.py`: Central capability registry, task router, and safe fallback coordinator.
