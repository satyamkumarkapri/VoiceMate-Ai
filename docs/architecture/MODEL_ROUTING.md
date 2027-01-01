# Model Routing (Auto & Manual)

`ModelRouter` (`backend/app/ai/model_router.py`) and `ProviderRegistry` (`backend/app/providers/provider_registry.py`) implement two modes:

- **Auto Mode (`selected_model="auto"`)**: Routes by question category and modality (vision -> Gemini multimodal; coding -> Gemini/Groq/NVIDIA coding; reasoning -> evaluated reasoning models; everyday chat -> fast general models) with automatic fallback across configured providers on transient errors.
- **Manual Mode (`provider:model_id`)**: Strictly enforces the user's chosen provider and model. Never silently switches providers if the selected model fails or lacks credentials.
