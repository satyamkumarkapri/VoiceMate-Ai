"""Task- and modality-aware model router delegating to ProviderRegistry."""
from typing import Tuple

from backend.app.providers import provider_registry


class ModelRouter:
    """Routes requests to the appropriate provider/model for Auto or Manual mode."""

    def route(
        self,
        category: str = "general_knowledge",
        modality: str = "text",
        selected_model: str = "auto",
    ) -> Tuple[str, str, bool]:
        """Return (provider_name, model_id, is_manual)."""
        return provider_registry.select_for_task(
            category=category,
            modality=modality,
            selected_model=selected_model,
        )


model_router = ModelRouter()
