"""Safe fallback manager (Auto-mode only, never overrides manual selection)."""
from typing import Dict, List

from backend.app.providers import provider_registry
from backend.app.providers.base import ProviderResponse


class FallbackManager:
    """Executes generation with Auto-mode fallback and strict Manual-mode respect."""

    async def execute(
        self,
        messages: List[Dict[str, str]],
        category: str = "general_knowledge",
        modality: str = "text",
        selected_model: str = "auto",
        max_tokens: int = 512,
        temperature: float = 0.3,
    ) -> ProviderResponse:
        return await provider_registry.generate_with_routing(
            messages=messages,
            category=category,
            modality=modality,
            selected_model=selected_model,
            max_tokens=max_tokens,
            temperature=temperature,
        )


fallback_manager = FallbackManager()
