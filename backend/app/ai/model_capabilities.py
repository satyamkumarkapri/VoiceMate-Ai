"""Model capability lookup & filtering across configured providers."""
from typing import List, Optional

from backend.app.providers import provider_registry
from backend.app.providers.base import ModelCapabilities


class ModelCapabilityIndex:
    """Provides capability queries over the live ProviderRegistry."""

    def all(self) -> List[ModelCapabilities]:
        return provider_registry.list_capabilities()

    def configured(self) -> List[ModelCapabilities]:
        return [c for c in self.all() if c.configured]

    def by_modality(self, modality: str = "text") -> List[ModelCapabilities]:
        return [c for c in self.configured() if modality in c.modalities]

    def find(self, selected_model: str) -> Optional[ModelCapabilities]:
        for c in self.all():
            if c.model_id == selected_model or f"{c.provider}:{c.model_id}" == selected_model:
                return c
        return None


def get_capability_index() -> ModelCapabilityIndex:
    return ModelCapabilityIndex()
