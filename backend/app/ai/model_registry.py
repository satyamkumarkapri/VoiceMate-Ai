"""Unified model registry exposing Auto + all provider models."""
from typing import Any, Dict, List

from backend.app.providers import provider_registry


class UnifiedModelRegistry:
    """Central catalog of selectable models for UI & API endpoints."""

    def list_selectable_models(self) -> List[Dict[str, Any]]:
        models: List[Dict[str, Any]] = [
            {
                "id": "auto",
                "provider": "auto",
                "model_id": "auto",
                "label": "Auto (Intelligent Router)",
                "role": "auto",
                "purpose": "Selects best available model per task & modality with safe fallback",
                "configured": True,
                "modalities": ["text", "image"],
                "supports_streaming": True,
            }
        ]
        for cap in provider_registry.list_capabilities():
            models.append(
                {
                    "id": f"{cap.provider}:{cap.model_id}",
                    "provider": cap.provider,
                    "model_id": cap.model_id,
                    "label": cap.label,
                    "role": cap.role,
                    "purpose": cap.purpose,
                    "configured": cap.configured,
                    "modalities": cap.modalities,
                    "supports_streaming": cap.supports_streaming,
                    "context_window": cap.context_window,
                }
            )
        return models


unified_model_registry = UnifiedModelRegistry()
