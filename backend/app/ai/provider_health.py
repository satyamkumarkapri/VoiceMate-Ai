"""Aggregated provider health reporter."""
from typing import Any, Dict

from backend.app.providers import provider_registry


class ProviderHealthService:
    """Reports honest live health for Gemini, NVIDIA, Groq, Cloudflare, and Local."""

    async def check_all(self) -> Dict[str, Any]:
        return await provider_registry.health_all()


provider_health_service = ProviderHealthService()
