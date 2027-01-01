"""Response normalizer for consistent API output across all providers."""
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field

from backend.app.providers.base import ProviderResponse


class NormalizedAIResponse(BaseModel):
    answer: str
    provider: str
    model_id: str
    model_label: str
    latency_ms: Optional[float] = None
    usage: Dict[str, Any] = Field(default_factory=dict)
    finish_reason: Optional[str] = None
    error: Optional[str] = None


def normalize_provider_response(resp: ProviderResponse) -> NormalizedAIResponse:
    prefix = (
        "google/"
        if resp.provider == "gemini"
        else (f"{resp.provider}/" if resp.provider in ("nvidia", "groq", "cloudflare") else "")
    )
    return NormalizedAIResponse(
        answer=resp.content,
        provider=resp.provider,
        model_id=resp.model_id,
        model_label=f"{prefix}{resp.model_id}",
        latency_ms=resp.latency_ms,
        usage=resp.usage,
        finish_reason=resp.finish_reason,
        error=resp.error,
    )
