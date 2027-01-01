"""Unified conversation engine delegating to FallbackManager & ResponseNormalizer."""
from typing import Dict, List

from backend.app.ai.fallback_manager import fallback_manager
from backend.app.ai.response_normalizer import NormalizedAIResponse, normalize_provider_response


class ConversationEngine:
    """Single entry point for multi-provider conversational turns."""

    async def complete(
        self,
        messages: List[Dict[str, str]],
        category: str = "general_knowledge",
        modality: str = "text",
        selected_model: str = "auto",
        max_tokens: int = 512,
        temperature: float = 0.3,
    ) -> NormalizedAIResponse:
        resp = await fallback_manager.execute(
            messages=messages,
            category=category,
            modality=modality,
            selected_model=selected_model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return normalize_provider_response(resp)


conversation_engine = ConversationEngine()
