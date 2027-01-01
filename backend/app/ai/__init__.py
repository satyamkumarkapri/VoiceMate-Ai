"""Unified AI orchestration package (`backend.app.ai`)."""
from backend.app.ai.context_manager import ContextManager, context_manager
from backend.app.ai.conversation_engine import ConversationEngine, conversation_engine
from backend.app.ai.fallback_manager import FallbackManager, fallback_manager
from backend.app.ai.model_capabilities import ModelCapabilityIndex, get_capability_index
from backend.app.ai.model_registry import UnifiedModelRegistry, unified_model_registry
from backend.app.ai.model_router import ModelRouter, model_router
from backend.app.ai.provider_health import ProviderHealthService, provider_health_service
from backend.app.ai.response_normalizer import NormalizedAIResponse, normalize_provider_response

__all__ = [
    "ContextManager",
    "ConversationEngine",
    "FallbackManager",
    "ModelCapabilityIndex",
    "ModelRouter",
    "NormalizedAIResponse",
    "ProviderHealthService",
    "UnifiedModelRegistry",
    "context_manager",
    "conversation_engine",
    "fallback_manager",
    "get_capability_index",
    "model_router",
    "normalize_provider_response",
    "provider_health_service",
    "unified_model_registry",
]
