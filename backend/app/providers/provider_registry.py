"""Central 4-Provider Registry & Task-Aware Model Selection (Gemini + NVIDIA + Groq + Cloudflare + Local)."""
import logging
from typing import Any, AsyncGenerator, Dict, List, Tuple

from backend.app.providers.base import BaseLLMProvider, ModelCapabilities, ProviderResponse
from backend.app.providers.cloudflare_workers_ai_provider import CloudflareWorkersAIProvider
from backend.app.providers.gemini_provider import GeminiUnifiedProvider
from backend.app.providers.groq_provider import GroqProvider
from backend.app.providers.local_provider import LocalOfflineProvider
from backend.app.providers.nvidia_provider import NvidiaProvider
from services.shared.config import get_settings

logger = logging.getLogger("voicemate.providers.registry")


class ProviderRegistry:
    def __init__(self) -> None:
        self.gemini = GeminiUnifiedProvider()
        self.nvidia = NvidiaProvider()
        self.groq = GroqProvider()
        self.cloudflare = CloudflareWorkersAIProvider()
        self.local = LocalOfflineProvider()

    def get_provider(self, name: str) -> BaseLLMProvider:
        return {
            "gemini": self.gemini,
            "nvidia": self.nvidia,
            "groq": self.groq,
            "cloudflare": self.cloudflare,
        }.get(name, self.local)

    def list_capabilities(self) -> List[ModelCapabilities]:
        return (
            self.gemini.get_capabilities()
            + self.nvidia.get_capabilities()
            + self.groq.get_capabilities()
            + self.cloudflare.get_capabilities()
            + self.local.get_capabilities()
        )

    def select_for_task(
        self,
        category: str = "general_knowledge",
        modality: str = "text",
        selected_model: str = "auto",
    ) -> Tuple[str, str, bool]:
        """Return (provider_name, model_id, is_manual)."""
        caps = self.list_capabilities()

        # Manual mode: never silently override user's explicit model selection
        if selected_model and selected_model != "auto":
            for c in caps:
                if c.model_id == selected_model or f"{c.provider}:{c.model_id}" == selected_model:
                    return c.provider, c.model_id, True
            if ":" in selected_model:
                prov, mid = selected_model.split(":", 1)
                if prov in ("gemini", "nvidia", "groq", "cloudflare", "local"):
                    return prov, mid, True

        s = get_settings()
        # Auto mode: route by modality & task category
        if modality == "image" and self.gemini.is_configured:
            return "gemini", s.GEMINI_MULTIMODAL_MODEL, False

        if category in ("research", "company_organization", "person_identity", "current_information"):
            if self.gemini.is_configured:
                return "gemini", s.GEMINI_FAST_MODEL, False
            if self.groq.is_configured:
                return "groq", s.GROQ_DEFAULT_MODEL, False
            if self.nvidia.is_configured:
                return "nvidia", s.NVIDIA_DEFAULT_MODEL, False

        if category == "programming_technical":
            if self.gemini.is_configured:
                return "gemini", s.GEMINI_CODING_MODEL, False
            if self.groq.is_configured:
                return "groq", s.GROQ_CODING_MODEL, False
            if self.nvidia.is_configured:
                return "nvidia", s.NVIDIA_CODING_MODEL, False

        if category == "academic":
            if self.gemini.is_configured:
                return "gemini", s.GEMINI_REASONING_MODEL, False
            if self.groq.is_configured:
                return "groq", s.GROQ_REASONING_MODEL, False
            if self.nvidia.is_configured:
                return "nvidia", s.NVIDIA_REASONING_MODEL, False

        if self.gemini.is_configured:
            return "gemini", s.GEMINI_FAST_MODEL, False
        if self.groq.is_configured:
            return "groq", s.GROQ_DEFAULT_MODEL, False
        if self.nvidia.is_configured:
            return "nvidia", s.NVIDIA_DEFAULT_MODEL, False
        if self.cloudflare.is_configured:
            return "cloudflare", s.CLOUDFLARE_DEFAULT_MODEL, False
        return "local", s.OFFLINE_MODEL_ID, False

    async def generate_with_routing(
        self,
        messages: List[Dict[str, str]],
        category: str = "general_knowledge",
        selected_model: str = "auto",
        max_tokens: int = 512,
        temperature: float = 0.3,
    ) -> ProviderResponse:
        prov_name, model_id, is_manual = self.select_for_task(category, "text", selected_model)
        provider = self.get_provider(prov_name)
        resp = await provider.generate(messages, model_id=model_id, max_tokens=max_tokens, temperature=temperature)

        # Manual mode: do NOT silently override user's explicit choice
        if is_manual or not resp.error:
            return resp

        # Auto mode safe fallback across configured providers
        s = get_settings()
        fallback_order: List[Tuple[str, str]] = []
        if prov_name != "groq" and self.groq.is_configured:
            fallback_order.append(("groq", s.GROQ_REASONING_MODEL))
        if prov_name != "nvidia" and self.nvidia.is_configured:
            fallback_order.append(("nvidia", s.NVIDIA_DEFAULT_MODEL))
        if prov_name != "gemini" and self.gemini.is_configured:
            fallback_order.append(("gemini", s.GEMINI_FAST_MODEL))
        if prov_name != "cloudflare" and self.cloudflare.is_configured:
            fallback_order.append(("cloudflare", s.CLOUDFLARE_DEFAULT_MODEL))
        if prov_name != "local" and self.local.is_configured:
            fallback_order.append(("local", s.OFFLINE_MODEL_ID))

        for fb_prov, fb_mid in fallback_order:
            logger.warning("Primary %s:%s failed (%s); falling back to %s:%s", prov_name, model_id, resp.error, fb_prov, fb_mid)
            fb_resp = await self.get_provider(fb_prov).generate(
                messages, model_id=fb_mid, max_tokens=max_tokens, temperature=temperature
            )
            if not fb_resp.error and fb_resp.content:
                return fb_resp

        return resp

    async def stream_with_routing(
        self,
        messages: List[Dict[str, str]],
        category: str = "general_knowledge",
        selected_model: str = "auto",
        max_tokens: int = 512,
        temperature: float = 0.3,
    ) -> Tuple[AsyncGenerator[str, None], str, str]:
        prov_name, model_id, _ = self.select_for_task(category, "text", selected_model)
        provider = self.get_provider(prov_name)
        return provider.stream(messages, model_id=model_id, max_tokens=max_tokens, temperature=temperature), prov_name, model_id

    async def health_all(self) -> Dict[str, Any]:
        return {
            "gemini": await self.gemini.health_check(),
            "nvidia": await self.nvidia.health_check(),
            "groq": await self.groq.health_check(),
            "cloudflare": await self.cloudflare.health_check(),
            "local": await self.local.health_check(),
        }


provider_registry = ProviderRegistry()
