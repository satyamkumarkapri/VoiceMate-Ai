"""Base contracts for unified LLM providers."""
from abc import ABC, abstractmethod
from typing import Any, AsyncGenerator, Dict, List, Optional

from pydantic import BaseModel, Field


class ModelCapabilities(BaseModel):
    provider: str
    model_id: str
    label: str
    role: str  # fast | reasoning | coding | multimodal | lightweight | offline
    purpose: str
    configured: bool
    modalities: List[str] = Field(default_factory=lambda: ["text"])
    supports_streaming: bool = True
    supports_tools: bool = False
    supports_json: bool = False
    max_output_tokens: int = 1024
    context_window: int = 8192


class ProviderResponse(BaseModel):
    content: str
    provider: str
    model_id: str
    finish_reason: Optional[str] = None
    usage: Dict[str, Any] = Field(default_factory=dict)
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)
    error: Optional[str] = None
    latency_ms: Optional[float] = None


class BaseLLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    async def generate(
        self,
        messages: List[Dict[str, str]],
        model_id: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.3,
    ) -> ProviderResponse:
        ...

    @abstractmethod
    async def stream(
        self,
        messages: List[Dict[str, str]],
        model_id: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.3,
    ) -> AsyncGenerator[str, None]:
        ...

    @abstractmethod
    async def health_check(self) -> Dict[str, Any]:
        ...

    @abstractmethod
    async def list_models(self) -> List[str]:
        ...

    @abstractmethod
    def get_capabilities(self) -> List[ModelCapabilities]:
        ...

    def count_tokens(self, text: str) -> int:
        return max(1, len(text.split()))
