"""Groq Provider Adapter (OpenAI-compatible /openai/v1/chat/completions)."""
import asyncio
import json
import logging
import time
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx

from backend.app.providers.base import BaseLLMProvider, ModelCapabilities, ProviderResponse
from services.shared.config import get_settings

logger = logging.getLogger("voicemate.providers.groq")


class GroqProvider(BaseLLMProvider):
    name = "groq"
    BASE_URL = "https://api.groq.com/openai/v1"

    @property
    def is_configured(self) -> bool:
        return bool((get_settings().GROQ_API_KEY or "").strip())

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {(get_settings().GROQ_API_KEY or '').strip()}",
            "Content-Type": "application/json",
        }

    def get_capabilities(self) -> List[ModelCapabilities]:
        s = get_settings()
        cfg = self.is_configured
        return [
            ModelCapabilities(
                provider="groq",
                model_id=s.GROQ_DEFAULT_MODEL,
                label="Groq GPT-OSS 20B (Fast)",
                role="fast",
                purpose="Low-latency general chat via Groq LPU",
                configured=cfg,
                modalities=["text"],
                supports_streaming=True,
                supports_tools=True,
                supports_json=True,
                max_output_tokens=2048,
                context_window=131072,
            ),
            ModelCapabilities(
                provider="groq",
                model_id=s.GROQ_REASONING_MODEL,
                label="Groq GPT-OSS 120B (Reasoning)",
                role="reasoning",
                purpose="High-capability reasoning & instruction following",
                configured=cfg,
                modalities=["text"],
                supports_streaming=True,
                supports_tools=True,
                supports_json=True,
                max_output_tokens=4096,
                context_window=131072,
            ),
            ModelCapabilities(
                provider="groq",
                model_id=s.GROQ_CODING_MODEL,
                label="Groq Qwen3.8 27B (Coding)",
                role="coding",
                purpose="Programming, debugging & mathematical reasoning",
                configured=cfg,
                modalities=["text"],
                supports_streaming=True,
                supports_tools=True,
                supports_json=True,
                max_output_tokens=4096,
                context_window=131072,
            ),
        ]

    async def generate(
        self,
        messages: List[Dict[str, str]],
        model_id: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> ProviderResponse:
        s = get_settings()
        mid = (model_id or s.GROQ_DEFAULT_MODEL).strip()
        if not self.is_configured:
            return ProviderResponse(content="", provider="groq", model_id=mid, error="GROQ_API_KEY not configured.")

        effective_max = max(max_tokens, 1024)
        url = f"{self.BASE_URL}/chat/completions"
        payload = {
            "model": mid,
            "messages": messages,
            "max_tokens": effective_max,
            "temperature": temperature,
            "stream": False,
        }
        t0 = time.perf_counter()
        last_err: Optional[str] = None

        for attempt in range(2):
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.post(url, headers=self._headers(), json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    choice = (data.get("choices") or [{}])[0]
                    text = ((choice.get("message") or {}).get("content") or "").strip()
                    return ProviderResponse(
                        content=text,
                        provider="groq",
                        model_id=mid,
                        finish_reason=choice.get("finish_reason"),
                        usage=data.get("usage") or {},
                        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                        error=None if text else "Groq returned empty content.",
                    )
                if resp.status_code in (400, 401, 403, 404):
                    return ProviderResponse(
                        content="",
                        provider="groq",
                        model_id=mid,
                        error=f"Groq API error (HTTP {resp.status_code}).",
                        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                    )
                last_err = f"Groq rate-limit/transient error (HTTP {resp.status_code})."
                if attempt < 1:
                    await asyncio.sleep(1.5)
                    continue
            except Exception as exc:
                last_err = f"Groq connection error: {type(exc).__name__}"
                if attempt < 1:
                    await asyncio.sleep(1.0)
                    continue
        return ProviderResponse(
            content="",
            provider="groq",
            model_id=mid,
            error=last_err or "Groq request failed.",
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )

    async def stream(
        self,
        messages: List[Dict[str, str]],
        model_id: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> AsyncGenerator[str, None]:
        s = get_settings()
        mid = (model_id or s.GROQ_DEFAULT_MODEL).strip()
        if not self.is_configured:
            return
        effective_max = max(max_tokens, 1024)
        url = f"{self.BASE_URL}/chat/completions"
        payload = {
            "model": mid,
            "messages": messages,
            "max_tokens": effective_max,
            "temperature": temperature,
            "stream": True,
        }
        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
                async with client.stream("POST", url, headers=self._headers(), json=payload) as resp:
                    if resp.status_code != 200:
                        logger.warning("Groq stream %s returned HTTP %s", mid, resp.status_code)
                        return
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        chunk_str = line[6:].strip()
                        if chunk_str == "[DONE]":
                            break
                        try:
                            delta = ((json.loads(chunk_str).get("choices") or [{}])[0]).get("delta") or {}
                            txt = delta.get("content") or ""
                            if txt:
                                yield txt
                        except json.JSONDecodeError:
                            continue
        except Exception as exc:
            logger.warning("Groq stream failed: %s", type(exc).__name__)

    async def list_models(self) -> List[str]:
        if not self.is_configured:
            return []
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(f"{self.BASE_URL}/models", headers=self._headers())
            if resp.status_code != 200:
                return []
            return [m["id"] for m in resp.json().get("data", []) if m.get("id")]
        except Exception:
            return []

    async def health_check(self) -> Dict[str, Any]:
        if not self.is_configured:
            return {"configured": False, "status": "not_configured"}
        s = get_settings()
        res = await self.generate([{"role": "user", "content": "Reply with OK"}], model_id=s.GROQ_REASONING_MODEL, max_tokens=256)
        return {
            "configured": True,
            "status": "healthy" if not res.error else "degraded",
            "default_model": s.GROQ_DEFAULT_MODEL,
            "error": res.error,
        }
