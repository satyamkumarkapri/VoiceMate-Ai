"""Unified Multi-Model Google Gemini Provider Adapter."""
import asyncio
import json
import logging
import time
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx

from backend.app.providers.base import BaseLLMProvider, ModelCapabilities, ProviderResponse
from services.shared.config import get_settings

logger = logging.getLogger("voicemate.providers.gemini")


class GeminiUnifiedProvider(BaseLLMProvider):
    name = "gemini"
    BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

    @property
    def is_configured(self) -> bool:
        return bool((get_settings().GEMINI_API_KEY or "").strip())

    def _headers(self) -> Dict[str, str]:
        return {
            "x-goog-api-key": (get_settings().GEMINI_API_KEY or "").strip(),
            "Content-Type": "application/json",
        }

    def get_capabilities(self) -> List[ModelCapabilities]:
        s = get_settings()
        cfg = self.is_configured
        return [
            ModelCapabilities(
                provider="gemini",
                model_id=s.GEMINI_FAST_MODEL,
                label="Gemini Fast",
                role="fast",
                purpose="Fast general chat & quick explanations",
                configured=cfg,
                modalities=["text", "image"],
                supports_streaming=True,
                supports_tools=True,
                supports_json=True,
                max_output_tokens=2048,
                context_window=1000000,
            ),
            ModelCapabilities(
                provider="gemini",
                model_id=s.GEMINI_REASONING_MODEL,
                label="Gemini Advanced",
                role="reasoning",
                purpose="Complex reasoning, math & deep analysis",
                configured=cfg,
                modalities=["text", "image", "audio", "video", "pdf"],
                supports_streaming=True,
                supports_tools=True,
                supports_json=True,
                max_output_tokens=4096,
                context_window=1000000,
            ),
            ModelCapabilities(
                provider="gemini",
                model_id=s.GEMINI_CODING_MODEL,
                label="Gemini Coding & Multimodal",
                role="coding",
                purpose="Programming, debugging & diagram/image analysis",
                configured=cfg,
                modalities=["text", "image", "audio", "video", "pdf"],
                supports_streaming=True,
                supports_tools=True,
                supports_json=True,
                max_output_tokens=4096,
                context_window=1000000,
            ),
            ModelCapabilities(
                provider="gemini",
                model_id=s.GEMINI_LIGHTWEIGHT_MODEL,
                label="Gemini Lightweight",
                role="lightweight",
                purpose="Fast classification, routing & short summaries",
                configured=cfg,
                modalities=["text", "image"],
                supports_streaming=True,
                supports_tools=False,
                supports_json=True,
                max_output_tokens=1024,
                context_window=1000000,
            ),
        ]

    @staticmethod
    def _build_payload(messages: List[Dict[str, str]], max_tokens: int, temperature: float) -> Dict[str, Any]:
        sys_parts = [m["content"] for m in messages if m.get("role") == "system" and m.get("content")]
        contents = [
            {
                "role": "model" if m.get("role") == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in messages
            if m.get("role") in ("user", "assistant") and m.get("content")
        ]
        body: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature},
        }
        if sys_parts:
            body["systemInstruction"] = {"parts": [{"text": "\n".join(sys_parts)}]}
        return body

    async def generate(
        self,
        messages: List[Dict[str, str]],
        model_id: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.3,
    ) -> ProviderResponse:
        s = get_settings()
        mid = (model_id or s.GEMINI_FAST_MODEL).strip()
        if not self.is_configured:
            return ProviderResponse(content="", provider="gemini", model_id=mid, error="GEMINI_API_KEY not configured.")

        body = self._build_payload(messages, max_tokens=max_tokens, temperature=temperature)
        url = f"{self.BASE_URL}/models/{mid}:generateContent"
        t0 = time.perf_counter()
        last_err: Optional[str] = None

        for attempt in range(3):
            try:
                async with httpx.AsyncClient(timeout=35.0) as client:
                    resp = await client.post(url, headers=self._headers(), json=body)
                if resp.status_code == 200:
                    data = resp.json()
                    cands = data.get("candidates") or []
                    parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
                    text = "".join(p.get("text", "") for p in parts).strip()
                    usage_meta = data.get("usageMetadata") or {}
                    return ProviderResponse(
                        content=text,
                        provider="gemini",
                        model_id=mid,
                        finish_reason=cands[0].get("finishReason") if cands else None,
                        usage={
                            "input_tokens": usage_meta.get("promptTokenCount"),
                            "output_tokens": usage_meta.get("candidatesTokenCount"),
                            "total_tokens": usage_meta.get("totalTokenCount"),
                        },
                        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                        error=None if text else "Gemini returned empty text.",
                    )
                if resp.status_code in (400, 401, 403, 404):
                    return ProviderResponse(
                        content="",
                        provider="gemini",
                        model_id=mid,
                        error=f"Gemini API error (HTTP {resp.status_code}).",
                        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                    )
                last_err = f"Gemini transient error (HTTP {resp.status_code})."
                if attempt < 2:
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
            except Exception as exc:
                last_err = f"Gemini connection error: {type(exc).__name__}"
                if attempt < 2:
                    await asyncio.sleep(1.0)
                    continue
        return ProviderResponse(
            content="",
            provider="gemini",
            model_id=mid,
            error=last_err or "Gemini request failed.",
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )

    async def stream(
        self,
        messages: List[Dict[str, str]],
        model_id: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.3,
    ) -> AsyncGenerator[str, None]:
        s = get_settings()
        mid = (model_id or s.GEMINI_FAST_MODEL).strip()
        if not self.is_configured:
            return
        body = self._build_payload(messages, max_tokens=max_tokens, temperature=temperature)
        url = f"{self.BASE_URL}/models/{mid}:streamGenerateContent?alt=sse"
        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
                async with client.stream("POST", url, headers=self._headers(), json=body) as resp:
                    if resp.status_code != 200:
                        logger.warning("Gemini stream %s returned HTTP %s", mid, resp.status_code)
                        return
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        chunk_str = line[6:].strip()
                        if not chunk_str or chunk_str == "[DONE]":
                            continue
                        try:
                            cands = json.loads(chunk_str).get("candidates") or []
                            parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
                            for p in parts:
                                txt = p.get("text", "")
                                if txt:
                                    yield txt
                        except json.JSONDecodeError:
                            continue
        except Exception as exc:
            logger.warning("Gemini stream failed: %s", type(exc).__name__)

    async def generate_vision(
        self,
        prompt: str,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
        model_id: Optional[str] = None,
        max_tokens: int = 1600,
        temperature: float = 0.2,
        json_mode: bool = True,
        system_instruction: Optional[str] = None,
    ) -> ProviderResponse:
        """Analyze an image using Gemini's multimodal generateContent API."""
        import base64

        s = get_settings()
        mid = (model_id or s.GEMINI_MULTIMODAL_MODEL or s.GEMINI_FAST_MODEL).strip()
        if not self.is_configured:
            return ProviderResponse(content="", provider="gemini", model_id=mid, error="GEMINI_API_KEY not configured.")
        if not image_bytes:
            return ProviderResponse(content="", provider="gemini", model_id=mid, error="Empty image payload.")

        b64_data = base64.b64encode(image_bytes).decode("ascii")
        gen_cfg: Dict[str, Any] = {"maxOutputTokens": max_tokens, "temperature": temperature}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        body: Dict[str, Any] = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inline_data": {"mime_type": mime_type, "data": b64_data}},
                        {"text": prompt},
                    ],
                }
            ],
            "generationConfig": gen_cfg,
        }
        if system_instruction:
            body["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        url = f"{self.BASE_URL}/models/{mid}:generateContent"
        start = time.perf_counter()
        last_err = "Unknown Gemini Vision error"

        for attempt in range(3):
            try:
                async with httpx.AsyncClient(timeout=45.0) as client:
                    resp = await client.post(url, headers=self._headers(), json=body)
                if resp.status_code == 200:
                    data = resp.json()
                    cands = data.get("candidates") or []
                    parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
                    text = "".join(p.get("text", "") for p in parts).strip()
                    if not text:
                        finish = cands[0].get("finishReason") if cands else None
                        return ProviderResponse(
                            content="",
                            provider="gemini",
                            model_id=mid,
                            finish_reason=finish,
                            error=f"Gemini returned empty vision content (finishReason={finish}).",
                        )
                    return ProviderResponse(
                        content=text,
                        provider="gemini",
                        model_id=mid,
                        finish_reason=cands[0].get("finishReason") if cands else None,
                        usage=data.get("usageMetadata") or {},
                        latency_ms=round((time.perf_counter() - start) * 1000, 1),
                    )
                last_err = f"HTTP {resp.status_code}"
                if resp.status_code in (429, 500, 503) and attempt < 2:
                    await asyncio.sleep(0.8 * (attempt + 1))
                    continue
                break
            except Exception as exc:
                last_err = type(exc).__name__
                if attempt < 2:
                    await asyncio.sleep(0.6 * (attempt + 1))
                    continue
        logger.warning("Gemini vision %s failed: %s", mid, last_err)
        return ProviderResponse(content="", provider="gemini", model_id=mid, error=last_err)

    async def list_models(self) -> List[str]:
        if not self.is_configured:
            return []
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(f"{self.BASE_URL}/models", headers=self._headers())
            if resp.status_code != 200:
                return []
            return [
                m["name"].replace("models/", "")
                for m in resp.json().get("models", [])
                if "generateContent" in m.get("supportedGenerationMethods", [])
            ]
        except Exception:
            return []

    async def health_check(self) -> Dict[str, Any]:
        if not self.is_configured:
            return {"configured": False, "status": "not_configured"}
        res = await self.generate([{"role": "user", "content": "Reply with OK"}], max_tokens=16)
        return {
            "configured": True,
            "status": "healthy" if not res.error else "degraded",
            "default_model": get_settings().GEMINI_FAST_MODEL,
            "error": res.error,
        }
