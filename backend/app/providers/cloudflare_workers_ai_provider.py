"""Cloudflare Workers AI & Optional Cloudflare AI Gateway Provider Adapter."""
import json
import logging
import time
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx

from backend.app.providers.base import BaseLLMProvider, ModelCapabilities, ProviderResponse
from services.shared.config import get_settings

logger = logging.getLogger("voicemate.providers.cloudflare")


def get_ai_gateway_config() -> Dict[str, Any]:
    """Return privacy-safe Cloudflare AI Gateway status without exposing tokens."""
    s = get_settings()
    return {
        "enabled": bool(s.CLOUDFLARE_AI_GATEWAY_ENABLED and (s.CLOUDFLARE_AI_GATEWAY_BASE_URL or "").strip()),
        "base_url_configured": bool((s.CLOUDFLARE_AI_GATEWAY_BASE_URL or "").strip()),
    }


class CloudflareWorkersAIProvider(BaseLLMProvider):
    name = "cloudflare"
    API_BASE = "https://api.cloudflare.com/client/v4"

    @property
    def token_configured(self) -> bool:
        return bool((get_settings().CLOUDFLARE_API_TOKEN or "").strip())

    @property
    def is_configured(self) -> bool:
        s = get_settings()
        return bool((s.CLOUDFLARE_API_TOKEN or "").strip() and (s.CLOUDFLARE_ACCOUNT_ID or "").strip())

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {(get_settings().CLOUDFLARE_API_TOKEN or '').strip()}",
            "Content-Type": "application/json",
        }

    def _run_url(self, model_id: str) -> str:
        s = get_settings()
        if s.CLOUDFLARE_AI_GATEWAY_ENABLED and (s.CLOUDFLARE_AI_GATEWAY_BASE_URL or "").strip():
            gw = s.CLOUDFLARE_AI_GATEWAY_BASE_URL.rstrip("/")
            return f"{gw}/workers-ai/{model_id}"
        return f"{self.API_BASE}/accounts/{s.CLOUDFLARE_ACCOUNT_ID.strip()}/ai/run/{model_id}"

    def get_capabilities(self) -> List[ModelCapabilities]:
        s = get_settings()
        cfg = self.is_configured
        return [
            ModelCapabilities(
                provider="cloudflare",
                model_id=s.CLOUDFLARE_DEFAULT_MODEL,
                label="Cloudflare Workers AI (Llama 3.1 8B)",
                role="fast",
                purpose="Edge serverless text generation via Cloudflare Workers AI",
                configured=cfg,
                modalities=["text"],
                supports_streaming=True,
                supports_tools=False,
                supports_json=False,
                max_output_tokens=1024,
                context_window=8192,
            )
        ]

    async def verify_token(self) -> Dict[str, Any]:
        if not self.token_configured:
            return {"token_valid": False, "message": "CLOUDFLARE_API_TOKEN not configured."}
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(f"{self.API_BASE}/user/tokens/verify", headers=self._headers())
            data = resp.json()
            return {
                "token_valid": bool(resp.status_code == 200 and data.get("success")),
                "status_code": resp.status_code,
            }
        except Exception as exc:
            return {"token_valid": False, "message": type(exc).__name__}

    async def generate(
        self,
        messages: List[Dict[str, str]],
        model_id: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.3,
    ) -> ProviderResponse:
        s = get_settings()
        mid = (model_id or s.CLOUDFLARE_DEFAULT_MODEL).strip()
        if not self.token_configured:
            return ProviderResponse(content="", provider="cloudflare", model_id=mid, error="CLOUDFLARE_API_TOKEN not configured.")
        if not (s.CLOUDFLARE_ACCOUNT_ID or "").strip():
            return ProviderResponse(
                content="",
                provider="cloudflare",
                model_id=mid,
                error="CLOUDFLARE_ACCOUNT_ID not configured in .env (required by Workers AI /accounts/{id}/ai/run).",
            )

        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    self._run_url(mid),
                    headers=self._headers(),
                    json={"messages": messages, "max_tokens": max_tokens, "temperature": temperature},
                )
            if resp.status_code == 200:
                data = resp.json()
                result = data.get("result") or {}
                text = (result.get("response") or "").strip()
                return ProviderResponse(
                    content=text,
                    provider="cloudflare",
                    model_id=mid,
                    usage=result.get("usage") or {},
                    latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                    error=None if text else "Cloudflare Workers AI returned empty response.",
                )
            return ProviderResponse(
                content="",
                provider="cloudflare",
                model_id=mid,
                error=f"Cloudflare Workers AI error (HTTP {resp.status_code}).",
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            )
        except Exception as exc:
            return ProviderResponse(
                content="",
                provider="cloudflare",
                model_id=mid,
                error=f"Cloudflare connection error: {type(exc).__name__}",
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            )

    async def stream(
        self,
        messages: List[Dict[str, str]],
        model_id: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.3,
    ) -> AsyncGenerator[str, None]:
        if not self.is_configured:
            return
        s = get_settings()
        mid = (model_id or s.CLOUDFLARE_DEFAULT_MODEL).strip()
        try:
            async with httpx.AsyncClient(timeout=40.0) as client:
                async with client.stream(
                    "POST",
                    self._run_url(mid),
                    headers=self._headers(),
                    json={"messages": messages, "max_tokens": max_tokens, "temperature": temperature, "stream": True},
                ) as resp:
                    if resp.status_code != 200:
                        return
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        chunk_str = line[6:].strip()
                        if chunk_str == "[DONE]":
                            break
                        try:
                            txt = json.loads(chunk_str).get("response") or ""
                            if txt:
                                yield txt
                        except json.JSONDecodeError:
                            continue
        except Exception as exc:
            logger.warning("Cloudflare stream failed: %s", type(exc).__name__)

    async def list_models(self) -> List[str]:
        if not self.is_configured:
            return []
        s = get_settings()
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(
                    f"{self.API_BASE}/accounts/{s.CLOUDFLARE_ACCOUNT_ID.strip()}/ai/models/search?per_page=20&task=Text%20Generation",
                    headers=self._headers(),
                )
            if resp.status_code != 200:
                return []
            return [m["name"] for m in (resp.json().get("result") or []) if m.get("name")]
        except Exception:
            return []

    async def health_check(self) -> Dict[str, Any]:
        tok_info = await self.verify_token()
        gw = get_ai_gateway_config()
        if not self.token_configured:
            return {"configured": False, "status": "not_configured", "gateway": gw}
        if not (get_settings().CLOUDFLARE_ACCOUNT_ID or "").strip():
            return {
                "configured": False,
                "token_valid": tok_info.get("token_valid", False),
                "account_id_configured": False,
                "status": "needs_account_id",
                "gateway": gw,
            }
        res = await self.generate([{"role": "user", "content": "Reply with OK"}], max_tokens=16)
        return {
            "configured": True,
            "token_valid": tok_info.get("token_valid", False),
            "account_id_configured": True,
            "status": "healthy" if not res.error else "degraded",
            "default_model": get_settings().CLOUDFLARE_DEFAULT_MODEL,
            "gateway": gw,
            "error": res.error,
        }
