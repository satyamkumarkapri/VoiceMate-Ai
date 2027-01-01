"""Dedicated Google Gemini Provider supporting text, structured JSON, streaming, and model discovery."""
import asyncio
import base64
import json
import logging
from typing import AsyncGenerator, Dict, List, Optional, Tuple, Type

import httpx
from pydantic import BaseModel

from services.shared.config import get_settings

logger = logging.getLogger("voicemate.gemini")


class GeminiProvider:
    """Google Gemini API provider with retries, quota handling, SSE streaming, and JSON validation."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

    @property
    def is_configured(self) -> bool:
        return bool((get_settings().GEMINI_API_KEY or "").strip())

    @property
    def model_name(self) -> str:
        return (get_settings().GEMINI_MODEL or "gemini-3.5-flash-lite").strip()

    def _headers(self) -> Dict[str, str]:
        api_key = (get_settings().GEMINI_API_KEY or "").strip()
        return {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }

    @staticmethod
    def _build_payload(
        msgs: List[Dict],
        max_new_tokens: int,
        temperature: float = 0.3,
        json_schema: bool = False,
    ) -> Dict:
        system_parts = [m["content"] for m in msgs if m.get("role") == "system" and m.get("content")]
        contents = [
            {
                "role": "model" if m.get("role") == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in msgs
            if m.get("role") in ("user", "assistant") and m.get("content")
        ]
        gen_cfg: Dict = {
            "maxOutputTokens": max_new_tokens,
            "temperature": temperature,
        }
        if json_schema:
            gen_cfg["responseMimeType"] = "application/json"

        body: Dict = {"contents": contents, "generationConfig": gen_cfg}
        if system_parts:
            body["systemInstruction"] = {"parts": [{"text": "\n".join(system_parts)}]}
        return body

    async def list_models(self) -> List[str]:
        """Discover available Gemini models supporting generateContent."""
        if not self.is_configured:
            return []
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(f"{self.BASE_URL}/models", headers=self._headers())
            if resp.status_code != 200:
                logger.warning("Gemini list_models returned HTTP %s", resp.status_code)
                return []
            models = resp.json().get("models", [])
            return [
                m["name"].replace("models/", "")
                for m in models
                if "generateContent" in m.get("supportedGenerationMethods", [])
            ]
        except Exception as exc:
            logger.warning("Gemini list_models failed: %s", type(exc).__name__)
            return []

    async def generate(
        self,
        msgs: List[Dict],
        max_new_tokens: int = 512,
        temperature: float = 0.3,
        max_retries: int = 2,
    ) -> Tuple[Optional[str], Optional[str]]:
        """Generate text via Gemini API. Returns (text, error_message)."""
        if not self.is_configured:
            return None, "Gemini API key not configured."

        body = self._build_payload(msgs, max_new_tokens=max_new_tokens, temperature=temperature)
        url = f"{self.BASE_URL}/models/{self.model_name}:generateContent"

        last_err: Optional[str] = None
        for attempt in range(max_retries + 1):
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.post(url, headers=self._headers(), json=body)
                if resp.status_code == 200:
                    data = resp.json()
                    candidates = data.get("candidates") or []
                    if not candidates:
                        return None, "Gemini returned no candidates."
                    parts = (candidates[0].get("content") or {}).get("parts") or []
                    text = "".join(p.get("text", "") for p in parts).strip()
                    return (text or None), (None if text else "Gemini returned empty text.")
                if resp.status_code == 429:
                    last_err = "Gemini API quota/rate limit exceeded (HTTP 429)."
                    logger.warning("Gemini rate limited on attempt %d", attempt + 1)
                    if attempt < max_retries:
                        await asyncio.sleep(1.5 * (attempt + 1))
                        continue
                    return None, last_err
                if resp.status_code >= 500 and attempt < max_retries:
                    last_err = f"Gemini server error (HTTP {resp.status_code})."
                    await asyncio.sleep(1.0 * (attempt + 1))
                    continue
                last_err = f"Gemini API error (HTTP {resp.status_code})."
                logger.warning("Gemini returned HTTP %s", resp.status_code)
                return None, last_err
            except httpx.TimeoutException:
                last_err = "Gemini API request timed out."
                if attempt < max_retries:
                    await asyncio.sleep(1.0)
                    continue
            except Exception as exc:
                last_err = f"Gemini connection error: {type(exc).__name__}"
                logger.warning("Gemini error: %s", type(exc).__name__)
                break
        return None, last_err

    async def generate_structured(
        self,
        prompt: str,
        schema_cls: Type[BaseModel],
        system_prompt: str = "Return strictly valid JSON matching the requested schema.",
        max_new_tokens: int = 512,
    ) -> Tuple[Optional[BaseModel], Optional[str]]:
        """Generate and Pydantic-validate a structured JSON response."""
        if not self.is_configured:
            return None, "Gemini API key not configured."
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        body = self._build_payload(msgs, max_new_tokens=max_new_tokens, temperature=0.1, json_schema=True)
        url = f"{self.BASE_URL}/models/{self.model_name}:generateContent"
        last_err: Optional[str] = None
        for attempt in range(3):
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.post(url, headers=self._headers(), json=body)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                    last_err = f"Gemini structured generation returned HTTP {resp.status_code}."
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                if resp.status_code != 200:
                    return None, f"Gemini structured generation returned HTTP {resp.status_code}."
                candidates = resp.json().get("candidates") or []
                parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
                raw_text = "".join(p.get("text", "") for p in parts).strip()
                parsed = json.loads(raw_text)
                validated = schema_cls.model_validate(parsed)
                return validated, None
            except Exception as exc:
                logger.warning("Gemini structured generation failed: %s", type(exc).__name__)
                last_err = f"Structured validation failed: {type(exc).__name__}"
                break
        return None, last_err

    async def stream_generate(
        self,
        msgs: List[Dict],
        max_new_tokens: int = 512,
        temperature: float = 0.3,
    ) -> AsyncGenerator[str, None]:
        """True SSE streaming via Gemini :streamGenerateContent?alt=sse."""
        if not self.is_configured:
            return
        body = self._build_payload(msgs, max_new_tokens=max_new_tokens, temperature=temperature)
        url = f"{self.BASE_URL}/models/{self.model_name}:streamGenerateContent?alt=sse"
        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
                async with client.stream("POST", url, headers=self._headers(), json=body) as resp:
                    if resp.status_code != 200:
                        logger.warning("Gemini stream returned HTTP %s", resp.status_code)
                        return
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        chunk_str = line[6:].strip()
                        if not chunk_str or chunk_str == "[DONE]":
                            continue
                        try:
                            chunk_json = json.loads(chunk_str)
                            candidates = chunk_json.get("candidates") or []
                            if not candidates:
                                continue
                            parts = (candidates[0].get("content") or {}).get("parts") or []
                            for part in parts:
                                txt = part.get("text", "")
                                if txt:
                                    yield txt
                        except json.JSONDecodeError:
                            continue
        except Exception as exc:
            logger.warning("Gemini streaming failed: %s", type(exc).__name__)

    async def generate_with_image(
        self,
        prompt: str,
        image_bytes: bytes,
        mime_type: str = "image/png",
        max_new_tokens: int = 512,
    ) -> Tuple[Optional[str], Optional[str]]:
        """Multimodal image + text understanding via Gemini generateContent."""
        if not self.is_configured:
            return None, "Gemini API key not configured."
        b64 = base64.b64encode(image_bytes).decode("ascii")
        body = {
            "systemInstruction": {
                "parts": [
                    {
                        "text": (
                            "You are VoiceMate AI, an accessible multimodal assistant. "
                            "Describe and answer questions about the attached image accurately. "
                            "If text or labels are unclear or ambiguous, state the uncertainty honestly."
                        )
                    }
                ]
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {"inlineData": {"mimeType": mime_type, "data": b64}},
                    ],
                }
            ],
            "generationConfig": {"maxOutputTokens": max_new_tokens, "temperature": 0.2},
        }
        url = f"{self.BASE_URL}/models/{self.model_name}:generateContent"
        try:
            async with httpx.AsyncClient(timeout=35.0) as client:
                resp = await client.post(url, headers=self._headers(), json=body)
            if resp.status_code != 200:
                return None, f"Gemini multimodal returned HTTP {resp.status_code}."
            candidates = resp.json().get("candidates") or []
            parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
            text = "".join(p.get("text", "") for p in parts).strip()
            return (text or None), (None if text else "Gemini returned empty multimodal response.")
        except Exception as exc:
            logger.warning("Gemini multimodal failed: %s", type(exc).__name__)
            return None, f"Gemini multimodal error: {type(exc).__name__}"

    async def check_health(self) -> Dict:
        if not self.is_configured:
            return {"configured": False, "status": "not_configured", "model": self.model_name}
        models = await self.list_models()
        text, err = await self.generate([{"role": "user", "content": "Reply with OK"}], max_new_tokens=16)
        return {
            "configured": True,
            "status": "healthy" if text else "degraded",
            "model": self.model_name,
            "available_models_count": len(models),
            "error": err,
        }


gemini_provider = GeminiProvider()
