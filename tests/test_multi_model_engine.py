"""Integration & unit tests for Four-Provider Multi-Model Intelligence Engine (Gemini + NVIDIA + Groq + Cloudflare + Router)."""
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
import pytest

from backend.app.providers import provider_registry
from backend.app.providers.base import ProviderResponse
from backend.app.providers.cloudflare_workers_ai_provider import get_ai_gateway_config
from services.api_gateway.main import app as gateway_app
from services.shared.schemas import TokenUser
from services.shared.security import get_current_user


def _fake_user():
    return TokenUser(user_id="u-multi", email="student@voicemate.ai", role="student", full_name="Test Student")


@pytest.mark.asyncio
async def test_live_nvidia_models_and_generation():
    assert provider_registry.nvidia.is_configured, "NVIDIA_API_KEY must be configured"
    models = await provider_registry.nvidia.list_models()
    assert len(models) > 0

    resp = await provider_registry.nvidia.generate(
        [
            {"role": "user", "content": "Remember the number 42."},
            {"role": "assistant", "content": "I will remember 42."},
            {"role": "user", "content": "What number did I ask you to remember?"},
        ],
        max_tokens=128,
    )
    assert resp.error is None
    assert "42" in resp.content


@pytest.mark.asyncio
async def test_live_nvidia_streaming():
    chunks = []
    async for ch in provider_registry.nvidia.stream(
        [{"role": "user", "content": "Say 'NVIDIA stream ok' in 3 words."}],
        max_tokens=64,
    ):
        chunks.append(ch)
    assert len("".join(chunks).strip()) > 0


@pytest.mark.asyncio
async def test_live_gemini_multi_model_roles():
    caps = provider_registry.gemini.get_capabilities()
    roles = {c.role for c in caps}
    assert {"fast", "reasoning", "coding", "lightweight"}.issubset(roles)

    resp = await provider_registry.gemini.generate(
        [{"role": "user", "content": "Reply with 'Gemini OK'"}],
        max_tokens=32,
    )
    assert resp.error is None
    assert "gemini" in resp.content.lower() or "ok" in resp.content.lower()


@pytest.mark.asyncio
async def test_manual_selection_never_overridden_and_auto_fallback_works():
    # Manual selection failure must NOT silently switch providers
    with (
        patch.object(
            provider_registry.nvidia,
            "generate",
            new=AsyncMock(return_value=ProviderResponse(content="", provider="nvidia", model_id="nvidia/nemotron-3.5-lightning-30b-a3b", error="NVIDIA 503")),
        ),
        patch.object(
            provider_registry.gemini,
            "generate",
            new=AsyncMock(return_value=ProviderResponse(content="Fallback Gemini", provider="gemini", model_id="gemini-3.5-flash-lite")),
        ),
    ):
        manual_res = await provider_registry.generate_with_routing(
            [{"role": "user", "content": "hi"}],
            selected_model="nvidia:nvidia/nemotron-3.5-lightning-30b-a3b",
        )
        assert manual_res.provider == "nvidia"
        assert manual_res.error == "NVIDIA 503"

    # Auto mode falls back to Groq, then NVIDIA when Gemini & Groq fail
    with (
        patch.object(
            provider_registry.gemini,
            "generate",
            new=AsyncMock(return_value=ProviderResponse(content="", provider="gemini", model_id="gemini-3.5-flash-lite", error="Gemini 503")),
        ),
        patch.object(
            provider_registry.groq,
            "generate",
            new=AsyncMock(return_value=ProviderResponse(content="", provider="groq", model_id="openai/gpt-oss-120b", error="Groq 503")),
        ),
        patch.object(
            provider_registry.nvidia,
            "generate",
            new=AsyncMock(return_value=ProviderResponse(content="NVIDIA fallback answer", provider="nvidia", model_id="nvidia/nemotron-3.5-lightning-30b-a3b")),
        ),
    ):
        auto_res = await provider_registry.generate_with_routing(
            [{"role": "user", "content": "hi"}],
            selected_model="auto",
        )
        assert auto_res.provider == "nvidia"
        assert "NVIDIA fallback answer" in auto_res.content


def test_gateway_chat_models_and_providers_health():
    gateway_app.dependency_overrides[get_current_user] = _fake_user
    client = TestClient(gateway_app)
    r_models = client.get("/api/chat/models")
    assert r_models.status_code == 200
    models = r_models.json()["models"]
    providers = {m["provider"] for m in models}
    assert {"gemini", "nvidia", "groq", "cloudflare", "local"}.issubset(providers)
    gateway_app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_live_groq_models_generation_and_streaming():
    assert provider_registry.groq.is_configured, "GROQ_API_KEY must be configured"
    models = await provider_registry.groq.list_models()
    assert len(models) > 0

    resp = await provider_registry.groq.generate(
        [{"role": "user", "content": "Reply with 'Groq OK' and nothing else."}],
        model_id="openai/gpt-oss-20b",
        max_tokens=64,
    )
    assert resp.error is None
    assert "groq" in resp.content.lower() or "ok" in resp.content.lower()

    chunks = []
    async for ch in provider_registry.groq.stream(
        [{"role": "user", "content": "Say 'Groq stream ok' in 3 words."}],
        model_id="openai/gpt-oss-20b",
        max_tokens=64,
    ):
        chunks.append(ch)
    assert len("".join(chunks).strip()) > 0


@pytest.mark.asyncio
async def test_live_cloudflare_token_and_gateway_config():
    assert provider_registry.cloudflare.token_configured, "CLOUDFLARE_API_TOKEN must be configured"
    v = await provider_registry.cloudflare.verify_token()
    assert v.get("token_valid") is True

    gw = get_ai_gateway_config()
    assert "enabled" in gw

    if not provider_registry.cloudflare.is_configured:
        resp = await provider_registry.cloudflare.generate([{"role": "user", "content": "hi"}])
        assert resp.error is not None
        assert "CLOUDFLARE_ACCOUNT_ID" in resp.error
        health = await provider_registry.cloudflare.health_check()
        assert health["status"] == "needs_account_id"
        assert health["token_valid"] is True
