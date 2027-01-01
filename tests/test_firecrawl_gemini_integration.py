"""Integration & resilience tests for Firecrawl + Gemini + Intelligent Search Pipeline."""
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from services.ai_engine.firecrawl_service import FirecrawlService, firecrawl_service
from services.ai_engine.gemini_provider import GeminiProvider, gemini_provider
from services.ai_engine.router import run_intelligent_answer, validate_citations
from services.api_gateway.main import app as gateway_app
from services.shared.schemas import TokenUser
from services.shared.security import get_current_user


class _StructuredStudyAnswer(BaseModel):
    topic: str
    summary: str
    key_points: list[str]


def _fake_user():
    return TokenUser(user_id="user-1", email="student@voicemate.ai", role="student", full_name="Test Student")


@pytest.mark.asyncio
async def test_live_gemini_connectivity_and_models():
    assert gemini_provider.is_configured, "GEMINI_API_KEY must be configured in .env"
    models = await gemini_provider.list_models()
    assert len(models) > 0
    text, err = await gemini_provider.generate(
        [{"role": "user", "content": "Explain photosynthesis in one short sentence."}],
        max_new_tokens=80,
    )
    assert err is None
    assert text and len(text) > 10


@pytest.mark.asyncio
async def test_live_gemini_structured_json_and_streaming():
    assert gemini_provider.is_configured
    structured, err = await gemini_provider.generate_structured(
        "Explain binary search for a student. Return JSON with topic, summary, and key_points (list of 2 strings).",
        _StructuredStudyAnswer,
        max_new_tokens=256,
    )
    assert err is None
    assert structured is not None
    assert structured.topic
    assert len(structured.key_points) >= 1

    chunks = []
    async for ch in gemini_provider.stream_generate(
        [{"role": "user", "content": "Say 'Hello VoiceMate' in 2 words."}],
        max_new_tokens=24,
    ):
        chunks.append(ch)
    assert len("".join(chunks).strip()) > 0


@pytest.mark.asyncio
async def test_live_firecrawl_search_scrape_and_cache():
    assert firecrawl_service.is_configured, "FIRECRAWL_API_KEY must be configured in .env"
    svc = FirecrawlService(cache_ttl_seconds=120)
    results = await svc.search("PyTorch Transformer documentation", limit=3)
    assert len(results) >= 1
    urls = [r["url"] for r in results]
    assert len(urls) == len(set(u.rstrip("/") for u in urls)), "Duplicate URLs must be removed"
    assert all(r["title"] and r["url"].startswith("http") and r["domain"] for r in results)

    # Verify cache hit returns identical results without network
    cached = await svc.search("PyTorch Transformer documentation", limit=3, use_cache=True)
    assert len(cached) == len(results)

    scraped = await svc.scrape(results[0]["url"])
    assert scraped["status"] == "ok"
    assert len(scraped["markdown"]) > 50


@pytest.mark.asyncio
async def test_live_end_to_end_firecrawl_plus_gemini_pipeline():
    res = await run_intelligent_answer(
        "What is PyTorch nn.Transformer?",
        mode="web",
        concise=True,
    )
    assert res["route"] == "web"
    assert "web_search" in res["tools_used"]
    assert "foundation_llm" in res["tools_used"]
    assert len(res["citations"]) >= 1
    assert res["model_used"].startswith("google/")
    assert len(res["answer"]) > 20


def test_citation_validation_strips_invalid_markers():
    cleaned = validate_citations("Transformers use attention [1] and something [99] and [2].", num_citations=2)
    assert "[1]" in cleaned
    assert "[2]" in cleaned
    assert "[99]" not in cleaned


@pytest.mark.asyncio
async def test_rate_limit_and_quota_error_handling():
    resp_429 = type("Resp", (), {"status_code": 429, "text": "rate limit"})()

    class _Client429:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            return resp_429

    fc = FirecrawlService()
    gm = GeminiProvider()
    with (
        patch("services.ai_engine.firecrawl_service.httpx.AsyncClient", return_value=_Client429()),
        patch("services.ai_engine.gemini_provider.httpx.AsyncClient", return_value=_Client429()),
        patch("asyncio.sleep", return_value=None),
    ):
        fc_res = await fc.search("test quota", limit=2, use_cache=False)
        assert fc_res == []
        gm_text, gm_err = await gm.generate([{"role": "user", "content": "hi"}], max_retries=1)
        assert gm_text is None
        assert "429" in (gm_err or "")


def test_gateway_providers_health_endpoint():
    gateway_app.dependency_overrides[get_current_user] = _fake_user
    client = TestClient(gateway_app)
    resp = client.get("/api/providers/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["firecrawl"]["configured"] is True
    assert data["gemini"]["configured"] is True
    assert "api_key" not in str(data).lower()
    gateway_app.dependency_overrides.clear()
