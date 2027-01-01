"""Integration & unit tests for VoiceMate AI Ultimate Transformation."""
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from services.ai_engine.calculator import try_evaluate_math
from services.ai_engine.router import classify_route, run_intelligent_answer
from services.ai_engine.search_engine import decompose_research_query, search_firecrawl, universal_web_search
from services.api_gateway.main import app as gateway_app
from services.module3_service.main import app as module3_app
from services.shared.schemas import TokenUser
from services.shared.security import get_current_user


class _InMemoryCursor:
    def __init__(self, docs):
        self._docs = list(docs)

    def sort(self, *args, **kwargs):
        return self

    def limit(self, n):
        self._docs = self._docs[:n]
        return self

    def __aiter__(self):
        self._iter = iter(self._docs)
        return self

    async def __anext__(self):
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration


class _InMemoryCollection:
    def __init__(self):
        self.docs = []

    def find(self, filt=None):
        filt = filt or {}
        matched = []
        for d in self.docs:
            ok = True
            for k, v in filt.items():
                if isinstance(v, dict) and "$regex" in v:
                    if v["$regex"].lower() not in str(d.get(k, "")).lower():
                        ok = False
                elif d.get(k) != v:
                    ok = False
            if ok:
                matched.append(dict(d))
        return _InMemoryCursor(matched)

    async def find_one(self, filt):
        for d in self.docs:
            if all(d.get(k) == v for k, v in filt.items()):
                return dict(d)
        return None

    async def insert_one(self, doc):
        self.docs.append(dict(doc))

    async def update_one(self, filt, update, upsert=False):
        for idx, d in enumerate(self.docs):
            if all(d.get(k) == v for k, v in filt.items()):
                if "$set" in update:
                    d.update(update["$set"])
                if "$push" in update:
                    for pk, pv in update["$push"].items():
                        d.setdefault(pk, [])
                        if isinstance(pv, dict) and "$each" in pv:
                            d[pk].extend(pv["$each"])
                        else:
                            d[pk].append(pv)
                self.docs[idx] = d
                return type("Res", (), {"matched_count": 1})()
        return type("Res", (), {"matched_count": 0})()

    async def delete_one(self, filt):
        for idx, d in enumerate(self.docs):
            if all(d.get(k) == v for k, v in filt.items()):
                self.docs.pop(idx)
                return type("Res", (), {"deleted_count": 1})()
        return type("Res", (), {"deleted_count": 0})()


class _InMemoryDB(dict):
    def __getitem__(self, name):
        if name not in self:
            self[name] = _InMemoryCollection()
        return super().__getitem__(name)


def _fake_user():
    return TokenUser(user_id="user-1", email="student@voicemate.ai", role="student", full_name="Test Student")


def test_calculator_safe_evaluation():
    assert try_evaluate_math("2 + 3 * 4") == "14"
    assert try_evaluate_math("(10 + 5) / 3") == "5"
    assert try_evaluate_math("sqrt(16)") == "4"
    assert try_evaluate_math("import os") is None
    assert try_evaluate_math("Explain photosynthesis") is None


def test_router_classification():
    assert classify_route("What is 25 * 4?") == "math"
    assert classify_route("Latest AI news in 2026") == "web"
    assert classify_route("Literature review on transformers") == "deep_research"
    assert classify_route("Search in my notes for mitosis") == "documents"
    assert classify_route("Explain binary search") == "general"
    assert classify_route("Explain binary search", mode="web") == "web"


@pytest.mark.asyncio
async def test_search_engine_decompose_and_search():
    subqs = decompose_research_query("Transformer self-attention")
    assert len(subqs) >= 2

    mock_wiki = [
        {
            "title": "Transformer (deep learning architecture)",
            "url": "https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture)",
            "domain": "en.wikipedia.org",
            "snippet": "A transformer is a deep learning architecture.",
            "published_date": "2026-01-01",
            "source_type": "web",
        }
    ]
    with (
        patch("services.ai_engine.search_engine.search_firecrawl", new=AsyncMock(return_value=[])),
        patch("services.ai_engine.search_engine.search_wikipedia", new=AsyncMock(return_value=mock_wiki)),
        patch("services.ai_engine.search_engine.search_duckduckgo", new=AsyncMock(return_value=[])),
        patch("services.ai_engine.search_engine.search_arxiv", new=AsyncMock(return_value=[])),
    ):
        results = await universal_web_search("Transformer architecture", include_academic=True, limit=5)
        assert results["status"] == "ok"
        assert len(results["web_results"]) == 1
        assert results["web_results"][0]["domain"] == "en.wikipedia.org"


@pytest.mark.asyncio
async def test_firecrawl_search_parsing():
    mock_resp = type(
        "Resp",
        (),
        {
            "status_code": 200,
            "json": staticmethod(
                lambda: {
                    "success": True,
                    "data": {
                        "web": [
                            {
                                "url": "https://pytorch.org/docs/stable/generated/torch.nn.Transformer.html",
                                "title": "Transformer — PyTorch Documentation",
                                "description": "A transformer model in PyTorch.",
                                "markdown": "# Transformer\nPyTorch nn.Transformer module.",
                                "metadata": {"publishedTime": "2026-02-10T00:00:00Z"},
                            }
                        ]
                    },
                }
            ),
        },
    )()

    class _MockClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            return mock_resp

    from services.ai_engine.firecrawl_service import firecrawl_service

    firecrawl_service._search_cache.clear()
    with (
        patch("services.ai_engine.firecrawl_service.get_settings", return_value=type("S", (), {"FIRECRAWL_API_KEY": "fc-test-key"})()),
        patch("services.ai_engine.firecrawl_service.httpx.AsyncClient", return_value=_MockClient()),
    ):
        items = await search_firecrawl("PyTorch Transformer", limit=3)
        assert len(items) == 1
        assert items[0]["provider"] == "firecrawl"
        assert items[0]["domain"] == "pytorch.org"
        assert items[0]["published_date"] == "2026-02-10"


@pytest.mark.asyncio
async def test_intelligent_answer_math():
    res = await run_intelligent_answer("12 * 12")
    assert res["route"] == "math"
    assert "144" in res["answer"]
    assert "calculator" in res["tools_used"]


def test_gateway_conversations_chat_search_research():
    fake_db = _InMemoryDB()
    gateway_app.dependency_overrides[get_current_user] = _fake_user

    with (
        patch("services.ai_engine.api.get_database", return_value=fake_db),
        patch(
            "services.ai_engine.api.run_intelligent_answer",
            new=AsyncMock(
                return_value={
                    "answer": "Self-attention weighs relationships between all tokens.",
                    "route": "general",
                    "intent": "Explanation",
                    "tools_used": ["foundation_llm"],
                    "citations": [],
                    "model_used": "test-model",
                }
            ),
        ),
        patch(
            "services.ai_engine.api.universal_web_search",
            new=AsyncMock(
                return_value={
                    "status": "ok",
                    "web_results": [],
                    "academic_results": [
                        {
                            "title": "Attention Is All You Need",
                            "url": "https://arxiv.org/abs/1706.03762",
                            "domain": "arxiv.org",
                            "snippet": "We propose a new simple network architecture, the Transformer.",
                            "published_date": "2017-06-12",
                            "source_type": "academic",
                        }
                    ],
                }
            ),
        ),
        patch("services.ai_engine.api.query_user_documents", new=AsyncMock(return_value=[])),
        patch("services.ai_engine.api.llm_provider.generate", new=AsyncMock(return_value=("Synthesized overview.", "test-model"))),
    ):
        client = TestClient(gateway_app)

        # Create conversation
        c_res = client.post("/api/conversations", json={"title": "Study Session", "mode": "auto"})
        assert c_res.status_code == 201
        cid = c_res.json()["id"]

        # List conversations
        l_res = client.get("/api/conversations")
        assert l_res.status_code == 200
        assert len(l_res.json()["conversations"]) == 1

        # Chat
        chat_res = client.post("/api/chat", json={"conversation_id": cid, "message": "Explain self-attention", "mode": "auto"})
        assert chat_res.status_code == 200
        assert "Self-attention" in chat_res.json()["message"]["content"]

        # Pin & rename conversation
        p_res = client.patch(f"/api/conversations/{cid}", json={"title": "Transformers Notes", "pinned": True})
        assert p_res.status_code == 200

        # Universal search
        s_res = client.post("/api/search", json={"query": "Transformer architecture", "include_academic": True, "include_documents": False})
        assert s_res.status_code == 200
        assert len(s_res.json()["academic_results"]) == 1

        # Deep research
        r_res = client.post("/api/research", json={"topic": "Transformer architecture"})
        assert r_res.status_code == 200
        assert r_res.json()["topic"] == "Transformer architecture"
        assert len(r_res.json()["sources"]) >= 1

        # Delete conversation
        d_res = client.delete(f"/api/conversations/{cid}")
        assert d_res.status_code == 200

    gateway_app.dependency_overrides.clear()


def test_module3_study_notes_and_compare():
    module3_app.dependency_overrides[get_current_user] = _fake_user
    mock_rag_res = {
        "answer": "Grounded summary from document.",
        "sources": [{"document": "notes.pdf", "page": 1, "content": "Key excerpt."}],
        "retrieved_chunks": ["Key excerpt."],
        "confidence": None,
    }
    with patch("services.module3_service.main.rag_engine.query", return_value=mock_rag_res):
        client = TestClient(module3_app)
        sn = client.post("/api/v1/module3/study-notes", json={"document": "notes.pdf"})
        assert sn.status_code == 200
        assert sn.json()["document"] == "notes.pdf"
        assert "Grounded summary" in sn.json()["study_notes"]

        cmp = client.post("/api/v1/module3/compare", json={"doc1": "notes.pdf", "doc2": "slides.pdf"})
        assert cmp.status_code == 200
        assert cmp.json()["doc1"] == "notes.pdf"
        assert cmp.json()["doc2"] == "slides.pdf"
    module3_app.dependency_overrides.clear()


def test_frontend_routes_registered():
    app_tsx = Path("frontend/src/App.tsx").read_text(encoding="utf-8")
    for route in ('"/chat"', '"/search"', '"/research"', '"/model-lab"'):
        assert route in app_tsx


@pytest.mark.asyncio
async def test_gemini_provider_generate():
    from services.ai_engine.llm_provider import FoundationLLMProvider

    provider = FoundationLLMProvider()
    provider.settings = type(
        "S",
        (),
        {
            "GEMINI_API_KEY": "test-gemini-key",
            "GEMINI_MODEL": "gemini-3.5-flash-lite",
            "OPENAI_API_KEY": "",
            "OFFLINE_MODEL_ID": "Qwen/Qwen2.5-0.5B-Instruct",
            "OFFLINE_MODEL_LOCAL_DIR": "./data/models/qwen2.5-0.5b-instruct",
        },
    )()

    mock_resp = type(
        "Resp",
        (),
        {
            "status_code": 200,
            "json": staticmethod(
                lambda: {
                    "candidates": [
                        {"content": {"parts": [{"text": "Self-attention relates tokens across a sequence."}]}}
                    ]
                }
            ),
        },
    )()

    class _MockClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            return mock_resp

    with patch("services.ai_engine.llm_provider.httpx.AsyncClient", return_value=_MockClient()):
        text, model_used = await provider.generate("What is self-attention?")
        assert "Self-attention relates tokens" in text
        assert model_used == "google/gemini-3.5-flash-lite"
