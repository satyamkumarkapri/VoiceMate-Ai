"""Factual accuracy, entity disambiguation, citation validation, and anti-hallucination tests."""
from unittest.mock import AsyncMock, patch

import pytest

from services.ai_engine.classifier import classify_question
from services.ai_engine.router import run_intelligent_answer
from services.ai_engine.verifier import (
    ABSTENTION_MESSAGE,
    assess_evidence,
    filter_sources_for_entity,
    validate_citations_strict,
)


def test_10_category_question_classifier():
    assert classify_question("What is 15 * 12?")["category"] == "mathematical"
    assert classify_question("Show my profile email")["category"] == "personal_profile"
    assert classify_question("Search in my notes for attention")["category"] == "uploaded_documents"
    p = classify_question("Who is Satyam Kumar Kapri?")
    assert p["category"] == "person_identity"
    assert p["entity"] == "Satyam Kumar Kapri"
    assert classify_question("Who is the CEO of Anthropic company?")["category"] == "company_organization"
    assert classify_question("Latest AI news in 2027")["category"] == "current_information"
    assert classify_question("Literature review on transformers arxiv")["category"] == "research"
    assert classify_question("How does FastAPI dependency injection work in Python?")["category"] == "programming_technical"
    assert classify_question("Explain photosynthesis")["category"] == "academic"
    assert classify_question("Why is the sky blue?")["category"] == "general_knowledge"


def test_entity_disambiguation_rejects_similar_names():
    sources = [
        {
            "title": "Satyam Kumar Kapri",
            "url": "https://linkedin.com/in/satyamkumarkapri",
            "domain": "linkedin.com",
            "snippet": "Satyam Kumar Kapri CSE Student @ KL University",
            "source_type": "web",
        },
        {
            "title": "Hi, I'm Satyam Kumar",
            "url": "https://krsatyam.in",
            "domain": "krsatyam.in",
            "snippet": "21yo software engineer from India",
            "source_type": "web",
        },
        {
            "title": "SECL SN KAPRI SELECTED FOR DIRECTOR TECH POST",
            "url": "https://indianmandarins.com/news/secl-sn-kapri",
            "domain": "indianmandarins.com",
            "snippet": "S N Kapri General Manager",
            "source_type": "web",
        },
    ]
    matched, meta = filter_sources_for_entity("Satyam Kumar Kapri", sources)
    assert len(matched) == 1
    assert matched[0]["url"] == "https://linkedin.com/in/satyamkumarkapri"
    assert meta["rejected_count"] == 2


def test_abstention_when_no_reliable_entity_match():
    ev = assess_evidence("person_identity", "Zyxwvu Qrstopmn", [])
    assert ev["sufficient"] is False
    assert ev["identity_match"] == "unverified"


def test_strict_citation_validation_removes_fake_markers_and_unused_sources():
    cits = [
        {"index": 1, "title": "Source 1", "url": "https://example.com/1", "source_type": "web"},
        {"index": 2, "title": "Unused", "url": "https://example.com/2", "source_type": "web"},
    ]
    cleaned, valid = validate_citations_strict("Verified claim [1] and fabricated [99].", cits)
    assert "[1]" in cleaned
    assert "[99]" not in cleaned
    assert len(valid) == 1
    assert valid[0]["index"] == 1


@pytest.mark.asyncio
async def test_abstains_on_nonexistent_person_without_hallucination():
    with patch(
        "services.ai_engine.router.universal_web_search",
        new=AsyncMock(return_value={"status": "unavailable", "web_results": [], "academic_results": []}),
    ):
        res = await run_intelligent_answer("Who is Zyxwvu Qrstopmn?", mode="auto")
        assert res["answer"] == ABSTENTION_MESSAGE
        assert res["citations"] == []
        assert res["model_used"] == "evidence_abstention_guard"


@pytest.mark.asyncio
async def test_live_satyam_kumar_kapri_consistent_and_grounded():
    r1 = await run_intelligent_answer("Who is Satyam Kumar Kapri?", mode="auto", concise=True)
    r2 = await run_intelligent_answer("Who is Satyam Kumar Kapri?", mode="auto", concise=True)
    for res in (r1, r2):
        ans_l = res["answer"].lower()
        assert "indian actor" not in ans_l
        assert "ai tutor for visually impaired" not in ans_l
        assert res["question_category"] == "person_identity"
        if res["answer"] != ABSTENTION_MESSAGE:
            assert "satyam kumar kapri" in ans_l
            assert len(res["citations"]) >= 1
            assert all("satyam" in (c["title"] + c["snippet"] + c["url"]).lower() for c in res["citations"])


@pytest.mark.asyncio
async def test_live_unrelated_factual_query_grounded():
    res = await run_intelligent_answer("Who is Ada Lovelace?", mode="auto", concise=True)
    assert res["question_category"] == "person_identity"
    assert "lovelace" in res["answer"].lower()
    assert len(res["citations"]) >= 1
