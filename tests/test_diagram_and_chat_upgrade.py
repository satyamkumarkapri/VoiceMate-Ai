"""Tests for Diagram Explainer multimodal repair and Universal Chat Engine upgrades."""
import io
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app.providers.base import ProviderResponse
from services.ai_engine.classifier import classify_question
from services.ai_engine.verifier import assess_evidence
from services.module1_service.main import app as m1_app
from services.module1_service.vision_pipeline import preprocess_image_bytes
from services.shared.config import get_settings
from services.shared.schemas import UserRole
from services.shared.security import create_access_token


def _headers():
    token = create_access_token("u_diag", "student@voicemate.ai", UserRole.STUDENT, "Student")
    return {"Authorization": f"Bearer {token}"}


def _make_flowchart_png(size=(480, 320)) -> bytes:
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([140, 20, 340, 70], outline="black", width=2)
    draw.text((195, 38), "Start Process", fill="black")
    draw.line([240, 70, 240, 120], fill="black", width=2)
    draw.rectangle([140, 120, 340, 175], outline="black", width=2)
    draw.text((185, 140), "Check Input", fill="black")
    draw.line([240, 175, 240, 225], fill="black", width=2)
    draw.rectangle([140, 225, 340, 280], outline="black", width=2)
    draw.text((195, 245), "End Output", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_barchart_png() -> bytes:
    img = Image.new("RGB", (500, 320), "white")
    draw = ImageDraw.Draw(img)
    draw.line([60, 260, 440, 260], fill="black", width=2)
    draw.line([60, 40, 60, 260], fill="black", width=2)
    draw.rectangle([100, 160, 150, 260], fill="teal")
    draw.text((105, 268), "2024", fill="black")
    draw.rectangle([200, 110, 250, 260], fill="navy")
    draw.text((205, 268), "2025", fill="black")
    draw.rectangle([300, 70, 350, 260], fill="olive")
    draw.text((305, 268), "2026", fill="black")
    draw.text((140, 12), "Student Enrollment Bar Chart", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_preprocess_image_validation_and_resizing():
    # Valid oversized image is safely resized <= 1600px
    big = Image.new("RGBA", (2200, 1200), (240, 240, 240, 255))
    buf = io.BytesIO()
    big.save(buf, format="PNG")
    norm, mime, w, h, _ = preprocess_image_bytes(buf.getvalue(), "big.png", "image/png")
    assert mime == "image/png"
    assert max(w, h) <= 1600
    assert len(norm) > 0

    # Corrupt image rejected cleanly
    with pytest.raises(HTTPException) as exc_corrupt:
        preprocess_image_bytes(b"not-a-real-image", "fake.png", "image/png")
    assert exc_corrupt.value.status_code == 400

    # Unsupported MIME rejected
    with pytest.raises(HTTPException) as exc_mime:
        preprocess_image_bytes(b"12345678", "doc.pdf", "application/pdf")
    assert exc_mime.value.status_code == 400


def test_diagram_upload_mocked_vision_and_followup(monkeypatch):
    from services.module1_service import vision_pipeline as vp

    class _FakeGemini:
        is_configured = True

        async def generate_vision(self, **kwargs):
            return ProviderResponse(
                content='{"diagram_type":"Flowchart","title":"Input Processing Flowchart","overall_explanation":"The flowchart shows a three-step sequence from Start Process through Check Input to End Output.","important_components":["Start Process","Check Input","End Output"],"relationships":["Start Process flows to Check Input","Check Input flows to End Output"],"step_by_step":["Start Process","Check Input","End Output"],"important_observations":["Linear 3-step flow"],"easy_summary":"It starts, checks input, and ends.","ocr_text":"Start Process | Check Input | End Output","ocr_uncertain_notes":""}',
                provider="gemini",
                model_id="gemini-2.5-flash",
                latency_ms=110.0,
            )

    monkeypatch.setattr(vp.provider_registry, "gemini", _FakeGemini())

    with TestClient(m1_app) as client:
        png_bytes = _make_flowchart_png()
        res = client.post(
            "/api/v1/module1/image",
            headers=_headers(),
            files={"file": ("flowchart.png", png_bytes, "image/png")},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["diagram_type"] == "Flowchart"
        assert "Start Process" in body["labels"]
        assert body["provider_used"] == "gemini"
        assert len(body["reading_order"]) == 3


@pytest.mark.skipif(not (get_settings().GEMINI_API_KEY or "").strip(), reason="GEMINI_API_KEY not set")
def test_diagram_real_gemini_vision_flowchart_and_barchart():
    with TestClient(m1_app) as client:
        for fname, payload in [("flowchart.png", _make_flowchart_png()), ("barchart.png", _make_barchart_png())]:
            res = client.post(
                "/api/v1/module1/image",
                headers=_headers(),
                files={"file": (fname, payload, "image/png")},
            )
            assert res.status_code == 200, res.text
            body = res.json()
            assert body["provider_used"] == "gemini"
            assert len(body["description"]) > 15
            assert len(body["reading_order"]) >= 1


def test_universal_classifier_followup_formats_and_abstention():
    # Comparison format
    cmp_cls = classify_question("Compare Python and JavaScript for backend development")
    assert cmp_cls["response_format"] == "comparison"

    # Location format & evidence
    loc_cls = classify_question("Where is Gaya located?")
    assert loc_cls["category"] == "location_geography"
    assert loc_cls["response_format"] == "location"
    assert assess_evidence("location_geography", None, [])["sufficient"] is True

    # Follow-up resolution preserves prior institution context
    hist = [
        {"role": "user", "content": "Tell me about KL University B.Tech CSE"},
        {"role": "assistant", "content": "KL University offers B.Tech CSE..."},
    ]
    fu = classify_question("What about its syllabus?", history=hist)
    assert fu["is_followup"] == "true"
    assert fu["category"] == "syllabus_curriculum"
    assert fu["response_format"] == "college_university"

    # Person identity still enforces web disambiguation (regression check)
    p_cls = classify_question("Who is Satyam Kumar Kapri?")
    assert p_cls["category"] == "person_identity"
    assert p_cls["route"] == "web"
    assert assess_evidence("person_identity", "Satyam Kumar Kapri", [])["sufficient"] is False
