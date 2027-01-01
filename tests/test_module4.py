import json
from fastapi.testclient import TestClient

from ml.module4.download_model import (
    validate_lora_adapter,
    validate_offline_model,
)
from services.module4_service.main import app as m4_app
from services.shared.schemas import UserRole
from services.shared.security import create_access_token


def _headers():
    token = create_access_token("u4", "student@voicemate.ai", UserRole.STUDENT, "Student")
    return {"Authorization": f"Bearer {token}"}


def test_validate_offline_model_missing_incomplete_and_valid(tmp_path):
    missing_dir = tmp_path / "does_not_exist"
    res_missing = validate_offline_model(str(missing_dir))
    assert res_missing["available"] is False
    assert res_missing["status"] in {"missing", "missing_directory", "incomplete"}
    assert len(res_missing["missing_files"]) > 0

    incomplete_dir = tmp_path / "incomplete"
    incomplete_dir.mkdir()
    (incomplete_dir / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
    res_incomplete = validate_offline_model(str(incomplete_dir))
    assert res_incomplete["available"] is False
    assert res_incomplete["status"] == "incomplete_download"
    assert len(res_incomplete["missing_files"]) > 0

    valid_res = validate_offline_model("./data/models/qwen2.5-0.5b-instruct")
    assert valid_res["available"] is True
    assert valid_res["status"] == "ready"
    assert valid_res["missing_files"] == []
    assert valid_res["size_mb"] > 0


def test_validate_lora_adapter_missing_incompatible_and_valid(tmp_path):
    res_missing = validate_lora_adapter(str(tmp_path / "no_adapter"), "Qwen/Qwen2.5-0.5B-Instruct")
    assert res_missing["available"] is False
    assert res_missing["compatible"] is False

    bad_adapter = tmp_path / "bad_adapter"
    bad_adapter.mkdir()
    (bad_adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "meta-llama/Llama-3.2-1B"}),
        encoding="utf-8",
    )
    (bad_adapter / "adapter_model.safetensors").write_bytes(b"stub")
    res_incompat = validate_lora_adapter(str(bad_adapter), "Qwen/Qwen2.5-0.5B-Instruct")
    assert res_incompat["available"] is True
    assert res_incompat["compatible"] is False

    res_valid = validate_lora_adapter(
        "./data/models/qwen2.5-0.5b-voicemate-lora",
        "Qwen/Qwen2.5-0.5B-Instruct",
    )
    assert res_valid["available"] is True
    assert res_valid["compatible"] is True


def test_module4_status_endpoint_local_and_render_simulation(monkeypatch):
    with TestClient(m4_app) as client:
        res_local = client.get("/api/v1/module4/status", headers=_headers())
        assert res_local.status_code == 200
        body_local = res_local.json()
        assert body_local["model_id"] == "Qwen/Qwen2.5-0.5B-Instruct"
        assert body_local["model_available"] is True
        assert body_local["adapter_available"] is True
        assert body_local["adapter_compatible"] is True
        assert body_local["runtime_available"] is True
        assert body_local["cloud_host"] is False

        monkeypatch.setenv("RENDER", "1")
        res_cloud = client.get("/api/v1/module4/status", headers=_headers())
        assert res_cloud.status_code == 200
        body_cloud = res_cloud.json()
        assert body_cloud["cloud_host"] is True
        assert "message" in body_cloud and len(body_cloud["message"]) > 0


def test_module4_offline_explain_comparisons_and_ratings():
    with TestClient(m4_app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["dependencies"]["offline_model_local"] == "ready"

        exp_res = client.post(
            "/api/v1/module4/explain",
            headers=_headers(),
            json={
                "text": "Photosynthesis converts solar energy into chemical energy inside chloroplasts.",
                "use_finetuned": True,
            },
        )
        assert exp_res.status_code == 200
        data = exp_res.json()
        assert data["offline_mode"] is True
        assert len(data["simplified_explanation"]) > 0

        # Submit real listener rating
        r_res = client.post(
            "/api/v1/module4/ratings",
            headers=_headers(),
            json={"example_id": 1, "base_clarity_rating": 3, "finetuned_clarity_rating": 5},
        )
        assert r_res.status_code == 201

        comp_res = client.get("/api/v1/module4/comparisons", headers=_headers())
        assert comp_res.status_code == 200
        examples = comp_res.json()["examples"]
        assert len(examples) == 20
        assert examples[0]["rating_count"] >= 1


def test_module4_cloud_fallback_and_strict_offline_flag(monkeypatch):
    from backend.app.providers.base import ProviderResponse
    from services.module4_service import main as m4_main

    monkeypatch.setattr(
        m4_main,
        "get_module4_environment_status",
        lambda: {
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "model_available": False,
            "model_status": "missing_directory",
            "missing_files": ["model.safetensors"],
            "model_size_mb": 0.0,
            "adapter_available": False,
            "adapter_compatible": False,
            "adapter_status": "missing_adapter",
            "runtime_available": False,
            "cloud_host": True,
            "cloud_fallback_available": True,
            "cloud_fallback_providers": ["groq", "gemini", "cloudflare"],
            "message": "Cloud deployment mode",
        },
    )

    class _FakeProvider:
        def __init__(self, provider_name: str, model_id: str, fail: bool = False):
            self.is_configured = True
            self.provider_name = provider_name
            self.model_id = model_id
            self.fail = fail

        async def generate(self, messages, model_id=None, max_tokens=320, temperature=0.25):
            if self.fail:
                return ProviderResponse(
                    content="",
                    provider=self.provider_name,
                    model_id=model_id or self.model_id,
                    error="quota exceeded",
                )
            return ProviderResponse(
                content="Gaya is a historic city in Bihar, India, near Bodh Gaya.",
                provider=self.provider_name,
                model_id=model_id or self.model_id,
                latency_ms=42.0,
            )

    with TestClient(m4_app) as client:
        # Strict offline request must not silently use cloud fallback
        strict_res = client.post(
            "/api/v1/module4/explain",
            headers=_headers(),
            json={"text": "where is gaya", "use_finetuned": False, "allow_cloud_fallback": False},
        )
        assert strict_res.status_code == 503

        # Explicit cloud fallback prefers Groq
        monkeypatch.setattr(m4_main.provider_registry, "groq", _FakeProvider("groq", "llama-3.1-8b-instant"))
        monkeypatch.setattr(m4_main.provider_registry, "gemini", _FakeProvider("gemini", "gemini-2.5-flash"))
        res_groq = client.post(
            "/api/v1/module4/explain",
            headers=_headers(),
            json={"text": "where is gaya", "use_finetuned": False, "allow_cloud_fallback": True},
        )
        assert res_groq.status_code == 200
        body_groq = res_groq.json()
        assert body_groq["offline_mode"] is False
        assert body_groq["adapter_loaded"] is False
        assert body_groq["provider_used"] == "groq"
        assert body_groq["model_used"] == m4_main.settings.GROQ_DEFAULT_MODEL

        # When Groq fails, falls back to Gemini
        monkeypatch.setattr(m4_main.provider_registry, "groq", _FakeProvider("groq", "llama-3.1-8b-instant", fail=True))
        res_gem = client.post(
            "/api/v1/module4/explain",
            headers=_headers(),
            json={"text": "where is gaya", "use_finetuned": False, "allow_cloud_fallback": True},
        )
        assert res_gem.status_code == 200
        body_gem = res_gem.json()
        assert body_gem["offline_mode"] is False
        assert body_gem["provider_used"] == "gemini"
