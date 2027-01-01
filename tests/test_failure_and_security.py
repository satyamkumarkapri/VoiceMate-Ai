"""Failure, Security & Isolation Tests for VoiceMate AI."""
from fastapi.testclient import TestClient
import pytest

from backend.app.providers import provider_registry
from run_local import app
from services.shared.schemas import TokenUser
from services.shared.security import get_current_user


def test_unauthenticated_access_rejected_on_protected_routes():
    app.dependency_overrides.clear()
    with TestClient(app) as client:
        for method, path in [
            ("GET", "/api/conversations"),
            ("POST", "/api/chat"),
            ("GET", "/api/v1/auth/me"),
            ("GET", "/api/v1/admin/analytics"),
            ("POST", "/api/v1/module3/upload"),
        ]:
            r = client.request(method, path)
            assert r.status_code in (401, 403, 422), f"{method} {path} returned {r.status_code}"


def test_invalid_file_upload_and_empty_file_rejected():
    app.dependency_overrides[get_current_user] = lambda: TokenUser(
        user_id="sec-user-1", email="sec1@voicemate.ai", role="student", full_name="Sec User"
    )
    try:
        with TestClient(app) as client:
            r_empty = client.post("/api/v1/module3/extract-text", files={"file": ("empty.txt", b"", "text/plain")})
            assert r_empty.status_code == 400

            r_bad_ext = client.post(
                "/api/v1/module3/extract-text",
                files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
            )
            assert r_bad_ext.status_code == 400
    finally:
        app.dependency_overrides.clear()


def test_cross_user_document_isolation():
    # User A uploads a private document; User B must not retrieve it
    user_a = TokenUser(user_id="user-a-iso", email="a@voicemate.ai", role="student", full_name="User A")
    user_b = TokenUser(user_id="user-b-iso", email="b@voicemate.ai", role="student", full_name="User B")

    with TestClient(app) as client:
        app.dependency_overrides[get_current_user] = lambda: user_a
        up = client.post(
            "/api/v1/module3/upload",
            files={"file": ("secret_a.txt", b"SecretProjectAlpha uses quantum lattice keys.", "text/plain")},
        )
        assert up.status_code == 200

        app.dependency_overrides[get_current_user] = lambda: user_b
        q_b = client.post(
            "/api/v1/module3/query",
            json={"question": "What does SecretProjectAlpha use?", "top_k": 3, "similarity_threshold": 0.1},
        )
        assert q_b.status_code == 200
        sources_b = q_b.json().get("sources", [])
        assert not any(s.get("document") == "secret_a.txt" for s in sources_b)
    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_manual_invalid_model_and_missing_cloudflare_account_id_fail_honestly():
    res = await provider_registry.generate_with_routing(
        [{"role": "user", "content": "hello"}],
        selected_model="nvidia:nonexistent-model-xyz",
    )
    assert res.provider == "nvidia"
    assert res.error is not None

    if not provider_registry.cloudflare.is_configured:
        cf_res = await provider_registry.generate_with_routing(
            [{"role": "user", "content": "hello"}],
            selected_model="cloudflare:@cf/meta/llama-3.1-8b-instruct",
        )
        assert cf_res.provider == "cloudflare"
        assert cf_res.error is not None
        assert "CLOUDFLARE_ACCOUNT_ID" in cf_res.error


@pytest.mark.asyncio
async def test_demo_users_not_seeded_when_disabled(monkeypatch):
    from services.auth_service.main import seed_demo_users
    from services.shared import config

    class _DisabledSeedSettings:
        APP_ENV = "production"
        SEED_DEMO_USERS = False

    monkeypatch.setattr("services.auth_service.main.get_settings", lambda: _DisabledSeedSettings())
    called = False

    async def _fail_if_called():
        nonlocal called
        called = True

    monkeypatch.setattr("services.auth_service.main.ensure_database_ready", _fail_if_called)
    await seed_demo_users()
    assert called is False
    config.get_settings.cache_clear()


def test_register_payload_role_escalation_blocked():
    with TestClient(app) as client:
        import uuid
        email = f"esc_{uuid.uuid4().hex[:8]}@voicemate.ai"
        res = client.post(
            "/api/v1/auth/register",
            json={"email": email, "password": "StrongPass@123!", "full_name": "Esc Test", "role": "admin"},
        )
        assert res.status_code == 201
        assert res.json()["user"]["role"] == "student"


def test_module4_comparisons_schema_safe():
    app.dependency_overrides[get_current_user] = lambda: TokenUser(
        user_id="m4-reg", email="m4@voicemate.ai", role="student", full_name="M4 Reg"
    )
    try:
        with TestClient(app) as client:
            r = client.get("/api/v1/module4/comparisons")
            assert r.status_code == 200
            examples = r.json().get("examples", [])
            assert isinstance(examples, list)
    finally:
        app.dependency_overrides.clear()
