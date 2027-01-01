from fastapi.testclient import TestClient

from services.auth_service.main import app as auth_app
from services.module2_service.main import app as m2_app
from services.shared.schemas import UserRole
from services.shared.security import create_access_token


def test_all_23_frontend_pages_routed():
    with open("frontend/src/App.tsx", "r", encoding="utf-8") as f:
        src = f.read()
    expected_routes = [
        'path="/"', 'path="/login"', 'path="/register"', 'path="/forgot-password"',
        'path="/dashboard"', 'path="/voice"', 'path="/reader"', 'path="/documents"',
        'path="/diagrams"', 'path="/lectures"', 'path="/module1"', 'path="/module2"',
        'path="/module3"', 'path="/module4"', 'path="/training"', 'path="/evaluation"',
        'path="/history"', 'path="/profile"', 'path="/mentor"', 'path="/admin"',
        'path="/settings"', 'path="/accessibility"', 'path="/help"',
    ]
    for r in expected_routes:
        assert r in src, f"Missing route {r}"


def test_model_registry_admin_analytics_and_forgot_password():
    admin_token = create_access_token("a1", "admin@voicemate.ai", UserRole.ADMIN, "Admin")
    headers = {"Authorization": f"Bearer {admin_token}"}
    with TestClient(auth_app) as client:
        reg_res = client.get("/models/registry", headers=headers)
        assert reg_res.status_code == 200
        assert len(reg_res.json()["models"]) >= 6

        ana_res = client.get("/admin/analytics", headers=headers)
        assert ana_res.status_code == 200
        assert "users_count" in ana_res.json()

        fp_res = client.post("/auth/forgot-password", json={"email": "nonexistent@voicemate.ai", "new_password": "NewPass@123!"})
        assert fp_res.status_code == 400

    with TestClient(m2_app) as m2_client:
        fb_res = m2_client.get("/api/v1/module2/feedback", headers=headers)
        assert fb_res.status_code == 200
        assert "items" in fb_res.json()


def test_vector_store_interface_and_api_ai_routes():
    from services.module3_service.vector_store import ChromaVectorStore, SupabasePgVectorStore
    import pytest

    chroma = ChromaVectorStore()
    assert chroma.count() >= 0

    supa = SupabasePgVectorStore()
    with pytest.raises(NotImplementedError):
        supa.query([0.1, 0.2], 5)

    with open("services/api_gateway/main.py", "r", encoding="utf-8") as f:
        gw = f.read()
    for ep in [
        "/api/ai/classify",
        "/api/ai/explain",
        "/api/ai/simplify",
        "/api/ai/diagram",
        "/api/ai/transcribe",
        "/api/ai/summarize",
        "/api/rag/upload",
        "/api/rag/query",
        "/api/ai/offline",
    ]:
        assert ep in gw, f"Missing gateway route {ep}"
