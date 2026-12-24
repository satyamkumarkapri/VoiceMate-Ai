import asyncio
import uuid
from fastapi.testclient import TestClient

from backend.app.database.mongodb import (
    REQUIRED_COLLECTIONS,
    check_mongodb_health,
    close_mongodb,
    get_mongodb_database,
    init_mongodb,
)
from services.api_gateway.main import app as gateway_app
from services.auth_service.main import app as auth_app
from services.shared.security import hash_password, verify_password


def test_1_2_3_atlas_connection_database_and_10_collections():
    async def _run():
        info = await init_mongodb()
        assert info["database"] == "voicemate_ai"
        db = get_mongodb_database()
        assert db.name == "voicemate_ai"
        colls = set(await db.list_collection_names())
        for req in REQUIRED_COLLECTIONS:
            assert req in colls, f"Missing required collection: {req}"
        health = await check_mongodb_health()
        assert health["status"] == "healthy"
        assert health["collections_count"] >= 10
        await close_mongodb()

    asyncio.run(_run())


def test_4_5_6_7_8_9_atlas_auth_roles_and_crud():
    unique_email = f"atlas_student_{uuid.uuid4().hex[:8]}@voicemate.ai"
    password = "AtlasUser@2026!"

    # 7. Password verification (Argon2)
    h = hash_password(password)
    assert verify_password(password, h) is True
    assert verify_password("WrongPass!", h) is False

    with TestClient(auth_app) as client:
        # 4. User registration
        reg = client.post(
            "/auth/register",
            json={"email": unique_email, "password": password, "full_name": "Atlas Test Student", "role": "student"},
        )
        assert reg.status_code == 201
        reg_data = reg.json()
        assert reg_data["user"]["email"] == unique_email

        # 5. Duplicate email rejection
        dup = client.post(
            "/auth/register",
            json={"email": unique_email, "password": password, "full_name": "Duplicate", "role": "student"},
        )
        assert dup.status_code == 409
        assert dup.json()["error"]["code"] == "EMAIL_EXISTS"

        # 6. Login
        login = client.post("/auth/login", json={"email": unique_email, "password": password})
        assert login.status_code == 200
        tokens = login.json()
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}

        # 9. CRUD: GET /users/me, PUT /auth/profile, POST /auth/history, GET /history, GET /documents
        me = client.get("/users/me", headers=headers)
        assert me.status_code == 200
        assert me.json()["email"] == unique_email

        upd = client.put("/auth/profile", headers=headers, json={"full_name": "Atlas Updated Student"})
        assert upd.status_code == 200
        assert upd.json()["full_name"] == "Atlas Updated Student"

        hist_post = client.post(
            "/auth/history",
            headers=headers,
            json={
                "user_id": "self",
                "module": "module3",
                "action": "atlas_crud_test",
                "input_summary": "Test question",
                "output_summary": "Test answer",
                "metadata": {},
            },
        )
        assert hist_post.status_code == 201

        hist_get = client.get("/history", headers=headers)
        assert hist_get.status_code == 200
        assert any(item["action"] == "atlas_crud_test" for item in hist_get.json())

        docs_get = client.get("/documents", headers=headers)
        assert docs_get.status_code == 200
        assert "documents" in docs_get.json()

        # 8. Role authorization
        assert client.get("/auth/mentor/students", headers=headers).status_code == 403
        assert client.get("/auth/admin/users", headers=headers).status_code == 403

        admin_login = client.post("/auth/login", json={"email": "admin@voicemate.ai", "password": "Admin@123!"})
        assert admin_login.status_code == 200
        admin_headers = {"Authorization": f"Bearer {admin_login.json()['access_token']}"}
        assert client.get("/auth/admin/users", headers=admin_headers).status_code == 200

        # Logout
        out = client.post("/auth/logout", json={"refresh_token": tokens["refresh_token"]})
        assert out.status_code == 200


def test_10_database_health_endpoint():
    with TestClient(gateway_app) as client:
        res = client.get("/api/v1/health/database")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "healthy"
        assert data["database"] == "voicemate_ai"
        assert data["collections_count"] >= 10
