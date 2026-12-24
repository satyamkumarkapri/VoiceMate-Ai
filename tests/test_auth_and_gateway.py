import pytest
from fastapi.testclient import TestClient

from services.auth_service.main import app as auth_app, seed_demo_users
from services.api_gateway.main import app as gateway_app
from services.shared.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from services.shared.schemas import UserRole


def test_argon2_password_hashing():
    hashed = hash_password("VoiceMate#2026")
    assert hashed != "VoiceMate#2026"
    assert verify_password("VoiceMate#2026", hashed) is True
    assert verify_password("wrong-pass", hashed) is False


def test_jwt_access_and_refresh_tokens():
    access = create_access_token("u1", "u1@voicemate.ai", UserRole.STUDENT, "Student One")
    refresh = create_refresh_token("u1", "u1@voicemate.ai", UserRole.STUDENT, "Student One")

    decoded_access = decode_token(access, expected_type="access")
    assert decoded_access.user_id == "u1"
    assert decoded_access.role == UserRole.STUDENT

    decoded_refresh = decode_token(refresh, expected_type="refresh")
    assert decoded_refresh.user_id == "u1"


def test_auth_service_register_login_roles_and_history():
    with TestClient(auth_app) as client:
        # Health check
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["dependencies"]["mongodb"] == "healthy"

        # Seeded student login
        login_res = client.post(
            "/auth/login",
            json={"email": "student@voicemate.ai", "password": "Student@123!"},
        )
        assert login_res.status_code == 200
        student_tokens = login_res.json()
        student_headers = {"Authorization": f"Bearer {student_tokens['access_token']}"}

        # Student profile & history
        me = client.get("/auth/me", headers=student_headers)
        assert me.status_code == 200
        assert me.json()["role"] == "student"

        hist_post = client.post(
            "/auth/history",
            headers=student_headers,
            json={
                "user_id": "self",
                "module": "module1",
                "action": "test_query",
                "input_summary": "What is gravity?",
                "output_summary": "Gravity is a fundamental force.",
                "metadata": {},
            },
        )
        assert hist_post.status_code == 201

        hist_get = client.get("/auth/history", headers=student_headers)
        assert hist_get.status_code == 200
        assert len(hist_get.json()) >= 1

        # Student cannot access mentor or admin endpoints
        assert client.get("/auth/mentor/students", headers=student_headers).status_code == 403
        assert client.get("/auth/admin/users", headers=student_headers).status_code == 403

        # Mentor login can access mentor endpoint, not admin
        mentor_res = client.post(
            "/auth/login",
            json={"email": "mentor@voicemate.ai", "password": "Mentor@123!"},
        )
        assert mentor_res.status_code == 200
        mentor_headers = {"Authorization": f"Bearer {mentor_res.json()['access_token']}"}
        assert client.get("/auth/mentor/students", headers=mentor_headers).status_code == 200
        assert client.get("/auth/admin/users", headers=mentor_headers).status_code == 403

        # Admin login can access admin endpoint
        admin_res = client.post(
            "/auth/login",
            json={"email": "admin@voicemate.ai", "password": "Admin@123!"},
        )
        assert admin_res.status_code == 200
        admin_headers = {"Authorization": f"Bearer {admin_res.json()['access_token']}"}
        assert client.get("/auth/admin/users", headers=admin_headers).status_code == 200

        # Refresh token rotation
        refresh_res = client.post(
            "/auth/refresh",
            json={"refresh_token": student_tokens["refresh_token"]},
        )
        assert refresh_res.status_code == 200
        assert refresh_res.json()["access_token"] != student_tokens["access_token"]


def test_api_gateway_health_endpoint():
    with TestClient(gateway_app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        assert res.json()["service"] == "api_gateway"
