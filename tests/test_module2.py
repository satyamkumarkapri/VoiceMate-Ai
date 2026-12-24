from fastapi.testclient import TestClient

from services.module2_service.main import app as m2_app
from services.shared.schemas import UserRole
from services.shared.security import create_access_token


def _headers():
    token = create_access_token("u2", "student@voicemate.ai", UserRole.STUDENT, "Student")
    return {"Authorization": f"Bearer {token}"}


def test_module2_requires_auth():
    with TestClient(m2_app) as client:
        assert client.post("/api/v1/module2/classify", json={"text": "What is DNA?"}).status_code == 401


def test_module2_all_three_custom_transformers():
    with TestClient(m2_app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        deps = h.json()["dependencies"]
        assert deps["encoder_ckpt"] == "ready"
        assert deps["decoder_ckpt"] == "ready"
        assert deps["seq2seq_ckpt"] == "ready"

        cls_res = client.post(
            "/api/v1/module2/classify",
            headers=_headers(),
            json={"text": "Compare mitosis and meiosis."},
        )
        assert cls_res.status_code == 200
        assert "predicted_class" in cls_res.json()

        gen_res = client.post(
            "/api/v1/module2/generate",
            headers=_headers(),
            json={"prompt": "What is photosynthesis", "max_new_tokens": 16, "temperature": 0.8, "top_k": 15, "top_p": 0.9},
        )
        assert gen_res.status_code == 200
        assert len(gen_res.json()["generated_text"]) > 0

        simp_res = client.post(
            "/api/v1/module2/simplify",
            headers=_headers(),
            json={"text": "Mitochondria generate ATP through oxidative phosphorylation."},
        )
        assert simp_res.status_code == 200
        assert "simplified_text" in simp_res.json()

        m_res = client.get("/api/v1/module2/metrics", headers=_headers())
        assert m_res.status_code == 200
        assert m_res.json()["encoder_only"] is not None
