from fastapi.testclient import TestClient

from services.module4_service.main import app as m4_app
from services.shared.schemas import UserRole
from services.shared.security import create_access_token


def _headers():
    token = create_access_token("u4", "student@voicemate.ai", UserRole.STUDENT, "Student")
    return {"Authorization": f"Bearer {token}"}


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
