import io
from fastapi.testclient import TestClient

from services.module3_service.main import app as m3_app
from services.shared.schemas import UserRole
from services.shared.security import create_access_token


def _headers():
    token = create_access_token("u3", "student@voicemate.ai", UserRole.STUDENT, "Student")
    return {"Authorization": f"Bearer {token}"}


def test_module3_rag_upload_query_and_grounding():
    with TestClient(m3_app) as client:
        h = client.get("/health")
        assert h.status_code == 200

        # Upload TXT study note
        note = b"Cellular respiration converts glucose and oxygen into ATP inside the mitochondria."
        up_res = client.post(
            "/api/v1/module3/upload",
            headers=_headers(),
            files={"file": ("respiration_test.txt", io.BytesIO(note), "text/plain")},
            data={"chunk_size": "300", "chunk_overlap": "50"},
        )
        assert up_res.status_code == 200
        assert up_res.json()["chunks_indexed"] >= 1

        # Grounded query
        q_res = client.post(
            "/api/v1/module3/query",
            headers=_headers(),
            json={"question": "Where does cellular respiration produce ATP?", "top_k": 5, "similarity_threshold": 0.2},
        )
        assert q_res.status_code == 200
        data = q_res.json()
        assert data["confidence"] is None
        assert len(data["sources"]) >= 1
        assert "mitochondria" in " ".join(data["retrieved_chunks"]).lower()

        # Ungrounded query (high threshold -> insufficient evidence)
        miss_res = client.post(
            "/api/v1/module3/query",
            headers=_headers(),
            json={"question": "What is the capital of Mars in 2099?", "top_k": 5, "similarity_threshold": 0.95},
        )
        assert miss_res.status_code == 200
        assert "do not provide enough information" in miss_res.json()["answer"].lower()

        # Evaluation endpoint
        eval_res = client.get("/api/v1/module3/evaluation", headers=_headers())
        assert eval_res.status_code == 200
        assert eval_res.json()["total_questions"] >= 20
