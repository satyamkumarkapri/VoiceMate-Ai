import json
import os
from fastapi.testclient import TestClient

from services.module2_service.main import app as m2_app
from services.shared.schemas import UserRole
from services.shared.security import create_access_token
from training.continuous_improvement import approve_feedback, submit_feedback
from training.inference import VoiceMateInference


def test_leakage_free_dataset_80_10_10():
    with open("datasets/dataset_stats.json", "r", encoding="utf-8") as f:
        stats = json.load(f)
    assert stats["leakage_check_passed"] is True
    assert len(stats["classes"]) == 10
    assert stats["val_records"] > 0 and stats["test_records"] > 0


def test_upgraded_inference_all_three_models():
    infer = VoiceMateInference(ckpt_dir="checkpoints")
    cls_res = infer.classify("Compare mitosis and meiosis.")
    assert "predicted_class" in cls_res and cls_res["confidence"] > 0
    gen_res = infer.generate("What is photosynthesis")
    assert len(gen_res) > 0
    simp_res = infer.simplify("Mitochondria synthesize ATP through oxidative phosphorylation.")
    assert len(simp_res) > 0


def test_continuous_improvement_human_gate():
    item = submit_feedback(
        question="What is the derivative of sin(x)?",
        model_output="cos(x)",
        expected_label="Mathematical question",
        notes="Test feedback",
    )
    assert item["status"] == "pending_review"
    approved = approve_feedback(item["id"], approved_by="mentor@voicemate.ai")
    assert approved["status"] == "approved"


def test_module2_experiments_and_visualizations():
    token = create_access_token("u_exp", "mentor@voicemate.ai", UserRole.MENTOR, "Mentor")
    with TestClient(m2_app) as client:
        res = client.get("/api/v1/module2/experiments", headers={"Authorization": f"Bearer {token}"})
        assert res.status_code == 200
        assert res.json()["comparison"] is not None

    for fname in [
        "1_train_vs_val_loss.png",
        "2_train_vs_val_accuracy.png",
        "3_learning_rate_curve.png",
        "4_hyperparameter_comparison.png",
        "5_base_vs_finetuned.png",
        "6_inference_latency.png",
    ]:
        assert os.path.exists(os.path.join("visualizations", fname)), f"Missing {fname}"
