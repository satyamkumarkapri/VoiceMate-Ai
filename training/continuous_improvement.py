"""Continuous Improvement Pipeline with Human Approval Gate & Checkpoint Rollback."""
from datetime import datetime, timezone
import json
import os
import shutil
from typing import Dict, List
import uuid

from training.prepare_dataset import CLASSES_10, make_spoken_simple, normalize_text
from training.stability import save_json

FEEDBACK_PATH = "evaluation/feedback_queue.json"
REGISTRY_PATH = "evaluation/model_registry.json"


def _load_list(path: str) -> List[Dict]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def submit_feedback(question: str, model_output: str, expected_label: str, notes: str = "") -> Dict:
    """Step 1: Collect user feedback as pending_review (never auto-trained)."""
    queue = _load_list(FEEDBACK_PATH)
    item = {
        "id": str(uuid.uuid4())[:8],
        "question": normalize_text(question),
        "model_output": normalize_text(model_output),
        "expected_label": expected_label if expected_label in CLASSES_10 else "Explanation",
        "notes": notes,
        "status": "pending_review",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    queue.append(item)
    save_json(queue, FEEDBACK_PATH)
    return item


def approve_feedback(feedback_id: str, approved_by: str) -> Dict:
    """Step 2-3: Mentor/Admin reviews and approves a feedback example."""
    queue = _load_list(FEEDBACK_PATH)
    for item in queue:
        if item["id"] == feedback_id:
            item["status"] = "approved"
            item["approved_by"] = approved_by
            item["approved_at"] = datetime.now(timezone.utc).isoformat()
            save_json(queue, FEEDBACK_PATH)
            return item
    raise KeyError(f"Feedback ID {feedback_id} not found")


def run_improvement_cycle(version_tag: str = "v2") -> Dict:
    """Steps 4-10: Version dataset with approved examples, retrain, evaluate on unchanged test set, promote or rollback."""
    queue = _load_list(FEEDBACK_PATH)
    approved = [q for q in queue if q.get("status") == "approved"]
    if not approved:
        return {"promoted": False, "reason": "No approved feedback examples available."}

    # Create versioned dataset (keeping val.json and test.json unchanged!)
    ver_dir = os.path.join("datasets", "versions", version_tag)
    os.makedirs(ver_dir, exist_ok=True)
    with open("datasets/train.json", "r", encoding="utf-8") as f:
        train_rows = json.load(f)
    for fname in ("val.json", "test.json"):
        shutil.copyfile(os.path.join("datasets", fname), os.path.join(ver_dir, fname))

    for ex in approved:
        lbl = ex["expected_label"]
        train_rows.append(
            {
                "question": ex["question"],
                "answer": ex["model_output"],
                "support": ex["question"],
                "simplified": make_spoken_simple(ex["question"], ex["model_output"]),
                "label": lbl,
                "label_id": CLASSES_10.index(lbl),
                "source": "approved_feedback",
                "group": f"fb_{ex['id']}",
                "lm_text": f"{ex['question']} Answer: {ex['model_output']}",
            }
        )
    save_json(train_rows, os.path.join(ver_dir, "train.json"))

    # Archive current best checkpoint for rollback
    os.makedirs("checkpoints/archive", exist_ok=True)
    prev_ckpt = "checkpoints/encoder_best.pt"
    archive_ckpt = f"checkpoints/archive/encoder_pre_{version_tag}.pt"
    if os.path.exists(prev_ckpt):
        shutil.copyfile(prev_ckpt, archive_ckpt)

    prev_metrics = _load_list("experiments/encoder_optimized.json")
    prev_acc = prev_metrics.get("test_accuracy", 0.0) if isinstance(prev_metrics, dict) else 0.0

    from training.train_encoder import train_encoder_experiment

    cand_ckpt = f"checkpoints/encoder_cand_{version_tag}.pt"
    cand_res = train_encoder_experiment(
        run_name=f"ci_{version_tag}",
        data_dir=ver_dir,
        ckpt_path=cand_ckpt,
        tok_path="checkpoints/encoder_tokenizer.json",
        out_path=f"experiments/encoder_ci_{version_tag}.json",
        epochs=6,
        patience=2,
    )

    promoted = cand_res["test_accuracy"] >= prev_acc
    if promoted:
        shutil.copyfile(cand_ckpt, prev_ckpt)
        for ex in approved:
            ex["status"] = "trained"
        save_json(queue, FEEDBACK_PATH)

    record = {
        "version": version_tag,
        "approved_examples_added": len(approved),
        "previous_test_accuracy": prev_acc,
        "candidate_test_accuracy": cand_res["test_accuracy"],
        "promoted": promoted,
        "rollback_checkpoint": archive_ckpt if os.path.exists(archive_ckpt) else None,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    save_json(record, REGISTRY_PATH)
    return record
