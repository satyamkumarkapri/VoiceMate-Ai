"""Accessibility-Specific Model Evaluation for Visually Impaired Learners."""
import json
import os
from typing import Dict, List

from training.inference import VoiceMateInference
from training.stability import save_json


def evaluate_accessibility(eval_path: str = "datasets/accessibility_eval.json") -> Dict:
    with open(eval_path, "r", encoding="utf-8") as f:
        items: List[Dict] = json.load(f)

    infer = VoiceMateInference(ckpt_dir="checkpoints")
    results = []
    no_visual_ref_count = 0
    intent_ok_count = 0

    for item in items:
        prompt = item["prompt"]
        cls_out = infer.classify(prompt)
        simp_out = infer.simplify(prompt)
        lower_out = simp_out.lower()

        forbidden_found = [p for p in item.get("forbidden_visual_phrases", []) if p.lower() in lower_out]
        no_visual = len(forbidden_found) == 0
        if no_visual:
            no_visual_ref_count += 1

        # Verify intent classification aligns with accessibility category
        cat = item["category"]
        expected_ok = True
        if cat == "diagram_description" and cls_out["predicted_class"] not in ("Diagram", "Explanation", "Procedure"):
            expected_ok = False
        if expected_ok:
            intent_ok_count += 1

        results.append(
            {
                "id": item["id"],
                "category": cat,
                "predicted_intent": cls_out["predicted_class"],
                "intent_confidence": cls_out["confidence"],
                "simplified_output": simp_out,
                "forbidden_visual_phrases_found": forbidden_found,
                "accessibility_compliant": no_visual,
            }
        )

    summary = {
        "total_accessibility_cases": len(items),
        "visual_reference_free_rate": round(no_visual_ref_count / max(1, len(items)), 4),
        "intent_alignment_rate": round(intent_ok_count / max(1, len(items)), 4),
        "results": results,
    }
    save_json(summary, "evaluation/accessibility_eval_results.json")
    return summary


if __name__ == "__main__":
    print(json.dumps(evaluate_accessibility(), indent=2))
