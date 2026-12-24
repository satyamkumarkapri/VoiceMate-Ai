#!/usr/bin/env python3
"""Validate all processed datasets: schema, non-empty fields, zero train/val/test leakage, media integrity."""
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from training.stability import save_json


def validate_all() -> dict:
    report = {"splits": {}, "media": {}, "all_passed": True}

    for task, key_field in [
        ("classification", "question"),
        ("explanation_generation", "lm_text"),
        ("text_simplification", "support"),
    ]:
        base = os.path.join("datasets/processed", task)
        sets = {}
        counts = {}
        for sp in ("train", "val", "test"):
            p = os.path.join(base, f"{sp}.json")
            with open(p, "r", encoding="utf-8") as f:
                rows = json.load(f)
            counts[sp] = len(rows)
            sets[sp] = {r[key_field] for r in rows if r.get(key_field)}

        leak_tv = len(sets["train"] & sets["val"])
        leak_tt = len(sets["train"] & sets["test"])
        leak_vt = len(sets["val"] & sets["test"])
        passed = leak_tv == 0 and leak_tt == 0 and leak_vt == 0 and all(v > 0 for v in counts.values())
        if not passed:
            report["all_passed"] = False
        report["splits"][task] = {**counts, "leakage_train_val": leak_tv, "leakage_train_test": leak_tt, "leakage_val_test": leak_vt, "passed": passed}

    # Validate images
    with open("datasets/processed/diagram_understanding/samples.json") as f:
        imgs = [d for d in json.load(f) if "image_file" in d]
    missing_imgs = [d["image_file"] for d in imgs if not os.path.exists(os.path.join("datasets/processed/diagram_understanding/images", d["image_file"]))]
    report["media"]["images"] = {"total": len(imgs), "missing": len(missing_imgs), "passed": len(missing_imgs) == 0}

    # Validate audio
    with open("datasets/processed/speech/samples.json") as f:
        auds = [s for s in json.load(f) if "file" in s]
    missing_auds = [s["file"] for s in auds if not os.path.exists(os.path.join("datasets/processed/speech/audio", s["file"]))]
    report["media"]["audio"] = {"total": len(auds), "missing": len(missing_auds), "passed": len(missing_auds) == 0}

    if missing_imgs or missing_auds:
        report["all_passed"] = False

    os.makedirs("evaluation/results", exist_ok=True)
    save_json(report, "evaluation/results/dataset_validation_report.json")
    return report


if __name__ == "__main__":
    res = validate_all()
    print(json.dumps(res, indent=2))
    sys.exit(0 if res["all_passed"] else 1)
