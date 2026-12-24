"""Unified Evaluation Script for all upgraded VoiceMate AI models."""
import json
import os
from training.stability import save_json


def evaluate_all() -> dict:
    report = {}
    for key, path in [
        ("encoder_baseline", "experiments/encoder_baseline.json"),
        ("encoder_optimized", "experiments/encoder_optimized.json"),
        ("decoder_baseline", "experiments/decoder_baseline.json"),
        ("decoder_optimized", "experiments/decoder_optimized.json"),
        ("seq2seq_baseline", "experiments/seq2seq_baseline.json"),
        ("seq2seq_optimized", "experiments/seq2seq_optimized.json"),
        ("module4_comparison", "experiments/module4_comparison.json"),
    ]:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                report[key] = json.load(f)
    save_json(report, "evaluation/model_evaluations.json")
    return report


if __name__ == "__main__":
    data = evaluate_all()
    print(f"Consolidated {len(data)} evaluation reports into evaluation/model_evaluations.json")
