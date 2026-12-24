"""Reproducible dataset preparation script for Module 2 (70/15/15 split).

Dataset: allenai/sciq (SciQ Science Exam Questions & Support Passages)
Source: Hugging Face Datasets (`allenai/sciq`)
Licence: CC BY-NC 3.0 (Non-commercial academic & research use)
"""
import argparse
import json
import os
import random
import re
from typing import Dict, List

from datasets import load_dataset

CLASSES = [
    "Definition",
    "Explanation",
    "Diagram",
    "Example",
    "Summary",
    "Comparison",
    "Procedure",
]


def classify_query(question: str) -> str:
    q = question.lower()
    if any(w in q for w in ("diagram", "figure", "chart", "labeled", "shown", "picture", "graph")):
        return "Diagram"
    if any(w in q for w in ("compare", "difference", "versus", "vs", "contrast", "different from")):
        return "Comparison"
    if any(w in q for w in ("step", "process", "how do", "how does", "procedure", "method", "sequence")):
        return "Procedure"
    if any(w in q for w in ("example", "instance", "such as", "which of the following is a")):
        return "Example"
    if any(w in q for w in ("summarize", "summary", "main idea", "overall", "briefly")):
        return "Summary"
    if any(w in q for w in ("what is", "define", "called", "term for", "meaning of", "known as")):
        return "Definition"
    return "Explanation"


def simplify_support(support: str, question: str, answer: str) -> str:
    """Create a spoken-friendly simplified target from the support passage and answer."""
    clean_sup = re.sub(r"\s+", " ", support).strip()
    first_sent = clean_sup.split(".")[0].strip()
    if len(first_sent) > 140:
        first_sent = first_sent[:140].rsplit(" ", 1)[0]
    return f"The answer is {answer}. {first_sent}."


def prepare_sciq_dataset(out_dir: str = "data/datasets/module2", max_records: int = 3500, seed: int = 42) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    ds = load_dataset("allenai/sciq", split="train")

    records: List[Dict] = []
    for row in ds:
        q = re.sub(r"\s+", " ", (row.get("question") or "")).strip()
        ans = re.sub(r"\s+", " ", (row.get("correct_answer") or "")).strip()
        sup = re.sub(r"\s+", " ", (row.get("support") or "")).strip()
        if len(q) < 10 or len(ans) < 1 or len(sup) < 25:
            continue
        label = classify_query(q)
        simplified = simplify_support(sup, q, ans)
        records.append(
            {
                "question": q,
                "answer": ans,
                "support": sup[:400],
                "simplified": simplified,
                "label": label,
                "label_id": CLASSES.index(label),
                "lm_text": f"{q} Answer: {ans}. {simplified}",
            }
        )
        if len(records) >= max_records:
            break

    rng = random.Random(seed)
    rng.shuffle(records)

    n = len(records)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)
    train_data = records[:n_train]
    val_data = records[n_train : n_train + n_val]
    test_data = records[n_train + n_val :]

    for name, split in [("train", train_data), ("val", val_data), ("test", test_data)]:
        with open(os.path.join(out_dir, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(split, f, indent=2)

    class_counts = {c: sum(1 for r in records if r["label"] == c) for c in CLASSES}
    stats = {
        "dataset_name": "allenai/sciq",
        "source": "https://huggingface.co/datasets/allenai/sciq",
        "licence": "CC BY-NC 3.0",
        "total_records": n,
        "train_records": len(train_data),
        "val_records": len(val_data),
        "test_records": len(test_data),
        "split_ratio": "70% train / 15% validation / 15% test",
        "classes": CLASSES,
        "class_distribution": class_counts,
    }
    with open(os.path.join(out_dir, "dataset_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/datasets/module2")
    parser.add_argument("--max-records", type=int, default=3500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    stats = prepare_sciq_dataset(args.out_dir, args.max_records, args.seed)
    print(json.dumps(stats, indent=2))
