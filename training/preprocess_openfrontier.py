#!/usr/bin/env python3
"""Preprocess OpenFrontier-10K into leakage-free SFT, classification, and held-out evaluation JSONL files."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()[:220]


def _normalize_preserve_math(text: str) -> str:
    """Clean trailing whitespace and excessive blank lines while preserving LaTeX & math notation."""
    text = text.replace("\r\n", "\n").strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def _strip_private_reasoning(text: str) -> str:
    """Remove any <think>...</think> blocks so deployed SFT targets teach clean explanations."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return _normalize_preserve_math(cleaned)


def preprocess_openfrontier(
    raw_path: Path = ROOT / "datasets/raw/openfrontier_10k.jsonl",
    sft_path: Path = ROOT / "datasets/processed/openfrontier_sft.jsonl",
    cls_path: Path = ROOT / "datasets/processed/openfrontier_classification.jsonl",
    eval_path: Path = ROOT / "datasets/processed/openfrontier_evaluation.jsonl",
    seed: int = 42,
) -> dict:
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")

    for p in (sft_path, cls_path, eval_path):
        p.parent.mkdir(parents=True, exist_ok=True)

    seen_near = set()
    clean_records = []

    with raw_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            prompt = _normalize_preserve_math(rec.get("prompt") or "")
            solution = _strip_private_reasoning(rec.get("solution") or "")
            msgs = rec.get("messages")

            if not prompt or len(solution) < 15:
                continue
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            roles = [m.get("role") for m in msgs if isinstance(m, dict)]
            if "user" not in roles or "assistant" not in roles:
                continue

            near_hash = hashlib.sha256(_norm_key(prompt).encode("utf-8")).hexdigest()
            if near_hash in seen_near:
                continue
            seen_near.add(near_hash)

            clean_records.append(
                {
                    "id": rec.get("id", ""),
                    "prompt": prompt,
                    "solution": solution,
                    "domain": str(rec.get("domain") or "general"),
                    "difficulty": str(rec.get("difficulty") or "unknown"),
                    "source": str(rec.get("source") or "unknown"),
                    "verified": bool(rec.get("verified", False)),
                    "output_tokens": int(rec.get("output_tokens") or 0),
                }
            )

    # Deterministic 80 / 10 / 10 split on deduplicated records (no near-duplicates across splits)
    rng = random.Random(seed)
    rng.shuffle(clean_records)
    n = len(clean_records)
    train_end = int(0.8 * n)
    val_end = int(0.9 * n)

    split_counts = {"train": 0, "val": 0, "test": 0}
    with (
        sft_path.open("w", encoding="utf-8") as fsft,
        cls_path.open("w", encoding="utf-8") as fcls,
        eval_path.open("w", encoding="utf-8") as feval,
    ):
        for idx, item in enumerate(clean_records):
            split = "train" if idx < train_end else ("val" if idx < val_end else "test")
            split_counts[split] += 1

            cls_row = {
                "id": item["id"],
                "split": split,
                "prompt": item["prompt"],
                "domain": item["domain"],
                "difficulty": item["difficulty"],
                "source": item["source"],
            }
            fcls.write(json.dumps(cls_row, ensure_ascii=False) + "\n")

            if split in ("train", "val"):
                sft_row = {
                    "id": item["id"],
                    "split": split,
                    "messages": [
                        {"role": "user", "content": item["prompt"]},
                        {"role": "assistant", "content": item["solution"]},
                    ],
                    "domain": item["domain"],
                    "difficulty": item["difficulty"],
                    "source": item["source"],
                    "verified": item["verified"],
                }
                fsft.write(json.dumps(sft_row, ensure_ascii=False) + "\n")
            else:
                eval_row = {
                    "id": item["id"],
                    "prompt": item["prompt"],
                    "reference_solution": item["solution"],
                    "domain": item["domain"],
                    "difficulty": item["difficulty"],
                    "source": item["source"],
                    "verified": item["verified"],
                }
                feval.write(json.dumps(eval_row, ensure_ascii=False) + "\n")

    summary = {
        "total_clean": n,
        "splits": split_counts,
        "sft_path": str(sft_path),
        "classification_path": str(cls_path),
        "evaluation_path": str(eval_path),
    }
    print(f"Preprocessed {n} clean records -> train={split_counts['train']}, val={split_counts['val']}, test(eval)={split_counts['test']}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess OpenFrontier-10K dataset.")
    parser.add_argument("--raw", default=str(ROOT / "datasets/raw/openfrontier_10k.jsonl"))
    args = parser.parse_args()
    preprocess_openfrontier(raw_path=Path(args.raw))
