#!/usr/bin/env python3
"""Incremental Multi-Domain Streaming, Language Detection, Token Counting & Leakage-Free Merger."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Dict, List, Set

ROOT = Path(__file__).resolve().parents[1]

PII_PATTERNS = [
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
    re.compile(r"\b\d{3}[-.\s]?\d{2}[-.\s]?\d{4}\b"),
]
UNSAFE_TERMS = {"kill yourself", "make a bomb", "credit card dump", "ransomware payload"}


def detect_language(text: str) -> str:
    if re.search(r"[\u0900-\u097F]", text):
        return "hi"
    if re.search(r"[\u0C00-\u0C7F]", text):
        return "te"
    return "en"


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.3))


def _norm_key(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text.lower()).strip().encode("utf-8")).hexdigest()


def _stream_hf_pilot(limit_per_ds: int = 100) -> List[Dict]:
    from datasets import load_dataset

    rows: List[Dict] = []
    # 1. GSM8K (train split only)
    try:
        ds_math = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
        for i, ex in enumerate(ds_math):
            if i >= limit_per_ds:
                break
            rows.append(
                {
                    "prompt": ex["question"].strip(),
                    "response": ex["answer"].strip(),
                    "domain": "mathematics",
                    "source": "openai/gsm8k",
                    "license": "MIT",
                }
            )
    except Exception as exc:
        print(f"GSM8K stream skipped: {type(exc).__name__}")

    # 2. AI2 ARC-Easy (train split only)
    try:
        ds_sci = load_dataset("allenai/ai2_arc", "ARC-Easy", split="train", streaming=True)
        for i, ex in enumerate(ds_sci):
            if i >= limit_per_ds:
                break
            choices = ex.get("choices", {})
            labels = choices.get("label", [])
            texts = choices.get("text", [])
            ans_key = ex.get("answerKey", "")
            ans_text = next((t for lbl, t in zip(labels, texts) if lbl == ans_key), "")
            if ans_text:
                opts = "\n".join(f"{lbl}) {t}" for lbl, t in zip(labels, texts))
                rows.append(
                    {
                        "prompt": f"{ex['question'].strip()}\n{opts}",
                        "response": f"The correct answer is {ans_key}) {ans_text}.",
                        "domain": "science",
                        "source": "allenai/ai2_arc",
                        "license": "CC-BY-SA-4.0",
                    }
                )
    except Exception as exc:
        print(f"ARC stream skipped: {type(exc).__name__}")
    return rows


def main(stream_limit: int = 100) -> Dict:
    base_dir = ROOT / "datasets/all_domain"
    existing_rows: List[Dict] = []
    for sp in ("train", "val", "test"):
        p = base_dir / f"{sp}.jsonl"
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        existing_rows.append(json.loads(line))

    eval_keys: Set[str] = set()
    for p in (ROOT / "datasets/evaluation").glob("*.json"):
        for r in json.loads(p.read_text(encoding="utf-8")):
            q = (r.get("query") or r.get("question") or "").strip()
            if q:
                eval_keys.add(_norm_key(q))

    streamed = _stream_hf_pilot(limit_per_ds=stream_limit)
    seen: Set[str] = {_norm_key(r["prompt"]) for r in existing_rows}
    added = 0
    for r in streamed:
        k = _norm_key(r["prompt"])
        if k in seen or k in eval_keys:
            continue
        if any(p.search(r["prompt"] + r["response"]) for p in PII_PATTERNS):
            continue
        if any(t in (r["prompt"] + r["response"]).lower() for t in UNSAFE_TERMS):
            continue
        seen.add(k)
        existing_rows.append(r)
        added += 1

    total_tokens = 0
    lang_counts: Dict[str, int] = {}
    domain_counts: Dict[str, int] = {}
    for r in existing_rows:
        r["language"] = r.get("language") or detect_language(r["prompt"])
        r["est_tokens"] = estimate_tokens(r["prompt"] + " " + r["response"])
        total_tokens += r["est_tokens"]
        lang_counts[r["language"]] = lang_counts.get(r["language"], 0) + 1
        d = r.get("domain", "general")
        domain_counts[d] = domain_counts.get(d, 0) + 1

    n = len(existing_rows)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    splits = {
        "train": existing_rows[:n_train],
        "val": existing_rows[n_train : n_train + n_val],
        "test": existing_rows[n_train + n_val :],
    }
    base_dir.mkdir(parents=True, exist_ok=True)
    for sp, rows in splits.items():
        with (base_dir / f"{sp}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "version": "2.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_records": n,
        "streamed_hf_added": added,
        "total_estimated_tokens": total_tokens,
        "languages": lang_counts,
        "domains": domain_counts,
        "splits": {k: len(v) for k, v in splits.items()},
    }
    (ROOT / "datasets/manifests/all_domain_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Multi-domain dataset v2.0.0: total={n} (+{added} streamed), tokens~={total_tokens}, splits={manifest['splits']}")
    return manifest


if __name__ == "__main__":
    main()
