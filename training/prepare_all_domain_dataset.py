#!/usr/bin/env python3
"""All-Domain Dataset Curation, Deduplication, PII/Safety Filtering & Leakage-Free Split Pipeline."""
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
    re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
]

UNSAFE_TERMS = {"kill yourself", "make a bomb", "credit card dump", "ransomware payload"}


def _norm_key(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text.lower()).strip().encode("utf-8")).hexdigest()


def _has_pii_or_unsafe(text: str) -> bool:
    low = text.lower()
    if any(t in low for t in UNSAFE_TERMS):
        return True
    return any(p.search(text) for p in PII_PATTERNS)


def _load_eval_prompts() -> Set[str]:
    held_out: Set[str] = set()
    eval_dir = ROOT / "datasets/evaluation"
    if eval_dir.exists():
        for p in eval_dir.glob("*.json"):
            try:
                for row in json.loads(p.read_text(encoding="utf-8")):
                    q = (row.get("query") or row.get("question") or "").strip()
                    if q:
                        held_out.add(_norm_key(q))
            except Exception:
                pass
    return held_out


def curate() -> Dict:
    held_out_keys = _load_eval_prompts()
    seen_keys: Set[str] = set()
    curated: List[Dict] = []
    stats = {"raw_scanned": 0, "duplicates_removed": 0, "pii_or_unsafe_filtered": 0, "eval_leakage_prevented": 0, "too_short_filtered": 0}

    # 1. OpenFrontier-10K processed SFT (MIT License)
    of_path = ROOT / "datasets/processed/openfrontier_sft.jsonl"
    if of_path.exists():
        with of_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                stats["raw_scanned"] += 1
                row = json.loads(line)
                msgs = row.get("messages") or []
                prompt = row.get("prompt") or (msgs[0]["content"] if msgs else "")
                resp = row.get("response") or (msgs[1]["content"] if len(msgs) > 1 else "")
                if len(prompt.strip()) < 8 or len(resp.strip()) < 16:
                    stats["too_short_filtered"] += 1
                    continue
                k = _norm_key(prompt)
                if k in held_out_keys:
                    stats["eval_leakage_prevented"] += 1
                    continue
                if k in seen_keys:
                    stats["duplicates_removed"] += 1
                    continue
                if _has_pii_or_unsafe(f"{prompt}\n{resp}"):
                    stats["pii_or_unsafe_filtered"] += 1
                    continue
                seen_keys.add(k)
                curated.append(
                    {
                        "prompt": prompt.strip(),
                        "response": resp.strip(),
                        "domain": row.get("domain", "general"),
                        "source": "aimar00/OpenFrontier-10K",
                        "license": "MIT",
                    }
                )

    # 2. Local educational RAG corpus (project-authored, MIT)
    rag_dir = ROOT / "datasets/rag_corpus"
    if rag_dir.exists():
        for p in sorted(rag_dir.glob("*.txt")):
            txt = p.read_text(encoding="utf-8").strip()
            for para in [x.strip() for x in txt.split("\n\n") if len(x.strip()) > 40]:
                stats["raw_scanned"] += 1
                prompt = f"Explain the following concept from {p.stem.replace('_', ' ')}."
                k = _norm_key(para)
                if k in seen_keys or k in held_out_keys:
                    stats["duplicates_removed"] += 1
                    continue
                seen_keys.add(k)
                curated.append(
                    {
                        "prompt": prompt,
                        "response": para,
                        "domain": p.stem.replace("_notes", ""),
                        "source": f"datasets/rag_corpus/{p.name}",
                        "license": "MIT",
                    }
                )

    n = len(curated)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    splits = {
        "train": curated[:n_train],
        "val": curated[n_train : n_train + n_val],
        "test": curated[n_train + n_val :],
    }

    out_dir = ROOT / "datasets/all_domain"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in splits.items():
        with (out_dir / f"{split_name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_curated": n,
        "splits": {k: len(v) for k, v in splits.items()},
        "filtering_stats": stats,
        "sources": [
            {"name": "aimar00/OpenFrontier-10K", "license": "MIT"},
            {"name": "datasets/rag_corpus", "license": "MIT"},
        ],
    }
    man_path = ROOT / "datasets/manifests/all_domain_manifest.json"
    man_path.parent.mkdir(parents=True, exist_ok=True)
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Curated {n} records -> train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")
    return manifest


if __name__ == "__main__":
    curate()
