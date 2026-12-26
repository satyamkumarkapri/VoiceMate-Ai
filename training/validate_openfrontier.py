#!/usr/bin/env python3
"""Audit and validate the complete OpenFrontier-10K raw dataset without modifying raw data."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXPECTED_FIELDS = [
    "id",
    "messages",
    "prompt",
    "reasoning",
    "solution",
    "domain",
    "source",
    "model",
    "difficulty",
    "output_tokens",
    "verified",
]


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()[:220]


def validate_dataset(
    raw_path: Path = ROOT / "datasets/raw/openfrontier_10k.jsonl",
    audit_json_path: Path = ROOT / "reports/openfrontier_dataset_audit.json",
    audit_md_path: Path = ROOT / "reports/openfrontier_dataset_audit.md",
    removed_path: Path = ROOT / "datasets/manifests/openfrontier_removed.jsonl",
) -> dict:
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")

    audit_json_path.parent.mkdir(parents=True, exist_ok=True)
    removed_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    missing_counts = Counter({f: 0 for f in EXPECTED_FIELDS})
    domain_counts = Counter()
    difficulty_counts = Counter()
    source_counts = Counter()
    model_counts = Counter()
    verified_counts = Counter()

    prompt_lens = []
    solution_lens = []
    token_counts = []

    seen_exact = set()
    seen_near = set()
    exact_dups = 0
    near_dups = 0
    malformed_msgs = 0
    empty_prompt = 0
    empty_solution = 0
    truncated_or_short = 0
    json_errors = 0
    valid_records = 0

    with raw_path.open("r", encoding="utf-8") as fin, removed_path.open("w", encoding="utf-8") as frem:
        for line_no, line in enumerate(fin, start=1):
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                json_errors += 1
                frem.write(json.dumps({"line": line_no, "reason": "json_decode_error"}) + "\n")
                continue

            for f in EXPECTED_FIELDS:
                val = rec.get(f)
                if val is None or val == "" or val == []:
                    missing_counts[f] += 1

            prompt = (rec.get("prompt") or "").strip()
            solution = (rec.get("solution") or "").strip()
            msgs = rec.get("messages")

            domain_counts[str(rec.get("domain") or "unknown")] += 1
            difficulty_counts[str(rec.get("difficulty") or "unknown")] += 1
            source_counts[str(rec.get("source") or "unknown")] += 1
            model_counts[str(rec.get("model") or "unknown")] += 1
            verified_counts[str(rec.get("verified"))] += 1

            prompt_lens.append(len(prompt))
            solution_lens.append(len(solution))
            if isinstance(rec.get("output_tokens"), (int, float)):
                token_counts.append(int(rec["output_tokens"]))

            reasons = []
            if not prompt:
                empty_prompt += 1
                reasons.append("empty_prompt")
            if not solution:
                empty_solution += 1
                reasons.append("empty_solution")
            elif len(solution) < 15:
                truncated_or_short += 1
                reasons.append("truncated_or_too_short_solution")

            if not isinstance(msgs, list) or len(msgs) < 2:
                malformed_msgs += 1
                reasons.append("malformed_messages")
            else:
                roles = [m.get("role") for m in msgs if isinstance(m, dict)]
                if "user" not in roles or "assistant" not in roles:
                    malformed_msgs += 1
                    reasons.append("missing_user_or_assistant_role")

            exact_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            near_hash = hashlib.sha256(_norm_key(prompt).encode("utf-8")).hexdigest()
            if prompt:
                if exact_hash in seen_exact:
                    exact_dups += 1
                    reasons.append("exact_duplicate_prompt")
                elif near_hash in seen_near:
                    near_dups += 1
                    reasons.append("near_duplicate_prompt")
                seen_exact.add(exact_hash)
                seen_near.add(near_hash)

            if reasons:
                frem.write(
                    json.dumps(
                        {
                            "id": rec.get("id", f"line_{line_no}"),
                            "reasons": reasons,
                            "verified": rec.get("verified"),
                        }
                    )
                    + "\n"
                )
            else:
                valid_records += 1

    audit = {
        "dataset": "aimar00/OpenFrontier-10K",
        "audited_at": datetime.now(timezone.utc).isoformat(),
        "total_records": total,
        "valid_records": valid_records,
        "removed_records": total - valid_records,
        "quality_issues": {
            "json_errors": json_errors,
            "empty_prompt": empty_prompt,
            "empty_solution": empty_solution,
            "truncated_or_short_solution": truncated_or_short,
            "malformed_messages": malformed_msgs,
            "exact_duplicate_prompts": exact_dups,
            "near_duplicate_prompts": near_dups,
        },
        "missing_values": dict(missing_counts),
        "domains": dict(domain_counts.most_common()),
        "difficulty_distribution": dict(difficulty_counts.most_common()),
        "top_sources": dict(source_counts.most_common(15)),
        "models": dict(model_counts.most_common()),
        "verified_distribution": dict(verified_counts),
        "length_stats": {
            "avg_prompt_chars": round(statistics.mean(prompt_lens), 2) if prompt_lens else 0,
            "avg_solution_chars": round(statistics.mean(solution_lens), 2) if solution_lens else 0,
            "output_tokens_min": min(token_counts) if token_counts else 0,
            "output_tokens_max": max(token_counts) if token_counts else 0,
            "output_tokens_mean": round(statistics.mean(token_counts), 2) if token_counts else 0,
            "output_tokens_median": statistics.median(token_counts) if token_counts else 0,
        },
    }

    audit_json_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    md_lines = [
        "# OpenFrontier-10K Dataset Audit Report",
        "",
        f"- **Dataset**: `aimar00/OpenFrontier-10K` (MIT License)",
        f"- **Audited At**: `{audit['audited_at']}`",
        f"- **Total Raw Records**: `{total}`",
        f"- **Valid Clean Records**: `{valid_records}`",
        f"- **Removed/Flagged Records**: `{total - valid_records}` (logged to `datasets/manifests/openfrontier_removed.jsonl`)",
        "",
        "## Quality & Integrity Checks",
        f"- Empty prompts: `{empty_prompt}`",
        f"- Empty solutions: `{empty_solution}`",
        f"- Truncated/short solutions (<15 chars): `{truncated_or_short}`",
        f"- Malformed `messages`: `{malformed_msgs}`",
        f"- Exact duplicate prompts: `{exact_dups}`",
        f"- Near-duplicate prompts: `{near_dups}`",
        "",
        "## Length & Token Distribution",
        f"- Average prompt length: `{audit['length_stats']['avg_prompt_chars']}` chars",
        f"- Average solution length: `{audit['length_stats']['avg_solution_chars']}` chars",
        f"- `output_tokens` min / median / mean / max: `{audit['length_stats']['output_tokens_min']}` / `{audit['length_stats']['output_tokens_median']}` / `{audit['length_stats']['output_tokens_mean']}` / `{audit['length_stats']['output_tokens_max']}`",
        "",
        "## Verified Distribution (Metadata Only)",
        *[f"- `{k}`: `{v}`" for k, v in audit["verified_distribution"].items()],
        "",
        "## Domain Distribution",
        *[f"- `{k}`: `{v}`" for k, v in audit["domains"].items()],
        "",
        "## Difficulty Distribution",
        *[f"- `{k}`: `{v}`" for k, v in audit["difficulty_distribution"].items()],
        "",
        "## Top Sources",
        *[f"- `{k}`: `{v}`" for k, v in audit["top_sources"].items()],
    ]
    audit_md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Audit complete: {valid_records}/{total} valid records. Report saved to {audit_md_path}")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate OpenFrontier-10K dataset.")
    parser.add_argument("--raw", default=str(ROOT / "datasets/raw/openfrontier_10k.jsonl"))
    args = parser.parse_args()
    validate_dataset(raw_path=Path(args.raw))
