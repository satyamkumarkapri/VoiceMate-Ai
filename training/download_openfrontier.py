#!/usr/bin/env python3
"""Download the complete aimar00/OpenFrontier-10K dataset from Hugging Face."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def download_openfrontier(
    output_path: Path = ROOT / "datasets/raw/openfrontier_10k.jsonl",
    manifest_path: Path = ROOT / "datasets/manifests/openfrontier_manifest.json",
) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    print("Downloading complete aimar00/OpenFrontier-10K (config=default, split=train)...")
    ds = load_dataset("aimar00/OpenFrontier-10K", "default", split="train")
    total_rows = len(ds)
    if total_rows <= 100:
        raise RuntimeError(f"Expected ~10.1K rows, got only {total_rows}. Aborting.")

    columns = list(ds.column_names)
    with output_path.open("w", encoding="utf-8") as f:
        for row in ds:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    size_mb = round(output_path.stat().st_size / (1024 * 1024), 2)
    manifest = {
        "dataset": "aimar00/OpenFrontier-10K",
        "config": "default",
        "split": "train",
        "license": "MIT",
        "source_url": "https://huggingface.co/datasets/aimar00/OpenFrontier-10K",
        "total_rows": total_rows,
        "columns": columns,
        "raw_file": str(output_path.relative_to(ROOT)),
        "raw_size_mb": size_mb,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {total_rows} rows ({size_mb} MB) to {output_path}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download complete OpenFrontier-10K dataset.")
    parser.add_argument("--output", default=str(ROOT / "datasets/raw/openfrontier_10k.jsonl"))
    parser.add_argument("--manifest", default=str(ROOT / "datasets/manifests/openfrontier_manifest.json"))
    args = parser.parse_args()
    download_openfrontier(Path(args.output), Path(args.manifest))
