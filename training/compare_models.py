#!/usr/bin/env python3
"""Compare OpenFrontier training experiments and Base vs Fine-Tuned evaluation metrics."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    ckpt_dir = ROOT / "checkpoints/openfrontier"
    for name in ("metrics_pilot.json", "metrics_full.json", "eval_comparison.json"):
        p = ckpt_dir / name
        if p.exists():
            print(f"=== {name} ===")
            print(p.read_text(encoding="utf-8"))
        else:
            print(f"=== {name} (not yet generated) ===")


if __name__ == "__main__":
    main()
