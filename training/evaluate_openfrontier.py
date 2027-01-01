#!/usr/bin/env python3
"""Evaluate Base Qwen2.5-0.5B vs OpenFrontier LoRA Fine-Tuned model on held-out test examples."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
from typing import Dict, List

from peft import PeftModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.stability import get_device, get_memory_mb, set_seed


def _tokenize_f1(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def compute_f1(pred: str, ref: str) -> float:
    p_toks = _tokenize_f1(pred)
    r_toks = _tokenize_f1(ref)
    if not p_toks or not r_toks:
        return 0.0
    common = sum((Counter(p_toks) & Counter(r_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(r_toks)
    return round(2 * prec * rec / (prec + rec), 4)


def _load_eval_examples(eval_path: Path, limit: int) -> List[Dict]:
    items = []
    with eval_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if len(rec.get("prompt", "")) <= 1600:
                items.append(rec)
            if len(items) >= limit:
                break
    return items


@torch.no_grad()
def _eval_single_model(model, tokenizer, examples: List[Dict], device: torch.device, max_new_tokens: int = 128) -> Dict:
    model.eval()
    f1_scores = []
    latencies = []
    non_empty = 0
    sample_outputs = []

    for ex in examples:
        msgs = [{"role": "user", "content": ex["prompt"]}]
        prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=384).to(device)
        t0 = time.time()
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        lat = time.time() - t0
        latencies.append(lat)
        pred = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        if len(pred) > 10:
            non_empty += 1
        f1 = compute_f1(pred, ex["reference_solution"])
        f1_scores.append(f1)
        if len(sample_outputs) < 3:
            sample_outputs.append(
                {
                    "id": ex["id"],
                    "domain": ex["domain"],
                    "prompt_preview": ex["prompt"][:160],
                    "prediction_preview": pred[:240],
                    "token_f1": f1,
                    "latency_s": round(lat, 2),
                }
            )

    return {
        "examples_evaluated": len(examples),
        "avg_token_f1": round(sum(f1_scores) / max(1, len(f1_scores)), 4),
        "non_empty_rate": round(non_empty / max(1, len(examples)), 4),
        "avg_latency_seconds": round(sum(latencies) / max(1, len(latencies)), 2),
        "peak_ram_mb": get_memory_mb(),
        "samples": sample_outputs,
    }


def evaluate_models(
    base_dir: Path = ROOT / "data/models/qwen2.5-0.5b-instruct",
    adapter_dir: Path = ROOT / "checkpoints/openfrontier/best_adapter",
    eval_path: Path = ROOT / "datasets/processed/openfrontier_evaluation.jsonl",
    limit: int = 12,
) -> Dict:
    set_seed(42)
    device = get_device(prefer_mps=True)
    examples = _load_eval_examples(eval_path, limit=limit)
    tokenizer = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Evaluating Base model on {len(examples)} held-out examples...")
    base_model = AutoModelForCausalLM.from_pretrained(str(base_dir), local_files_only=True).to(device)
    base_metrics = _eval_single_model(base_model, tokenizer, examples, device)

    ft_metrics = None
    if adapter_dir.exists():
        print(f"Evaluating OpenFrontier LoRA model ({adapter_dir}) on {len(examples)} held-out examples...")
        ft_model = PeftModel.from_pretrained(base_model, str(adapter_dir)).to(device)
        ft_metrics = _eval_single_model(ft_model, tokenizer, examples, device)

    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "held_out_count": len(examples),
        "base_model": base_metrics,
        "finetuned_model": ft_metrics,
        "checkpoint_dir": str(adapter_dir),
    }
    out_json = ROOT / "checkpoints/openfrontier/eval_comparison.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# OpenFrontier-10K Evaluation Report (Base vs Fine-Tuned)",
        "",
        f"- **Held-Out Test Examples**: `{len(examples)}`",
        f"- **Adapter Checkpoint**: `{adapter_dir}`",
        "",
        "## Comparison",
        "| Metric | Base Qwen2.5-0.5B | OpenFrontier LoRA |",
        "| --- | --- | --- |",
        f"| Avg Token F1 | {base_metrics['avg_token_f1']} | {ft_metrics['avg_token_f1'] if ft_metrics else 'N/A'} |",
        f"| Non-Empty Rate | {base_metrics['non_empty_rate']} | {ft_metrics['non_empty_rate'] if ft_metrics else 'N/A'} |",
        f"| Avg Latency (s) | {base_metrics['avg_latency_seconds']} | {ft_metrics['avg_latency_seconds'] if ft_metrics else 'N/A'} |",
        f"| Peak RAM (MB) | {base_metrics['peak_ram_mb']} | {ft_metrics['peak_ram_mb'] if ft_metrics else 'N/A'} |",
    ]
    (ROOT / "reports/openfrontier_evaluation_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Evaluation complete. Saved to {out_json}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Base vs OpenFrontier LoRA model.")
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()
    evaluate_models(limit=args.limit)
