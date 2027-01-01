#!/usr/bin/env python3
"""MacBook Air M3 Safe Multi-Domain LoRA Pilot Training + Held-Out Comparison."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Dict, List

import psutil
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.shared.config import get_settings  # noqa: E402


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def _load_jsonl(path: Path, limit: int) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


def _token_f1(pred: str, ref: str) -> float:
    p_toks = set(re.findall(r"[a-z0-9]+", pred.lower()))
    r_toks = set(re.findall(r"[a-z0-9]+", ref.lower()))
    if not p_toks or not r_toks:
        return 0.0
    inter = len(p_toks & r_toks)
    if inter == 0:
        return 0.0
    prec = inter / len(p_toks)
    rec = inter / len(r_toks)
    return 2 * prec * rec / (prec + rec)


def main() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="training/configs/multi_domain_mac_m3.yaml")
    parser.add_argument("--resume", default="auto")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    _set_seed(cfg["seed"])

    vm = psutil.virtual_memory()
    if vm.percent > cfg["hardware"]["max_ram_percent"]:
        raise RuntimeError(f"RAM usage {vm.percent}% exceeds safe threshold")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    settings = get_settings()
    base_dir = settings.OFFLINE_MODEL_LOCAL_DIR
    if not Path(base_dir).exists():
        raise FileNotFoundError(f"Base local model missing at {base_dir}")

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train_rows = _load_jsonl(ROOT / cfg["train_path"], cfg["training"]["pilot_train_samples"])
    val_rows = _load_jsonl(ROOT / cfg["val_path"], cfg["training"]["pilot_val_samples"])
    test_rows = _load_jsonl(ROOT / cfg["test_path"], cfg["training"].get("pilot_test_samples", 6))

    def _encode(row: Dict) -> Dict:
        txt = f"### Question:\n{row['prompt'][:240]}\n\n### Answer:\n{row['response'][:320]}"
        enc = tok(txt, truncation=True, max_length=cfg["training"]["max_seq_len"], return_tensors="pt")
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}

    train_encs = [_encode(r) for r in train_rows]
    val_encs = [_encode(r) for r in val_rows]

    base_model = AutoModelForCausalLM.from_pretrained(base_dir, local_files_only=True)
    base_model.eval()

    def _eval_loss(mdl, encs) -> float:
        mdl.eval()
        tot = 0.0
        with torch.no_grad():
            for e in encs:
                out = mdl(input_ids=e["input_ids"], attention_mask=e["attention_mask"], labels=e["input_ids"])
                tot += float(out.loss.item())
        return round(tot / max(1, len(encs)), 4)

    def _eval_test_f1(mdl) -> Dict:
        mdl.eval()
        f1s, lats = [], []
        for r in test_rows:
            p_txt = f"### Question:\n{r['prompt'][:200]}\n\n### Answer:\n"
            inp = tok(p_txt, return_tensors="pt", truncation=True, max_length=128)
            t0 = time.perf_counter()
            with torch.no_grad():
                out = mdl.generate(**inp, max_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id)
            lats.append(time.perf_counter() - t0)
            gen = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)
            f1s.append(_token_f1(gen, r["response"]))
        return {
            "avg_token_f1": round(sum(f1s) / max(1, len(f1s)), 4),
            "avg_latency_s": round(sum(lats) / max(1, len(lats)), 3),
        }

    import math
    init_val_loss = _eval_loss(base_model, val_encs)
    init_ppl = round(math.exp(min(init_val_loss, 10.0)), 2)

    lora_cfg = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"]["dropout"],
        target_modules=cfg["lora"]["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in peft_model.parameters())

    opt = torch.optim.AdamW(peft_model.parameters(), lr=cfg["training"]["learning_rate"], weight_decay=cfg["training"]["weight_decay"])
    grad_accum = cfg["training"]["gradient_accumulation_steps"]

    t_start = time.perf_counter()
    peft_model.train()
    running_loss = 0.0
    opt.zero_grad()
    for step, e in enumerate(train_encs, 1):
        out = peft_model(input_ids=e["input_ids"], attention_mask=e["attention_mask"], labels=e["input_ids"])
        loss = out.loss / grad_accum
        loss.backward()
        running_loss += float(out.loss.item())
        if step % grad_accum == 0 or step == len(train_encs):
            torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
    duration_s = round(time.perf_counter() - t_start, 2)
    final_train_loss = round(running_loss / max(1, len(train_encs)), 4)
    final_val_loss = _eval_loss(peft_model, val_encs)
    final_ppl = round(math.exp(min(final_val_loss, 10.0)), 2)

    out_dir = ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(out_dir / "best_adapter")
    torch.save(
        {
            "epoch": 1,
            "step": len(train_encs),
            "seed": cfg["seed"],
            "optimizer_state_dict": opt.state_dict(),
            "final_train_loss": final_train_loss,
            "final_val_loss": final_val_loss,
        },
        out_dir / "trainer_state.pt",
    )

    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "base_model": base_dir,
        "train_samples": len(train_encs),
        "val_samples": len(val_encs),
        "test_samples": len(test_rows),
        "trainable_params": trainable,
        "total_params": total_params,
        "duration_s": duration_s,
        "initial_val_loss": init_val_loss,
        "initial_perplexity": init_ppl,
        "final_train_loss": final_train_loss,
        "final_val_loss": final_val_loss,
        "final_perplexity": final_ppl,
        "adapter_path": str(out_dir / "best_adapter"),
        "promoted_to_default": False,
    }
    (out_dir / "pilot_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Pilot done in {duration_s}s: val_loss {init_val_loss} -> {final_val_loss}, ppl {init_ppl} -> {final_ppl}")
    return metrics


if __name__ == "__main__":
    main()
