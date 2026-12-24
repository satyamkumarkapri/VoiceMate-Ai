"""Upgraded Module 4 LoRA Fine-Tuning & Comprehensive Base vs Fine-Tuned Evaluation."""
import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np
from peft import LoraConfig, TaskType, get_peft_model
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from services.shared.config import get_settings
from training.stability import get_memory_mb, save_json, set_seed


def _flesch_reading_ease(text: str) -> float:
    words = text.split()
    sentences = max(1, text.count(".") + text.count("!") + text.count("?"))
    if not words:
        return 0.0
    syllables = sum(max(1, sum(1 for c in w.lower() if c in "aeiouy")) for w in words)
    return round(206.835 - 1.015 * (len(words) / sentences) - 84.6 * (syllables / len(words)), 2)


class SimplificationPairDataset(Dataset):
    def __init__(self, pairs: List[Dict], tokenizer, max_len: int = 128):
        self.items = []
        for p in pairs:
            prompt = f"Simplify for a visually impaired student to listen to:\n{p['support']}\nSimple spoken explanation: "
            full = prompt + p["simplified"] + tokenizer.eos_token
            enc = tokenizer(full, truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
            ids = enc["input_ids"].squeeze(0)
            mask = enc["attention_mask"].squeeze(0)
            labels = ids.clone()
            labels[mask == 0] = -100
            self.items.append({"input_ids": ids, "attention_mask": mask, "labels": labels})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def _generate_one(model, tokenizer, text: str, max_new_tokens: int = 24) -> tuple[str, float]:
    prompt = f"Simplify for a visually impaired student to listen to:\n{text}\nSimple spoken explanation: "
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(model.device)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    lat_ms = (time.time() - t0) * 1000.0
    decoded = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    return decoded or "No output generated.", lat_ms


def run_advanced_finetuning(epochs: int = 2, batch_size: int = 4, lr: float = 2e-4, train_limit: int = 40) -> Dict:
    set_seed(42)
    settings = get_settings()
    local_dir = settings.OFFLINE_MODEL_LOCAL_DIR
    adapter_dir = "checkpoints/offline_lora_best"
    os.makedirs(adapter_dir, exist_ok=True)

    with open("datasets/train.json", "r", encoding="utf-8") as f:
        train_rows = json.load(f)[:train_limit]
    with open("datasets/test.json", "r", encoding="utf-8") as f:
        heldout_rows = json.load(f)[:20]

    tokenizer = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(local_dir, local_files_only=True, dtype=torch.float32)

    base_outputs, base_lats = [], []
    for ex in heldout_rows:
        out, lat = _generate_one(base_model, tokenizer, ex["support"])
        base_outputs.append(out)
        base_lats.append(lat)

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    ds = SimplificationPairDataset(train_rows, tokenizer)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(peft_model.parameters(), lr=lr)

    curve = []
    peft_model.train()
    for epoch in range(1, epochs + 1):
        tot = 0.0
        for batch in loader:
            optimizer.zero_grad()
            out = peft_model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"])
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
            optimizer.step()
            tot += out.loss.item()
        curve.append({"epoch": epoch, "train_loss": round(tot / max(1, len(loader)), 4)})

    peft_model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    peft_model.eval()
    ft_outputs, ft_lats = [], []
    for ex in heldout_rows:
        out, lat = _generate_one(peft_model, tokenizer, ex["support"])
        ft_outputs.append(out)
        ft_lats.append(lat)

    # Compute readability, accuracy (ROUGE-1 vs reference), and semantic meaning preservation
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    refs = [r["simplified"] for r in heldout_rows]
    ref_emb = emb.encode(refs, normalize_embeddings=True)
    base_emb = emb.encode(base_outputs, normalize_embeddings=True)
    ft_emb = emb.encode(ft_outputs, normalize_embeddings=True)

    def _rouge1(preds, references):
        scores = []
        for p, r in zip(preds, references):
            ps, rs = set(p.lower().split()), set(r.lower().split())
            scores.append((2 * len(ps & rs)) / max(1, len(ps) + len(rs)))
        return round(sum(scores) / max(1, len(scores)), 4)

    summary = {
        "model": settings.OFFLINE_MODEL_ID,
        "adapter_dir": adapter_dir,
        "heldout_count": len(heldout_rows),
        "peak_memory_mb": get_memory_mb(),
        "training_curve": curve,
        "base_model": {
            "rouge1_accuracy": _rouge1(base_outputs, refs),
            "meaning_preservation": round(float(np.mean(np.sum(base_emb * ref_emb, axis=1))), 4),
            "avg_flesch_readability": round(sum(_flesch_reading_ease(o) for o in base_outputs) / len(base_outputs), 2),
            "avg_latency_ms": round(sum(base_lats) / len(base_lats), 2),
        },
        "finetuned_model": {
            "rouge1_accuracy": _rouge1(ft_outputs, refs),
            "meaning_preservation": round(float(np.mean(np.sum(ft_emb * ref_emb, axis=1))), 4),
            "avg_flesch_readability": round(sum(_flesch_reading_ease(o) for o in ft_outputs) / len(ft_outputs), 2),
            "avg_latency_ms": round(sum(ft_lats) / len(ft_lats), 2),
        },
        "examples": [
            {
                "id": i + 1,
                "original_text": r["support"],
                "reference_simple": r["simplified"],
                "base_output": b,
                "finetuned_output": f_out,
            }
            for i, (r, b, f_out) in enumerate(zip(heldout_rows, base_outputs, ft_outputs))
        ],
    }
    save_json(summary, "experiments/module4_comparison.json")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    res = run_advanced_finetuning(epochs=args.epochs)
    print(json.dumps({k: v for k, v in res.items() if k != "examples"}, indent=2))
