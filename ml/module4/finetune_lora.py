"""LoRA Fine-Tuning & 20-Example Held-Out Evaluation for Module 4."""
import argparse
import json
import os
from typing import List, Dict

from peft import LoraConfig, PeftModel, TaskType, get_peft_model
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from services.shared.config import get_settings


def build_simplification_dataset(
    sciq_train_path: str = "data/datasets/module2/train.json",
    sciq_test_path: str = "data/datasets/module2/test.json",
    out_dir: str = "data/datasets/module4",
    train_limit: int = 120,
    heldout_limit: int = 20,
) -> tuple[List[Dict], List[Dict]]:
    os.makedirs(out_dir, exist_ok=True)
    with open(sciq_train_path, "r", encoding="utf-8") as f:
        train_raw = json.load(f)[:train_limit]
    with open(sciq_test_path, "r", encoding="utf-8") as f:
        test_raw = json.load(f)[:heldout_limit]

    train_pairs = [{"complex": r["support"], "simple": r["simplified"]} for r in train_raw]
    heldout_pairs = [{"id": i + 1, "complex": r["support"], "simple": r["simplified"]} for i, r in enumerate(test_raw)]

    with open(os.path.join(out_dir, "train_pairs.json"), "w", encoding="utf-8") as f:
        json.dump(train_pairs, f, indent=2)
    with open(os.path.join(out_dir, "heldout_20.json"), "w", encoding="utf-8") as f:
        json.dump(heldout_pairs, f, indent=2)
    return train_pairs, heldout_pairs


class SimplificationDataset(Dataset):
    def __init__(self, pairs: List[Dict], tokenizer, max_len: int = 192):
        self.samples = []
        for p in pairs:
            prompt = f"Simplify for a visually impaired student to listen to:\n{p['complex']}\nSimple spoken explanation: "
            full = prompt + p["simple"] + tokenizer.eos_token
            enc = tokenizer(full, truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
            input_ids = enc["input_ids"].squeeze(0)
            attention_mask = enc["attention_mask"].squeeze(0)
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100
            self.samples.append({"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def generate_offline(model, tokenizer, text: str, max_new_tokens: int = 36) -> str:
    prompt = f"Simplify for a visually impaired student to listen to:\n{text}\nSimple spoken explanation: "
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    decoded = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    return decoded or "No output generated."


def run_finetuning(epochs: int = 2, batch_size: int = 4, lr: float = 2e-4):
    settings = get_settings()
    local_dir = settings.OFFLINE_MODEL_LOCAL_DIR
    adapter_dir = settings.OFFLINE_ADAPTER_DIR
    os.makedirs(adapter_dir, exist_ok=True)
    os.makedirs("data/results", exist_ok=True)

    train_pairs, heldout_pairs = build_simplification_dataset(train_limit=40, heldout_limit=20)

    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(local_dir, local_files_only=True, dtype=torch.float32).to(device)

    print("Generating base model outputs on 20 held-out examples...", flush=True)
    base_outputs = []
    for i, ex in enumerate(heldout_pairs):
        base_outputs.append(generate_offline(base_model, tokenizer, ex["complex"], max_new_tokens=24))
        if (i + 1) % 5 == 0:
            print(f"  Base eval {i + 1}/20", flush=True)

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
    )
    peft_model = get_peft_model(base_model, lora_cfg).to(device)
    ds = SimplificationDataset(train_pairs, tokenizer, max_len=128)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(peft_model.parameters(), lr=lr)

    curve = []
    peft_model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for batch in loader:
            optimizer.zero_grad()
            out = peft_model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            out.loss.backward()
            optimizer.step()
            total_loss += out.loss.item()
        avg_loss = total_loss / max(1, len(loader))
        curve.append({"epoch": epoch, "train_loss": round(avg_loss, 4)})
        print(f"[Module 4 LoRA] Epoch {epoch}/{epochs} | train_loss={avg_loss:.4f}", flush=True)

    peft_model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    print("Generating fine-tuned model outputs on 20 held-out examples...", flush=True)
    peft_model.eval()
    ft_outputs = []
    for i, ex in enumerate(heldout_pairs):
        ft_outputs.append(generate_offline(peft_model, tokenizer, ex["complex"], max_new_tokens=24))
        if (i + 1) % 5 == 0:
            print(f"  Fine-tuned eval {i + 1}/20", flush=True)

    comparisons = []
    for ex, base_out, ft_out in zip(heldout_pairs, base_outputs, ft_outputs):
        comparisons.append(
            {
                "id": ex["id"],
                "original_text": ex["complex"],
                "reference_simple": ex["simple"],
                "base_output": base_out,
                "finetuned_output": ft_out,
            }
        )

    with open("data/results/module4_heldout_comparisons.json", "w", encoding="utf-8") as f:
        json.dump(comparisons, f, indent=2)

    metrics = {
        "base_model": settings.OFFLINE_MODEL_ID,
        "licence": "Apache-2.0",
        "method": "LoRA (r=8, alpha=16, q_proj/v_proj)",
        "train_examples": len(train_pairs),
        "heldout_examples": len(heldout_pairs),
        "epochs": epochs,
        "training_curve": curve,
    }
    with open("data/results/module4_training_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(run_finetuning(epochs=args.epochs, batch_size=args.batch_size), indent=2))
