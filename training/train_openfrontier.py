#!/usr/bin/env python3
"""LoRA fine-tuning of Qwen2.5-0.5B-Instruct on OpenFrontier-10K with atomic checkpointing & resume."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import shutil
import signal
import sys
import time
from typing import Dict, List, Optional

import numpy as np
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.stability import (
    EarlyStopping,
    build_warmup_cosine_scheduler,
    get_device,
    get_memory_mb,
    set_seed,
)

PRIORITY_DOMAINS = {
    "ml_math",
    "ai_research",
    "ai_ml_research",
    "omniscience_cal",
    "engineering_swe",
    "calibration_style",
}

_STOP_REQUESTED = False


def _handle_signal(signum, frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"\nReceived signal {signum}; will save checkpoint and stop safely after current step.", flush=True)


signal.signal(signal.SIGINT, _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)


class OpenFrontierSFTDataset(Dataset):
    def __init__(self, records: List[Dict], tokenizer, max_seq_len: int) -> None:
        self.samples = []
        for rec in records:
            msgs = rec["messages"]
            prompt_msgs = [msgs[0]]
            prompt_text = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True
            )
            full_text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            full_enc = tokenizer(
                full_text,
                truncation=True,
                max_length=max_seq_len,
                return_tensors="pt",
            )
            input_ids = full_enc["input_ids"].squeeze(0)
            attention_mask = full_enc["attention_mask"].squeeze(0)
            labels = input_ids.clone()
            prompt_len = min(len(prompt_ids), max_seq_len)
            labels[:prompt_len] = -100
            labels[attention_mask == 0] = -100
            if (labels != -100).sum().item() < 8:
                continue
            self.samples.append(
                {
                    "id": rec.get("id", ""),
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.samples[idx]["input_ids"],
            "attention_mask": self.samples[idx]["attention_mask"],
            "labels": self.samples[idx]["labels"],
        }


def _load_sft_records(sft_path: Path, split: str, limit: int) -> List[Dict]:
    priority, fallback = [], []
    with sft_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("split") != split:
                continue
            if len(rec["messages"][0]["content"]) > 1800:
                continue
            if rec.get("domain") in PRIORITY_DOMAINS:
                priority.append(rec)
            else:
                fallback.append(rec)
    return (priority + fallback)[:limit]


def _check_resources(min_free_disk_gb: float, max_ram_gb: float) -> None:
    free_gb = shutil.disk_usage(ROOT).free / (1024**3)
    ram_gb = get_memory_mb() / 1024.0
    if free_gb < min_free_disk_gb:
        raise RuntimeError(f"Insufficient disk space: {free_gb:.1f} GB < {min_free_disk_gb} GB")
    if ram_gb > max_ram_gb:
        raise RuntimeError(f"Memory pressure exceeded: {ram_gb:.2f} GB > {max_ram_gb} GB")


def _validate_checkpoint(ckpt_dir: Path) -> Optional[Dict]:
    """Verify checkpoint completeness and return loaded training state or None if corrupted/missing."""
    state_file = ckpt_dir / "training_state.pt"
    adapter_cfg = ckpt_dir / "adapter_config.json"
    if not state_file.exists() or not adapter_cfg.exists():
        return None
    try:
        state = torch.load(state_file, map_location="cpu", weights_only=False)
        required = {"epoch", "dataset_pos", "global_step", "optimizer_state_dict", "scheduler_state_dict", "seed"}
        if not required.issubset(state.keys()):
            print(f"Incomplete checkpoint at {ckpt_dir}: missing keys.", flush=True)
            return None
        return state
    except Exception as exc:
        print(f"Corrupted checkpoint detected at {ckpt_dir}: {exc}", flush=True)
        return None


def _save_atomic_checkpoint(
    ckpt_dir: Path,
    model,
    tokenizer,
    optimizer,
    scheduler,
    epoch: int,
    dataset_pos: int,
    global_step: int,
    seed: int,
    best_val_loss: float,
    cfg: Dict,
    last_train_loss: Optional[float],
) -> None:
    tmp_dir = ckpt_dir.parent / f"{ckpt_dir.name}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(str(tmp_dir))
    tokenizer.save_pretrained(str(tmp_dir))
    state = {
        "epoch": epoch,
        "dataset_pos": dataset_pos,
        "global_step": global_step,
        "seed": seed,
        "best_val_loss": best_val_loss,
        "last_train_loss": last_train_loss,
        "config": cfg,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    torch.save(state, tmp_dir / "training_state.pt")
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    tmp_dir.rename(ckpt_dir)


@torch.no_grad()
def evaluate_loss(model, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    steps = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        if not torch.isnan(out.loss):
            total_loss += float(out.loss.item())
            steps += 1
    model.train()
    return round(total_loss / max(1, steps), 4)


def train_openfrontier(
    mode: str = "pilot",
    resume: str = "none",
    config_path: Path = ROOT / "training/configs/openfrontier_mac_m3.yaml",
) -> dict:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ds_cfg = cfg["dataset"]
    m_cfg = cfg["model"]
    hw = cfg["macbook_m3"]

    set_seed(hw["seed"])
    _check_resources(hw["min_free_disk_gb"], hw["max_process_ram_gb"])

    device = get_device(prefer_mps=hw["prefer_mps"])
    n_train = hw["pilot_train_samples"] if mode == "pilot" else hw["full_train_samples"]
    n_val = hw["pilot_val_samples"] if mode == "pilot" else hw["full_val_samples"]
    epochs = hw["pilot_epochs"] if mode == "pilot" else hw["full_epochs"]

    base_dir = ROOT / m_cfg["base_model_dir"]
    out_dir = ROOT / m_cfg["output_checkpoint_dir"]
    latest_ckpt_dir = out_dir / "latest_checkpoint"
    best_adapter_dir = ROOT / m_cfg["best_adapter_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    sft_path = ROOT / ds_cfg["sft_path"]
    train_recs = _load_sft_records(sft_path, "train", n_train)
    val_recs = _load_sft_records(sft_path, "val", n_val)

    train_ds = OpenFrontierSFTDataset(train_recs, tokenizer, hw["max_seq_len"])
    val_ds = OpenFrontierSFTDataset(val_recs, tokenizer, hw["max_seq_len"])

    # Deterministic order without shuffling mid-epoch loss on resume
    train_loader = DataLoader(train_ds, batch_size=hw["batch_size"], shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=hw["batch_size"], shuffle=False)

    resume_state = None
    if resume != "none":
        target_ckpt = latest_ckpt_dir if resume == "auto" else Path(resume)
        resume_state = _validate_checkpoint(target_ckpt)
        if resume_state:
            print(
                f"Resuming from checkpoint {target_ckpt} "
                f"(epoch={resume_state['epoch']}, dataset_pos={resume_state['dataset_pos']}, global_step={resume_state['global_step']})",
                flush=True,
            )
        else:
            print(f"No valid checkpoint found at {target_ckpt}; starting fresh.", flush=True)

    base_model = AutoModelForCausalLM.from_pretrained(str(base_dir), local_files_only=True)
    base_model.config.use_cache = False
    if resume_state:
        target_ckpt = latest_ckpt_dir if resume == "auto" else Path(resume)
        model = PeftModel.from_pretrained(base_model, str(target_ckpt), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=hw["lora_r"],
            lora_alpha=hw["lora_alpha"],
            lora_dropout=hw["lora_dropout"],
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        model = get_peft_model(base_model, lora_cfg)

    model.to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    grad_accum = hw["gradient_accumulation_steps"]
    total_opt_steps = max(1, (len(train_loader) * epochs) // grad_accum)
    warmup_steps = max(1, int(total_opt_steps * hw["warmup_ratio"]))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=hw["learning_rate"],
        weight_decay=hw["weight_decay"],
    )
    scheduler = build_warmup_cosine_scheduler(optimizer, warmup_steps=warmup_steps, total_steps=total_opt_steps)
    early_stopping = EarlyStopping(patience=hw["early_stopping_patience"])

    start_epoch = 1
    start_pos = 0
    global_step = 0
    best_val_loss = float("inf")
    if resume_state:
        optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        scheduler.load_state_dict(resume_state["scheduler_state_dict"])
        start_epoch = resume_state["epoch"]
        start_pos = resume_state["dataset_pos"]
        global_step = resume_state["global_step"]
        best_val_loss = resume_state.get("best_val_loss", float("inf"))
        if start_pos >= len(train_loader):
            start_epoch += 1
            start_pos = 0

    baseline_val_loss = evaluate_loss(model, val_loader, device)
    if best_val_loss == float("inf"):
        best_val_loss = baseline_val_loss

    history = []
    peak_ram_mb = get_memory_mb()
    t0 = time.time()

    print(
        f"[{mode.upper()}] Device={device} | Train={len(train_ds)} | Val={len(val_ds)} | "
        f"Trainable={trainable_params:,}/{total_params:,} | Initial val_loss={baseline_val_loss}",
        flush=True,
    )

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        optimizer.zero_grad()

        for step_idx, batch in enumerate(train_loader, start=1):
            if epoch == start_epoch and step_idx <= start_pos:
                continue
            if _STOP_REQUESTED:
                _save_atomic_checkpoint(
                    latest_ckpt_dir, model, tokenizer, optimizer, scheduler,
                    epoch, step_idx - 1, global_step, hw["seed"], best_val_loss, cfg,
                    round(running_loss / max(1, steps), 4) if steps else None,
                )
                print("Saved checkpoint safely on stop signal.", flush=True)
                return {"status": "paused", "epoch": epoch, "dataset_pos": step_idx - 1, "global_step": global_step}

            _check_resources(hw["min_free_disk_gb"], hw["max_process_ram_gb"])
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            if torch.isnan(loss):
                raise RuntimeError("NaN loss detected during training.")
            (loss / grad_accum).backward()
            running_loss += float(loss.item())
            steps += 1

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), hw["max_grad_norm"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                _save_atomic_checkpoint(
                    latest_ckpt_dir, model, tokenizer, optimizer, scheduler,
                    epoch, step_idx, global_step, hw["seed"], best_val_loss, cfg,
                    round(running_loss / max(1, steps), 4),
                )
                print(
                    f"  epoch {epoch} step {step_idx}/{len(train_loader)} | loss={loss.item():.4f} | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

            peak_ram_mb = max(peak_ram_mb, get_memory_mb())
            if step_idx % grad_accum != 0 and step_idx != len(train_loader):
                print(
                    f"  micro-step {step_idx}/{len(train_loader)} | loss={loss.item():.4f} | ram={peak_ram_mb} MB | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

        train_loss = round(running_loss / max(1, steps), 4)
        val_loss = evaluate_loss(model, val_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": round(scheduler.get_last_lr()[0], 8),
                "ram_mb": peak_ram_mb,
            }
        )
        print(f"Epoch {epoch}/{epochs} | train_loss={train_loss} | val_loss={val_loss} | peak_ram={peak_ram_mb} MB", flush=True)

        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(str(best_adapter_dir))
            tokenizer.save_pretrained(str(best_adapter_dir))

        if early_stopping.step(val_loss, train_loss):
            print("Early stopping triggered.", flush=True)
            break

    if not best_adapter_dir.exists():
        model.save_pretrained(str(best_adapter_dir))
        tokenizer.save_pretrained(str(best_adapter_dir))

    duration_s = round(time.time() - t0, 2)
    metrics = {
        "mode": mode,
        "base_model": m_cfg["base_model_id"],
        "device": str(device),
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "baseline_val_loss": baseline_val_loss,
        "final_train_loss": history[-1]["train_loss"] if history else None,
        "best_val_loss": best_val_loss,
        "duration_seconds": duration_s,
        "peak_ram_mb": peak_ram_mb,
        "checkpoint_dir": str(best_adapter_dir),
        "latest_checkpoint_dir": str(latest_ckpt_dir),
        "history": history,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / f"metrics_{mode}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    md = [
        f"# OpenFrontier-10K Training Report ({mode.upper()})",
        "",
        f"- **Base Model**: `{m_cfg['base_model_id']}`",
        f"- **Device**: `{device}`",
        f"- **Train / Val Examples**: `{len(train_ds)}` / `{len(val_ds)}`",
        f"- **Trainable LoRA Params**: `{trainable_params:,}` / `{total_params:,}`",
        f"- **Baseline Val Loss**: `{baseline_val_loss}`",
        f"- **Best Val Loss**: `{best_val_loss}`",
        f"- **Final Train Loss**: `{metrics['final_train_loss']}`",
        f"- **Duration**: `{duration_s}s`",
        f"- **Peak Process RAM**: `{peak_ram_mb} MB`",
        f"- **Best Adapter Checkpoint**: `{best_adapter_dir}`",
    ]
    (ROOT / "reports/openfrontier_training_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Qwen2.5-0.5B LoRA on OpenFrontier-10K.")
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--resume", default="none", help="Use 'auto', a checkpoint path, or 'none'.")
    parser.add_argument("--config", default=str(ROOT / "training/configs/openfrontier_mac_m3.yaml"))
    args = parser.parse_args()
    train_openfrontier(mode=args.mode, resume=args.resume, config_path=Path(args.config))
