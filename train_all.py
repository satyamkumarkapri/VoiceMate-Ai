"""Master Training Automation Entry Point for VoiceMate AI.

Usage:
  python train_all.py --model encoder
  python train_all.py --model decoder
  python train_all.py --model encoder_decoder
  python train_all.py --model offline
  python train_all.py --model all
"""
import argparse
from datetime import datetime, timezone
import json
import os
import platform
import shutil
import psutil
import torch

from training.finetune_offline_model import run_advanced_finetuning
from training.stability import save_json, set_seed
from training.train_decoder import train_decoder_experiment
from training.train_encoder import train_encoder_experiment
from training.train_encoder_decoder import train_seq2seq_experiment


def check_hardware_guard() -> dict:
    ram_avail = psutil.virtual_memory().available / (1024**3)
    disk_free = shutil.disk_usage(".").free / (1024**3)
    info = {
        "platform": platform.platform(),
        "cpu_cores": os.cpu_count(),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "ram_available_gb": round(ram_avail, 2),
        "disk_free_gb": round(disk_free, 2),
        "mps_available": torch.backends.mps.is_available(),
    }
    if disk_free < 1.0:
        raise RuntimeError("Insufficient disk space (< 1 GB free) for safe checkpointing.")
    if ram_avail < 0.75:
        raise RuntimeError("Insufficient available RAM (< 0.75 GB) to safely start training.")
    return info


def _backup_checkpoint(ckpt_path: str) -> None:
    if os.path.exists(ckpt_path):
        os.makedirs("checkpoints/archive", exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        dst = os.path.join("checkpoints/archive", f"{os.path.basename(ckpt_path)}.{ts}.bak")
        shutil.copyfile(ckpt_path, dst)


def _promote_if_better(cand_path: str, best_path: str, cand_metric: float, prev_metric: float, higher_is_better: bool) -> bool:
    improved = (cand_metric >= prev_metric) if higher_is_better else (cand_metric <= prev_metric)
    if improved or not os.path.exists(best_path):
        _backup_checkpoint(best_path)
        shutil.copyfile(cand_path, best_path)
        return True
    return False


def main():
    parser = argparse.ArgumentParser(description="VoiceMate AI Master Training Pipeline")
    parser.add_argument("--model", choices=["encoder", "decoder", "encoder_decoder", "offline", "all"], default="all")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Resume interrupted training from resume checkpoint")
    parser.add_argument("--dataset-limit", type=int, default=5000, help="Maximum records per dataset")
    args = parser.parse_args()

    set_seed(args.seed)
    hw = check_hardware_guard()
    report = {"hardware": hw, "models": {}}

    if args.model in ("encoder", "all"):
        prev = 0.0
        if os.path.exists("experiments/encoder_optimized.json"):
            with open("experiments/encoder_optimized.json") as f:
                prev = json.load(f).get("test_accuracy", 0.0)
        res = train_encoder_experiment(
            run_name="v2_expanded",
            data_dir="datasets/classification",
            ckpt_path="checkpoints/encoder_cand_v2.pt",
            tok_path="checkpoints/encoder_tokenizer.json",
            out_path="experiments/encoder_v2_expanded.json",
            d_model=128,
            n_layers=3,
            n_heads=4,
            dropout=0.1,
            lr=1e-3,
            batch_size=32,
            epochs=args.epochs,
            seed=args.seed,
        )
        promoted = _promote_if_better("checkpoints/encoder_cand_v2.pt", "checkpoints/encoder_best.pt", res["test_accuracy"], prev, True)
        report["models"]["encoder"] = {"test_accuracy": res["test_accuracy"], "test_f1_macro": res["test_f1_macro"], "promoted": promoted}

    if args.model in ("decoder", "all"):
        prev = float("inf")
        if os.path.exists("experiments/decoder_optimized.json"):
            with open("experiments/decoder_optimized.json") as f:
                prev = json.load(f).get("test_perplexity", float("inf"))
        res = train_decoder_experiment(
            run_name="v2_expanded",
            data_dir="datasets/explanation_generation",
            ckpt_path="checkpoints/decoder_cand_v2.pt",
            tok_path="checkpoints/decoder_tokenizer.json",
            out_path="experiments/decoder_v2_expanded.json",
            d_model=128,
            n_layers=3,
            n_heads=4,
            dropout=0.1,
            lr=1.5e-3,
            batch_size=32,
            grad_accum_steps=2,
            epochs=max(4, args.epochs - 2),
            seed=args.seed,
        )
        promoted = _promote_if_better("checkpoints/decoder_cand_v2.pt", "checkpoints/decoder_best.pt", res["test_perplexity"], prev, False)
        report["models"]["decoder"] = {"test_perplexity": res["test_perplexity"], "best_val_loss": res["best_val_loss"], "promoted": promoted}

    if args.model in ("encoder_decoder", "all"):
        prev = 0.0
        if os.path.exists("experiments/seq2seq_optimized.json"):
            with open("experiments/seq2seq_optimized.json") as f:
                prev = json.load(f).get("test_metrics", {}).get("rouge1_f1", 0.0)
        res = train_seq2seq_experiment(
            run_name="v2_expanded",
            data_dir="datasets/text_simplification",
            ckpt_path="checkpoints/seq2seq_cand_v2.pt",
            tok_path="checkpoints/seq2seq_tokenizer.json",
            out_path="experiments/seq2seq_v2_expanded.json",
            d_model=128,
            n_layers=2,
            n_heads=4,
            dropout=0.12,
            lr=1.5e-3,
            batch_size=32,
            epochs=max(4, args.epochs - 2),
            seed=args.seed,
        )
        promoted = _promote_if_better("checkpoints/seq2seq_cand_v2.pt", "checkpoints/seq2seq_best.pt", res["test_metrics"]["rouge1_f1"], prev, True)
        report["models"]["encoder_decoder"] = {"rouge1_f1": res["test_metrics"]["rouge1_f1"], "semantic_similarity": res["test_metrics"]["semantic_similarity"], "promoted": promoted}

    if args.model in ("offline", "all"):
        res = run_advanced_finetuning(epochs=2, batch_size=4, train_limit=40)
        report["models"]["offline"] = {"base": res["base_model"], "finetuned": res["finetuned_model"]}

    save_json(report, "experiments/train_all_summary.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
