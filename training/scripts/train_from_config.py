#!/usr/bin/env python3
"""Config-driven Sequential Trainer with Periodic Checkpointing & --resume Support."""
import argparse
import json
import os
import sys
import time
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ml.module2.models import EncoderClassifierTransformer
from ml.module2.tokenizer import EducationalTokenizer
from training.prepare_dataset import CLASSES_10
from training.stability import (
    EarlyStopping,
    build_warmup_cosine_scheduler,
    get_device,
    get_memory_mb,
    save_json,
    set_seed,
    setup_logger,
)


def train_encoder_with_resume(cfg: dict, resume: bool = False) -> dict:
    set_seed(cfg["seed"])
    logger = setup_logger("cfg_encoder", cfg["log_file"])
    device = get_device(prefer_mps=False)
    t0 = time.time()

    with open(os.path.join(cfg["data_dir"], "train.json")) as f:
        train_rows = json.load(f)
    with open(os.path.join(cfg["data_dir"], "val.json")) as f:
        val_rows = json.load(f)
    with open(os.path.join(cfg["data_dir"], "test.json")) as f:
        test_rows = json.load(f)

    tok = EducationalTokenizer(vocab_size=cfg["vocab_size"])
    tok.fit([r["question"] for r in train_rows])
    os.makedirs(os.path.dirname(cfg["tokenizer_path"]), exist_ok=True)
    tok.save(cfg["tokenizer_path"])

    def _loader(rows, shuffle=False):
        x = torch.tensor([tok.pad(tok.encode(r["question"], max_len=cfg["context_len"]), cfg["context_len"]) for r in rows], dtype=torch.long)
        y = torch.tensor([r["label_id"] for r in rows], dtype=torch.long)
        return DataLoader(TensorDataset(x, y), batch_size=cfg["batch_size"], shuffle=shuffle)

    tr_loader = _loader(train_rows, True)
    va_loader = _loader(val_rows)
    te_loader = _loader(test_rows)

    model = EncoderClassifierTransformer(
        vocab_size=len(tok.token_to_id),
        num_classes=len(CLASSES_10),
        d_model=cfg["d_model"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        d_ff=cfg["d_model"] * 2,
        max_len=cfg["context_len"],
        dropout=cfg["dropout"],
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = build_warmup_cosine_scheduler(optimizer, cfg["warmup_steps"], max(1, len(tr_loader) * cfg["epochs"]))

    start_epoch = 1
    best_val_loss = float("inf")
    history = []

    if resume and os.path.exists(cfg["resume_path"]):
        state = torch.load(cfg["resume_path"], map_location=device)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        start_epoch = state["epoch"] + 1
        best_val_loss = state["best_val_loss"]
        history = state.get("history", [])
        logger.info("Resumed encoder training from epoch %d", start_epoch)

    early_stop = EarlyStopping(patience=cfg["patience"])
    for epoch in range(start_epoch, cfg["epochs"] + 1):
        model.train()
        tr_loss = 0.0
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tr_loss += loss.item() * bx.size(0)
        tr_loss /= len(train_rows)

        model.eval()
        va_loss, va_corr = 0.0, 0
        with torch.no_grad():
            for bx, by in va_loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                va_loss += criterion(logits, by).item() * bx.size(0)
                va_corr += (logits.argmax(-1) == by).sum().item()
        va_loss /= len(val_rows)
        va_acc = va_corr / len(val_rows)
        history.append({"epoch": epoch, "train_loss": round(tr_loss, 4), "val_loss": round(va_loss, 4), "val_acc": round(va_acc, 4)})
        logger.info("Epoch %d/%d | tr_loss=%.4f va_loss=%.4f va_acc=%.4f", epoch, cfg["epochs"], tr_loss, va_loss, va_acc)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": {
                        "vocab_size": len(tok.token_to_id),
                        "num_classes": len(CLASSES_10),
                        "d_model": cfg["d_model"],
                        "n_layers": cfg["n_layers"],
                        "n_heads": cfg["n_heads"],
                        "d_ff": cfg["d_model"] * 2,
                        "max_len": cfg["context_len"],
                        "dropout": cfg["dropout"],
                    },
                    "classes": CLASSES_10,
                },
                cfg["checkpoint_path"],
            )

        # Save periodic resume state every epoch
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
                "history": history,
            },
            cfg["resume_path"],
        )
        if early_stop.step(va_loss, tr_loss) is False and early_stop.should_stop:
            break

    # Final held-out test evaluation
    best = torch.load(cfg["checkpoint_path"], map_location=device)
    model.load_state_dict(best["state_dict"])
    model.eval()
    corr = 0
    t_inf = time.time()
    with torch.no_grad():
        for bx, by in te_loader:
            corr += (model(bx.to(device)).argmax(-1).cpu() == by).sum().item()
    lat_ms = ((time.time() - t_inf) / max(1, len(test_rows))) * 1000.0

    out = {
        "model": cfg["model_name"],
        "train_size": len(train_rows),
        "val_size": len(val_rows),
        "test_size": len(test_rows),
        "best_val_loss": round(best_val_loss, 4),
        "test_accuracy": round(corr / max(1, len(test_rows)), 4),
        "inference_latency_ms": round(lat_ms, 4),
        "peak_memory_mb": get_memory_mb(),
        "training_time_sec": round(time.time() - t0, 2),
        "history": history,
    }
    save_json(out, cfg["output_metrics_path"])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="training/configs/encoder.yaml")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    print(json.dumps(train_encoder_with_resume(cfg, resume=args.resume), indent=2))
