"""Advanced Encoder-Only Transformer Training Pipeline (10-class educational query classifier)."""
import argparse
from collections import Counter
import json
import os
import time
from typing import Dict, List

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ml.module2.models import EncoderClassifierTransformer
from ml.module2.tokenizer import EducationalTokenizer
from training.prepare_dataset import CLASSES_10
from training.stability import (
    EarlyStopping,
    build_warmup_cosine_scheduler,
    check_loss_finite,
    get_device,
    get_memory_mb,
    save_json,
    set_seed,
    setup_logger,
)


def load_rows(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def train_encoder_experiment(
    run_name: str = "optimized",
    data_dir: str = "datasets",
    ckpt_path: str = "checkpoints/encoder_best.pt",
    tok_path: str = "checkpoints/encoder_tokenizer.json",
    out_path: str = "experiments/encoder_optimized.json",
    vocab_size: int = 6000,
    d_model: int = 128,
    n_layers: int = 2,
    n_heads: int = 4,
    dropout: float = 0.15,
    context_len: int = 64,
    lr: float = 1.5e-3,
    weight_decay: float = 0.01,
    warmup_steps: int = 30,
    batch_size: int = 32,
    epochs: int = 12,
    patience: int = 4,
    use_class_weights: bool = True,
    seed: int = 42,
) -> Dict:
    set_seed(seed)
    logger = setup_logger(f"encoder_{run_name}", f"logs/encoder_{run_name}.log")
    device = get_device(prefer_mps=False)
    t0 = time.time()

    train_rows = load_rows(os.path.join(data_dir, "train.json"))
    val_rows = load_rows(os.path.join(data_dir, "val.json"))
    test_rows = load_rows(os.path.join(data_dir, "test.json"))

    tokenizer = EducationalTokenizer(vocab_size=vocab_size)
    tokenizer.fit([r["question"] for r in train_rows])
    os.makedirs(os.path.dirname(tok_path), exist_ok=True)
    tokenizer.save(tok_path)

    def make_loader(rows, shuffle=False):
        x = torch.tensor(
            [tokenizer.pad(tokenizer.encode(r["question"], max_len=context_len), context_len) for r in rows],
            dtype=torch.long,
        )
        y = torch.tensor([r["label_id"] for r in rows], dtype=torch.long)
        return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)

    train_loader = make_loader(train_rows, shuffle=True)
    val_loader = make_loader(val_rows)
    test_loader = make_loader(test_rows)

    model = EncoderClassifierTransformer(
        vocab_size=len(tokenizer.token_to_id),
        num_classes=len(CLASSES_10),
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_model * 2,
        max_len=context_len,
        dropout=dropout,
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters())

    if use_class_weights:
        counts = Counter(r["label_id"] for r in train_rows)
        total = len(train_rows)
        weights = torch.tensor(
            [total / (len(CLASSES_10) * max(1, counts.get(i, 1))) for i in range(len(CLASSES_10))],
            dtype=torch.float,
            device=device,
        )
        weights = torch.clamp(weights, min=0.5, max=3.0)
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = build_warmup_cosine_scheduler(optimizer, warmup_steps=warmup_steps, total_steps=total_steps)
    early_stop = EarlyStopping(patience=patience)

    history = []
    best_val_acc = 0.0
    best_val_loss = float("inf")
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_correct = 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            if not check_loss_finite(loss, epoch, logger):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            tr_loss += loss.item() * bx.size(0)
            tr_correct += (logits.argmax(dim=-1) == by).sum().item()

        tr_loss /= len(train_rows)
        tr_acc = tr_correct / len(train_rows)

        model.eval()
        va_loss = 0.0
        va_correct = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                va_loss += criterion(logits, by).item() * bx.size(0)
                va_correct += (logits.argmax(dim=-1) == by).sum().item()
        va_loss /= len(val_rows)
        va_acc = va_correct / len(val_rows)
        cur_lr = scheduler.get_last_lr()[0]

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 4),
                "val_loss": round(va_loss, 4),
                "train_acc": round(tr_acc, 4),
                "val_acc": round(va_acc, 4),
                "lr": round(cur_lr, 6),
            }
        )
        logger.info(
            "Epoch %d/%d | train_loss=%.4f val_loss=%.4f | train_acc=%.4f val_acc=%.4f | lr=%.6f",
            epoch, epochs, tr_loss, va_loss, tr_acc, va_acc, cur_lr,
        )

        improved = early_stop.step(va_loss, tr_loss)
        if improved or va_acc > best_val_acc:
            best_val_loss = min(best_val_loss, va_loss)
            best_val_acc = max(best_val_acc, va_acc)
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": {
                        "vocab_size": len(tokenizer.token_to_id),
                        "num_classes": len(CLASSES_10),
                        "d_model": d_model,
                        "n_layers": n_layers,
                        "n_heads": n_heads,
                        "d_ff": d_model * 2,
                        "max_len": context_len,
                        "dropout": dropout,
                    },
                    "classes": CLASSES_10,
                },
                ckpt_path,
            )
        if early_stop.should_stop:
            logger.info("Early stopping triggered at epoch %d", epoch)
            break

    # Load best checkpoint for held-out test evaluation
    best_ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(best_ckpt["state_dict"])
    model.eval()

    y_true, y_pred = [], []
    lat_start = time.time()
    with torch.no_grad():
        for bx, by in test_loader:
            preds = model(bx.to(device)).argmax(dim=-1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(by.tolist())
    avg_latency_ms = ((time.time() - lat_start) / max(1, len(test_rows))) * 1000.0

    acc = accuracy_score(y_true, y_pred)
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    _, _, f1_m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES_10)))).tolist()
    per_class = classification_report(
        y_true, y_pred, labels=list(range(len(CLASSES_10))), target_names=CLASSES_10, output_dict=True, zero_division=0
    )

    result = {
        "run_name": run_name,
        "architecture": "EncoderClassifierTransformer",
        "parameters": param_count,
        "training_time_sec": round(time.time() - t0, 2),
        "peak_memory_mb": get_memory_mb(),
        "inference_latency_ms_per_sample": round(avg_latency_ms, 4),
        "config": best_ckpt["config"],
        "hyperparameters": {
            "lr": lr,
            "weight_decay": weight_decay,
            "warmup_steps": warmup_steps,
            "batch_size": batch_size,
            "use_class_weights": use_class_weights,
        },
        "best_val_loss": round(best_val_loss, 4),
        "best_val_acc": round(best_val_acc, 4),
        "test_accuracy": round(float(acc), 4),
        "test_precision_weighted": round(float(prec_w), 4),
        "test_recall_weighted": round(float(rec_w), 4),
        "test_f1_weighted": round(float(f1_w), 4),
        "test_f1_macro": round(float(f1_m), 4),
        "overfitting_warnings": early_stop.overfitting_warnings,
        "confusion_matrix": cm,
        "per_class_metrics": per_class,
        "history": history,
    }
    save_json(result, out_path)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="optimized")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-class-weights", action="store_true")
    args = parser.parse_args()
    res = train_encoder_experiment(
        run_name=args.run_name,
        epochs=args.epochs,
        lr=args.lr,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        dropout=args.dropout,
        batch_size=args.batch_size,
        use_class_weights=not args.no_class_weights,
        out_path=f"experiments/encoder_{args.run_name}.json",
    )
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_class_metrics", "confusion_matrix")}, indent=2))
