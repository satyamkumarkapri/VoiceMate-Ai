"""Training script for Module 2A: Encoder-Only Query Classifier Transformer."""
import argparse
import json
import os

from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ml.module2.models import EncoderClassifierTransformer
from ml.module2.prepare_dataset import CLASSES
from ml.module2.tokenizer import EducationalTokenizer


def load_split(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def train_encoder(
    data_dir: str = "data/datasets/module2",
    ckpt_dir: str = "data/models/module2",
    results_dir: str = "data/results",
    vocab_size: int = 5000,
    d_model: int = 128,
    n_layers: int = 2,
    n_heads: int = 4,
    context_len: int = 64,
    lr: float = 1e-3,
    batch_size: int = 32,
    epochs: int = 6,
):
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    train_rows = load_split(os.path.join(data_dir, "train.json"))
    val_rows = load_split(os.path.join(data_dir, "val.json"))
    test_rows = load_split(os.path.join(data_dir, "test.json"))

    tokenizer = EducationalTokenizer(vocab_size=vocab_size)
    tokenizer.fit([r["question"] for r in train_rows])
    tokenizer.save(os.path.join(ckpt_dir, "encoder_tokenizer.json"))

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

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = EncoderClassifierTransformer(
        vocab_size=len(tokenizer.token_to_id),
        num_classes=len(CLASSES),
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_model * 2,
        max_len=context_len,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * bx.size(0)
        train_loss /= len(train_rows)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                val_loss += criterion(model(bx), by).item() * bx.size(0)
        val_loss /= len(val_rows)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"[Encoder] Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

    # Test evaluation
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for bx, by in test_loader:
            preds = model(bx.to(device)).argmax(dim=-1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(by.tolist())

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "vocab_size": len(tokenizer.token_to_id),
                "num_classes": len(CLASSES),
                "d_model": d_model,
                "n_layers": n_layers,
                "n_heads": n_heads,
                "d_ff": d_model * 2,
                "max_len": context_len,
            },
            "classes": CLASSES,
        },
        os.path.join(ckpt_dir, "encoder_classifier.pt"),
    )

    metrics = {
        "architecture": "EncoderClassifierTransformer",
        "epochs": epochs,
        "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "test_accuracy": float(acc),
        "test_precision_weighted": float(prec),
        "test_recall_weighted": float(rec),
        "test_f1_weighted": float(f1),
        "history": history,
    }
    with open(os.path.join(results_dir, "module2_encoder_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    print(json.dumps(train_encoder(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr), indent=2))
