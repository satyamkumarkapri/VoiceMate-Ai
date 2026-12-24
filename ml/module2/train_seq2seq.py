"""Training script for Module 2C: Encoder-Decoder Spoken-Friendly Simplifier."""
import argparse
import json
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ml.module2.models import EncoderDecoderSimplifier
from ml.module2.tokenizer import EducationalTokenizer, PAD_ID


def load_split(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def train_seq2seq(
    data_dir: str = "data/datasets/module2",
    ckpt_dir: str = "data/models/module2",
    results_dir: str = "data/results",
    vocab_size: int = 6000,
    d_model: int = 128,
    n_layers: int = 2,
    n_heads: int = 4,
    context_len: int = 80,
    lr: float = 1e-3,
    batch_size: int = 32,
    epochs: int = 5,
):
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    train_rows = load_split(os.path.join(data_dir, "train.json"))
    val_rows = load_split(os.path.join(data_dir, "val.json"))
    test_rows = load_split(os.path.join(data_dir, "test.json"))

    tokenizer = EducationalTokenizer(vocab_size=vocab_size)
    tokenizer.fit([r["support"] + " " + r["simplified"] for r in train_rows])
    tokenizer.save(os.path.join(ckpt_dir, "seq2seq_tokenizer.json"))

    def make_loader(rows, shuffle=False):
        src = torch.tensor(
            [tokenizer.pad(tokenizer.encode(r["support"], max_len=context_len), context_len) for r in rows],
            dtype=torch.long,
        )
        tgt = torch.tensor(
            [tokenizer.pad(tokenizer.encode(r["simplified"], max_len=context_len), context_len) for r in rows],
            dtype=torch.long,
        )
        return DataLoader(TensorDataset(src, tgt), batch_size=batch_size, shuffle=shuffle)

    train_loader = make_loader(train_rows, shuffle=True)
    val_loader = make_loader(val_rows)
    test_loader = make_loader(test_rows)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = EncoderDecoderSimplifier(
        vocab_size=len(tokenizer.token_to_id),
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_model * 2,
        max_len=context_len,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for src, tgt in train_loader:
            src, tgt = src.to(device), tgt.to(device)
            optimizer.zero_grad()
            logits = model(src, tgt[:, :-1])
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * src.size(0)
        train_loss /= len(train_rows)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for src, tgt in val_loader:
                src, tgt = src.to(device), tgt.to(device)
                logits = model(src, tgt[:, :-1])
                val_loss += criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1)).item() * src.size(0)
        val_loss /= len(val_rows)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"[Seq2Seq] Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

    # Test evaluation: token overlap (ROUGE-1 F1 proxy) on 50 test samples
    model.eval()
    f1_scores = []
    samples = []
    for row in test_rows[:50]:
        src_ids = torch.tensor(
            [tokenizer.pad(tokenizer.encode(row["support"], max_len=context_len), context_len)],
            dtype=torch.long,
        ).to(device)
        out_ids = model.simplify(src_ids, max_new_tokens=28)
        pred_text = tokenizer.decode(out_ids[0].cpu().tolist())
        pred_set = set(pred_text.lower().split())
        ref_set = set(row["simplified"].lower().split())
        overlap = len(pred_set & ref_set)
        f1 = (2 * overlap / max(1, len(pred_set) + len(ref_set)))
        f1_scores.append(f1)
        if len(samples) < 3:
            samples.append({"source": row["support"][:120], "target": row["simplified"], "predicted": pred_text})

    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "vocab_size": len(tokenizer.token_to_id),
                "d_model": d_model,
                "n_layers": n_layers,
                "n_heads": n_heads,
                "d_ff": d_model * 2,
                "max_len": context_len,
            },
        },
        os.path.join(ckpt_dir, "seq2seq_simplifier.pt"),
    )

    metrics = {
        "architecture": "EncoderDecoderSimplifier",
        "epochs": epochs,
        "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "test_unigram_f1": sum(f1_scores) / max(1, len(f1_scores)),
        "samples": samples,
        "history": history,
    }
    with open(os.path.join(results_dir, "module2_seq2seq_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    print(json.dumps(train_seq2seq(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr), indent=2))
