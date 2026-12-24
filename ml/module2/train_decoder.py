"""Training script for Module 2B: Decoder-Only Autoregressive Transformer."""
import argparse
import json
import math
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ml.module2.models import DecoderLMTransformer
from ml.module2.tokenizer import EducationalTokenizer, PAD_ID


def load_split(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def train_decoder(
    data_dir: str = "data/datasets/module2",
    ckpt_dir: str = "data/models/module2",
    results_dir: str = "data/results",
    vocab_size: int = 6000,
    d_model: int = 128,
    n_layers: int = 2,
    n_heads: int = 4,
    context_len: int = 96,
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
    tokenizer.fit([r["lm_text"] for r in train_rows])
    tokenizer.save(os.path.join(ckpt_dir, "decoder_tokenizer.json"))

    def make_loader(rows, shuffle=False):
        seqs = torch.tensor(
            [tokenizer.pad(tokenizer.encode(r["lm_text"], max_len=context_len), context_len) for r in rows],
            dtype=torch.long,
        )
        return DataLoader(TensorDataset(seqs), batch_size=batch_size, shuffle=shuffle)

    train_loader = make_loader(train_rows, shuffle=True)
    val_loader = make_loader(val_rows)
    test_loader = make_loader(test_rows)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = DecoderLMTransformer(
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
        for (bx,) in train_loader:
            bx = bx.to(device)
            inp, tgt = bx[:, :-1], bx[:, 1:]
            optimizer.zero_grad()
            logits = model(inp)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * bx.size(0)
        train_loss /= len(train_rows)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for (bx,) in val_loader:
                bx = bx.to(device)
                logits = model(bx[:, :-1])
                loss = criterion(logits.reshape(-1, logits.size(-1)), bx[:, 1:].reshape(-1))
                val_loss += loss.item() * bx.size(0)
        val_loss /= len(val_rows)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"[Decoder] Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

    # Test evaluation
    model.eval()
    test_loss = 0.0
    with torch.no_grad():
        for (bx,) in test_loader:
            bx = bx.to(device)
            logits = model(bx[:, :-1])
            test_loss += criterion(logits.reshape(-1, logits.size(-1)), bx[:, 1:].reshape(-1)).item() * bx.size(0)
    test_loss /= len(test_rows)
    perplexity = math.exp(min(test_loss, 20.0))

    # Sample generation
    prompt_ids = torch.tensor([tokenizer.encode("what is photosynthesis", max_len=20, add_eos=False)], dtype=torch.long).to(device)
    gen_ids = model.generate(prompt_ids, max_new_tokens=24, temperature=0.8, top_k=20, top_p=0.9)
    sample_output = tokenizer.decode(gen_ids[0].cpu().tolist())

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
        os.path.join(ckpt_dir, "decoder_lm.pt"),
    )

    metrics = {
        "architecture": "DecoderLMTransformer",
        "epochs": epochs,
        "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "test_loss": test_loss,
        "test_perplexity": perplexity,
        "sample_generation": sample_output,
        "history": history,
    }
    with open(os.path.join(results_dir, "module2_decoder_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    print(json.dumps(train_decoder(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr), indent=2))
