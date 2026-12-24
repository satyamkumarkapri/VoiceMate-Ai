"""Advanced Decoder-Only Causal LM Training Pipeline + Multi-Strategy Decoding Benchmark."""
import argparse
import json
import math
import os
import time
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from ml.module2.models import DecoderLMTransformer
from ml.module2.tokenizer import EducationalTokenizer, PAD_ID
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


def decode_with_strategy(
    model: DecoderLMTransformer,
    tokenizer: EducationalTokenizer,
    prompt: str,
    strategy: str = "top_p",
    max_new_tokens: int = 24,
) -> Dict:
    model.eval()
    ids = torch.tensor([tokenizer.encode(prompt, max_len=model.max_len, add_eos=False)], dtype=torch.long)
    t0 = time.time()
    with torch.no_grad():
        if strategy == "greedy":
            gen = ids.clone()
            for _ in range(max_new_tokens):
                logits = model(gen[:, -model.max_len :])[:, -1, :]
                next_tok = logits.argmax(dim=-1, keepdim=True)
                gen = torch.cat([gen, next_tok], dim=1)
                if next_tok.item() == 3:
                    break
        elif strategy == "beam":
            # Lightweight beam search (beam_width=3)
            beams = [(ids, 0.0)]
            for _ in range(max_new_tokens):
                candidates = []
                for seq, score in beams:
                    logits = F.log_softmax(model(seq[:, -model.max_len :])[:, -1, :], dim=-1)
                    top_vals, top_idx = torch.topk(logits, 3, dim=-1)
                    for k in range(3):
                        tok = top_idx[:, k : k + 1]
                        candidates.append((torch.cat([seq, tok], dim=1), score + top_vals[0, k].item()))
                candidates.sort(key=lambda x: x[1], reverse=True)
                beams = candidates[:3]
            gen = beams[0][0]
        elif strategy == "temperature":
            gen = model.generate(ids, max_new_tokens=max_new_tokens, temperature=0.8, top_k=0, top_p=1.0)
        elif strategy == "top_k":
            gen = model.generate(ids, max_new_tokens=max_new_tokens, temperature=0.8, top_k=20, top_p=1.0)
        else:  # top_p
            gen = model.generate(ids, max_new_tokens=max_new_tokens, temperature=0.8, top_k=20, top_p=0.9)

    latency_ms = (time.time() - t0) * 1000.0
    text = tokenizer.decode(gen[0].tolist())
    words = text.split()
    unique_ratio = len(set(words)) / max(1, len(words))
    repetition_rate = round(1.0 - unique_ratio, 4)
    return {"strategy": strategy, "text": text, "latency_ms": round(latency_ms, 2), "repetition_rate": repetition_rate}


def train_decoder_experiment(
    run_name: str = "optimized",
    data_dir: str = "datasets",
    ckpt_path: str = "checkpoints/decoder_best.pt",
    tok_path: str = "checkpoints/decoder_tokenizer.json",
    out_path: str = "experiments/decoder_optimized.json",
    vocab_size: int = 6000,
    d_model: int = 128,
    n_layers: int = 2,
    n_heads: int = 4,
    dropout: float = 0.15,
    context_len: int = 96,
    lr: float = 1.5e-3,
    weight_decay: float = 0.01,
    warmup_steps: int = 30,
    batch_size: int = 32,
    grad_accum_steps: int = 2,
    epochs: int = 8,
    patience: int = 3,
    seed: int = 42,
) -> Dict:
    set_seed(seed)
    logger = setup_logger(f"decoder_{run_name}", f"logs/decoder_{run_name}.log")
    device = get_device(prefer_mps=False)
    t0 = time.time()

    with open(os.path.join(data_dir, "train.json"), "r", encoding="utf-8") as f:
        train_rows = json.load(f)
    with open(os.path.join(data_dir, "val.json"), "r", encoding="utf-8") as f:
        val_rows = json.load(f)
    with open(os.path.join(data_dir, "test.json"), "r", encoding="utf-8") as f:
        test_rows = json.load(f)

    tokenizer = EducationalTokenizer(vocab_size=vocab_size)
    tokenizer.fit([r["lm_text"] for r in train_rows])
    os.makedirs(os.path.dirname(tok_path), exist_ok=True)
    tokenizer.save(tok_path)

    def make_loader(rows, shuffle=False):
        seqs = torch.tensor(
            [tokenizer.pad(tokenizer.encode(r["lm_text"], max_len=context_len), context_len) for r in rows],
            dtype=torch.long,
        )
        return DataLoader(TensorDataset(seqs), batch_size=batch_size, shuffle=shuffle)

    train_loader = make_loader(train_rows, shuffle=True)
    val_loader = make_loader(val_rows)
    test_loader = make_loader(test_rows)

    model = DecoderLMTransformer(
        vocab_size=len(tokenizer.token_to_id),
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_model * 2,
        max_len=context_len,
        dropout=dropout,
    ).to(device)
    param_count = sum(p.numel() for p in model.parameters())

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, (len(train_loader) // max(1, grad_accum_steps)) * epochs)
    scheduler = build_warmup_cosine_scheduler(optimizer, warmup_steps=warmup_steps, total_steps=total_steps)
    early_stop = EarlyStopping(patience=patience)

    history = []
    best_val_loss = float("inf")
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        optimizer.zero_grad()
        for step_idx, (bx,) in enumerate(train_loader):
            bx = bx.to(device)
            logits = model(bx[:, :-1])
            loss = criterion(logits.reshape(-1, logits.size(-1)), bx[:, 1:].reshape(-1))
            if not check_loss_finite(loss, step_idx, logger):
                continue
            (loss / grad_accum_steps).backward()
            if (step_idx + 1) % grad_accum_steps == 0 or (step_idx + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            tr_loss += loss.item() * bx.size(0)
        tr_loss /= len(train_rows)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for (bx,) in val_loader:
                bx = bx.to(device)
                logits = model(bx[:, :-1])
                va_loss += criterion(logits.reshape(-1, logits.size(-1)), bx[:, 1:].reshape(-1)).item() * bx.size(0)
        va_loss /= len(val_rows)
        cur_lr = scheduler.get_last_lr()[0]

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 4),
                "val_loss": round(va_loss, 4),
                "val_perplexity": round(math.exp(min(va_loss, 20.0)), 2),
                "lr": round(cur_lr, 6),
            }
        )
        logger.info("Epoch %d/%d | train_loss=%.4f val_loss=%.4f ppl=%.2f", epoch, epochs, tr_loss, va_loss, math.exp(min(va_loss, 20.0)))

        if early_stop.step(va_loss, tr_loss):
            best_val_loss = va_loss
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
                        "dropout": dropout,
                    },
                },
                ckpt_path,
            )
        if early_stop.should_stop:
            logger.info("Early stopping triggered at epoch %d", epoch)
            break

    best_ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(best_ckpt["state_dict"])
    model.eval()

    test_loss = 0.0
    with torch.no_grad():
        for (bx,) in test_loader:
            bx = bx.to(device)
            logits = model(bx[:, :-1])
            test_loss += criterion(logits.reshape(-1, logits.size(-1)), bx[:, 1:].reshape(-1)).item() * bx.size(0)
    test_loss /= len(test_rows)
    test_ppl = math.exp(min(test_loss, 20.0))

    decoding_comparison = [
        decode_with_strategy(model, tokenizer, "What is photosynthesis", strat)
        for strat in ("greedy", "beam", "temperature", "top_k", "top_p")
    ]

    result = {
        "run_name": run_name,
        "architecture": "DecoderLMTransformer",
        "parameters": param_count,
        "note": f"Lightweight custom educational GPT-style causal LM ({param_count:,} params); not equivalent to commercial LLMs.",
        "training_time_sec": round(time.time() - t0, 2),
        "peak_memory_mb": get_memory_mb(),
        "best_val_loss": round(best_val_loss, 4),
        "test_loss": round(test_loss, 4),
        "test_perplexity": round(test_ppl, 2),
        "decoding_comparison": decoding_comparison,
        "history": history,
    }
    save_json(result, out_path)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="optimized")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    args = parser.parse_args()
    print(json.dumps(train_decoder_experiment(run_name=args.run_name, epochs=args.epochs, lr=args.lr), indent=2))
