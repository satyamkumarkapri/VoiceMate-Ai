"""Advanced Encoder-Decoder Transformer Training Pipeline for Educational Text Simplification."""
import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ml.module2.models import EncoderDecoderSimplifier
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


def _lcs_length(a: List[str], b: List[str]) -> int:
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, wa in enumerate(a, 1):
        for j, wb in enumerate(b, 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if wa == wb else max(dp[i - 1][j], dp[i][j - 1])
    return dp[-1][-1]


def compute_text_metrics(preds: List[str], refs: List[str], sources: List[str]) -> Dict:
    rouge1_list, rougel_list, bleu1_list = [], [], []
    pred_lens, src_lens = [], []
    for p, r, s in zip(preds, refs, sources):
        pt = p.lower().split()
        rt = r.lower().split()
        st = s.lower().split()
        pred_lens.append(len(pt))
        src_lens.append(len(st))
        overlap = len(set(pt) & set(rt))
        r1 = (2 * overlap) / max(1, len(set(pt)) + len(set(rt)))
        lcs = _lcs_length(pt, rt)
        rl = (2 * lcs) / max(1, len(pt) + len(rt))
        b1 = sum(1 for w in pt if w in set(rt)) / max(1, len(pt))
        rouge1_list.append(r1)
        rougel_list.append(rl)
        bleu1_list.append(b1)

    sem_sim = None
    try:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer
        emb_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        p_emb = emb_model.encode(preds, normalize_embeddings=True)
        r_emb = emb_model.encode(refs, normalize_embeddings=True)
        sem_sim = round(float(np.mean(np.sum(p_emb * r_emb, axis=1))), 4)
    except Exception:
        sem_sim = None

    return {
        "rouge1_f1": round(sum(rouge1_list) / max(1, len(rouge1_list)), 4),
        "rougeL_f1": round(sum(rougel_list) / max(1, len(rougel_list)), 4),
        "bleu1": round(sum(bleu1_list) / max(1, len(bleu1_list)), 4),
        "semantic_similarity": sem_sim,
        "avg_predicted_words": round(sum(pred_lens) / max(1, len(pred_lens)), 2),
        "avg_source_words": round(sum(src_lens) / max(1, len(src_lens)), 2),
        "compression_ratio": round(
            (sum(pred_lens) / max(1, len(pred_lens))) / max(1.0, sum(src_lens) / max(1, len(src_lens))), 4
        ),
    }


def train_seq2seq_experiment(
    run_name: str = "optimized",
    data_dir: str = "datasets",
    ckpt_path: str = "checkpoints/seq2seq_best.pt",
    tok_path: str = "checkpoints/seq2seq_tokenizer.json",
    out_path: str = "experiments/seq2seq_optimized.json",
    vocab_size: int = 6000,
    d_model: int = 128,
    n_layers: int = 2,
    n_heads: int = 4,
    dropout: float = 0.15,
    context_len: int = 80,
    lr: float = 1.5e-3,
    weight_decay: float = 0.01,
    warmup_steps: int = 30,
    batch_size: int = 32,
    epochs: int = 8,
    patience: int = 3,
    seed: int = 42,
) -> Dict:
    set_seed(seed)
    logger = setup_logger(f"seq2seq_{run_name}", f"logs/seq2seq_{run_name}.log")
    device = get_device(prefer_mps=False)
    t0 = time.time()

    with open(os.path.join(data_dir, "train.json"), "r", encoding="utf-8") as f:
        train_rows = json.load(f)
    with open(os.path.join(data_dir, "val.json"), "r", encoding="utf-8") as f:
        val_rows = json.load(f)
    with open(os.path.join(data_dir, "test.json"), "r", encoding="utf-8") as f:
        test_rows = json.load(f)

    tokenizer = EducationalTokenizer(vocab_size=vocab_size)
    tokenizer.fit([r["support"] + " " + r["simplified"] for r in train_rows])
    os.makedirs(os.path.dirname(tok_path), exist_ok=True)
    tokenizer.save(tok_path)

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

    model = EncoderDecoderSimplifier(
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
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = build_warmup_cosine_scheduler(optimizer, warmup_steps=warmup_steps, total_steps=total_steps)
    early_stop = EarlyStopping(patience=patience)

    history = []
    best_val_loss = float("inf")
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for src, tgt in train_loader:
            src, tgt = src.to(device), tgt.to(device)
            optimizer.zero_grad()
            logits = model(src, tgt[:, :-1])
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
            if not check_loss_finite(loss, epoch, logger):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            tr_loss += loss.item() * src.size(0)
        tr_loss /= len(train_rows)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for src, tgt in val_loader:
                src, tgt = src.to(device), tgt.to(device)
                logits = model(src, tgt[:, :-1])
                va_loss += criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1)).item() * src.size(0)
        va_loss /= len(val_rows)
        cur_lr = scheduler.get_last_lr()[0]
        history.append({"epoch": epoch, "train_loss": round(tr_loss, 4), "val_loss": round(va_loss, 4), "lr": round(cur_lr, 6)})
        logger.info("Epoch %d/%d | train_loss=%.4f val_loss=%.4f", epoch, epochs, tr_loss, va_loss)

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
            break

    best_ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(best_ckpt["state_dict"])
    model.eval()

    eval_subset = test_rows[:60]
    preds, refs, srcs = [], [], []
    lat_start = time.time()
    for r in eval_subset:
        src_ids = torch.tensor(
            [tokenizer.pad(tokenizer.encode(r["support"], max_len=context_len), context_len)],
            dtype=torch.long,
        ).to(device)
        out_ids = model.simplify(src_ids, max_new_tokens=28)
        preds.append(tokenizer.decode(out_ids[0].cpu().tolist()))
        refs.append(r["simplified"])
        srcs.append(r["support"])
    lat_ms = ((time.time() - lat_start) / max(1, len(eval_subset))) * 1000.0

    text_metrics = compute_text_metrics(preds, refs, srcs)
    result = {
        "run_name": run_name,
        "architecture": "EncoderDecoderSimplifier",
        "parameters": param_count,
        "training_time_sec": round(time.time() - t0, 2),
        "peak_memory_mb": get_memory_mb(),
        "inference_latency_ms_per_sample": round(lat_ms, 4),
        "best_val_loss": round(best_val_loss, 4),
        "test_metrics": text_metrics,
        "samples": [{"source": s[:120], "reference": r, "predicted": p} for s, r, p in zip(srcs[:3], refs[:3], preds[:3])],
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
    print(json.dumps(train_seq2seq_experiment(run_name=args.run_name, epochs=args.epochs, lr=args.lr), indent=2))
