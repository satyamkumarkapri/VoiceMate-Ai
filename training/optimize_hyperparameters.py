"""Automated Hyperparameter Optimization Pipeline using Optuna (validation-metric driven)."""
import argparse
import json
import os
import time

import optuna

from training.stability import save_json
from training.train_encoder import train_encoder_experiment
from training.train_decoder import train_decoder_experiment
from training.train_encoder_decoder import train_seq2seq_experiment

optuna.logging.set_verbosity(optuna.logging.WARNING)


def optimize_encoder(n_trials: int = 5) -> dict:
    t0 = time.time()
    trials_log = []

    def objective(trial: optuna.Trial) -> float:
        lr = trial.suggest_float("lr", 5e-4, 3e-3, log=True)
        d_model = trial.suggest_categorical("d_model", [96, 128])
        n_layers = trial.suggest_int("n_layers", 1, 3)
        n_heads = trial.suggest_categorical("n_heads", [2, 4])
        dropout = trial.suggest_float("dropout", 0.05, 0.25)
        weight_decay = trial.suggest_float("weight_decay", 1e-4, 2e-2, log=True)
        warmup_steps = trial.suggest_int("warmup_steps", 10, 40)
        batch_size = trial.suggest_categorical("batch_size", [16, 32])
        context_len = trial.suggest_categorical("context_len", [48, 64])

        res = train_encoder_experiment(
            run_name=f"optuna_t{trial.number}",
            ckpt_path=f"checkpoints/optuna_enc_t{trial.number}.pt",
            tok_path="checkpoints/encoder_tokenizer.json",
            out_path=f"experiments/optuna_enc_t{trial.number}.json",
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            dropout=dropout,
            context_len=context_len,
            lr=lr,
            weight_decay=weight_decay,
            warmup_steps=warmup_steps,
            batch_size=batch_size,
            epochs=6,
            patience=2,
        )
        trials_log.append(
            {
                "trial": trial.number,
                "params": trial.params,
                "best_val_loss": res["best_val_loss"],
                "best_val_acc": res["best_val_acc"],
            }
        )
        return res["best_val_loss"]

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)

    # Re-train best configuration for full epochs and save to checkpoints/encoder_best.pt
    bp = study.best_params
    best_res = train_encoder_experiment(
        run_name="optimized",
        ckpt_path="checkpoints/encoder_best.pt",
        tok_path="checkpoints/encoder_tokenizer.json",
        out_path="experiments/encoder_optimized.json",
        d_model=bp["d_model"],
        n_layers=bp["n_layers"],
        n_heads=bp["n_heads"],
        dropout=bp["dropout"],
        context_len=bp["context_len"],
        lr=bp["lr"],
        weight_decay=bp["weight_decay"],
        warmup_steps=bp["warmup_steps"],
        batch_size=bp["batch_size"],
        epochs=10,
        patience=3,
    )

    summary = {
        "model": "encoder_only",
        "n_trials": n_trials,
        "search_time_sec": round(time.time() - t0, 2),
        "best_params": bp,
        "best_val_loss": study.best_value,
        "best_val_acc": best_res["best_val_acc"],
        "trials": trials_log,
    }
    save_json(summary, "experiments/optuna_encoder.json")
    return summary


def optimize_decoder(n_trials: int = 3) -> dict:
    t0 = time.time()
    trials_log = []

    def objective(trial: optuna.Trial) -> float:
        lr = trial.suggest_float("lr", 5e-4, 3e-3, log=True)
        d_model = trial.suggest_categorical("d_model", [96, 128])
        n_layers = trial.suggest_int("n_layers", 2, 3)
        dropout = trial.suggest_float("dropout", 0.05, 0.2)
        res = train_decoder_experiment(
            run_name=f"optuna_dec_t{trial.number}",
            ckpt_path=f"checkpoints/optuna_dec_t{trial.number}.pt",
            tok_path="checkpoints/decoder_tokenizer.json",
            out_path=f"experiments/optuna_dec_t{trial.number}.json",
            d_model=d_model,
            n_layers=n_layers,
            dropout=dropout,
            lr=lr,
            epochs=4,
            patience=2,
        )
        trials_log.append({"trial": trial.number, "params": trial.params, "best_val_loss": res["best_val_loss"]})
        return res["best_val_loss"]

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)
    bp = study.best_params
    best_res = train_decoder_experiment(
        run_name="optimized",
        ckpt_path="checkpoints/decoder_best.pt",
        tok_path="checkpoints/decoder_tokenizer.json",
        out_path="experiments/decoder_optimized.json",
        d_model=bp["d_model"],
        n_layers=bp["n_layers"],
        dropout=bp["dropout"],
        lr=bp["lr"],
        epochs=7,
        patience=3,
    )
    summary = {
        "model": "decoder_only",
        "n_trials": n_trials,
        "search_time_sec": round(time.time() - t0, 2),
        "best_params": bp,
        "best_val_loss": best_res["best_val_loss"],
        "trials": trials_log,
    }
    save_json(summary, "experiments/optuna_decoder.json")
    return summary


def optimize_seq2seq(n_trials: int = 3) -> dict:
    t0 = time.time()
    trials_log = []

    def objective(trial: optuna.Trial) -> float:
        lr = trial.suggest_float("lr", 5e-4, 3e-3, log=True)
        d_model = trial.suggest_categorical("d_model", [96, 128])
        n_layers = trial.suggest_int("n_layers", 2, 3)
        dropout = trial.suggest_float("dropout", 0.05, 0.2)
        res = train_seq2seq_experiment(
            run_name=f"optuna_s2s_t{trial.number}",
            ckpt_path=f"checkpoints/optuna_s2s_t{trial.number}.pt",
            tok_path="checkpoints/seq2seq_tokenizer.json",
            out_path=f"experiments/optuna_s2s_t{trial.number}.json",
            d_model=d_model,
            n_layers=n_layers,
            dropout=dropout,
            lr=lr,
            epochs=4,
            patience=2,
        )
        trials_log.append({"trial": trial.number, "params": trial.params, "best_val_loss": res["best_val_loss"]})
        return res["best_val_loss"]

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)
    bp = study.best_params
    best_res = train_seq2seq_experiment(
        run_name="optimized",
        ckpt_path="checkpoints/seq2seq_best.pt",
        tok_path="checkpoints/seq2seq_tokenizer.json",
        out_path="experiments/seq2seq_optimized.json",
        d_model=bp["d_model"],
        n_layers=bp["n_layers"],
        dropout=bp["dropout"],
        lr=bp["lr"],
        epochs=7,
        patience=3,
    )
    summary = {
        "model": "encoder_decoder",
        "n_trials": n_trials,
        "search_time_sec": round(time.time() - t0, 2),
        "best_params": bp,
        "best_val_loss": best_res["best_val_loss"],
        "trials": trials_log,
    }
    save_json(summary, "experiments/optuna_seq2seq.json")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--enc-trials", type=int, default=4)
    parser.add_argument("--dec-trials", type=int, default=3)
    parser.add_argument("--s2s-trials", type=int, default=3)
    args = parser.parse_args()
    enc = optimize_encoder(args.enc_trials)
    dec = optimize_decoder(args.dec_trials)
    s2s = optimize_seq2seq(args.s2s_trials)
    print(json.dumps({"encoder": enc, "decoder": dec, "seq2seq": s2s}, indent=2))
