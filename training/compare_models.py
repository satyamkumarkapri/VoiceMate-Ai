"""Model Comparison & 6 Real-Log Visualization Generator."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from training.stability import save_json


def _load(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compare_and_visualize() -> dict:
    os.makedirs("visualizations", exist_ok=True)
    enc_base = _load("experiments/encoder_baseline.json")
    enc_opt = _load("experiments/encoder_optimized.json")
    dec_base = _load("experiments/decoder_baseline.json")
    dec_opt = _load("experiments/decoder_optimized.json")
    s2s_base = _load("experiments/seq2seq_baseline.json")
    s2s_opt = _load("experiments/seq2seq_optimized.json")
    optuna_enc = _load("experiments/optuna_encoder.json")
    m4_comp = _load("experiments/module4_comparison.json")

    comparison = {}
    if enc_base and enc_opt:
        acc_imp = ((enc_opt["test_accuracy"] - enc_base["test_accuracy"]) / max(1e-6, enc_base["test_accuracy"])) * 100
        comparison["encoder_only"] = {
            "baseline_test_acc": enc_base["test_accuracy"],
            "optimized_test_acc": enc_opt["test_accuracy"],
            "improvement_pct": round(acc_imp, 2),
            "baseline_f1_macro": enc_base["test_f1_macro"],
            "optimized_f1_macro": enc_opt["test_f1_macro"],
            "optimized_params": enc_opt["parameters"],
            "training_time_sec": enc_opt["training_time_sec"],
            "latency_ms": enc_opt["inference_latency_ms_per_sample"],
        }

        # Graph 1: Training vs Validation Loss (Encoder Optimized)
        epochs = [h["epoch"] for h in enc_opt["history"]]
        plt.figure(figsize=(7, 4.5))
        plt.plot(epochs, [h["train_loss"] for h in enc_opt["history"]], marker="o", label="Train Loss")
        plt.plot(epochs, [h["val_loss"] for h in enc_opt["history"]], marker="s", label="Val Loss")
        plt.title("Encoder Transformer: Training vs Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Cross-Entropy Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("visualizations/1_train_vs_val_loss.png", dpi=150)
        plt.close()

        # Graph 2: Training vs Validation Accuracy
        plt.figure(figsize=(7, 4.5))
        plt.plot(epochs, [h["train_acc"] for h in enc_opt["history"]], marker="o", label="Train Accuracy")
        plt.plot(epochs, [h["val_acc"] for h in enc_opt["history"]], marker="s", label="Val Accuracy")
        plt.title("Encoder Transformer: Training vs Validation Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("visualizations/2_train_vs_val_accuracy.png", dpi=150)
        plt.close()

        # Graph 3: Learning-Rate Curve
        plt.figure(figsize=(7, 4.5))
        plt.plot(epochs, [h["lr"] for h in enc_opt["history"]], marker="^", color="#0D9488", label="Cosine LR w/ Warmup")
        plt.title("Encoder Learning-Rate Schedule")
        plt.xlabel("Epoch")
        plt.ylabel("Learning Rate")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("visualizations/3_learning_rate_curve.png", dpi=150)
        plt.close()

    if dec_base and dec_opt:
        ppl_imp = ((dec_base["test_perplexity"] - dec_opt["test_perplexity"]) / max(1e-6, dec_base["test_perplexity"])) * 100
        comparison["decoder_only"] = {
            "baseline_perplexity": dec_base["test_perplexity"],
            "optimized_perplexity": dec_opt["test_perplexity"],
            "perplexity_reduction_pct": round(ppl_imp, 2),
            "optimized_params": dec_opt["parameters"],
            "training_time_sec": dec_opt["training_time_sec"],
        }

    if s2s_base and s2s_opt:
        r1_base = s2s_base["test_metrics"]["rouge1_f1"]
        r1_opt = s2s_opt["test_metrics"]["rouge1_f1"]
        r1_imp = ((r1_opt - r1_base) / max(1e-6, r1_base)) * 100
        comparison["encoder_decoder"] = {
            "baseline_rouge1": r1_base,
            "optimized_rouge1": r1_opt,
            "improvement_pct": round(r1_imp, 2),
            "optimized_params": s2s_opt["parameters"],
            "training_time_sec": s2s_opt["training_time_sec"],
            "latency_ms": s2s_opt["inference_latency_ms_per_sample"],
        }

    # Graph 4: Hyperparameter Comparison (Optuna Trials)
    if optuna_enc and optuna_enc.get("trials"):
        plt.figure(figsize=(7, 4.5))
        t_nums = [f"T{t['trial']}" for t in optuna_enc["trials"]]
        t_vals = [t["best_val_loss"] for t in optuna_enc["trials"]]
        plt.bar(t_nums, t_vals, color="#1B365D")
        plt.title("Optuna Hyperparameter Search: Validation Loss per Trial")
        plt.xlabel("Trial")
        plt.ylabel("Best Validation Loss")
        plt.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig("visualizations/4_hyperparameter_comparison.png", dpi=150)
        plt.close()

    # Graph 5: Base vs Fine-Tuned Module 4
    if m4_comp:
        comparison["module4_offline"] = {
            "base": m4_comp["base_model"],
            "finetuned": m4_comp["finetuned_model"],
        }
        metrics = ["rouge1_accuracy", "meaning_preservation"]
        base_vals = [m4_comp["base_model"][m] for m in metrics]
        ft_vals = [m4_comp["finetuned_model"][m] for m in metrics]
        x = [0, 1]
        plt.figure(figsize=(7, 4.5))
        plt.bar([i - 0.18 for i in x], base_vals, width=0.35, label="Base Qwen2.5-0.5B", color="#64748B")
        plt.bar([i + 0.18 for i in x], ft_vals, width=0.35, label="LoRA Fine-Tuned", color="#0D9488")
        plt.xticks(x, ["ROUGE-1 Accuracy", "Meaning Preservation"])
        plt.title("Module 4: Base vs LoRA Fine-Tuned Model")
        plt.legend()
        plt.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig("visualizations/5_base_vs_finetuned.png", dpi=150)
        plt.close()

    # Graph 6: Inference Latency Comparison (Decoder Strategies + Encoder/Seq2Seq)
    if dec_opt and dec_opt.get("decoding_comparison"):
        plt.figure(figsize=(7, 4.5))
        strats = [d["strategy"] for d in dec_opt["decoding_comparison"]]
        lats = [d["latency_ms"] for d in dec_opt["decoding_comparison"]]
        plt.bar(strats, lats, color="#0F1E36")
        plt.title("Decoder Generation Latency by Decoding Strategy (ms)")
        plt.xlabel("Decoding Strategy")
        plt.ylabel("Latency (ms)")
        plt.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig("visualizations/6_inference_latency.png", dpi=150)
        plt.close()

    save_json(comparison, "evaluation/model_comparison.json")
    return comparison


if __name__ == "__main__":
    print(json.dumps(compare_and_visualize(), indent=2))
