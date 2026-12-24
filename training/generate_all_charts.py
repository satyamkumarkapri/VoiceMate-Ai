"""Phase 11: Generate all 7 real-data evaluation & comparison charts in visualizations/."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_7_charts() -> list:
    os.makedirs("visualizations", exist_ok=True)
    generated = []

    enc_v2 = _load("experiments/encoder_v2_expanded.json") or _load("experiments/encoder_optimized.json")
    enc_opt = _load("experiments/encoder_optimized.json")
    enc_base = _load("experiments/encoder_baseline.json")
    optuna_enc = _load("experiments/optuna_encoder.json")
    m4_comp = _load("experiments/module4_comparison.json")
    rag_100 = _load("evaluation/rag_100_evaluation.json")

    # 1. Training Loss Graph
    if enc_v2 and enc_v2.get("history"):
        ep = [h["epoch"] for h in enc_v2["history"]]
        plt.figure(figsize=(7, 4.5))
        plt.plot(ep, [h["train_loss"] for h in enc_v2["history"]], marker="o", label="Train Loss (Expanded)")
        if enc_opt and enc_opt.get("history"):
            ep_o = [h["epoch"] for h in enc_opt["history"]]
            plt.plot(ep_o, [h["train_loss"] for h in enc_opt["history"]], marker="s", linestyle="--", label="Train Loss (v1 Optuna)")
        plt.title("Encoder Transformer: Training Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        p = "visualizations/1_train_vs_val_loss.png"
        plt.savefig(p, dpi=150)
        plt.close()
        generated.append(p)

        # 2. Validation Loss Graph
        plt.figure(figsize=(7, 4.5))
        plt.plot(ep, [h["val_loss"] for h in enc_v2["history"]], marker="o", color="#0D9488", label="Val Loss (Expanded)")
        if enc_base and enc_base.get("history"):
            ep_b = [h["epoch"] for h in enc_base["history"]]
            plt.plot(ep_b, [h["val_loss"] for h in enc_base["history"]], marker="^", linestyle="--", color="#64748B", label="Val Loss (Baseline)")
        plt.title("Validation Loss Comparison")
        plt.xlabel("Epoch")
        plt.ylabel("Validation Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        p = "visualizations/2_val_loss_comparison.png"
        plt.savefig(p, dpi=150)
        plt.close()
        generated.append(p)

        # 3. Accuracy Graph
        plt.figure(figsize=(7, 4.5))
        plt.plot(ep, [h["train_acc"] for h in enc_v2["history"]], marker="o", label="Train Accuracy")
        plt.plot(ep, [h["val_acc"] for h in enc_v2["history"]], marker="s", label="Val Accuracy")
        plt.title("Encoder Transformer: Accuracy Curves")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        p = "visualizations/3_train_vs_val_accuracy.png"
        plt.savefig(p, dpi=150)
        plt.close()
        generated.append(p)

    # 4. Confusion Matrix Heatmap
    if enc_v2 and enc_v2.get("confusion_matrix"):
        cm = np.array(enc_v2["confusion_matrix"])
        plt.figure(figsize=(7.5, 6))
        plt.imshow(cm, cmap="Blues")
        plt.title("Encoder 10-Class Confusion Matrix")
        plt.xlabel("Predicted Class")
        plt.ylabel("True Class")
        plt.colorbar()
        plt.tight_layout()
        p = "visualizations/4_confusion_matrix.png"
        plt.savefig(p, dpi=150)
        plt.close()
        generated.append(p)

    # 5. Hyperparameter Comparison
    if optuna_enc and optuna_enc.get("trials"):
        plt.figure(figsize=(7, 4.5))
        plt.bar([f"T{t['trial']}" for t in optuna_enc["trials"]], [t["best_val_loss"] for t in optuna_enc["trials"]], color="#1B365D")
        plt.title("Optuna Hyperparameter Search (Validation Loss)")
        plt.xlabel("Trial")
        plt.ylabel("Best Validation Loss")
        plt.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        p = "visualizations/5_hyperparameter_comparison.png"
        plt.savefig(p, dpi=150)
        plt.close()
        generated.append(p)

    # 6. Base vs Fine-Tuned Module 4
    if m4_comp:
        x = [0, 1]
        plt.figure(figsize=(7, 4.5))
        plt.bar([i - 0.18 for i in x], [m4_comp["base_model"]["rouge1_accuracy"], m4_comp["base_model"]["meaning_preservation"]], width=0.35, label="Base Qwen2.5-0.5B", color="#64748B")
        plt.bar([i + 0.18 for i in x], [m4_comp["finetuned_model"]["rouge1_accuracy"], m4_comp["finetuned_model"]["meaning_preservation"]], width=0.35, label="LoRA Fine-Tuned", color="#0D9488")
        plt.xticks(x, ["ROUGE-1 Accuracy", "Meaning Preservation"])
        plt.title("Module 4: Base vs LoRA Fine-Tuned")
        plt.legend()
        plt.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        p = "visualizations/6_base_vs_finetuned.png"
        plt.savefig(p, dpi=150)
        plt.close()
        generated.append(p)

    # 7. RAG 100-Question Evaluation Chart
    if rag_100:
        labels = ["Hit Rate", "Recall@5", "MRR", "Faithfulness", "Citation"]
        vals = [
            rag_100["retrieval_hit_rate"],
            rag_100["recall_at_5"],
            rag_100["mrr"],
            rag_100["answer_faithfulness"],
            rag_100["citation_correctness"],
        ]
        plt.figure(figsize=(7.5, 4.5))
        plt.bar(labels, vals, color="#0F1E36")
        plt.ylim(0, 1.1)
        plt.title("Module 3: 100-Question Multi-Subject RAG Evaluation")
        plt.ylabel("Score (0.0 - 1.0)")
        plt.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        p = "visualizations/7_rag_evaluation.png"
        plt.savefig(p, dpi=150)
        plt.close()
        generated.append(p)

    return generated


if __name__ == "__main__":
    print(json.dumps({"generated_charts": generate_7_charts()}, indent=2))
