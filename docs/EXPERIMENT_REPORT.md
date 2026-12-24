# VoiceMate AI – Advanced Training & Model Optimization Experiment Report

## 1. Hardware Specifications
- **Platform**: Apple Silicon (`arm64`), 16 GB unified RAM
- **Device Used**: CPU for custom PyTorch transformer training & LoRA evaluation (reproducible deterministic execution)

## 2. Dataset Description & Leakage-Free Preparation (`training/prepare_dataset.py`)
- **Sources**: `allenai/sciq` (CC BY-NC 3.0) + `voicemate_curated` (MIT) covering Biology, Chemistry, Physics, Earth Science, Mathematics, Computer Science, Diagram Narration, and Study Skills.
- **Data Quality Pipeline**: Missing-data filtering, outlier length filtering, exact/normalized deduplication (`3,250 -> 3,238` records), `GroupShuffleSplit` by `support` prefix to prevent near-duplicate leakage (`leakage_check_passed: true`), and training-split-only class balancing across all **10 classification categories**.
- **Split (80/10/10)**: `1,419` balanced training / `324` validation / `322` held-out test records.

## 3. Baseline vs Optuna-Optimized Results

### A. Encoder-Only Transformer (`EncoderClassifierTransformer`)
| Metric | Baseline (1L, d=64, no weights) | Optuna-Optimized (3L, d=128, 4H, lr=7.8e-4, class weights) | Improvement |
|---|---|---|---|
| Parameters | 223,626 | 777,738 | — |
| Best Val Loss | 1.1126 | 0.3170 | -71.5% |
| Best Val Accuracy | 70.37% | 94.14% | +33.8% |
| Test Accuracy | 75.47% | **95.03%** | **+25.92%** |
| Test Macro F1 | 0.1836 | **0.7502** | **+308.6%** |
| Inference Latency | 0.0646 ms | 0.3246 ms | — |

### B. Decoder-Only Causal LM (`DecoderLMTransformer`)
- **Optuna Best Params**: `lr=0.001327`, `d_model=128`, `n_layers=3`, `dropout=0.105` (`val_loss=4.8622`).
- **Baseline**: `test_loss=6.0001`, `test_perplexity=403.45`.
- **Decoding Strategies Benchmarked**: Greedy, Beam (width=3), Temperature (0.8), Top-k (k=20), Top-p (p=0.9).
- **Model Scope**: Lightweight educational causal LM (~1.4M–1.8M parameters); not equivalent to commercial LLMs.

### C. Encoder-Decoder Simplifier (`EncoderDecoderSimplifier`)
- **Optuna Best Params**: `lr=0.001054`, `d_model=96`, `n_layers=2`, `dropout=0.126` (`val_loss=4.5415`).
- **Baseline**: `val_loss=4.9819`.

### D. Module 4 Offline AI (`Qwen/Qwen2.5-0.5B-Instruct` + LoRA)
| Metric (20 Held-Out Examples) | Base Model | LoRA Fine-Tuned (`r=8, alpha=16`) |
|---|---|---|
| ROUGE-1 Accuracy | 0.2154 | **0.5358** (+148.7%) |
| Meaning Preservation (Cosine Sim) | 0.5955 | **0.7463** (+25.3%) |
| Avg Flesch Readability | 40.20 | 25.16 |
| Avg Latency | 3030.66 ms | 3041.38 ms |
| Peak Memory | 2220.81 MB | 2220.81 MB |

## 4. Accessibility Evaluation (`evaluation/accessibility_eval_results.json`)
- **Visual-Reference-Free Rate**: **100.0%** (0 forbidden visual phrases like `"as you can see"`).
- **Intent Alignment Rate**: **100.0%** across Diagram, Math, Spoken Simplification, and Long-Document Reading test cases.

## 5. Visualizations (Generated from Actual Logs in `visualizations/`)
1. `visualizations/1_train_vs_val_loss.png`
2. `visualizations/2_train_vs_val_accuracy.png`
3. `visualizations/3_learning_rate_curve.png`
4. `visualizations/4_hyperparameter_comparison.png`
5. `visualizations/5_base_vs_finetuned.png`
6. `visualizations/6_inference_latency.png`

## 6. Continuous Improvement & Limitations
- **Continuous Improvement**: `training/continuous_improvement.py` enforces a human approval gate (`pending_review -> approved -> versioned dataset -> retrain -> promote only if >= previous test accuracy`, archiving rollback checkpoints in `checkpoints/archive/`).
- **Limitations**: CPU-only training constrained LoRA fine-tuning to 40 pairs / 2 epochs and Optuna trials to 3–4 trials per architecture. Scaling to GPU with larger curated simplification corpora will further improve generative fluency and Flesch readability.
