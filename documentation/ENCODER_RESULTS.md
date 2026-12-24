# Encoder-Only Transformer Results (`experiments/encoder_v2_expanded.json`)

| Metric | Baseline (v0) | Optuna v1 (SciQ) | Expanded v2 (SciQ + SQuAD + GSM8K + Curated) |
|---|---|---|---|
| Dataset Train / Val / Test | 1,419 / 324 / 322 | 1,419 / 324 / 322 | **3,996 / 508 / 481** |
| Test Accuracy | `75.47%` | `95.03%` | **`95.63%`** |
| Macro F1 | `0.1836` | `0.7502` | **`0.7755`** |
| Best Checkpoint | — | `encoder_best.pt` | `encoder_best.pt` (promoted) |
