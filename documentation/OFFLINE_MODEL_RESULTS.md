# Module 4 – Offline Model & LoRA Fine-Tuning Results (`experiments/module4_comparison.json`)

- **Model Selected**: `Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0 licence, ~988 MB weights).
- **Offline Verification**: Loaded via `local_files_only=True` from `data/models/qwen2.5-0.5b-instruct` with zero remote API calls.
- **LoRA Configuration**: `r=8`, `lora_alpha=16`, `lora_dropout=0.05`, target modules `q_proj`, `v_proj`, 2 epochs (`train_loss`: `2.8526 -> 2.4282`).

## Held-Out Comparison (20 Examples)
| Metric | Base Model | LoRA Fine-Tuned |
|---|---|---|
| ROUGE-1 Accuracy | `0.2154` | **`0.5358`** (+148.7%) |
| Meaning Preservation (Cosine Sim) | `0.5955` | **`0.7463`** (+25.3%) |
| Avg Flesch Readability | `40.20` | `25.16` |
| Avg Latency | `3030.66 ms` | `3041.38 ms` |
| Peak Memory | `2220.81 MB` | `2220.81 MB` |
