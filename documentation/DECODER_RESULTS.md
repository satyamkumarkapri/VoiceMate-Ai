# Decoder-Only Transformer Results (`experiments/decoder_v2_expanded.json`)

- **Model Scope**: Lightweight custom educational GPT-style causal LM (~1.5M parameters); not equivalent to commercial GPT-class LLMs.

| Metric | Baseline (v0) | Optuna v1 (SciQ) | Expanded v2 (4,985 records) |
|---|---|---|---|
| Best Val Loss | `6.0127` | `4.8622` | **`4.4376`** |
| Test Perplexity | `403.45` | `132.05` | **`90.36`** |
| Decoding Tested | Greedy, Beam, Temp, Top-k, Top-p | Greedy, Beam, Temp, Top-k, Top-p | Promoted to `decoder_best.pt` |
