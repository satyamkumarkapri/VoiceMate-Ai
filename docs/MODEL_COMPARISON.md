# Multi-Model Live Comparison (Gemini vs NVIDIA NIM vs Groq)

Based on `training/benchmark_multi_model.py` (`reports/model_comparison.json`, 32 live runs across 4 prompt categories: `general`, `reasoning`, `coding`, `multilingual`).

## Observed Results Summary

| Provider | Model ID | Pass Rate | Observed Latency Range (ms) | Notes |
| --- | --- | --- | --- | --- |
| gemini | `gemini-3.5-flash-lite` | 4/4 | 750.4 – 1129.6 | Consistent across all 4 categories |
| gemini | `gemini-2.5-pro` | 0/4 | 238.4 – 269.8 | Returned `HTTP 404` on current API key |
| nvidia | `nvidia/nemotron-3.5-lightning-30b-a3b` | 3/4 | 4251.7 – 43877.7 | Empty content on `coding` at `max_tokens=256` |
| nvidia | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | 4/4 | 1169.2 – 9389.0 | All 4 categories succeeded |
| nvidia | `qwen/qwen4-35b-a3b` | 4/4 | 5602.1 – 10556.8 | Strong structured responses |
| groq | `openai/gpt-oss-20b` | 4/4 | 315.1 – 875.6 | Fast general chat |
| groq | `openai/gpt-oss-120b` | 4/4 | 562.2 – 625.1 | Fast reasoning & multilingual |
| groq | `qwen/qwen3.8-27b` | 4/4 | 220.9 – 434.7 | Lowest latency overall |
| cloudflare | `@cf/meta/llama-3.1-8b-instruct` | Not benchmarked | — | Token valid; awaiting `CLOUDFLARE_ACCOUNT_ID` |

See `reports/model_comparison.md` and `reports/model_comparison.json` for full per-prompt records.
