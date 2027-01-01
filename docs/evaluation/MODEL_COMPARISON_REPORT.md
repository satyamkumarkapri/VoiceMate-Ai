# Model Comparison Report

## 1. Cloud Foundation Providers (`training/benchmark_multi_model.py`, 32 live runs)
| Provider | Model ID | Pass Rate | Observed Latency (ms) | Notes |
| --- | --- | --- | --- | --- |
| Groq | `qwen/qwen3.8-27b` | 4/4 | 220.9 – 434.7 | Lowest latency |
| Groq | `openai/gpt-oss-120b` | 4/4 | 562.2 – 625.1 | Strong reasoning & general chat |
| Groq | `openai/gpt-oss-20b` | 4/4 | 315.1 – 875.6 | Fast general chat |
| Google Gemini | `gemini-3.5-flash-lite` | 4/4 | 750.4 – 1129.6 | Primary fast & search synthesis |
| Google Gemini | `gemini-2.5-pro` | 0/4 | 238.4 – 269.8 | `HTTP 404` on current API key |
| NVIDIA NIM | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | 4/4 | 1169.2 – 9389.0 | Reasoning & coding |
| NVIDIA NIM | `qwen/qwen4-35b-a3b` | 4/4 | 5602.1 – 10556.8 | Structured responses |
| NVIDIA NIM | `nvidia/nemotron-3.5-lightning-30b-a3b` | 3/4 | 4251.7 – 43877.7 | Empty content on `coding` at `max_tokens=256` |

## 2. Local Offline Model (`Qwen2.5-0.5B-Instruct` vs OpenFrontier LoRA)
- Base `Qwen2.5-0.5B-Instruct`: Val loss `2.2579`, Avg Latency `6.85s`, Token F1 `0.2076`.
- OpenFrontier LoRA (`checkpoints/openfrontier/best_adapter`): Val loss `1.9325` (`-14.4%`), Avg Latency `5.79s` (`-15.5%`), Token F1 `0.2005`.
- **Routing Decision**: `openfrontier/best_adapter` remains the local offline fallback, while cloud providers (`Gemini`, `Groq`, `NVIDIA`) handle general-purpose, coding, reasoning, and web-grounded queries.
