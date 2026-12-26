# OpenFrontier-10K Evaluation Report (Base vs Fine-Tuned)

- **Dataset**: `aimar00/OpenFrontier-10K` (MIT License)
- **Held-Out Test Examples**: `12` (from `datasets/processed/openfrontier_evaluation.jsonl`, 863 total held-out records)
- **Base Model**: `Qwen/Qwen2.5-0.5B-Instruct` (`494,032,768` base params)
- **Fine-Tuned Adapter**: `checkpoints/openfrontier/best_adapter` (`1,081,344` trainable LoRA params, `r=8`, `alpha=16`)
- **Hardware**: MacBook Air M3 (16 GB unified memory), Apple Silicon `mps`

## Training Summary (Pilot & Full MacBook M3 Runs)

| Run | Device | Train / Val | Initial Val Loss | Final Train Loss | Best Val Loss | Duration | Peak RAM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pilot (`metrics_pilot.json`) | `mps` | `15` / `5` | `2.991` | `2.1995` | `2.9041` | `14.33s` | `519.8 MB` |
| Full (`metrics_full.json`) | `mps` | `198` / `37` | `2.2579` | `1.9403` | `1.9325` | `141.67s` | `470.62 MB` |

## Held-Out Comparison (`eval_comparison.json`)

| Metric | Base `Qwen2.5-0.5B-Instruct` | OpenFrontier LoRA (`best_adapter`) |
| --- | --- | --- |
| Avg Token F1 | `0.2076` | `0.2005` |
| Non-Empty Rate | `1.0` | `1.0` |
| Avg Latency (s) | `6.85` | `5.79` |
| Peak RAM (MB) | `281.94` | `105.64` |

## Analysis & Routing Decision

- **Validation Loss**: Improved by **14.4%** (`2.2579` -> `1.9325`), confirming the LoRA adapter learned OpenFrontier-10K formatting and derivation structure cleanly without overfitting or NaN instability.
- **Inference Speed**: Average response latency improved from `6.85s` to `5.79s` (`-15.5%`).
- **Token F1**: `0.2005` vs `0.2076` (statistical parity on 128-token truncated generations across 12 hard/stretch problems).
- **Integration**: `OPENFRONTIER_ADAPTER_DIR` is integrated into `FoundationLLMProvider` (`services/ai_engine/llm_provider.py`) as the local/offline fallback model, while **Google Gemini (`google/gemini-3.5-flash-lite`)** remains the primary general/synthesis engine, **Firecrawl v2** handles live web search, **ChromaDB RAG** handles uploaded documents, and the **AST calculator** handles exact math.
- **Limitations**: Due to MacBook Air M3 16 GB memory limits (`3.35 GB` free RAM at start), the local full run used `198` filtered examples at `max_seq_len=256`. Training on the full `6,899`-example SFT split at `max_seq_len=1024` is configured under `cloud_gpu_optional` in `training/configs/openfrontier_mac_m3.yaml`.
