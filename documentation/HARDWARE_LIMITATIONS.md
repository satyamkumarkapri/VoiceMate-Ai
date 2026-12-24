# VoiceMate AI – Hardware Limitations & Benchmark Report

## Hardware Profile
- **Device**: MacBook Air M3 (`arm64`, 8 cores, 16 GB unified memory, 512 GB SSD)
- **Active PyTorch Device**: CPU (`torch.backends.mps.is_available()` returned `False` on macOS 27.3 / PyTorch 2.16.0)

## Measured Model Benchmarks (`evaluation/results/benchmark_report.json`)
| Model | Parameters | Load Time | Inference Latency | Throughput | Memory |
|---|---|---|---|---|---|
| Encoder-Only | 1,166,986 | 36.61 ms | 1.248 ms / sample | 801.3 samples/sec | 429.08 MB |
| Decoder-Only | 1,939,696 | 26.77 ms | 35.31 ms / 20 tok | 566.4 tok/sec | 450.75 MB |
| Encoder-Decoder | 2,972,784 | 41.98 ms | 9.13 ms / 20 tok | 2,190.6 tok/sec | 471.61 MB |
| Offline Qwen2.5-0.5B + LoRA | 494,573,440 | 614.84 ms | 2,304.49 ms / 20 tok | 8.7 tok/sec | 1,390.67 MB |

## Limitations
- `mlx-lm` was not installed in Python 3.14; offline LoRA fine-tuning used PyTorch + PEFT (`local_files_only=True`).
- 4-bit QLoRA (`bitsandbytes`) and 3B–7B model fine-tuning exceed 16 GB unified CPU memory and require CUDA GPU (e.g., Google Colab T4/A100).
- `mozilla-foundation/common_voice_17_0` is gated without an HF token; `hf-internal-testing/librispeech_asr_dummy` was used for ASR WER evaluation.
