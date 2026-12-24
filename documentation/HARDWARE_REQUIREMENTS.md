# Hardware Requirements & Apple Silicon Optimization

## Detected Local Hardware
- **Architecture**: Apple Silicon (`arm64`, 8 cores)
- **RAM**: 16.0 GB unified memory
- **Free Disk**: 98.8 GB
- **PyTorch**: `2.16.0` (CPU active; `torch.backends.mps.is_available()` returned `False` on this macOS build)

## Local Training Configurations
- **Custom Transformers (Module 2)**: `d_model` 96–160, 2–3 layers, batch size 16–32, gradient accumulation 2, gradient clipping `1.0`, peak memory `~0.6–1.2 GB`. Runs comfortably on MacBook CPU.
- **Offline LLM LoRA (Module 4)**: `Qwen/Qwen2.5-0.5B-Instruct` (`float32`, LoRA `r=8`, batch size 2–4, max_len 128), peak memory `~2.2 GB`.

## What Requires Cloud GPU (e.g., Google Colab T4/A100)
- Fine-tuning larger 3B–7B models (e.g., `Qwen2.5-3B-Instruct`, `Llama-3.2-3B`, `Mistral-7B`) with QLoRA 4-bit quantization (`bitsandbytes` requires CUDA).
- Training >50M-parameter custom transformers over full multi-hundred-thousand-row datasets (e.g., full ELI5 / SQuAD / Common Voice).
