# Training Guide (MacBook Air M3 & Optional Cloud GPU)

- **Dataset Curation & Streaming**:
  - `python training/prepare_all_domain_dataset.py` (curates, deduplicates, PII-filters, and splits local data)
  - `python training/stream_multi_domain.py` (streams pilot subsets from `openai/gsm8k` & `allenai/ai2_arc` with language detection & token counting)
- **Custom Transformers (Module II)**: `python train_all.py` or `training/train_encoder.py`, `train_decoder.py`, `train_encoder_decoder.py`
- **LoRA Fine-Tuning (Module IV & Multi-Domain)**:
  - `training/train_openfrontier.py --resume auto` (completed `checkpoints/openfrontier/best_adapter`)
  - `training/train_multi_domain.py --config training/configs/multi_domain_mac_m3.yaml` (`cloud_gpu_optional` profile included for 24 GB VRAM GPUs)
