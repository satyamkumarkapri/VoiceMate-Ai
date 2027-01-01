# Training Report

## 1. Completed Local Training Runs
- **OpenFrontier-10K LoRA (`checkpoints/openfrontier/best_adapter`)**:
  - Base Model: `Qwen/Qwen2.5-0.5B-Instruct` (`494,032,768` params) + LoRA (`1,081,344` trainable params, `r=8`, `alpha=16`)
  - Hardware: MacBook Air M3 (`mps`), `198` train / `37` val (`max_seq_len=256`)
  - Duration: `141.67s`, Peak RAM: `470.62 MB`
  - Validation Loss: **`2.2579` -> `1.9325` (`-14.4%`)**, Final Train Loss: `1.9403`
  - Status: **Completed & Integrated** into `FoundationLLMProvider` / `LocalOfflineProvider`.
- **Custom Transformers (`checkpoints/`)**:
  - `encoder_best.pt`, `decoder_best.pt`, `seq2seq_best.pt` trained and verified by `tests/test_six_modules.py`.

## 2. Multi-Domain Dataset v2.0.0 Training Attempt & Hardware Limitation
- **Pipeline**: `training/train_multi_domain.py` + `training/configs/multi_domain_mac_m3.yaml`
- **Dataset**: `datasets/all_domain/` (`7,612` records: `6,089` train / `761` val / `762` test)
- **Observed Hardware Constraint**: During this session, `torch.backends.mps.is_available()` was `False` and free unified RAM was **`3.83 GB` (`77.7%` used)** with local `mongod`, Vite, and `uvicorn` running. Running a `0.5B` parameter backward pass on CPU exceeded `90–180s` due to memory pressure/swap and was stopped safely rather than risking system instability.
- **Recommended Execution**: Run `training/train_multi_domain.py` when `mps` is available with >=6 GB free RAM, or use the `cloud_gpu_optional` profile (`L4 / A10G 24 GB VRAM`) in `training/configs/multi_domain_mac_m3.yaml` for the full `6,089`-sample split.
