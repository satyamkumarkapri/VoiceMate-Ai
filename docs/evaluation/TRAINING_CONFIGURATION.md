# Training Configuration

- **Hardware Target**: MacBook Air M3 (16 GB unified memory, macOS ARM64; `mps` auto-detected with CPU fallback)
- **Local Config**: `training/configs/multi_domain_mac_m3.yaml`
  - Base Model: `Qwen/Qwen2.5-0.5B-Instruct` (`checkpoints/offline_lora_best`)
  - Adapter: LoRA (`r=8`, `alpha=16`, `dropout=0.05`, `target_modules=["q_proj", "v_proj"]`)
  - Optimizer: `AdamW` (`lr=2e-4`, `weight_decay=0.01`, gradient clipping `1.0`)
  - Batching: `batch_size=1`, `gradient_accumulation_steps=4`, `max_seq_len=128`
  - Safety Guards: `max_ram_percent=88.0`, `min_free_disk_gb=5.0`, checkpointing + `trainer_state.pt` resume state
- **Optional Cloud GPU Config (`cloud_gpu_optional` in YAML)**:
  - Recommended GPU: `L4 / A10G (24 GB VRAM)`
  - Full Split: `6,089` train samples at `max_seq_len=1024`, `batch_size=4`, `grad_accum=8`
