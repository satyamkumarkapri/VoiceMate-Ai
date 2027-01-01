# Module V — Fine-Tuning & Adaptation

## 1. Definition
Module V examines how pretrained foundation models are adapted to downstream tasks and domains: Prompting (ICL), RAG, Full Fine-Tuning, PEFT, LoRA, QLoRA, Bottleneck Adapters, Post-Training Quantization, dataset quality/provenance auditing, checkpointed resumable training, alignment theory (RLHF, PPO, DPO, RLAIF), and rigorous base-vs-fine-tuned evaluation.

## 2. Hardware-Aware Engineering (CPU Laptop vs Optional Cloud GPU)
- **Local Machine:** AMD Ryzen 7 5825U (16 logical CPUs), 16 GB RAM, `torch 2.15.0+cpu`, `CUDA: False`.
- **Separate Configs:**
  - Local CPU: [local_cpu_ryzen.yaml](file:///d:/GenAi%20Project/VoiceMate-Ai/training/configs/local_cpu_ryzen.yaml) (no 4-bit QLoRA, small batch=1, grad accum=4, `max_seq_len=192`).
  - Apple Silicon CPU/MPS: [openfrontier_mac_m3.yaml](file:///d:/GenAi%20Project/VoiceMate-Ai/training/configs/openfrontier_mac_m3.yaml).
  - Optional Google Colab CUDA GPU: [openfrontier_colab_gpu.yaml](file:///d:/GenAi%20Project/VoiceMate-Ai/training/configs/openfrontier_colab_gpu.yaml) (`qlora` NF4 4-bit gated strictly behind `require_cuda: true`).

## 3. Implementation
- **Lab Engine:** [module5_lab.py](file:///d:/GenAi%20Project/VoiceMate-Ai/services/labs_service/module5_lab.py)
- **Existing Training Scripts:** [train_openfrontier.py](file:///d:/GenAi%20Project/VoiceMate-Ai/training/train_openfrontier.py), [finetune_lora.py](file:///d:/GenAi%20Project/VoiceMate-Ai/ml/module4/finetune_lora.py)
- **Frontend:** [FineTuningLabPage.tsx](file:///d:/GenAi%20Project/VoiceMate-Ai/frontend/src/pages/FineTuningLabPage.tsx)
- **Verified Disk Artifacts:**
  - `datasets/manifests/openfrontier_manifest.json` (`aimar00/OpenFrontier-10K`, MIT License, 10,051 raw rows).
  - `reports/openfrontier_dataset_audit.json` (8,624 valid clean rows after removing 1,427 duplicates/short entries).
  - `evaluation/model_comparison.json` (Base Qwen2.5-0.5B vs LoRA adapter `checkpoints/offline_lora_best/`):
    - ROUGE-1: `0.2154 → 0.5358`
    - Meaning Preservation: `0.5955 → 0.7463`
    - Avg CPU Latency: `3030.66 ms → 3041.38 ms`
  - `data/results/module4_training_metrics.json`: LoRA (`r=8, alpha=16`), 40 train / 20 held-out, train loss `2.6564 → 2.2446`.

## 4. Honest Alignment Labeling
RLHF, PPO, DPO, and RLAIF are implemented as **conceptual educational modules plus a real interactive DPO loss math calculator** (`L_DPO = -log σ(β((log π(y_w) - log π_ref(y_w)) - (log π(y_l) - log π_ref(y_l))))`). VoiceMate AI explicitly does **not** claim to have trained a full RLHF/PPO/DPO model on this CPU laptop.

## 5. Demonstration Steps & Viva Q&A
1. Open **Labs → V · Fine-Tuning**.
2. Test **Memory / VRAM Estimator**: compare `7B QLoRA` (CUDA required) vs `0.5B LoRA FP16` (feasible on 16 GB laptop).
3. Click **Fresh Run (+6 steps)** then **Resume Checkpoint (+6 steps)** on the **Real Resumable PyTorch LoRA Smoke Proof** to prove optimizer + adapter state recovery (`resumed_from_checkpoint: true`).
4. Inspect the **OpenFrontier-10K** audit counts, **Base vs Fine-Tuned** table, and test **DPO Loss Calculator**.
- **Q1: Why choose LoRA over Full Fine-Tuning on a laptop?**  
  *A:* Full FT keeps gradients + AdamW states for 100% of parameters (~12–16 bytes/param). LoRA freezes base weights `W` and learns tiny rank-`r` matrices `A, B`, slashing optimizer/gradient memory dramatically.
- **Q2: Why can't QLoRA (bitsandbytes NF4) run on this laptop?**  
  *A:* Standard `bitsandbytes` 4-bit NF4 kernels require NVIDIA CUDA GPUs; therefore QLoRA is isolated inside `openfrontier_colab_gpu.yaml`.
- **Q3: When should you choose RAG over Fine-Tuning?**  
  *A:* Use RAG for changing private facts requiring citations; use fine-tuning to adapt output tone, format, style, or compact task behavior.
