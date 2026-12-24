#!/usr/bin/env python3
"""Fine-tune Offline Model from training/configs/offline.yaml."""
from training.finetune_offline_model import run_advanced_finetuning

if __name__ == "__main__":
    print(run_advanced_finetuning(epochs=2))
