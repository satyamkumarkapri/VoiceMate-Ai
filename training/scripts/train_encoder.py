#!/usr/bin/env python3
"""Train Encoder-Only Transformer from training/configs/encoder.yaml with --resume."""
import argparse
import yaml
from training.scripts.train_from_config import train_encoder_with_resume

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="training/configs/encoder.yaml")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    print(train_encoder_with_resume(cfg, resume=args.resume))
