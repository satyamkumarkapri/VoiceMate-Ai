#!/usr/bin/env python3
"""Train Decoder-Only Transformer from training/configs/decoder.yaml."""
import argparse
import yaml
from training.train_decoder import train_decoder_experiment

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="training/configs/decoder.yaml")
    args = p.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    print(train_decoder_experiment(run_name="cfg", data_dir=cfg["data_dir"], ckpt_path=cfg["checkpoint_path"], tok_path=cfg["tokenizer_path"], out_path=cfg["output_metrics_path"], epochs=cfg["epochs"], lr=cfg["lr"], batch_size=cfg["batch_size"], grad_accum_steps=cfg["grad_accum_steps"]))
