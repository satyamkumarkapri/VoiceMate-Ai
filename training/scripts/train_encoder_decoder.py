#!/usr/bin/env python3
"""Train Encoder-Decoder Transformer from training/configs/encoder_decoder.yaml."""
import argparse
import yaml
from training.train_encoder_decoder import train_seq2seq_experiment

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="training/configs/encoder_decoder.yaml")
    args = p.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    print(train_seq2seq_experiment(run_name="cfg", data_dir=cfg["data_dir"], ckpt_path=cfg["checkpoint_path"], tok_path=cfg["tokenizer_path"], out_path=cfg["output_metrics_path"], epochs=cfg["epochs"], lr=cfg["lr"], batch_size=cfg["batch_size"]))
