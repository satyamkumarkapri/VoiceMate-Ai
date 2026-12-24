#!/usr/bin/env python3
"""Benchmark model loading time, inference latency, throughput, and memory consumption."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from peft import PeftModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ml.module2.models import DecoderLMTransformer, EncoderClassifierTransformer, EncoderDecoderSimplifier
from ml.module2.tokenizer import EducationalTokenizer
from services.shared.config import get_settings
from training.stability import get_memory_mb, save_json


def benchmark_all() -> dict:
    results = {}

    # 1. Encoder-Only
    t0 = time.time()
    ckpt = torch.load("checkpoints/encoder_best.pt", map_location="cpu")
    tok = EducationalTokenizer.load("checkpoints/encoder_tokenizer.json")
    enc = EncoderClassifierTransformer(**ckpt["config"])
    enc.load_state_dict(ckpt["state_dict"])
    enc.eval()
    load_ms = (time.time() - t0) * 1000.0
    ids = torch.tensor([tok.pad(tok.encode("What is photosynthesis?", max_len=ckpt["config"]["max_len"]), ckpt["config"]["max_len"])], dtype=torch.long)
    t1 = time.time()
    with torch.no_grad():
        for _ in range(50):
            enc(ids)
    lat_ms = ((time.time() - t1) / 50.0) * 1000.0
    results["encoder_only"] = {
        "parameters": sum(p.numel() for p in enc.parameters()),
        "load_time_ms": round(load_ms, 2),
        "inference_latency_ms": round(lat_ms, 3),
        "throughput_samples_per_sec": round(1000.0 / max(1e-3, lat_ms), 1),
        "memory_mb": get_memory_mb(),
    }

    # 2. Decoder-Only
    t0 = time.time()
    ckpt_d = torch.load("checkpoints/decoder_best.pt", map_location="cpu")
    tok_d = EducationalTokenizer.load("checkpoints/decoder_tokenizer.json")
    dec = DecoderLMTransformer(**ckpt_d["config"])
    dec.load_state_dict(ckpt_d["state_dict"])
    dec.eval()
    load_ms = (time.time() - t0) * 1000.0
    ids_d = torch.tensor([tok_d.encode("What is photosynthesis", max_len=dec.max_len, add_eos=False)], dtype=torch.long)
    t1 = time.time()
    dec.generate(ids_d, max_new_tokens=20)
    lat_ms = (time.time() - t1) * 1000.0
    results["decoder_only"] = {
        "parameters": sum(p.numel() for p in dec.parameters()),
        "load_time_ms": round(load_ms, 2),
        "inference_latency_ms_20tok": round(lat_ms, 2),
        "throughput_tokens_per_sec": round(20.0 / max(1e-3, lat_ms / 1000.0), 1),
        "memory_mb": get_memory_mb(),
    }

    # 3. Encoder-Decoder
    t0 = time.time()
    ckpt_s = torch.load("checkpoints/seq2seq_best.pt", map_location="cpu")
    tok_s = EducationalTokenizer.load("checkpoints/seq2seq_tokenizer.json")
    s2s = EncoderDecoderSimplifier(**ckpt_s["config"])
    s2s.load_state_dict(ckpt_s["state_dict"])
    s2s.eval()
    load_ms = (time.time() - t0) * 1000.0
    ids_s = torch.tensor([tok_s.pad(tok_s.encode("Mitochondria synthesize ATP.", max_len=s2s.max_len), s2s.max_len)], dtype=torch.long)
    t1 = time.time()
    s2s.simplify(ids_s, max_new_tokens=20)
    lat_ms = (time.time() - t1) * 1000.0
    results["encoder_decoder"] = {
        "parameters": sum(p.numel() for p in s2s.parameters()),
        "load_time_ms": round(load_ms, 2),
        "inference_latency_ms_20tok": round(lat_ms, 2),
        "throughput_tokens_per_sec": round(20.0 / max(1e-3, lat_ms / 1000.0), 1),
        "memory_mb": get_memory_mb(),
    }

    # 4. Offline Qwen2.5-0.5B + LoRA
    settings = get_settings()
    if os.path.exists(settings.OFFLINE_MODEL_LOCAL_DIR):
        t0 = time.time()
        q_tok = AutoTokenizer.from_pretrained(settings.OFFLINE_MODEL_LOCAL_DIR, local_files_only=True)
        q_base = AutoModelForCausalLM.from_pretrained(settings.OFFLINE_MODEL_LOCAL_DIR, local_files_only=True)
        q_model = PeftModel.from_pretrained(q_base, "checkpoints/offline_lora_best", local_files_only=True) if os.path.exists("checkpoints/offline_lora_best") else q_base
        q_model.eval()
        load_ms = (time.time() - t0) * 1000.0
        q_inp = q_tok("Simplify: Photosynthesis makes glucose.", return_tensors="pt")
        t1 = time.time()
        with torch.no_grad():
            q_model.generate(**q_inp, max_new_tokens=20, do_sample=False, pad_token_id=q_tok.eos_token_id)
        lat_ms = (time.time() - t1) * 1000.0
        results["offline_qwen_lora"] = {
            "parameters": sum(p.numel() for p in q_model.parameters()),
            "load_time_ms": round(load_ms, 2),
            "inference_latency_ms_20tok": round(lat_ms, 2),
            "throughput_tokens_per_sec": round(20.0 / max(1e-3, lat_ms / 1000.0), 1),
            "memory_mb": get_memory_mb(),
        }

    os.makedirs("evaluation/results", exist_ok=True)
    save_json(results, "evaluation/results/benchmark_report.json")
    return results


if __name__ == "__main__":
    print(json.dumps(benchmark_all(), indent=2))
