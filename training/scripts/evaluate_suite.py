#!/usr/bin/env python3
"""Separate Evaluation Pipelines:
1. Speech Recognition WER (LibriSpeech 20 WAVs + Whisper-tiny)
2. Question Answering Exact Match & F1 (SQuAD subset + Flan-T5-base)
3. RAG Retrieval Recall@5 & MRR (MS MARCO v1.1 subset + all-MiniLM-L6-v2)
"""
import json
import os
import re
import sys
import time
from typing import List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from datasets import load_dataset
import numpy as np
from sentence_transformers import SentenceTransformer
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from services.module1_service.pipeline import engine as m1_engine
from training.stability import get_memory_mb, save_json


def _normalize_eval(s: str) -> List[str]:
    return re.sub(r"[^a-z0-9\s]", "", s.lower()).split()


def _word_error_rate(ref: str, hyp: str) -> float:
    r = _normalize_eval(ref)
    h = _normalize_eval(hyp)
    if not r:
        return 0.0 if not h else 1.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[-1][-1] / len(r)


def evaluate_asr_wer() -> dict:
    with open("datasets/processed/speech/samples.json") as f:
        samples = [s for s in json.load(f) if "file" in s]
    wers, lats = [], []
    details = []
    for s in samples:
        wav_path = os.path.join("datasets/processed/speech/audio", s["file"])
        t0 = time.time()
        hyp = m1_engine.transcribe_audio_file(wav_path)
        lats.append((time.time() - t0) * 1000.0)
        wer = _word_error_rate(s["transcript"], hyp)
        wers.append(wer)
        details.append({"file": s["file"], "ref": s["transcript"], "hyp": hyp, "wer": round(wer, 4)})
    out = {
        "model": "openai/whisper-tiny",
        "samples": len(samples),
        "avg_wer": round(sum(wers) / max(1, len(wers)), 4),
        "avg_latency_ms": round(sum(lats) / max(1, len(lats)), 2),
        "peak_memory_mb": get_memory_mb(),
        "details": details[:5],
    }
    save_json(out, "evaluation/asr_wer_evaluation.json")
    return {k: v for k, v in out.items() if k != "details"}


def evaluate_squad_qa_em_f1(limit: int = 30) -> dict:
    ds = load_dataset("rajpurkar/squad", split=f"validation[:{limit}]")
    tok = AutoTokenizer.from_pretrained("google/flan-t5-base")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
    ems, f1s, lats = [], [], []
    for row in ds:
        prompt = f"Answer briefly using the context.\nContext: {row['context'][:500]}\nQuestion: {row['question']}\nAnswer:"
        t0 = time.time()
        inp = tok(prompt, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            out_ids = model.generate(**inp, max_new_tokens=32, do_sample=False)
        lats.append((time.time() - t0) * 1000.0)
        pred = tok.decode(out_ids[0], skip_special_tokens=True).strip()
        refs = row["answers"]["text"] or [""]
        em = max(float(" ".join(_normalize_eval(pred)) == " ".join(_normalize_eval(r))) for r in refs)
        best_f1 = 0.0
        pt = _normalize_eval(pred)
        for r in refs:
            rt = _normalize_eval(r)
            common = len(set(pt) & set(rt))
            if common > 0:
                p, rec = common / len(pt), common / len(rt)
                best_f1 = max(best_f1, 2 * p * rec / (p + rec))
        ems.append(em)
        f1s.append(best_f1)
    out = {
        "dataset": "rajpurkar/squad_validation",
        "samples": len(ds),
        "exact_match": round(sum(ems) / max(1, len(ems)), 4),
        "f1_score": round(sum(f1s) / max(1, len(f1s)), 4),
        "avg_latency_ms": round(sum(lats) / max(1, len(lats)), 2),
    }
    save_json(out, "evaluation/squad_qa_evaluation.json")
    return out


def evaluate_ms_marco_rag() -> dict:
    with open("datasets/processed/rag_ms_marco/samples.json") as f:
        items = [r for r in json.load(f) if "query" in r]
    emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    corpus = [it["relevant_passage"] for it in items]
    c_emb = emb.encode(corpus, normalize_embeddings=True)
    recalls, mrrs, lats = [], [], []
    for idx, it in enumerate(items):
        t0 = time.time()
        q_emb = emb.encode([it["query"]], normalize_embeddings=True)[0]
        sims = np.dot(c_emb, q_emb)
        top_idx = np.argsort(-sims)[:5].tolist()
        lats.append((time.time() - t0) * 1000.0)
        hit = idx in top_idx
        recalls.append(1.0 if hit else 0.0)
        mrrs.append((1.0 / (top_idx.index(idx) + 1)) if hit else 0.0)
    out = {
        "dataset": "microsoft/ms_marco_v1.1",
        "queries": len(items),
        "recall_at_5": round(sum(recalls) / max(1, len(recalls)), 4),
        "mrr": round(sum(mrrs) / max(1, len(mrrs)), 4),
        "avg_retrieval_latency_ms": round(sum(lats) / max(1, len(lats)), 2),
    }
    save_json(out, "evaluation/ms_marco_rag_evaluation.json")
    return out


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    res = {
        "asr_wer": evaluate_asr_wer(),
        "squad_qa": evaluate_squad_qa_em_f1(limit=30),
        "ms_marco_rag": evaluate_ms_marco_rag(),
    }
    print(json.dumps(res, indent=2))
