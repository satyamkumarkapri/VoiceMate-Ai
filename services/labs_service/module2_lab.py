"""Module II — Foundations of Generative Models (Real PyTorch Attention, Logits, Decoding, Architecture Lab).

Every attention matrix, Q/K/V slice, logit, softmax distribution, and generation sample comes
DIRECTLY from the actual trained PyTorch checkpoints on disk (`checkpoints/encoder_best.pt`,
`checkpoints/decoder_best.pt`, `checkpoints/seq2seq_best.pt`). ZERO fake outputs.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional

try:
    import torch
    import torch.nn.functional as F
    from ml.module2.models import (
        DecoderLMTransformer,
        EncoderClassifierTransformer,
        EncoderDecoderSimplifier,
    )
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    DecoderLMTransformer = None  # type: ignore[assignment,misc]
    EncoderClassifierTransformer = None  # type: ignore[assignment,misc]
    EncoderDecoderSimplifier = None  # type: ignore[assignment,misc]

from ml.module2.tokenizer import EducationalTokenizer

_no_grad = torch.no_grad if torch is not None else (lambda: (lambda fn: fn))

_cache: Dict[str, Any] = {}


def _load_models():
    if "encoder" not in _cache and os.path.exists("checkpoints/encoder_best.pt") and os.path.exists("checkpoints/encoder_tokenizer.json"):
        ckpt = torch.load("checkpoints/encoder_best.pt", map_location="cpu", weights_only=False)
        tok = EducationalTokenizer.load("checkpoints/encoder_tokenizer.json")
        m = EncoderClassifierTransformer(**ckpt["config"])
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        _cache["encoder"] = (m, tok, ckpt["classes"], ckpt["config"])

    if "decoder" not in _cache and os.path.exists("checkpoints/decoder_best.pt") and os.path.exists("checkpoints/decoder_tokenizer.json"):
        ckpt = torch.load("checkpoints/decoder_best.pt", map_location="cpu", weights_only=False)
        tok = EducationalTokenizer.load("checkpoints/decoder_tokenizer.json")
        m = DecoderLMTransformer(**ckpt["config"])
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        _cache["decoder"] = (m, tok, ckpt["config"])

    if "seq2seq" not in _cache and os.path.exists("checkpoints/seq2seq_best.pt") and os.path.exists("checkpoints/seq2seq_tokenizer.json"):
        ckpt = torch.load("checkpoints/seq2seq_best.pt", map_location="cpu", weights_only=False)
        tok = EducationalTokenizer.load("checkpoints/seq2seq_tokenizer.json")
        m = EncoderDecoderSimplifier(**ckpt["config"])
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        _cache["seq2seq"] = (m, tok, ckpt["config"])

    return _cache


def _safe_float_matrix(tensor: torch.Tensor, max_rows: int = 16, max_cols: int = 16) -> List[List[Optional[float]]]:
    t = tensor[:max_rows, :max_cols]
    out: List[List[Optional[float]]] = []
    for row in t.tolist():
        out.append([None if (isinstance(v, float) and (math.isinf(v) or math.isnan(v))) else round(float(v), 4) for v in row])
    return out


@_no_grad()
def inspect_next_token_prediction(
    prompt: str,
    steps: int = 5,
    top_k_display: int = 8,
    temperature: float = 0.8,
    top_k_sample: int = 20,
    top_p: float = 0.9,
    greedy: bool = True,
) -> Dict[str, Any]:
    """Run step-by-step autoregressive prediction returning real logits, softmax probabilities & selection."""
    models = _load_models()
    if "decoder" not in models:
        raise RuntimeError("Decoder checkpoint checkpoints/decoder_best.pt not found.")
    model, tok, cfg = models["decoder"]

    ids = tok.encode(prompt, max_len=max(4, model.max_len - steps), add_eos=False)
    seq = torch.tensor([ids], dtype=torch.long)
    step_records = []

    for step_idx in range(max(1, min(steps, 16))):
        ctx = seq[:, -model.max_len :]
        raw_logits = model(ctx)[0, -1, :]
        scaled_logits = raw_logits / max(temperature, 1e-5)
        probs = F.softmax(scaled_logits, dim=-1)

        k_disp = min(max(3, top_k_display), probs.size(0))
        top_probs, top_idxs = torch.topk(probs, k_disp)
        candidates = [
            {
                "token_id": int(idx.item()),
                "token": tok.id_to_token.get(int(idx.item()), "<unk>"),
                "raw_logit": round(float(raw_logits[idx].item()), 4),
                "scaled_logit": round(float(scaled_logits[idx].item()), 4),
                "probability": round(float(p.item()), 5),
            }
            for p, idx in zip(top_probs, top_idxs)
        ]

        # Entropy of full distribution (uncertainty indicator)
        log_probs = torch.log(probs.clamp(min=1e-12))
        entropy = float(-(probs * log_probs).sum().item())

        if greedy or temperature <= 1e-4:
            chosen_id = int(raw_logits.argmax().item())
            strategy = "greedy"
        else:
            filt_logits = scaled_logits.clone()
            if top_k_sample > 0:
                kk = min(top_k_sample, filt_logits.size(0))
                kv, _ = torch.topk(filt_logits, kk)
                filt_logits[filt_logits < kv[-1]] = float("-inf")
            if 0.0 < top_p < 1.0:
                s_logits, s_idx = torch.sort(filt_logits, descending=True)
                cum = torch.cumsum(F.softmax(s_logits, dim=-1), dim=-1)
                mask = cum > top_p
                mask[1:] = mask[:-1].clone()
                mask[0] = False
                s_logits[mask] = float("-inf")
                filt_logits = torch.full_like(filt_logits, float("-inf")).scatter(0, s_idx, s_logits)
            samp_probs = F.softmax(filt_logits, dim=-1)
            chosen_id = int(torch.multinomial(samp_probs, 1).item())
            strategy = "nucleus_topk_sampling"

        chosen_tok = tok.id_to_token.get(chosen_id, "<unk>")
        step_records.append(
            {
                "step": step_idx + 1,
                "context_tail": [tok.id_to_token.get(int(i), "<unk>") for i in ctx[0].tolist()[-10:]],
                "chosen_token_id": chosen_id,
                "chosen_token": chosen_tok,
                "chosen_probability": round(float(probs[chosen_id].item()), 5),
                "entropy_nats": round(entropy, 4),
                "strategy": strategy,
                "top_candidates": candidates,
            }
        )
        seq = torch.cat([seq, torch.tensor([[chosen_id]], dtype=torch.long)], dim=1)
        if chosen_id == 3:  # <eos>
            break

    return {
        "model": "DecoderLMTransformer (checkpoints/decoder_best.pt)",
        "vocab_size": int(cfg["vocab_size"]),
        "d_model": int(cfg["d_model"]),
        "n_layers": int(cfg["n_layers"]),
        "n_heads": int(cfg["n_heads"]),
        "prompt": prompt,
        "generated_continuation": tok.decode(seq[0].tolist()),
        "steps": step_records,
    }


@_no_grad()
def visualize_attention(
    text: str,
    model_type: str = "encoder",
    layer_index: int = 0,
    target_text: str = "the answer is",
) -> Dict[str, Any]:
    """Extract REAL Q, K, V, dot-product scores, scaled scores, and softmax attention weights."""
    models = _load_models()
    lookup_key = "seq2seq" if model_type == "seq2seq_cross" else model_type
    if lookup_key not in models:
        raise RuntimeError(f"Checkpoint for '{model_type}' is not available.")

    if model_type == "encoder":
        model, tok, _, cfg = models["encoder"]
        raw_ids = tok.encode(text, max_len=min(16, int(cfg.get("max_len", 48))))
        ids = torch.tensor([raw_ids], dtype=torch.long)
        tokens = [tok.id_to_token.get(i, "<unk>") for i in raw_ids]
        pad_mask = ids == 0
        x = model.pos_enc(model.token_emb(ids))
        l_idx = max(0, min(layer_index, len(model.layers) - 1))
        for i, layer in enumerate(model.layers):
            if i == l_idx:
                _, details = layer.attn(x, x, x, key_padding_mask=pad_mask, return_details=True)
                x = layer(x, padding_mask=pad_mask)
                break
            x = layer(x, padding_mask=pad_mask)
        attn_mode = "bidirectional_self_attention"
        mask_applied = "padding_mask_only"
        query_tokens, key_tokens = tokens, tokens

    elif model_type == "decoder":
        model, tok, cfg = models["decoder"]
        raw_ids = tok.encode(text, max_len=min(16, int(cfg.get("max_len", 128))), add_eos=False)
        ids = torch.tensor([raw_ids], dtype=torch.long)
        tokens = [tok.id_to_token.get(i, "<unk>") for i in raw_ids]
        pad_mask = ids == 0
        x = model.pos_enc(model.token_emb(ids))
        l_idx = max(0, min(layer_index, len(model.layers) - 1))
        for i, layer in enumerate(model.layers):
            if i == l_idx:
                _, details = layer.self_attn(
                    x, x, x, attn_mask=model.causal_mask, key_padding_mask=pad_mask, return_details=True
                )
                x = layer(x, causal_mask=model.causal_mask, padding_mask=pad_mask)
                break
            x = layer(x, causal_mask=model.causal_mask, padding_mask=pad_mask)
        attn_mode = "causal_masked_self_attention"
        mask_applied = "upper_triangular_causal_mask (-inf prevents attending to future tokens)"
        query_tokens, key_tokens = tokens, tokens

    elif model_type == "seq2seq_cross":
        model, tok, cfg = models["seq2seq"]
        src_ids_list = tok.encode(text, max_len=min(16, int(cfg.get("max_len", 128))))
        tgt_ids_list = tok.encode(target_text, max_len=min(12, int(cfg.get("max_len", 128))), add_eos=False)
        src_ids = torch.tensor([src_ids_list], dtype=torch.long)
        tgt_ids = torch.tensor([tgt_ids_list], dtype=torch.long)
        query_tokens = [tok.id_to_token.get(i, "<unk>") for i in tgt_ids_list]
        key_tokens = [tok.id_to_token.get(i, "<unk>") for i in src_ids_list]
        mem, src_pad_mask = model.encode(src_ids)
        tgt_pad_mask = tgt_ids == 0
        dec = model.pos_enc(model.tgt_emb(tgt_ids))
        l_idx = max(0, min(layer_index, len(model.decoder_layers) - 1))
        for i, layer in enumerate(model.decoder_layers):
            if i == l_idx:
                dec_sa = layer.norm1(dec + layer.self_attn(dec, dec, dec, attn_mask=model.causal_mask, key_padding_mask=tgt_pad_mask))
                _, details = layer.cross_attn(dec_sa, mem, mem, key_padding_mask=src_pad_mask, return_details=True)
                break
            dec = layer(dec, mem, causal_mask=model.causal_mask, tgt_pad_mask=tgt_pad_mask, src_pad_mask=src_pad_mask)
        attn_mode = "encoder_decoder_cross_attention"
        mask_applied = "source_padding_mask (decoder queries attend to encoder keys/values)"
    else:
        raise ValueError("model_type must be 'encoder', 'decoder', or 'seq2seq_cross'.")

    head_dim = details["q"].size(-1)
    n_heads = details["q"].size(1)
    heads_out = []
    for h in range(n_heads):
        heads_out.append(
            {
                "head": h,
                "q_sample": _safe_float_matrix(details["q"][0, h], max_rows=8, max_cols=6),
                "k_sample": _safe_float_matrix(details["k"][0, h], max_rows=8, max_cols=6),
                "v_sample": _safe_float_matrix(details["v"][0, h], max_rows=8, max_cols=6),
                "raw_dot_scores": _safe_float_matrix(details["raw_scores"][0, h]),
                "scaled_scores": _safe_float_matrix(details["scaled_scores"][0, h]),
                "attention_weights": _safe_float_matrix(details["weights"][0, h]),
            }
        )

    return {
        "model_type": model_type,
        "attention_mode": attn_mode,
        "mask_applied": mask_applied,
        "layer_index": l_idx,
        "n_layers": int(cfg["n_layers"]),
        "n_heads": n_heads,
        "d_model": int(cfg["d_model"]),
        "head_dim": head_dim,
        "scaling_factor": round(math.sqrt(head_dim), 4),
        "formula": "Attention(Q, K, V) = softmax((Q @ K^T) / sqrt(d_k) + M) @ V",
        "query_tokens": query_tokens,
        "key_tokens": key_tokens,
        "heads": heads_out,
    }


@_no_grad()
def inspect_architecture_trace(text: str, model_type: str = "encoder") -> Dict[str, Any]:
    """Trace actual tensor shapes, layer stats (mean/std/norm), positional encoding & param counts."""
    models = _load_models()
    if model_type not in models:
        raise RuntimeError(f"Model '{model_type}' checkpoint missing.")
    bundle = models[model_type]
    model = bundle[0]
    tok = bundle[1]
    cfg = bundle[-1]

    def _stats(t: torch.Tensor) -> Dict[str, Any]:
        return {
            "shape": list(t.shape),
            "mean": round(float(t.mean().item()), 5),
            "std": round(float(t.std().item()), 5),
            "l2_norm": round(float(t.norm().item()), 4),
        }

    total_params = sum(p.numel() for p in model.parameters())
    ids_list = tok.encode(text, max_len=min(16, int(cfg.get("max_len", 48))))
    ids = torch.tensor([ids_list], dtype=torch.long)
    tokens = [tok.id_to_token.get(i, "<unk>") for i in ids_list]

    stages: List[Dict[str, Any]] = []
    if model_type == "encoder":
        emb = model.token_emb(ids)
        stages.append({"stage": "Token Embedding", "description": "Maps token IDs to dense vectors.", **_stats(emb)})
        pe = model.pos_enc.pe[:, : emb.size(1)]
        pos_out = emb + pe
        stages.append({"stage": "Sinusoidal Positional Encoding", "description": "Adds sin/cos position signals.", **_stats(pos_out)})
        x = pos_out
        pad_mask = ids == 0
        for idx, layer in enumerate(model.layers):
            attn_out = layer.attn(x, x, x, key_padding_mask=pad_mask)
            n1 = layer.norm1(x + attn_out)
            ffn_out = layer.ffn(n1)
            x = layer.norm2(n1 + ffn_out)
            stages.append({
                "stage": f"Encoder Block {idx+1} — Self-Attn + Residual + LayerNorm",
                "description": "Bidirectional multi-head attention followed by residual add & LayerNorm.",
                **_stats(n1),
            })
            stages.append({
                "stage": f"Encoder Block {idx+1} — FFN ({cfg['d_model']}→{cfg['d_ff']}→{cfg['d_model']}) + LayerNorm",
                "description": "Position-wise GELU feed-forward network with residual connection.",
                **_stats(x),
            })
        logits = model.classifier(x.mean(dim=1))
        stages.append({"stage": "Mean Pooling + Classifier Head", "description": "Projects sequence representation to class logits.", **_stats(logits)})

    elif model_type == "decoder":
        emb = model.token_emb(ids)
        stages.append({"stage": "Token Embedding", "description": "Dense token lookup.", **_stats(emb)})
        x = emb + model.pos_enc.pe[:, : emb.size(1)]
        stages.append({"stage": "Positional Encoding", "description": "Encodes token order.", **_stats(x)})
        pad_mask = ids == 0
        for idx, layer in enumerate(model.layers):
            sa = layer.self_attn(x, x, x, attn_mask=model.causal_mask, key_padding_mask=pad_mask)
            n1 = layer.norm1(x + sa)
            ffn = layer.ffn(n1)
            x = layer.norm2(n1 + ffn)
            stages.append({"stage": f"Decoder Block {idx+1} — Causal Self-Attn + LN", "description": "Masked so tokens only see past/current tokens.", **_stats(n1)})
            stages.append({"stage": f"Decoder Block {idx+1} — FFN + LN", "description": "GELU nonlinear transform + residual.", **_stats(x)})
        logits = model.lm_head(model.norm(x))
        stages.append({"stage": "Final LayerNorm + LM Head", "description": "Projects each position to vocabulary logits.", **_stats(logits)})

    else:  # seq2seq
        mem, src_pad_mask = model.encode(ids)
        stages.append({"stage": "Encoder Stack Output (Memory)", "description": "Contextual source embeddings for cross-attention.", **_stats(mem)})
        tgt_ids = torch.tensor([tok.encode("the answer is", max_len=8, add_eos=False)], dtype=torch.long)
        dec = model.tgt_emb(tgt_ids) + model.pos_enc.pe[:, : tgt_ids.size(1)]
        stages.append({"stage": "Decoder Target Embedding + PosEnc", "description": "Target prefix vectors.", **_stats(dec)})
        for idx, layer in enumerate(model.decoder_layers):
            d1 = layer.norm1(dec + layer.self_attn(dec, dec, dec, attn_mask=model.causal_mask))
            d2 = layer.norm2(d1 + layer.cross_attn(d1, mem, mem, key_padding_mask=src_pad_mask))
            dec = layer.norm3(d2 + layer.ffn(d2))
            stages.append({"stage": f"Decoder Block {idx+1} — Cross-Attention (Q=Dec, K/V=Enc)", "description": "Aligns generated tokens with source sentence.", **_stats(d2)})
            stages.append({"stage": f"Decoder Block {idx+1} — FFN + LN", "description": "Refines cross-attended representation.", **_stats(dec)})
        logits = model.lm_head(model.norm(dec))
        stages.append({"stage": "LM Head Logits", "description": "Vocabulary scores for next simplified token.", **_stats(logits)})

    return {
        "model_type": model_type,
        "tokens": tokens,
        "config": cfg,
        "total_parameters": total_params,
        "component_breakdown": {
            "embedding_params": sum(p.numel() for n, p in model.named_parameters() if "emb" in n),
            "attention_params": sum(p.numel() for n, p in model.named_parameters() if "attn" in n),
            "ffn_params": sum(p.numel() for n, p in model.named_parameters() if "ffn" in n),
            "norm_and_head_params": sum(p.numel() for n, p in model.named_parameters() if ("norm" in n or "head" in n or "classifier" in n)),
        },
        "stages": stages,
    }


@_no_grad()
def compare_architectures(text: str) -> Dict[str, Any]:
    """Compare BERT-style (Encoder), GPT-style (Decoder), and T5-style (Encoder-Decoder) live."""
    models = _load_models()
    comparison = [
        {
            "family": "Encoder-Only (BERT style)",
            "voicemate_model": "EncoderClassifierTransformer",
            "attention_mask": "Bidirectional (sees entire input)",
            "training_objective": "MLM / Supervised Classification",
            "best_use_cases": ["Intent classification", "Sentiment/NER", "Dense retrieval embeddings"],
            "limitations": ["Not naturally suited for autoregressive open-ended generation"],
            "checkpoint_ready": "encoder" in models,
            "live_output": None,
        },
        {
            "family": "Decoder-Only (GPT style)",
            "voicemate_model": "DecoderLMTransformer",
            "attention_mask": "Causal / Lower-triangular (left-to-right only)",
            "training_objective": "Next-token prediction (CLM)",
            "best_use_cases": ["Chatbots", "Code & essay generation", "In-context few-shot prompting"],
            "limitations": ["Token-by-token generation latency", "Can hallucinate without grounding"],
            "checkpoint_ready": "decoder" in models,
            "live_output": None,
        },
        {
            "family": "Encoder-Decoder (T5 style)",
            "voicemate_model": "EncoderDecoderSimplifier",
            "attention_mask": "Bidirectional encoder + Causal decoder + Cross-attention",
            "training_objective": "Sequence-to-sequence conditional generation",
            "best_use_cases": ["Translation", "Text simplification", "Abstractive summarization"],
            "limitations": ["Higher architectural complexity than single-stack decoder"],
            "checkpoint_ready": "seq2seq" in models,
            "live_output": None,
        },
    ]

    if "encoder" in models:
        m, tok, classes, cfg = models["encoder"]
        ml = int(cfg.get("max_len", 48))
        ids = torch.tensor([tok.pad(tok.encode(text, max_len=ml), ml)], dtype=torch.long)
        probs = F.softmax(m(ids)[0], dim=-1)
        idx = int(probs.argmax().item())
        comparison[0]["live_output"] = {
            "predicted_class": classes[idx],
            "confidence": round(float(probs[idx].item()), 4),
            "parameters": sum(p.numel() for p in m.parameters()),
        }
    if "decoder" in models:
        m, tok, cfg = models["decoder"]
        ids = torch.tensor([tok.encode(text, max_len=m.max_len, add_eos=False)], dtype=torch.long)
        out = m.generate(ids, max_new_tokens=20, greedy=True)
        comparison[1]["live_output"] = {
            "generated_text": tok.decode(out[0].tolist()),
            "parameters": sum(p.numel() for p in m.parameters()),
        }
    if "seq2seq" in models:
        m, tok, cfg = models["seq2seq"]
        ids = torch.tensor([tok.pad(tok.encode(text, max_len=m.max_len), m.max_len)], dtype=torch.long)
        out = m.simplify(ids, max_new_tokens=24)
        comparison[2]["live_output"] = {
            "simplified_text": tok.decode(out[0].tolist()),
            "parameters": sum(p.numel() for p in m.parameters()),
        }

    return {"input_text": text, "architectures": comparison}


@_no_grad()
def decoding_playground(
    prompt: str,
    max_new_tokens: int = 24,
    temperature: float = 0.8,
    top_k: int = 20,
    top_p: float = 0.9,
) -> Dict[str, Any]:
    """Run Greedy, Low-Temp, Balanced, High-Temp, and Custom decoding side-by-side on DecoderLMTransformer."""
    models = _load_models()
    if "decoder" not in models:
        raise RuntimeError("Decoder checkpoint checkpoints/decoder_best.pt missing.")
    model, tok, _ = models["decoder"]
    ids = torch.tensor([tok.encode(prompt, max_len=max(4, model.max_len - max_new_tokens), add_eos=False)], dtype=torch.long)
    prompt_len = ids.size(1)

    presets = [
        {"label": "Greedy (argmax)", "greedy": True, "temperature": 0.0, "top_k": 0, "top_p": 1.0},
        {"label": "Focused (T=0.3, top_k=10)", "greedy": False, "temperature": 0.3, "top_k": 10, "top_p": 0.85},
        {"label": "Balanced (T=0.8, top_k=20, top_p=0.9)", "greedy": False, "temperature": 0.8, "top_k": 20, "top_p": 0.9},
        {"label": "Creative (T=1.4, top_p=0.95)", "greedy": False, "temperature": 1.4, "top_k": 0, "top_p": 0.95},
        {"label": f"Custom (T={temperature}, k={top_k}, p={top_p})", "greedy": False, "temperature": temperature, "top_k": top_k, "top_p": top_p},
    ]

    results = []
    for p in presets:
        torch.manual_seed(42)  # reproducible educational comparison
        out = model.generate(
            ids,
            max_new_tokens=max_new_tokens,
            temperature=max(p["temperature"], 0.05),
            top_k=p["top_k"],
            top_p=p["top_p"],
            greedy=p["greedy"],
        )
        new_ids = out[0, prompt_len:].tolist()
        new_tokens = [tok.id_to_token.get(int(i), "<unk>") for i in new_ids]
        unique_ratio = round(len(set(new_tokens)) / max(1, len(new_tokens)), 3)
        results.append(
            {
                **p,
                "full_text": tok.decode(out[0].tolist()),
                "new_tokens": new_tokens,
                "generated_count": len(new_tokens),
                "unique_token_ratio": unique_ratio,
            }
        )

    return {
        "prompt": prompt,
        "model": "DecoderLMTransformer (checkpoints/decoder_best.pt)",
        "seed": 42,
        "comparisons": results,
    }


def get_training_lifecycle() -> Dict[str, Any]:
    """Return real training curves from disk + structured lifecycle & hallucination explanation."""
    curves: Dict[str, Any] = {}
    files = {
        "encoder_optimized": "experiments/encoder_optimized.json",
        "encoder_baseline": "data/results/module2_encoder_metrics.json",
        "decoder": "data/results/module2_decoder_metrics.json",
        "seq2seq": "data/results/module2_seq2seq_metrics.json",
        "lora_offline": "data/results/module4_training_metrics.json",
    }
    for key, path in files.items():
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    d = json.load(f)
                hist = d.get("history") or d.get("training_curve") or []
                curves[key] = {
                    "source_file": path,
                    "architecture": d.get("architecture") or d.get("base_model") or key,
                    "history": hist,
                    "final_metrics": {
                        k: v for k, v in d.items()
                        if k not in ("history", "training_curve", "confusion_matrix", "samples", "per_class_metrics")
                    },
                }
            except Exception:
                pass

    stages = [
        {"stage": "1. Pre-training", "description": "Self-supervised next-token or masked-language prediction over huge corpora to learn syntax, facts, and representations.", "cost": "Very high (thousands of GPU hours)", "voicemate_note": "Reuses Apache-2.0 pretrained weights (Flan-T5, Qwen2.5-0.5B) + small custom PyTorch demos trained from scratch on CPU."},
        {"stage": "2. Fine-tuning (SFT / LoRA)", "description": "Supervised training on curated instruction/response pairs to specialize tone, formatting, and domain behavior.", "cost": "Low–Moderate (minutes to hours with LoRA)", "voicemate_note": "Custom PyTorch models trained on SciQ/SQuAD/GSM8K; Qwen2.5 adapted with PEFT LoRA (r=8)."},
        {"stage": "3. Alignment (RLHF / DPO / RLAIF)", "description": "Shapes model preferences toward helpfulness, honesty, and harmlessness using human or AI preference pairs.", "cost": "Moderate–High", "voicemate_note": "Explored conceptually in Module V (NOT claimed as full RLHF trained locally)."},
        {"stage": "4. Scaling & Compute Trade-offs", "description": "Neural scaling laws relate loss smoothly to model parameters, dataset tokens, and compute—with diminishing returns if data quality lags.", "cost": "Hardware-bound", "voicemate_note": "On 16GB CPU laptops, retrieval (RAG) + small specialized models outperform brute-force scaling."},
        {"stage": "5. Limitations & Hallucinations", "description": "Autoregressive models optimize token likelihood—not truth verification—so low-frequency facts can produce fluent falsehoods.", "cost": "Mitigated via RAG + citation verification", "voicemate_note": "Module III grounds answers in retrieved chunks and removes out-of-range/unsupported citations."},
    ]
    return {"stages": stages, "real_training_curves": curves}
