"""Three custom PyTorch Transformer architectures for Module 2:
1. EncoderClassifierTransformer (Encoder-Only)
2. DecoderLMTransformer (Decoder-Only with causal mask & top-k/top-p/temperature sampling)
3. EncoderDecoderSimplifier (Encoder-Decoder with cross-attention)
"""
import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Learnable or sinusoidal positional embeddings."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    """Multi-head scaled dot-product attention (supports self-attention and cross-attention)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        return_details: bool = False,
    ):
        B, T_q, _ = query.shape
        T_k = key.size(1)

        q = self.q_proj(query).view(B, T_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, T_k, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, T_k, self.n_heads, self.head_dim).transpose(1, 2)

        raw_scores = torch.matmul(q, k.transpose(-2, -1))
        scores = raw_scores / math.sqrt(self.head_dim)

        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask[:T_q, :T_k].unsqueeze(0).unsqueeze(0), float("-inf"))
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"))

        weights = F.softmax(scores, dim=-1)
        weights_drop = self.dropout(weights)
        ctx = torch.matmul(weights_drop, v).transpose(1, 2).contiguous().view(B, T_q, self.d_model)
        out = self.out_proj(ctx)
        if return_details:
            return out, {
                "q": q.detach(),
                "k": k.detach(),
                "v": v.detach(),
                "raw_scores": raw_scores.detach(),
                "scaled_scores": scores.detach(),
                "weights": weights.detach(),
            }
        return out


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.norm1(x + self.attn(x, x, x, key_padding_mask=padding_mask))
        x = self.norm2(x + self.ffn(x))
        return x


class EncoderClassifierTransformer(nn.Module):
    """A. Encoder-Only Transformer for classifying educational student queries."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 256,
        max_len: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        self.layers = nn.ModuleList(
            [TransformerEncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        pad_mask = input_ids == 0
        x = self.pos_enc(self.token_emb(input_ids))
        for layer in self.layers:
            x = layer(x, padding_mask=pad_mask)
        # Masked mean pooling
        valid_mask = (~pad_mask).unsqueeze(-1).float()
        pooled = (x * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1.0)
        return self.classifier(pooled)


class TransformerDecoderLMBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        causal_mask: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.norm1(x + self.self_attn(x, x, x, attn_mask=causal_mask, key_padding_mask=padding_mask))
        x = self.norm2(x + self.ffn(x))
        return x


class DecoderLMTransformer(nn.Module):
    """B. Decoder-Only Autoregressive Transformer for generating educational explanations."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 256,
        max_len: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        self.layers = nn.ModuleList(
            [TransformerDecoderLMBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)
        causal = torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", causal)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        pad_mask = input_ids == 0
        x = self.pos_enc(self.token_emb(input_ids))
        for layer in self.layers:
            x = layer(x, causal_mask=self.causal_mask, padding_mask=pad_mask)
        return self.lm_head(self.norm(x))

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 0.8,
        top_k: int = 20,
        top_p: float = 0.9,
        eos_id: int = 3,
        greedy: bool = False,
    ) -> torch.Tensor:
        self.eval()
        generated = input_ids.clone()
        for _ in range(max_new_tokens):
            ctx = generated[:, -self.max_len :]
            raw_logits = self(ctx)[:, -1, :]
            if greedy or temperature <= 1e-4:
                next_tok = raw_logits.argmax(dim=-1, keepdim=True)
            else:
                logits = raw_logits / max(temperature, 1e-5)

                if top_k > 0:
                    k = min(top_k, logits.size(-1))
                    topk_vals, _ = torch.topk(logits, k)
                    logits[logits < topk_vals[:, [-1]]] = float("-inf")

                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    remove_mask = cum_probs > top_p
                    remove_mask[:, 1:] = remove_mask[:, :-1].clone()
                    remove_mask[:, 0] = False
                    sorted_logits[remove_mask] = float("-inf")
                    logits = torch.zeros_like(logits).scatter(1, sorted_idx, sorted_logits)

                probs = F.softmax(logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_tok], dim=1)
            if (next_tok == eos_id).all():
                break
        return generated


class TransformerSeq2SeqDecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        causal_mask: torch.Tensor,
        tgt_pad_mask: Optional[torch.Tensor] = None,
        src_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.norm1(x + self.self_attn(x, x, x, attn_mask=causal_mask, key_padding_mask=tgt_pad_mask))
        x = self.norm2(x + self.cross_attn(x, memory, memory, key_padding_mask=src_pad_mask))
        x = self.norm3(x + self.ffn(x))
        return x


class EncoderDecoderSimplifier(nn.Module):
    """C. Encoder-Decoder Transformer with cross-attention for spoken-friendly text simplification."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 256,
        max_len: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.src_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.tgt_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)

        self.encoder_layers = nn.ModuleList(
            [TransformerEncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.decoder_layers = nn.ModuleList(
            [TransformerSeq2SeqDecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)
        causal = torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", causal)

    def encode(self, src_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        src_pad_mask = src_ids == 0
        mem = self.pos_enc(self.src_emb(src_ids))
        for layer in self.encoder_layers:
            mem = layer(mem, padding_mask=src_pad_mask)
        return mem, src_pad_mask

    def forward(self, src_ids: torch.Tensor, tgt_ids: torch.Tensor) -> torch.Tensor:
        mem, src_pad_mask = self.encode(src_ids)
        tgt_pad_mask = tgt_ids == 0
        dec = self.pos_enc(self.tgt_emb(tgt_ids))
        for layer in self.decoder_layers:
            dec = layer(dec, mem, causal_mask=self.causal_mask, tgt_pad_mask=tgt_pad_mask, src_pad_mask=src_pad_mask)
        return self.lm_head(self.norm(dec))

    @torch.no_grad()
    def simplify(self, src_ids: torch.Tensor, max_new_tokens: int = 32, bos_id: int = 2, eos_id: int = 3) -> torch.Tensor:
        self.eval()
        mem, src_pad_mask = self.encode(src_ids)
        B = src_ids.size(0)
        tgt = torch.full((B, 1), bos_id, dtype=torch.long, device=src_ids.device)
        for _ in range(max_new_tokens):
            ctx = tgt[:, -self.max_len :]
            dec = self.pos_enc(self.tgt_emb(ctx))
            for layer in self.decoder_layers:
                dec = layer(dec, mem, causal_mask=self.causal_mask, src_pad_mask=src_pad_mask)
            logits = self.lm_head(self.norm(dec))[:, -1, :]
            next_tok = logits.argmax(dim=-1, keepdim=True)
            tgt = torch.cat([tgt, next_tok], dim=1)
            if (next_tok == eos_id).all():
                break
        return tgt
