# Module II — Foundations of Generative Models (Transformer Lab)

## 1. Definition
Module II explains and demonstrates the internal mechanics of the Transformer architecture: token embeddings, sinusoidal positional encodings, scaled dot-product multi-head self-attention and cross-attention, causal masking, feed-forward networks, residual connections, LayerNorm, autoregressive decoding (`greedy`, `temperature`, `top-k`, `top-p`), and the training lifecycle.

## 2. Why It Matters
Understanding `Attention(Q, K, V) = softmax((QKᵀ) / √d_k + M)V` and autoregressive next-token probabilities explains why BERT excels at classification, GPT excels at generation, T5 excels at conditional simplification/translation, and why LLMs can hallucinate statistically fluent falsehoods.

## 3. Implementation (100% Real PyTorch Checkpoints)
- **Model Definitions:** [models.py](file:///d:/GenAi%20Project/VoiceMate-Ai/ml/module2/models.py) — extended `MultiHeadAttention.forward(..., return_details=True)` to return exact `q`, `k`, `v`, `raw_scores`, `scaled_scores`, and `weights` tensors without altering any parameter names (100% backwards-compatible with existing checkpoints). Added `greedy: bool` mode to `DecoderLMTransformer.generate`.
- **Lab Engine:** [module2_lab.py](file:///d:/GenAi%20Project/VoiceMate-Ai/services/labs_service/module2_lab.py)
- **Checkpoints Loaded:** `checkpoints/encoder_best.pt`, `checkpoints/decoder_best.pt`, `checkpoints/seq2seq_best.pt`.
- **Frontend:** [Module2TransformerLabPage.tsx](file:///d:/GenAi%20Project/VoiceMate-Ai/frontend/src/pages/Module2TransformerLabPage.tsx)

## 4. Demonstration Steps
1. Open **Labs → II · Transformers → Attention Visualizer**.
2. Select **Decoder-Only (GPT Causal)** and observe the strict upper-triangular `0.00` attention weights caused by the `-inf` causal mask.
3. Switch to **Encoder-Only (BERT)** to see bidirectional attention across all tokens, and **Seq2Seq Cross-Attention (T5)** to see decoder query tokens attending to encoder source keys.
4. Open **Next-Token Logits** to inspect per-step top-8 vocabulary candidates, raw logits, softmax probabilities, and Shannon entropy (nats).
5. Open **BERT vs GPT vs T5** to execute all three trained checkpoints live on the same input plus inspect the layer-by-layer tensor shape/mean/std trace.
6. Open **Decoding Playground** to compare Greedy, Focused (T=0.3), Balanced (T=0.8), Creative (T=1.4), and Custom parameters with deterministic `seed=42`.
7. Open **Training Lifecycle** to inspect actual training/validation loss histories read straight from disk JSON artifacts.

## 5. Technical Challenges, Limitations & Viva Q&A
- **Limitation:** The custom PyTorch checkpoints are compact educational models (`~778K` params encoder, small vocab) trained on CPU; fluency is below billion-parameter LLMs, which makes them ideal glass-box teaching models.
- **Q1: Why do we divide `QKᵀ` by `√d_k`?**  
  *A:* Without scaling, dot products grow in variance proportional to `d_k`, pushing softmax into flat saturation regions with vanishingly small gradients.
- **Q2: Why do decoder-only models apply a causal mask?**  
  *A:* During parallel training and autoregressive inference, token `i` must only attend to tokens `<= i` so it cannot cheat by peeking at future target tokens.
- **Q3: What is the difference between top-k and top-p (nucleus) sampling?**  
  *A:* Top-k keeps a fixed count `k` of highest-probability tokens; top-p keeps the smallest dynamic set whose cumulative probability reaches `p`, adapting automatically to sharp vs flat distributions.
