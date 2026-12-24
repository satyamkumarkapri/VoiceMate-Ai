# Model Training Methodology & Experimental Results

## Module 2: Custom PyTorch Transformers (`ml/module2/`)

All three architectures were implemented from scratch in PyTorch (`ml/module2/models.py`) and trained on the `allenai/sciq` 70/15/15 split (`train=2,450`, `val=525`, `test=525`).

### 1. Encoder-Only Query Classifier (`EncoderClassifierTransformer`)
- **Architecture**: Token Embedding + Sinusoidal Positional Encoding + 2 Transformer Encoder blocks (`d_model=128`, `n_heads=4`, `d_ff=256`) + Masked Mean Pooling + Linear Classification Head (7 classes).
- **Training (6 epochs, AdamW `lr=1e-3`, `batch_size=32`)**:
  - Train Loss: `0.7546` (Epoch 1) -> `0.1071` (Epoch 6)
  - Val Loss: `0.3729` (Epoch 1) -> `0.2511` (Epoch 6)
- **Test Set Evaluation**:
  - Accuracy: **94.67%** (`0.9467`)
  - Weighted Precision: **94.07%** (`0.9407`)
  - Weighted Recall: **94.67%** (`0.9467`)
  - Weighted F1: **94.09%** (`0.9409`)

### 2. Decoder-Only Autoregressive Generator (`DecoderLMTransformer`)
- **Architecture**: Causal upper-triangular self-attention mask + 2 Transformer Decoder blocks (`d_model=128`, `n_heads=4`, `d_ff=256`) + LM Head, supporting Temperature, Top-k, and Top-p sampling.
- **Training (5 epochs, AdamW `lr=1e-3`, `batch_size=32`)**:
  - Train Loss: `5.9370` -> `4.1815`
  - Val Loss: `4.9098` -> `4.3205`
- **Test Set Evaluation**:
  - Test Loss: `4.2871`
  - Test Perplexity: `72.76`

### 3. Encoder-Decoder Simplifier (`EncoderDecoderSimplifier`)
- **Architecture**: 2-layer Encoder + 2-layer Decoder with Masked Self-Attention and Cross-Attention (`d_model=128`, `n_heads=4`, `d_ff=256`).
- **Training (5 epochs, AdamW `lr=1e-3`, `batch_size=32`)**:
  - Train Loss: `5.5964` -> `3.2126`
  - Val Loss: `4.6462` -> `3.1475`
- **Test Set Evaluation**:
  - Unigram F1 (50 test samples): `0.4644`

## Module 4: Offline Open-Source Model & LoRA Fine-Tuning (`ml/module4/`)
- **Selected Model**: `Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0 licence, ~988 MB weights, runs locally on CPU/MPS without internet after download).
- **Fine-Tuning Method**: PEFT LoRA (`r=8`, `lora_alpha=16`, `lora_dropout=0.05`, target modules `q_proj`, `v_proj`) on 120 complex-to-simple educational pairs, evaluated on 20 held-out examples.
- **Artifacts**: `data/models/qwen2.5-0.5b-voicemate-lora/`, `data/results/module4_training_metrics.json`, `data/results/module4_heldout_comparisons.json`.
