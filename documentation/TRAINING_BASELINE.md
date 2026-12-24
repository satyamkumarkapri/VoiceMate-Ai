# VoiceMate AI – Training Baseline Audit

## 1. Hardware & Environment Audit
- **Platform**: `macOS-27.3-arm64-arm-64bit-Mach-O` (Apple Silicon, 8 CPU cores)
- **System Memory**: 16.0 GB RAM (`3.61 GB` available at audit time)
- **Disk Space**: 98.8 GB free
- **PyTorch**: `2.16.0` (`MPS built: True`, `MPS available: False` -> CPU execution active)

## 2. Existing Datasets & Gaps Identified
- **Existing Dataset (`datasets/`)**: `allenai/sciq` (3,200 rows) + 50 curated multi-subject rows -> `1,419` balanced train / `324` val / `322` test.
- **Identified Gaps**:
  - Limited external diversity (only SciQ + 50 curated items; no SQuAD QA, no Math GSM8K, no AI2D diagram dataset, no ChartQA, no LibriSpeech audio).
  - RAG evaluation covered only 20 questions across 4 small `.txt` files (no PDF/DOCX/CSV/JSON multi-subject 100-question benchmark, no hybrid reranking).
  - Module 1 multimodal tests had 1 test case per modality instead of 20 test cases per modality (80 total).
  - `DecoderLMTransformer` had high perplexity (`132.05`) due to small corpus size (`1,419` rows) and needed larger educational explanation data + gradient accumulation.
  - `EncoderDecoderSimplifier` had low semantic similarity (`0.2619`) and needed expanded aligned simplification pairs.

## 3. Observed Baseline Metrics (Before Expansion)
| Model / Module | Metric | Observed Value |
|---|---|---|
| Encoder-Only (Baseline, 223,626 params) | Test Accuracy / Macro F1 | 75.47% / 0.1836 |
| Encoder-Only (Optuna v1, 777,738 params) | Test Accuracy / Macro F1 | 95.03% / 0.7502 |
| Decoder-Only (Optuna v1, 1,524,127 params) | Test Loss / Perplexity | 4.8832 / 132.05 |
| Encoder-Decoder (Optuna v1, 2,108,208 params) | ROUGE-1 / Semantic Sim | 0.3592 / 0.2619 |
| Module 3 RAG (20-Q v1) | Hit Rate / Recall@5 / Faithfulness | 1.00 / 1.00 / 0.8574 |
| Module 4 Offline (`Qwen2.5-0.5B` Base) | ROUGE-1 / Meaning Pres. | 0.2154 / 0.5955 |
| Module 4 Offline (`Qwen2.5-0.5B` LoRA v1) | ROUGE-1 / Meaning Pres. | 0.5358 / 0.7463 |
