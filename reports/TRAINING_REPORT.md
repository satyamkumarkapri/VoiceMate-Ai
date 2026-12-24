# VoiceMate AI – Config-Driven Training & Evaluation Report

## 1. Hardware & Configuration
- **Machine**: MacBook Air M3 / Apple Silicon (`arm64`, 8 cores, 16 GB unified memory, 98.8 GB free SSD).
- **Execution Device**: CPU active (`torch.backends.mps.is_available()` is `False` on this macOS build).
- **Config Files**: `training/configs/datasets.yaml`, `encoder.yaml`, `decoder.yaml`, `encoder_decoder.yaml`, `offline.yaml`.

## 2. Actual Training & Evaluation Metrics
- **Encoder-Only (`checkpoints/encoder_best.pt`, config `encoder.yaml`, `--resume` verified)**:
  - Train/Val/Test: `4,636 / 608 / 638`
  - Best Val Loss: **`0.1583`**, Test Accuracy: **`96.71%`**, Latency: **`0.2162 ms`**, Peak RAM: `610.98 MB`.
- **Decoder-Only (`checkpoints/decoder_best.pt`)**:
  - Test Perplexity: **`90.36`**, Best Val Loss: `4.4376`.
- **Encoder-Decoder (`checkpoints/seq2seq_best.pt`)**:
  - ROUGE-1 F1: **`0.4001`**, Semantic Similarity: **`0.3058`**.
- **Speech Recognition WER (`evaluation/asr_wer_evaluation.json`)**:
  - `openai/whisper-tiny` on 20 LibriSpeech WAVs: **Avg WER = `0.0996` (9.96%)**, Latency = `3278.3 ms`, Peak RAM = `970.91 MB`.
- **SQuAD Question Answering (`evaluation/squad_qa_evaluation.json`)**:
  - `google/flan-t5-base` on 30 SQuAD validation questions: **Exact Match = `76.67%`**, **F1 = `87.89%`**, Latency = `216.13 ms`.
- **RAG Retrieval (`evaluation/ms_marco_rag_evaluation.json` & `evaluation/rag_100_evaluation.json`)**:
  - MS MARCO (150 queries): **Recall@5 = `100.0%`**, **MRR = `1.0`**, Latency = `5.02 ms`.
  - 6-Subject 100-Q Benchmark: **Recall@5 = `99.0%`**, **MRR = `0.965`**, **Faithfulness = `89.48%`**, **Citation = `94.0%`**.
- **Module 4 Offline (`Qwen/Qwen2.5-0.5B-Instruct` + LoRA)**:
  - ROUGE-1: **`0.5358`** (+148.7% over base `0.2154`), Meaning Preservation: **`0.7463`** (+25.3% over base `0.5955`).
  - *MLX Note*: `mlx-lm` was not installed in the Python 3.14 environment; PEFT LoRA on `Qwen2.5-0.5B-Instruct` (`local_files_only=True`) was used for local offline fine-tuning.
