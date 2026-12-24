# VoiceMate AI – Training Roadmap

1. **Stage 1 (Completed)**: Hardware audit, baseline metrics, leakage-free 80/10/10 dataset preparation (`SciQ`).
2. **Stage 2 (Completed)**: Multi-domain expansion (`SQuAD`, `GSM8K`, `AG News`, `AI2D`, `ChartQA`, `DocVQA`, `LibriSpeech`, `MS MARCO`) with YAML configs and dataset validation (`evaluation/results/dataset_validation_report.json`).
3. **Stage 3 (Completed)**: Sequential training & `--resume` checkpoint recovery for Encoder (`96.71%` acc), Decoder (`90.36` ppl), Encoder-Decoder (`0.4001` ROUGE-1), and Offline `Qwen2.5-0.5B` LoRA (`0.5358` ROUGE-1).
4. **Stage 4 (Completed)**: Evaluation & benchmarking (`WER = 9.96%`, `SQuAD EM = 76.67% / F1 = 87.89%`, `MS MARCO Recall@5 = 100% / MRR = 1.0`, `100-Q RAG Recall@5 = 99%`).
5. **Stage 5 (Cloud Migration - Deferred)**: Connect `SupabasePgVectorStore` (`services/module3_service/vector_store.py`) and deploy to Render + Vercel.
