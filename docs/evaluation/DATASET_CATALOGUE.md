# Multi-Domain Dataset Catalogue

| Dataset | Source URL | Domain | Language | License | Size / Count | Format | Quality Assessment | Intended Use | Download Status | Processing Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `aimar00/OpenFrontier-10K` | https://huggingface.co/datasets/aimar00/OpenFrontier-10K | Multi-domain reasoning, science, math, coding | `en` | MIT | 7,378 SFT | JSONL | High-quality multi-step solutions | SFT & LoRA | `downloaded_local` | `processed_and_split` |
| `VoiceMate Educational RAG Corpus` | `datasets/rag_corpus/` | Bio, Chem, CS, Eng, Math, Physics | `en` | MIT | 34 passages | TXT | Manually curated academic notes | RAG & SFT | `downloaded_local` | `processed_and_split` |
| `openai/gsm8k` | https://huggingface.co/datasets/openai/gsm8k | Mathematics (step-by-step arithmetic & algebra) | `en` | MIT | 100 pilot (7.47K train) | Streaming | Verified step-by-step math | SFT math (train only) | `streamed_pilot_subset` | `processed_and_split` |
| `allenai/ai2_arc` (`ARC-Easy`) | https://huggingface.co/datasets/allenai/ai2_arc | Science reasoning QA | `en` | CC-BY-SA-4.0 | 100 pilot (2.25K train) | Streaming | Standardized science QA | SFT science (train only) | `streamed_pilot_subset` | `processed_and_split` |
| `wikimedia/wikipedia` | https://huggingface.co/datasets/wikimedia/wikipedia | General knowledge, humanities | `en`, `hi`, `te` | CC-BY-SA-3.0 | Multi-GB | Streaming | Encyclopedic reference | Cloud GPU / incremental RAG | `catalogued_streaming_ready` | `catalogued_only` |
| `HuggingFaceFW/fineweb-edu` | https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu | Educational web text | `en` | ODC-By | Multi-TB | Streaming | Classifier-filtered web text | Cloud GPU pretraining | `catalogued_streaming_ready` | `catalogued_only` |
| `cais/mmlu` | https://huggingface.co/datasets/cais/mmlu | 57 academic & professional subjects | `en` | MIT | 57 subjects | Parquet | Held-out benchmark | Evaluation only | `catalogued_eval_only` | `held_out_eval_only` |
