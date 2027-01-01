# Dataset Processing Report

- **Pipeline**: `training/prepare_all_domain_dataset.py` + `training/stream_multi_domain.py`
- **Manifest**: `datasets/manifests/all_domain_manifest.json` (`version: 2.0.0`)
- **Total Curated Records**: **7,612** (`+200` streamed from Hugging Face: `100` `openai/gsm8k` + `100` `allenai/ai2_arc`)
- **Estimated Tokens**: **11,046,043**
- **Splits (80 / 10 / 10)**:
  - `datasets/all_domain/train.jsonl`: **6,089**
  - `datasets/all_domain/val.jsonl`: **761**
  - `datasets/all_domain/test.jsonl`: **762**
- **Quality Controls Applied**:
  - SHA-256 exact/normalized prompt deduplication
  - Regex PII filtering (emails, phone numbers, SSN patterns)
  - Unsafe content filtering
  - Held-out evaluation leakage prevention against `datasets/evaluation/*.json`
  - Language detection (`en`, `hi`, `te`) and token count estimation
