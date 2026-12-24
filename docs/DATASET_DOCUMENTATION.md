# Dataset Documentation

## Module 2 Dataset: `allenai/sciq`
- **Dataset Name**: SciQ (`allenai/sciq`)
- **Original Source**: Hugging Face Datasets (`https://huggingface.co/datasets/allenai/sciq`)
- **Licence**: CC BY-NC 3.0
- **Records Used**: 3,500 cleaned educational science records
- **Split**: 70% Training (2,450) / 15% Validation (525) / 15% Testing (525) via `ml/module2/prepare_dataset.py` (seed=42)
- **Preprocessing**: Whitespace normalization, minimum length filtering, deterministic intent labeling into 7 classes (`Definition`, `Explanation`, `Diagram`, `Example`, `Summary`, `Comparison`, `Procedure`), and spoken-friendly target simplification.

## Module 4 Dataset: Simplification Pairs
- **Source**: Derived from cleaned `allenai/sciq` support passages paired with spoken-friendly simplified explanations (`ml/module4/finetune_lora.py`).
- **Train Split**: 120 complex-to-simple pairs (`data/datasets/module4/train_pairs.json`).
- **Held-Out Evaluation Set**: 20 unseen examples (`data/datasets/module4/heldout_20.json`).
