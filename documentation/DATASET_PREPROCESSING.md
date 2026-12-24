# Dataset Preprocessing & Leakage Prevention (`training/expand_datasets.py`)

1. **Missing-Data & Length Outlier Filtering**: Dropped rows with empty question/answer/context, questions `< 10` chars, or context `< 20` chars.
2. **Text Normalization**: Collapsed whitespace and stripped visual-only references (`"as you can see"`, `"shown below"`) from spoken targets.
3. **Deduplication**: Normalized alphanumeric hashing on questions removed duplicate entries.
4. **Label Validation**: Deterministic intent mapping across all 10 classes (`Definition`, `Explanation`, `Diagram`, `Example`, `Summary`, `Comparison`, `Procedure`, `Mathematical question`, `Technical question`, `General study question`).
5. **Leakage-Free 80/10/10 Split**: `GroupShuffleSplit` grouped by `md5(context[:40])` ensures near-duplicate passages never appear in both training and validation/test splits.
6. **Audio & Image Conversion**: `hf-internal-testing/librispeech_asr_dummy` FLAC bytes decoded via `imageio-ffmpeg` into 16kHz mono WAVs; `lmms-lab/ai2d` and `HuggingFaceM4/ChartQA` streamed and saved as RGB PNGs.
