# VoiceMate AI – Dataset Inventory (`datasets/manifests/dataset_manifest.json`)

| Module | Dataset / Domain | Sources & Licences | Raw / Subset Counts | Splits (Train / Val / Test) |
|---|---|---|---|---|
| **Module 1 (Images)** | Diagram, Chart & DocVQA | `lmms-lab/ai2d` (30, Research), `HuggingFaceM4/ChartQA` (20, GPL-3.0), `lmms-lab/DocVQA` (20, Research) | 70 validated RGB PNGs | Evaluation / Multimodal |
| **Module 1 (Speech)** | ASR Speech | `hf-internal-testing/librispeech_asr_dummy` (CC BY 4.0) | 20 16kHz mono WAVs | ASR WER Benchmark |
| **Module 2 (Encoder)** | Query Classification (10 classes) | `allenai/sciq` (CC BY-NC 3.0), `rajpurkar/squad` (CC BY-SA 4.0), `openai/gsm8k` (MIT), `fancyzhx/ag_news` (Sci/Tech), `voicemate_curated` | 5,882 | 4,636 / 608 / 638 |
| **Module 2 (Decoder)** | Explanation Generation | `allenai/sciq`, `rajpurkar/squad`, `openai/gsm8k`, `voicemate_curated` | 5,482 | 4,368 / 589 / 525 |
| **Module 2 (Seq2Seq)** | Text Simplification | `allenai/sciq`, `rajpurkar/squad`, `openai/gsm8k`, `voicemate_curated` | 5,482 | 4,368 / 589 / 525 |
| **Module 3 (RAG)** | MS MARCO + Multi-Subject | `microsoft/ms_marco` v1.1 (Research) + 6-subject `datasets/rag_corpus/` | 150 MS MARCO + 100-Q corpus | Retrieval Evaluation |
| **Module 4 (Offline)** | Accessibility Instructions | Curated 6-category accessibility tasks + aligned simplification pairs | 131 | 106 train / 25 held-out |

*Unavailable / Gated Sources*: `mozilla-foundation/common_voice_17_0` returned `EmptyDatasetError` without HF token; `rexhash/wikihow` was not found on Hub. Neither was fabricated.
