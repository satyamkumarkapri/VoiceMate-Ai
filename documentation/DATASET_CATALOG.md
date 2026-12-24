# Dataset Catalog (`datasets/dataset_catalog.json`)

| Domain Folder | Sources | Licences | Total Records | Train / Val / Test |
|---|---|---|---|---|
| `datasets/classification/` | `allenai/sciq`, `rajpurkar/squad`, `openai/gsm8k`, `voicemate_curated` | CC BY-NC 3.0, CC BY-SA 4.0, MIT | 4,985 | 3,996 / 508 / 481 |
| `datasets/question_answering/` | `allenai/sciq`, `rajpurkar/squad`, `openai/gsm8k`, `voicemate_curated` | CC BY-NC 3.0, CC BY-SA 4.0, MIT | 4,985 | Full QA pairs |
| `datasets/explanation_generation/` | `allenai/sciq`, `rajpurkar/squad`, `openai/gsm8k`, `voicemate_curated` | CC BY-NC 3.0, CC BY-SA 4.0, MIT | 4,985 | 3,996 / 508 / 481 |
| `datasets/text_simplification/` | `allenai/sciq`, `rajpurkar/squad`, `openai/gsm8k`, `voicemate_curated` | CC BY-NC 3.0, CC BY-SA 4.0, MIT | 4,985 | 3,996 / 508 / 481 |
| `datasets/diagram_understanding/` | `lmms-lab/ai2d` (20), `HuggingFaceM4/ChartQA` (10) | Research / GPL-3.0 | 30 | Streaming subset |
| `datasets/speech/` | `hf-internal-testing/librispeech_asr_dummy` | CC BY 4.0 | 20 | 16kHz mono WAVs |
| `datasets/rag_corpus/` | Multi-subject notes (Math, CS, Physics, Chemistry, Biology, Engineering) | MIT | 6 subjects (TXT, DOCX, JSON) | 100-Q Eval |

*Note on unavailable datasets*: `rexhash/wikihow` was not found on Hugging Face Hub and was excluded without fabrication.
