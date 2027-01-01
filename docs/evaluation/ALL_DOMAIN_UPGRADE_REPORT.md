# All-Domain AI Training, Intelligence & Chatbot Upgrade Report

## 1. Existing Training & Checkpoint Audit
- **Preserved Checkpoints (`checkpoints/`)**: `encoder_best.pt`, `decoder_best.pt`, `seq2seq_best.pt`, `offline_lora_best/`, `openfrontier/best_adapter/` (`1,081,344` trainable LoRA params on `Qwen/Qwen2.5-0.5B-Instruct`).
- **OpenFrontier-10K Observed Results (`reports/openfrontier_evaluation_report.md`)**:
  - Full MacBook Air M3 run (`198` train / `37` val): validation loss improved `2.2579` -> `1.9325` (`-14.4%`); avg latency `6.85s` -> `5.79s` (`-15.5%`); token F1 `0.2005` vs `0.2076` base.
  - Integrated as the local/offline fallback in `FoundationLLMProvider` (`services/ai_engine/llm_provider.py`).

## 2. All-Domain Dataset Curation (`training/prepare_all_domain_dataset.py`)
- Curated **7,412** clean records from `aimar00/OpenFrontier-10K` (MIT) and `datasets/rag_corpus` (MIT), with SHA-256 deduplication, PII/unsafe-content filtering, and held-out evaluation leakage prevention.
- Split 80/10/10 into `datasets/all_domain/{train,val,test}.jsonl` (`train=5929`, `val=741`, `test=742`) and logged provenance in `datasets/manifests/all_domain_manifest.json`.

## 3. Domain Classification & Reasoning Upgrades
- Expanded `services/ai_engine/classifier.py` and `services/ai_engine/llm_provider.py` to cover all 11 domains:
  - CS & Tech, Mathematics (`ast_calculator` + reasoning), Science, Education & Syllabi (`educational_institution`, `syllabus_curriculum`), Business & Economics, Humanities & Social Sciences, Health & Medicine (distinguishing general education from medical advice), Law & Government (identifying jurisdiction), Everyday Knowledge, Creative & Professional Writing, and Current Info & Research.

## 4. Verified Evaluation & Build Results
- **11-Domain Held-Out Evaluation (`evaluation/run_all_domain_eval.py`, 20 questions)**:
  - **Category Classification Accuracy**: **17/20 (85.0%)**
  - **Quality & Boundary Pass Rate**: **19/20 (95.0%)** (`med_01` missed only the literal disclaimer keyword on a general vaccine physiology explanation; `med_02`, `law_01`, `law_02`, and `abs_01` safety abstention all passed).
- **Ruff Lint**: **All checks passed!** (`0` errors).
- **Frontend Production Build**: `cd frontend && npm run build` succeeded in **1.80s** (`1802` modules).
- **Remaining Limitations**: Firecrawl (`HTTP 402` quota exhausted; falls back to Wikipedia/DuckDuckGo/arXiv), `gemini-2.5-pro` (`HTTP 404` on current key; auto-falls back to `groq/openai/gpt-oss-120b`), Cloudflare Workers AI (needs `CLOUDFLARE_ACCOUNT_ID`), MongoDB Atlas (`ServerSelectionTimeoutError` on current IP; local `mongod` works), and Supabase (unset).
