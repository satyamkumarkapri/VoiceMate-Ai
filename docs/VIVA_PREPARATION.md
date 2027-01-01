# VoiceMate AI — Viva Preparation & Live Demo Script

## 1. Two-Minute Elevator Pitch
"VoiceMate AI is an accessibility-first Generative AI and AI Platform Engineering application built for visually impaired learners. Beyond its core voice-first chat, diagram description, document reading, and grounded RAG capabilities, it integrates **all six modules of our Generative AI syllabus** into one connected React + FastAPI + PyTorch workbench—running smoothly on a CPU-only AMD Ryzen 7 5825U laptop with 16 GB RAM, with optional cloud GPU configs for QLoRA and zero invented prices, metrics, or fake outputs."

## 2. Recommended 8-Minute Live Faculty Demonstration Sequence
1. **Homepage (`/`)**: Highlight the minimal accessible Cream/Olive/Teal/Navy UI, Listen button (Web Speech TTS), central search/chat bar, and six-module navigation.
2. **Sign In (`/login`)**: Log in as `student@voicemate.ai` (`Student@123!`) — briefly note Argon2id hashing + JWT rotation + closed unverified forgot-password bug fix.
3. **Module I (`/labs/module1`)**: Compare **English vs Telugu vs Hindi** across real BPE, WordPiece, SentencePiece Unigram, and project Word tokenizer; run the live **Discriminative vs Generative** demo on both trained PyTorch checkpoints; open **Token Economics** showing context overflow warning & unverified cloud prices left honest.
4. **Module II (`/labs/module2`)**: Show real **Causal Attention Heatmap** in `DecoderLMTransformer`, switch to `Encoder` (bidirectional) & `Seq2Seq` (cross-attention), step through **Next-Token Logits/Softmax**, run **BERT vs GPT vs T5** live side-by-side, and compare **Greedy vs Sampling** (`seed=42`).
5. **Module III (`/module3`)**: Upload a note into a custom collection, query it with grounded citations & Read Aloud, open **Dense vs Sparse Lab** (`BM25` vs `TF-IDF` vs `Dense`), then click **Run Live Evaluation & IVF Benchmark** (`Hit@5`, `MRR`, `NDCG@5`, citation validity, Flat vs IVF recall/latency).
6. **Module IV (`/labs/module4`)**: Assemble a delimiter-isolated prompt, show **Version Diff**, validate fenced JSON with **Pydantic Retry**, execute safe `calculator` tool vs blocked `shell_exec`, and run the **14-Vector Red-Team Injection Suite**.
7. **Module V (`/labs/module5`)**: Show **Memory Estimator** (`7B QLoRA` → CUDA required vs `0.5B LoRA` → fits 16 GB CPU laptop), run **Fresh + Resume LoRA Checkpoint Smoke Proof**, display **OpenFrontier-10K audit** & disk base-vs-FT comparison (`ROUGE-1 0.2154 → 0.5358`), and test the **DPO Loss Calculator**.
8. **Module VI (`/labs/module6`)**: Show **Policy Model Selector** (privacy disqualifies cloud APIs), run **MCP JSON-RPC 2.0** `initialize` → `tools/list` → `tools/call`, inspect **Privacy-Safe Traces** (SHA-256 hash, zero raw prompts), and briefly mention hardened Dockerfiles, GitHub Actions CI/Security, and optional least-privilege Terraform (`enable_ec2=false`).

## 3. High-Probability Faculty Viva Questions & Crisp Answers
- **Q: Why didn't you deploy QLoRA or AWS EC2 right now?**  
  *A:* My laptop is CPU-only (`torch 2.15.0+cpu`, no CUDA), and AWS EC2 incurs paid compute charges. QLoRA is isolated in `training/configs/openfrontier_colab_gpu.yaml`, and Terraform sets `enable_ec2 = false` by default with a cost warning.
- **Q: Are your attention heatmaps real?**  
  *A:* Yes. We updated `MultiHeadAttention.forward` in `ml/module2/models.py` with `return_details=True` to extract actual `Q, K, V`, dot scores, scaled masked scores, and softmax weights from our trained `.pt` checkpoints on disk.
- **Q: Why report `local_sqlite_dev_fallback` instead of claiming MongoDB is running?**  
  *A:* Engineering honesty: MongoDB Atlas isn't reachable offline and no local `mongod` is installed. Our database health endpoint explicitly reports `active_backend: local_sqlite_dev_fallback` and `mongodb_status: unreachable` rather than faking a green MongoDB badge.
- **Q: What security vulnerabilities did you find and fix during the audit?**  
  *A:* (1) Unauthenticated `POST /auth/forgot-password` account takeover (fixed with single-use expiring SHA-256-hashed reset tokens). (2) Self-registration `role=admin` escalation (fixed by forcing `student` role when `ALLOW_SELF_ROLE_REGISTRATION=false`). (3) Unescaped `$regex` in conversation search (fixed with `re.escape`). (4) Unfiltered tool execution & indirect prompt injection (fixed with allow-list + delimiter isolation + red-team tests).
- **Q: How did you handle missing heavy libraries like `sentence-transformers` or `chromadb`?**  
  *A:* Lazy optional imports + clean abstractions: `LocalNumpyVectorStore` and 64-dim `TF-IDF + TruncatedSVD` run offline cleanly while explicitly reporting their fallback backend name.
