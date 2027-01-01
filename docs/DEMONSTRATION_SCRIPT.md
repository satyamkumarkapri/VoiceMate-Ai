# VoiceMate AI — Live Academic Demonstration Script (25CS2207E)

## 1. Core Accessible Voice-First Product (1.5 min)
1. Open `http://127.0.0.1:5173/` — highlight the cream/navy/teal/olive accessible design and central AI search/chat bar.
2. Sign in (`student@voicemate.ai` / `Student@123!`) and open **AI Chat (`/chat`)** or **Universal Search (`/search`)**:
   - Ask a math expression (`(18 * 4) + sqrt(144)`) → routed to the safe AST calculator (`84`).
   - Ask a current web question (`Latest PyTorch nn.Transformer documentation`) → routed to Firecrawl v2 + Gemini (`gemini-3.5-flash-lite`) with verified clickable citations.
   - Toggle **Read Aloud** and **Accessibility Settings (`/accessibility`)** to demonstrate WCAG 2.2 AA keyboard navigation, speech rate, and high-contrast mode.

## 2. Module I — GenAI & Tokenization (`/labs/module1`) (1.5 min)
1. Open **I · GenAI & Tokens** from the sidebar.
2. Enter an English sentence alongside Hindi/Telugu text and run the tokenizer comparison (`Qwen2.5 BPE` vs `WordPiece` vs `Word` vocab) to show real token IDs, token counts, and `<unk>` behavior.
3. Inspect the **Model Comparison** tab to show verified specs and zero fabricated pricing.

## 3. Module II — Transformer Architecture (`/labs/module2`) (1.5 min)
1. Open **II · Transformers**.
2. Run **Attention Visualization** on the trained custom PyTorch checkpoints (`encoder_best.pt`, `decoder_best.pt`, `seq2seq_best.pt`) to inspect real `Q`, `K`, `V` and softmax attention weights.
3. Compare **Greedy**, **Temperature**, **Top-k**, and **Top-p** decoding in the Decoding Playground.

## 4. Module III — Embeddings, Vectors & RAG (`/module3`) (1.5 min)
1. Open **III · RAG & Vectors**.
2. Upload a PDF/TXT/DOCX document, run **Sparse (TF-IDF/BM25) vs Dense** retrieval, and query with strict citation verification.
3. Show the **RAG Evaluation** metrics (`Hit@5`, `MRR`, `NDCG@5`, latency) and Flat vs IVF benchmark.

## 5. Module IV — Prompt Studio & Safety (`/labs/module4`) (1 min)
1. Open **IV · Prompt Studio**.
2. Test **Structured Output** (Pydantic validation + JSON repair) and **Allow-Listed Tools** (`calculator` succeeds, `shell_exec` is blocked).
3. Run the **14-Vector Red-Team Injection Suite** showing `100%` detection accuracy.

## 6. Module V — Fine-Tuning & OpenFrontier-10K (`/labs/module5`) (1 min)
1. Open **V · Fine-Tuning**.
2. Inspect the `aimar00/OpenFrontier-10K` provenance (`10,051` raw → `8,624` clean MIT records), MacBook Air M3 MPS LoRA training results (`val_loss` `2.2579 → 1.9325`), and Base vs Fine-Tuned comparison.

## 7. Module VI — AI Platform Engineering (`/labs/module6`) (1 min)
1. Open **VI · Platform & MCP**.
2. Demonstrate **Policy-Based Model Selection** (`privacy_required=True` selects local models), **PII-Redacted Observability**, **MCP JSON-RPC 2.0** tool calls, and the **Admin Kill Switch**.
