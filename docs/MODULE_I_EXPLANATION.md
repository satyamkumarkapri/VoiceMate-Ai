# Module I — Generative AI & Tokenization (VoiceMate AI Explanation)

## 1. Definition
Module I establishes the foundations of Generative AI: how AI, ML, Deep Learning, NLP, and Generative AI relate; how discriminative tasks (`P(y|x)`) differ from generative tasks (`P(x)` or autoregressive `P(t_{k+1}|t_{1..k})`); how text is decomposed into subword token IDs; and how token counts drive context limits, latency, and API cost.

## 2. Why It Matters
Tokenization silently shapes accuracy, cost, and fairness. Non-Latin scripts like Telugu (`తెలుగు`) and Hindi (`हिन्दी`) often fragment into significantly more tokens than English on English-heavy vocabularies, increasing cost and latency while consuming context window capacity faster. Word-level vocabularies also collapse unseen scripts to `<unk>`.

## 3. Architecture & Implementation
- **Backend:** [module1_lab.py](file:///d:/GenAi%20Project/VoiceMate-Ai/services/labs_service/module1_lab.py)
- **API Routes:** `/api/v1/module1-lab/concepts`, `/disc-vs-gen`, `/models`, `/tokenize`, `/tokenize/compare`, `/economics`
- **Frontend:** [Module1GenAILabPage.tsx](file:///d:/GenAi%20Project/VoiceMate-Ai/frontend/src/pages/Module1GenAILabPage.tsx)
- **Real Tokenizers Used:**
  1. Hugging Face `tokenizers` **Byte-Level BPE** trained on EN/Telugu/Hindi educational corpus (`data/tokenizers/voicemate_bpe.json`).
  2. Hugging Face `tokenizers` **WordPiece** (BERT-style `##` continuation tokens).
  3. Hugging Face `tokenizers` **Unigram (SentencePiece-style)** with `▁` metaspace prefix.
  4. Project checkpoint **Word+Punctuation tokenizer** loaded from `checkpoints/encoder_tokenizer.json`.
  5. Optional OpenAI `tiktoken` (`cl100k_base`) when the rank file is cached/reachable.
- **Model Catalog Integrity:** Pricing is never invented. Local models report `$0.00 API (Local)`; cloud models report `unverified` (`null`) unless explicitly configured via `VERIFIED_PRICING_JSON`.

## 4. Demonstration Steps & Sample Inputs
1. Open **Labs → I · GenAI & Tokens → Tokenization Lab**.
2. Click **Mixed**, **Telugu**, **Hindi**, and **English** presets and press **Compare All Real Tokenizers**.
3. Observe how Byte-Level BPE avoids `<unk>` on Telugu/Hindi while Project Word tokenizer produces `<unk>`.
4. Switch to **Concepts & Live Demo**, enter `"What is photosynthesis?"`, and click **Run Both Models** to execute both `EncoderClassifierTransformer` (discriminative) and `DecoderLMTransformer` (generative).
5. Switch to **Token Economics**, test `input=1200, output=350, req/day=250`, and inspect context overflow warnings on small context models (`max_len=48`).

## 5. Challenges, Limitations & Viva Q&A
- **Limitation:** The offline trained BPE/WordPiece/Unigram tokenizers use a compact 1,200-token multilingual educational vocabulary (not 100K production web vocab) so they train deterministically offline in milliseconds.
- **Q1: Why does Byte-Level BPE never output `<unk>` for Telugu?**  
  *A:* It operates over raw UTF-8 byte values (256 base symbols), so any Unicode character is representable as byte subwords—though unfamiliar scripts consume more tokens.
- **Q2: Why are output tokens typically slower and more expensive than input tokens?**  
  *A:* Input prompt tokens are processed in parallel during prefill; output tokens are generated sequentially one autoregressive forward pass at a time.
- **Q3: How do you avoid inventing fake model prices?**  
  *A:* Unknown cloud pricing stays `null` / `unverified` unless supplied by the operator via `VERIFIED_PRICING_JSON`.
