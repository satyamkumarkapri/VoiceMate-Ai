# VoiceMate AI — Source Verification Architecture

```text
User Question (AI Chat / Voice Assistant / Search)
  │
  ▼
[10-Category Classifier] (services/ai_engine/classifier.py)
  ├─ mathematical          ──► AST Calculator (exact arithmetic)
  ├─ personal_profile      ──► Authenticated User Store (private, never sent to web)
  ├─ uploaded_documents    ──► User-Scoped RAG (ChromaDB / LocalRAGPlatform; abstains if empty)
  ├─ person_identity       ──► Quoted Exact-Name Firecrawl Search
  │                              ──► Entity Disambiguation (filter_sources_for_entity)
  │                              ──► Source Reliability Tiering (edu/gov > linkedin/github > reference > web)
  │                              ──► Evidence Assessment (abstain if 0 exact matches)
  │                              ──► Gemini Grounded Synthesis (no stale history)
  │                              ──► Strict Citation Validation (validate_citations_strict)
  ├─ company / current / research ──► Firecrawl v2 + Wikipedia + arXiv ──► Gemini + Citation Validation
  └─ academic / tech / general    ──► Gemini Grounded Synthesis (strict anti-hallucination prompt)
```
