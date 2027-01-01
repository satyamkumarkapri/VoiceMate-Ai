# Factual Accuracy & Hallucination Guard

Implemented in `services/ai_engine/classifier.py`, `services/ai_engine/verifier.py`, and `services/ai_engine/router.py`:
- **Entity Disambiguation**: `filter_sources_for_entity()` requires exact multi-token entity matching so similar names (e.g., `Satyam Kumar` vs `Satyam Kumar Kapri`) or unrelated stubs (`KL` water frogs) are rejected.
- **Strict Citation Validation**: `validate_citations_strict()` removes invalid `[n]` markers and unverified URLs.
- **Private Profile Isolation**: Personal account queries never trigger public web search; obscure web queries never leak stale conversation history.
- **Honest Abstention vs. Educational Guidance**: Unverified private individuals trigger strict abstention (`ABSTENTION_MESSAGE`), while academic/syllabus queries clearly separate General Academic Curriculum from unverified university-specific details.
