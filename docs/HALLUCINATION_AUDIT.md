# VoiceMate AI — Hallucination Root Cause Audit

**Date:** 2027-01-01  
**Branch:** `main`

## 1. Observed Failure
Asking `"Who is Satyam Kumar Kapri?"` produced contradictory hallucinations:
1. `"Satyam Kumar Kari is an AI tutor for visually impaired students."`
2. `"Satyam Kumar Kapri is an Indian actor."`

## 2. Root Causes Identified
1. **Voice Assistant Bypassed Grounded Search (`VoiceAssistantPage.tsx`, `services/module1_service/pipeline.py`)**:
   - Voice Assistant sent queries to `/api/v1/module1/text` (`google/flan-t5-base`) with the prompt `"You are VoiceMate AI, an accessible tutor for visually impaired students."` With zero web search or abstention guard, `flan-t5-base` echoed the prompt as a fabricated biography.
2. **Cross-Person Name Contamination in Search (`services/ai_engine/router.py`, `search_engine.py`)**:
   - Live search for `"Satyam Kumar Kapri"` returned `linkedin.com/in/satyamkumarkapri` (exact match) mixed with unrelated people (`Satyam Kumar` on `krsatyam.in`, `india.com`, `zeebiz.com`, and `SN Kapri` on `indianmandarins.com`). Word-overlap ranking did not enforce full-name entity disambiguation.
3. **Coarse 5-Route Classifier Without Abstention Guard**:
   - `classify_route` did not separate `person_identity`, `company_organization`, `personal_profile`, or `academic` queries, and never abstained when no exact-identity source was retrieved.
4. **Unchecked Citation Retention**:
   - `validate_citations` stripped out-of-range `[n]` markers but did not prune unreferenced or mismatched citations from the returned `citations` list.

## 3. Fixes Implemented
- Created `services/ai_engine/classifier.py` (10-category classifier + person entity extractor).
- Created `services/ai_engine/verifier.py` (exact multi-token entity disambiguation, source reliability tiering, evidence assessment without fake percentages, strict citation validation, and `ABSTENTION_MESSAGE`).
- Upgraded `services/ai_engine/router.py` and `services/ai_engine/llm_provider.py` to enforce grounded synthesis, stale-history isolation on web/entity queries, and abstention when evidence is insufficient.
- Upgraded `frontend/src/pages/VoiceAssistantPage.tsx` to route standard voice queries through the unified `/api/chat` pipeline so Voice Assistant and AI Chat share identical factual verification.
