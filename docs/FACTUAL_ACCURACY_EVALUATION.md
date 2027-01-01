# VoiceMate AI — Factual Accuracy Evaluation

**Test Suite:** `tests/test_factual_accuracy.py`  
**Date:** 2027-01-01

## Evaluation Scenarios & Results
1. **10-Category Question Classification (`test_10_category_question_classifier`)**: **PASSED** — Correctly classifies `mathematical`, `personal_profile`, `uploaded_documents`, `person_identity`, `company_organization`, `current_information`, `research`, `programming_technical`, `academic`, and `general_knowledge`.
2. **Entity Disambiguation (`test_entity_disambiguation_rejects_similar_names`)**: **PASSED** — Rejects `2` partial-name matches (`Satyam Kumar`, `SN Kapri`) and retains only the exact `Satyam Kumar Kapri` match (`linkedin.com/in/satyamkumarkapri`).
3. **Evidence Abstention Guard (`test_abstention_when_no_reliable_entity_match`, `test_abstains_on_nonexistent_person_without_hallucination`)**: **PASSED** — Abstains cleanly with `"I couldn't verify that information from reliable sources."` and `0` citations when no matching source exists.
4. **Strict Citation Validation (`test_strict_citation_validation_removes_fake_markers_and_unused_sources`)**: **PASSED** — Strips out-of-range `[99]` markers and unreferenced sources.
5. **Live Consistency Check (`test_live_satyam_kumar_kapri_consistent_and_grounded`)**: **PASSED** — Executed twice consecutively; neither run claimed `"Indian actor"` or `"AI tutor"`, exact spelling was preserved, and only verified matching citations were returned.
6. **Live Unrelated Factual Check (`test_live_unrelated_factual_query_grounded`)**: **PASSED** — `"Who is Ada Lovelace?"` routed as `person_identity` with verified citations.
