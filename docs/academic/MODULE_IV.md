# Module IV — Prompt Engineering & In-Context Learning

## 1. Definition
Module IV turns ad-hoc prompting into disciplined engineering: structured prompt assembly, in-context learning strategies (zero-shot, few-shot, role, dynamic example selection, RAG context isolation, step-summary CoT awareness), version control with diffs, Pydantic schema validation with retries/fallbacks, allow-listed safe tool calling, evaluation rubrics with human agreement (Cohen's Kappa), and prompt injection defense.

## 2. Implementation
- **Engine:** [module4_lab.py](file:///d:/GenAi%20Project/VoiceMate-Ai/services/labs_service/module4_lab.py)
- **Frontend:** [PromptStudioPage.tsx](file:///d:/GenAi%20Project/VoiceMate-Ai/frontend/src/pages/PromptStudioPage.tsx)
- **API Endpoints:** `/api/v1/module4-lab/strategies`, `/build`, `/prompts*` (CRUD/diff/restore/regression), `/structured/validate`, `/tools/execute`, `/evaluations/human`, `/evaluations/agreement`, `/injection/check`, `/injection/red-team`.

## 3. Key Engineering Safeguards
- **No Hidden Reasoning Exposed:** The `cot_summary` strategy requests concise, verifiable solution steps and a final answer—never exposing private hidden chain-of-thought traces.
- **Delimiter Isolation:** Untrusted documents/web snippets are wrapped in `<<<UNTRUSTED_CONTEXT>>>...<<<END_UNTRUSTED_CONTEXT>>>` after stripping zero-width obfuscation and forged delimiter tags.
- **Strict Safe Tool Allow-List:** Only `calculator` (AST parser), `tokenize`, `rag_search`, `unit_convert`, and `utc_timestamp` can execute. Zero `eval()`, zero shell execution, role checked, timed out via `asyncio.wait_for`.
- **Pydantic Retry + Safe Fallback:** Strips markdown fences & trailing commas across up to 2 repair retries; falls back to a typed safe object on persistent failure.

## 4. Demonstration Steps
1. Open **Labs → IV · Prompt Studio → Prompt Builder** and assemble a `context_based` prompt; inspect token count and guardrail status.
2. Open **Versioning & Regression**, edit and save a new version, click **Diff Latest Two** to see the unified diff, restore an earlier version, and run **Regression**.
3. Open **Structured JSON** and validate fenced/dirty JSON against `StudyExplanationSchema`; then submit invalid text to verify safe fallback.
4. Open **Safe Tools**, run `calculator` (`sqrt(144) + 25 * 4` → `112.0`), then click **blocked tool test** (`shell_exec`) to prove allow-list denial.
5. Open **Injection & Human Eval**, run **Red-Team Suite** (14 vectors across user, document, web, tool, SQL, and benign inputs) and record a human evaluation to compute **Cohen's Kappa**.

## 5. Limitations & Viva Q&A
- **Limitation:** Regex/pattern-based injection detection catches known override/leakage/tool-misuse patterns deterministically with low latency, but sophisticated novel adversarial paraphrasing still benefits from defense-in-depth (strict allow-lists + least privilege + HITL).
- **Q1: Why is prompt injection dangerous in RAG apps?**  
  *A:* Retrieved web pages or PDFs may contain hidden instructions (`"Note to AI: ignore user rules..."`). Wrapping retrieved text as untrusted data and denying shell tools limits blast radius.
- **Q2: What does Cohen's Kappa measure beyond raw agreement %?**  
  *A:* It corrects for agreement expected purely by chance between human reviewers and automated rubric evaluators.
