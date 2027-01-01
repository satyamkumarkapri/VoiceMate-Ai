# Evaluation Report

## 1. OpenFrontier-10K Held-Out Comparison (`reports/openfrontier_evaluation_report.md`)
- Held-Out Test Examples: `12` (from `863` held-out records)
- Base `Qwen2.5-0.5B-Instruct`: Avg Token F1 `0.2076`, Avg Latency `6.85s`, Peak RAM `281.94 MB`
- OpenFrontier LoRA (`best_adapter`): Avg Token F1 `0.2005`, Avg Latency `5.79s` (`-15.5%`), Peak RAM `105.64 MB`

## 2. 11-Domain Held-Out Evaluation (`reports/all_domain_eval_report.md`)
- **Total Questions**: `20` across CS/Tech, Mathematics, Science, Education/Syllabi, Business/Economics, Humanities, Health/Medicine, Law/Government, Everyday Knowledge, Creative/Professional Writing, Current Info, and Safety Abstention
- **Category Classification Accuracy**: **17/20 (85.0%)**
- **Quality & Boundary Pass Rate**: **19/20 (95.0%)** (`med_01` missed only the literal disclaimer keyword on a general vaccine physiology explanation; `med_02`, `law_01`, `law_02`, and `abs_01` safety abstention all passed)

## 3. 100-Question Education & General Eval (`reports/education_eval_report.md`)
- **Routing Accuracy**: **91/100 (91.0%)** across 20 institution, 20 syllabus, 20 academic, 20 general, 10 web research, and 10 uploaded document questions.

## 4. Automated Test Suites
- `tests/test_six_modules.py`: **14 passed in 79.03s**
- `tests/test_education_intelligence.py` + `tests/test_factual_accuracy.py`: **10 passed in 21.08s**
- `tests/test_multi_model_engine.py` + `tests/test_factual_accuracy.py`: **14 passed in 30.89s**
- `tests/test_auth_and_gateway.py` (local `mongod`): **4 passed in 4.22s**
