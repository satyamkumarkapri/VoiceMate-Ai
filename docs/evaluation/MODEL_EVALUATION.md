# Model Evaluation Summary

## Live Multi-Model Benchmark (`training/benchmark_multi_model.py`, 32 runs)
- `groq/qwen/qwen3.8-27b`: 4/4 OK (`220.9–434.7 ms`)
- `groq/openai/gpt-oss-120b`: 4/4 OK (`562.2–625.1 ms`)
- `groq/openai/gpt-oss-20b`: 4/4 OK (`315.1–875.6 ms`)
- `gemini/gemini-3.5-flash-lite`: 4/4 OK (`750.4–1129.6 ms`)
- `gemini/gemini-2.5-pro`: 0/4 (`HTTP 404` on current API key)
- `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`: 4/4 OK (`1169.2–9389.0 ms`)
- `nvidia/qwen/qwen4-35b-a3b`: 4/4 OK (`5602.1–10556.8 ms`)
- `nvidia/nemotron-3.5-lightning-30b-a3b`: 3/4 OK (empty content on `coding` at `max_tokens=256`)

## 100-Question Education & General Eval (`evaluation/run_education_eval.py`)
- **Routing Accuracy**: `91/100` (`91.0%`) across 20 institution, 20 syllabus, 20 academic, 20 general, 10 web research, and 10 uploaded document questions.
- See `reports/model_comparison.md` and `reports/education_eval_report.md` for full outputs.
