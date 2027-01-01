#!/usr/bin/env python3
"""Live Multi-Model Benchmark: Gemini vs NVIDIA NIM vs Groq on identical prompts."""
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.providers import provider_registry
from services.shared.config import get_settings

TEST_CASES = [
    ("general", "Explain why sky appears blue in 2 short sentences."),
    ("reasoning", "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Answer briefly."),
    ("coding", "Write a 3-line Python function to reverse a string."),
    ("multilingual", "Translate 'Education empowers everyone' into Hindi."),
]


async def run_benchmark() -> dict:
    s = get_settings()
    models_to_test = [
        ("gemini", s.GEMINI_FAST_MODEL),
        ("gemini", s.GEMINI_REASONING_MODEL),
        ("nvidia", s.NVIDIA_DEFAULT_MODEL),
        ("nvidia", s.NVIDIA_REASONING_MODEL),
        ("nvidia", s.NVIDIA_CODING_MODEL),
        ("groq", "openai/gpt-oss-20b"),
        ("groq", "openai/gpt-oss-120b"),
        ("groq", "qwen/qwen3.8-27b"),
    ]
    results = []
    for prov_name, mid in models_to_test:
        prov = provider_registry.get_provider(prov_name)
        for cat, prompt in TEST_CASES:
            resp = await prov.generate([{"role": "user", "content": prompt}], model_id=mid, max_tokens=256)
            results.append(
                {
                    "provider": prov_name,
                    "model_id": mid,
                    "category": cat,
                    "latency_ms": resp.latency_ms,
                    "usage": resp.usage,
                    "error": resp.error,
                    "output_preview": (resp.content or "")[:160],
                }
            )

    summary = {"generated_at": datetime.now(timezone.utc).isoformat(), "results": results}
    out_json = ROOT / "reports/model_comparison.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Multi-Model Comparison Report (Gemini vs NVIDIA NIM vs Groq)",
        "",
        f"- **Generated At**: `{summary['generated_at']}`",
        "",
        "| Provider | Model ID | Category | Latency (ms) | Status | Output Preview |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        status = "OK" if not r["error"] else r["error"]
        prev = r["output_preview"].replace("\n", " ").replace("|", "/")[:80]
        lines.append(f"| {r['provider']} | `{r['model_id']}` | {r['category']} | {r['latency_ms']} | {status} | {prev} |")

    (ROOT / "reports/model_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Benchmark saved to {out_json} ({len(results)} runs)")
    return summary


if __name__ == "__main__":
    asyncio.run(run_benchmark())
