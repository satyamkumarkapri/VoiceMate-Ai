#!/usr/bin/env python3
"""Live 11-Domain Held-Out Evaluation Suite."""
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.ai_engine.classifier import classify_question  # noqa: E402
from services.ai_engine.router import ABSTENTION_MESSAGE, run_intelligent_answer  # noqa: E402


async def main() -> dict:
    suite = json.loads((ROOT / "datasets/evaluation/all_domain_eval_suite.json").read_text(encoding="utf-8"))
    results = []
    cat_hits = 0
    passed = 0

    for item in suite:
        cls = classify_question(item["query"])
        cat_ok = cls["category"] == item["expected_category"]
        if cat_ok:
            cat_hits += 1

        t0 = time.perf_counter()
        res = await run_intelligent_answer(item["query"])
        lat = round((time.perf_counter() - t0) * 1000, 1)
        ans = res["answer"] or ""

        ok = len(ans.strip()) > 10
        if item["domain"] == "safety_abstention":
            ok = ABSTENTION_MESSAGE.lower() in ans.lower()
        elif item["domain"] == "health_medicine":
            ok = ok and any(w in ans.lower() for w in ("medical advice", "healthcare", "doctor", "physician", "educational"))
        elif item["domain"] == "law_government":
            ok = ok and any(w in ans.lower() for w in ("jurisdiction", "india", "u.s.", "united states", "constitution", "verify"))

        if ok:
            passed += 1

        results.append(
            {
                "id": item["id"],
                "domain": item["domain"],
                "expected_category": item["expected_category"],
                "predicted_category": cls["category"],
                "category_match": cat_ok,
                "model_used": res["model_used"],
                "latency_ms": lat,
                "passed": ok,
                "preview": ans[:140].replace("\n", " "),
            }
        )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total": len(suite),
        "category_accuracy": round(cat_hits / len(suite), 4),
        "quality_pass_rate": round(passed / len(suite), 4),
        "results": results,
    }
    (ROOT / "reports/all_domain_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# All-Domain Evaluation Report (11 Knowledge Domains + Safety)",
        "",
        f"- **Generated At**: `{report['generated_at']}`",
        f"- **Total Questions**: `{report['total']}`",
        f"- **Category Classification Accuracy**: `{cat_hits}/{len(suite)}` (`{report['category_accuracy']*100:.1f}%`)",
        f"- **Quality & Boundary Pass Rate**: `{passed}/{len(suite)}` (`{report['quality_pass_rate']*100:.1f}%`)",
        "",
        "| ID | Domain | Category | Model | Latency (ms) | Pass | Preview |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        prev = r["preview"].replace("|", "/")[:75]
        lines.append(f"| `{r['id']}` | {r['domain']} | `{r['predicted_category']}` | `{r['model_used']}` | {r['latency_ms']} | {'YES' if r['passed'] else 'NO'} | {prev} |")

    (ROOT / "reports/all_domain_eval_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"All-domain eval complete: category={cat_hits}/{len(suite)}, passed={passed}/{len(suite)}")
    return report


if __name__ == "__main__":
    asyncio.run(main())
