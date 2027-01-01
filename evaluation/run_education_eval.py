#!/usr/bin/env python3
"""Evaluate the 100-question Education, Syllabus, General Knowledge & RAG dataset."""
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
from services.ai_engine.router import run_intelligent_answer  # noqa: E402


async def main() -> dict:
    data_path = ROOT / "datasets/evaluation/education_and_general_eval_100.json"
    items = json.loads(data_path.read_text(encoding="utf-8"))

    by_group = {}
    route_matches = 0
    for item in items:
        cls = classify_question(item["query"])
        g = item["group"]
        by_group.setdefault(g, {"total": 0, "routed_correctly": 0})
        by_group[g]["total"] += 1
        # Check group-appropriate routing
        cat = cls["category"]
        ok = False
        if g == "institution" and cat in ("educational_institution", "syllabus_curriculum", "company_organization"):
            ok = True
        elif g == "syllabus" and cat == "syllabus_curriculum":
            ok = True
        elif g == "academic" and cat in ("academic", "programming_technical", "general_knowledge", "syllabus_curriculum"):
            ok = True
        elif g == "general" and cat in ("general_knowledge", "academic", "programming_technical"):
            ok = True
        elif g == "web_research" and cls["route"] in ("web", "deep_research"):
            ok = True
        elif g == "uploaded_docs" and cat == "uploaded_documents":
            ok = True
        if ok:
            route_matches += 1
            by_group[g]["routed_correctly"] += 1

    # Live end-to-end sample across key user prompts (institutions, syllabus, academic, general)
    live_prompts = [
        "Give me details about Saint Joseph's School, Banka.",
        "Explain KL University and its B.Tech CSE programme.",
        "What is the syllabus for B.Tech CSE 2nd year?",
        "Explain the complete DBMS syllabus.",
        "What are the subjects in B.Tech ECE?",
        "Explain photosynthesis in simple language.",
    ]
    live_results = []
    for q in live_prompts:
        t0 = time.perf_counter()
        res = await run_intelligent_answer(q)
        lat = round((time.perf_counter() - t0) * 1000, 1)
        live_results.append(
            {
                "query": q,
                "route": res["route"],
                "category": res["question_category"],
                "model_used": res["model_used"],
                "citation_count": len(res.get("citations", [])),
                "latency_ms": lat,
                "answer_preview": (res["answer"] or "")[:180],
            }
        )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_questions": len(items),
        "routing_accuracy": round(route_matches / len(items), 4),
        "by_group": by_group,
        "live_sample_results": live_results,
    }
    (ROOT / "reports/education_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Education & General Intelligence Evaluation Report",
        "",
        f"- **Generated At**: `{report['generated_at']}`",
        f"- **Dataset Size**: `{report['total_questions']}` questions (20 institution, 20 syllabus, 20 academic, 20 general, 10 web research, 10 uploaded docs)",
        f"- **Routing Accuracy**: `{route_matches}/{len(items)}` (`{report['routing_accuracy']*100:.1f}%`)",
        "",
        "## Live End-to-End Sample Results",
        "",
        "| Query | Category | Model | Citations | Latency (ms) | Preview |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in live_results:
        prev = r["answer_preview"].replace("\n", " ").replace("|", "/")[:90]
        lines.append(f"| {r['query']} | `{r['category']}` | `{r['model_used']}` | {r['citation_count']} | {r['latency_ms']} | {prev} |")

    (ROOT / "reports/education_eval_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved education_eval_report.json (routing={route_matches}/{len(items)}, live={len(live_results)})")
    return report


if __name__ == "__main__":
    asyncio.run(main())
