"""Privacy-first structured observability collector + optional Langfuse/LangSmith exporter."""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
import re
import threading
from typing import Any, Deque, Dict, List, Optional

from services.shared.config import get_settings

TRACE_FILE = os.path.join("data", "observability", "traces.jsonl")
_lock = threading.RLock()
_ring: Deque[Dict[str, Any]] = deque(maxlen=500)


def redact_pii(text: str) -> str:
    """Redact emails, phone-like strings, and API key patterns before logging."""
    if not text:
        return ""
    s = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[REDACTED_EMAIL]", text)
    s = re.sub(r"(sk-|AIza|fc-)[A-Za-z0-9_\-]{10,}", "[REDACTED_SECRET]", s)
    s = re.sub(r"\b\d{10,13}\b", "[REDACTED_NUMBER]", s)
    return s


def record_trace(
    route: str,
    provider: str,
    model: str,
    duration_ms: float,
    input_tokens: int = 0,
    output_tokens: int = 0,
    retrieval_ms: Optional[float] = None,
    status: str = "ok",
    error_type: Optional[str] = None,
    estimated_cost_usd: Optional[float] = None,
    prompt_text: str = "",
    correlation_id: str = "",
) -> Dict[str, Any]:
    """Record a safe, structured trace without storing sensitive prompt contents by default."""
    settings = get_settings()
    entry: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "correlation_id": correlation_id,
        "route": route,
        "provider": provider,
        "model": model,
        "duration_ms": round(float(duration_ms), 2),
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "total_tokens": int(input_tokens) + int(output_tokens),
        "retrieval_ms": round(float(retrieval_ms), 2) if retrieval_ms is not None else None,
        "status": status,
        "error_type": error_type,
        "estimated_cost_usd": estimated_cost_usd,
        "prompt_sha256_prefix": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:12] if prompt_text else None,
        "prompt_char_len": len(prompt_text),
    }
    if settings.STORE_PROMPT_CONTENT_IN_LOGS and prompt_text:
        entry["redacted_prompt_preview"] = redact_pii(prompt_text)[:160]

    with _lock:
        _ring.append(entry)
        try:
            os.makedirs(os.path.dirname(TRACE_FILE), exist_ok=True)
            with open(TRACE_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception:
            pass
    return entry


def get_exporter_status() -> Dict[str, Any]:
    settings = get_settings()
    lf_keys = bool(settings.LANGFUSE_PUBLIC_KEY and settings.LANGFUSE_SECRET_KEY)
    lf_sdk = importlib.util.find_spec("langfuse") is not None
    ls_keys = bool(settings.LANGSMITH_API_KEY)
    ls_sdk = importlib.util.find_spec("langsmith") is not None
    return {
        "local_jsonl": {"status": "active", "path": TRACE_FILE, "stores_raw_prompts": settings.STORE_PROMPT_CONTENT_IN_LOGS},
        "langfuse": {
            "configured": lf_keys,
            "sdk_installed": lf_sdk,
            "host": settings.LANGFUSE_HOST,
            "status": "active" if (lf_keys and lf_sdk) else ("missing_sdk" if lf_keys else "unconfigured"),
        },
        "langsmith": {
            "configured": ls_keys,
            "sdk_installed": ls_sdk,
            "project": settings.LANGSMITH_PROJECT,
            "status": "active" if (ls_keys and ls_sdk) else ("missing_sdk" if ls_keys else "unconfigured"),
        },
    }


def get_recent_traces(limit: int = 50) -> List[Dict[str, Any]]:
    with _lock:
        items = list(_ring)
    items.reverse()
    return items[: max(1, min(limit, 200))]


def get_observability_summary() -> Dict[str, Any]:
    with _lock:
        items = list(_ring)
    if not items:
        return {
            "total_requests": 0,
            "error_count": 0,
            "error_rate_pct": 0.0,
            "avg_duration_ms": 0.0,
            "p95_duration_ms": 0.0,
            "total_tokens": 0,
            "known_estimated_cost_usd": 0.0,
            "by_provider": {},
            "exporters": get_exporter_status(),
        }
    durs = sorted(x["duration_ms"] for x in items)
    errors = sum(1 for x in items if x["status"] != "ok")
    p95_idx = min(len(durs) - 1, int(0.95 * len(durs)))
    by_prov: Dict[str, int] = {}
    for x in items:
        by_prov[x["provider"]] = by_prov.get(x["provider"], 0) + 1
    known_cost = sum(float(x["estimated_cost_usd"]) for x in items if x["estimated_cost_usd"] is not None)
    return {
        "total_requests": len(items),
        "error_count": errors,
        "error_rate_pct": round((errors / len(items)) * 100.0, 2),
        "avg_duration_ms": round(sum(durs) / len(durs), 2),
        "p95_duration_ms": round(durs[p95_idx], 2),
        "total_tokens": sum(x["total_tokens"] for x in items),
        "known_estimated_cost_usd": round(known_cost, 6),
        "by_provider": by_prov,
        "exporters": get_exporter_status(),
    }
