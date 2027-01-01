"""Module VI — Reliability (retry/backoff, circuit breaker, kill switch, HITL) & policy-based model selection."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import os
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, TypeVar
import uuid

from services.labs_service.module1_lab import get_model_catalog
from services.shared.config import get_settings

T = TypeVar("T")

HITL_QUEUE_PATH = os.path.join("data", "observability", "hitl_queue.json")
_kill_switch_state: Dict[str, Any] = {"enabled": False, "reason": "", "updated_by": "system", "updated_at": None}


def is_kill_switch_active() -> bool:
    return bool(get_settings().KILL_SWITCH_ENABLED or _kill_switch_state["enabled"])


def get_kill_switch_status() -> Dict[str, Any]:
    return {
        "enabled": is_kill_switch_active(),
        "env_locked": bool(get_settings().KILL_SWITCH_ENABLED),
        "runtime_enabled": _kill_switch_state["enabled"],
        "reason": _kill_switch_state["reason"],
        "updated_by": _kill_switch_state["updated_by"],
        "updated_at": _kill_switch_state["updated_at"],
    }


def set_kill_switch(enabled: bool, reason: str, actor: str) -> Dict[str, Any]:
    _kill_switch_state["enabled"] = bool(enabled)
    _kill_switch_state["reason"] = reason.strip()[:300]
    _kill_switch_state["updated_by"] = actor
    _kill_switch_state["updated_at"] = datetime.now(timezone.utc).isoformat()
    return get_kill_switch_status()


class CircuitBreaker:
    """Simple async-safe circuit breaker (closed -> open -> half_open)."""

    def __init__(self, name: str, failure_threshold: int = 3, reset_timeout_sec: float = 30.0) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.reset_timeout_sec = reset_timeout_sec
        self.failures = 0
        self.state = "closed"
        self.opened_at: Optional[float] = None

    def allow_request(self) -> bool:
        if self.state == "closed":
            return True
        if self.state == "open" and self.opened_at is not None:
            if (time.monotonic() - self.opened_at) >= self.reset_timeout_sec:
                self.state = "half_open"
                return True
            return False
        return True

    def record_success(self) -> None:
        self.failures = 0
        self.state = "closed"
        self.opened_at = None

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self.state = "open"
            self.opened_at = time.monotonic()

    def status(self) -> Dict[str, Any]:
        return {"name": self.name, "state": self.state, "failures": self.failures, "threshold": self.failure_threshold}


async def retry_async(
    fn: Callable[[], Awaitable[T]],
    max_retries: int = 2,
    base_delay: float = 0.25,
    timeout_sec: float = 15.0,
) -> T:
    """Execute async coroutine with timeout and exponential backoff."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return await asyncio.wait_for(fn(), timeout=timeout_sec)
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                await asyncio.sleep(base_delay * (2 ** attempt))
    assert last_exc is not None
    raise last_exc


def select_optimal_model(
    task: str = "general_qa",
    language: str = "english",
    privacy_required: bool = False,
    context_tokens_needed: int = 512,
    prefer_low_latency: bool = False,
    prefer_low_cost: bool = True,
) -> Dict[str, Any]:
    """Policy-based model router scoring configured models with explicit rationale."""
    catalog = get_model_catalog()
    scored = []
    for m in catalog:
        score = 50.0
        reasons: List[str] = []

        # Hard privacy filter
        is_cloud = "closed api" in m["model_type"].lower() or "external cloud" in m["privacy"].lower()
        if privacy_required and is_cloud:
            score -= 100.0
            reasons.append("Disqualified: external cloud violates privacy_required.")
        elif privacy_required and not is_cloud:
            score += 25.0
            reasons.append("On-device execution satisfies privacy requirement.")

        # Availability check
        if m["available"]:
            score += 30.0
            reasons.append("Available in current environment.")
        else:
            score -= 40.0
            reasons.append("Currently unavailable / unconfigured locally.")

        # Context fit
        if m["context_window"] >= context_tokens_needed:
            score += 15.0
            reasons.append(f"Context window ({m['context_window']}) fits request ({context_tokens_needed}).")
        else:
            score -= 50.0
            reasons.append(f"Context window too small ({m['context_window']} < {context_tokens_needed}).")

        # Task affinity
        if task == "classification" and "encoder" in m["id"]:
            score += 75.0
            reasons.append("Encoder-only classifier ideal for intent classification.")
        elif task == "simplification" and ("seq2seq" in m["id"] or "flan-t5" in m["id"] or "qwen" in m["id"].lower()):
            score += 25.0
            reasons.append("Seq2seq / instruction model tailored for simplification.")
        elif task == "multimodal" and ("image" in m["modalities"] or "audio" in m["modalities"]):
            score += 30.0
            reasons.append("Supports multimodal input natively.")
        elif task == "next_token_demo" and m["id"] == "voicemate-decoder":
            score += 40.0
            reasons.append("Exposes real causal logits & attention weights.")
        elif task == "deep_research" and m["context_window"] >= 32000:
            score += 25.0
            reasons.append("Large context window handles multi-source synthesis.")

        # Language affinity
        if language.lower() in ("telugu", "hindi", "multilingual"):
            if "gemini" in m["id"].lower() or "qwen" in m["id"].lower() or "gpt" in m["id"].lower():
                score += 20.0
                reasons.append("Better multilingual coverage.")
            else:
                score -= 15.0
                reasons.append("Trained predominantly on English.")

        # Latency & cost preferences
        if prefer_low_latency and m["measured_latency_ms"] is not None and m["measured_latency_ms"] < 50:
            score += 20.0
            reasons.append(f"Low measured latency ({m['measured_latency_ms']} ms).")
        if prefer_low_cost and m["pricing"]["pricing_status"] == "local_free":
            score += 15.0
            reasons.append("Zero per-token API cost (local).")

        scored.append(
            {
                "model_id": m["id"],
                "name": m["name"],
                "available": m["available"],
                "score": round(score, 1),
                "reasons": reasons,
                "pricing_status": m["pricing"]["pricing_status"],
                "privacy": m["privacy"],
            }
        )

    scored.sort(key=lambda x: x["score"], reverse=True)
    return {
        "policy_input": {
            "task": task,
            "language": language,
            "privacy_required": privacy_required,
            "context_tokens_needed": context_tokens_needed,
            "prefer_low_latency": prefer_low_latency,
            "prefer_low_cost": prefer_low_cost,
        },
        "recommended": scored[0] if scored else None,
        "rankings": scored,
    }


def _load_hitl() -> List[Dict[str, Any]]:
    if not os.path.exists(HITL_QUEUE_PATH):
        return []
    with open(HITL_QUEUE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_hitl(items: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(HITL_QUEUE_PATH), exist_ok=True)
    with open(HITL_QUEUE_PATH, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)


def enqueue_hitl_review(item_type: str, summary: str, risk_reason: str, submitted_by: str) -> Dict[str, Any]:
    items = _load_hitl()
    entry = {
        "id": str(uuid.uuid4())[:8],
        "item_type": item_type,
        "summary": summary[:300],
        "risk_reason": risk_reason[:200],
        "status": "pending",
        "submitted_by": submitted_by,
        "reviewed_by": None,
        "decision_note": "",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    items.append(entry)
    _save_hitl(items)
    return entry


def list_hitl_reviews() -> List[Dict[str, Any]]:
    return list(reversed(_load_hitl()))


def resolve_hitl_review(item_id: str, decision: str, reviewer: str, note: str = "") -> Dict[str, Any]:
    if decision not in ("approved", "rejected"):
        raise ValueError("Decision must be 'approved' or 'rejected'.")
    items = _load_hitl()
    for it in items:
        if it["id"] == item_id:
            it["status"] = decision
            it["reviewed_by"] = reviewer
            it["decision_note"] = note[:300]
            it["reviewed_at"] = datetime.now(timezone.utc).isoformat()
            _save_hitl(items)
            return it
    raise KeyError(f"HITL review '{item_id}' not found.")


circuit_breakers: Dict[str, CircuitBreaker] = {
    "gemini": CircuitBreaker("gemini"),
    "firecrawl": CircuitBreaker("firecrawl"),
    "openai": CircuitBreaker("openai"),
}
