"""Comprehensive end-to-end tests across ALL SIX modules, auth security fixes, and Platform Ops.

Runs 100% locally on CPU without external API keys, GPU, or Atlas network access.
"""
from __future__ import annotations

import os
import tempfile

from fastapi.testclient import TestClient
import pytest

from services.labs_service import module1_lab, module2_lab, module4_lab, module5_lab
from services.labs_service.module3_lab import LocalRAGPlatform, compute_cosine_pair, validate_citations_strict
from services.platform_ops import mcp_server, observability, reliability
from services.shared import database as shared_db
from services.shared.config import get_settings


@pytest.fixture()
def isolated_client(tmp_path, monkeypatch):
    db_file = str(tmp_path / "test_voicemate.sqlite3")
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("DEV_LOCAL_STORE_FALLBACK", "true")
    monkeypatch.setenv("DEV_LOCAL_STORE_PATH", db_file)
    monkeypatch.setenv("DEV_RETURN_RESET_TOKEN", "true")
    monkeypatch.setenv("ALLOW_SELF_ROLE_REGISTRATION", "false")
    monkeypatch.setenv("SEED_DEMO_USERS", "true")
    get_settings.cache_clear()
    shared_db.enable_local_fallback("pytest_isolated")

    # Import app after env overrides
    import run_local
    with TestClient(run_local.app) as client:
        yield client
    reliability.set_kill_switch(False, "reset after test", "pytest")
    get_settings.cache_clear()


def _login(client: TestClient, email: str, password: str) -> dict:
    r = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    token = r.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------------------
# SECURITY & AUTH FIX TESTS
# ---------------------------------------------------------------------------

def test_register_blocks_admin_role_escalation(isolated_client):
    r = isolated_client.post(
        "/api/v1/auth/register",
        json={"email": "attacker@example.com", "password": "StrongPassword@123", "full_name": "Test User", "role": "admin"},
    )
    assert r.status_code == 201
    assert r.json()["user"]["role"] == "student"


def test_forgot_password_blocks_unverified_reset_and_works_with_token(isolated_client):
    # Direct reset without token MUST fail (HTTP 400)
    bad = isolated_client.post(
        "/api/v1/auth/forgot-password",
        json={"email": "student@voicemate.ai", "new_password": "HackedPassword@123"},
    )
    assert bad.status_code == 400
    assert bad.json()["error"]["code"] == "RESET_TOKEN_REQUIRED"

    # Token flow works safely
    req = isolated_client.post("/api/v1/auth/forgot-password/request", json={"email": "student@voicemate.ai"})
    assert req.status_code == 200
    token = req.json().get("dev_reset_token")
    assert token

    ok = isolated_client.post(
        "/api/v1/auth/forgot-password/confirm",
        json={"email": "student@voicemate.ai", "reset_token": token, "new_password": "NewStudent@456!"},
    )
    assert ok.status_code == 200

    # Reusing the same token must fail
    reuse = isolated_client.post(
        "/api/v1/auth/forgot-password/confirm",
        json={"email": "student@voicemate.ai", "reset_token": token, "new_password": "AnotherPassword@789!"},
    )
    assert reuse.status_code == 400

    # Confirm login with new password succeeds
    login_r = isolated_client.post("/api/v1/auth/login", json={"email": "student@voicemate.ai", "password": "NewStudent@456!"})
    assert login_r.status_code == 200


def test_health_honestly_reports_dev_fallback(isolated_client):
    r = isolated_client.get("/api/v1/health/database")
    assert r.status_code == 200
    data = r.json()
    assert data["active_backend"] == "local_sqlite_dev_fallback"
    assert data["is_dev_fallback"] is True
    assert data["mongodb_status"] != "healthy"


# ---------------------------------------------------------------------------
# MODULE I — GenAI Concepts, Tokenization & Token Economics
# ---------------------------------------------------------------------------

def test_module1_real_multilingual_tokenizers():
    for lang, text in [
        ("English", "Transformers use self-attention to predict tokens."),
        ("Telugu", "కిరణజన్య సంయోగక్రియ ద్వారా మొక్కలు ఆహారాన్ని తయారు చేస్తాయి."),
        ("Hindi", "ट्रांसफॉर्मर मॉडल अगले टोकन की भविष्यवाणी करते हैं।"),
    ]:
        comp = module1_lab.compare_tokenizers(text)
        assert comp["detected_language"] == lang
        algos = {c["tokenizer_id"] for c in comp["comparisons"]}
        assert {"bpe", "wordpiece", "sentencepiece_unigram", "voicemate_word"}.issubset(algos)
        for c in comp["comparisons"]:
            assert c["token_count"] > 0
            assert len(c["tokens"]) == len(c["token_ids"])


def test_module1_economics_and_no_invented_prices():
    econ = module1_lab.calculate_token_economics(input_tokens=1000, output_tokens=300, requests_per_day=50, days_per_month=30)
    assert econ["total_tokens_per_request"] == 1300
    assert econ["monthly_requests"] == 1500
    by_id = {m["model_id"]: m for m in econ["models"]}
    # Local models have verified $0.00 API cost
    assert by_id["voicemate-encoder"]["cost_per_request_usd"] == 0.0
    assert by_id["voicemate-encoder"]["warning"] in ("overflow", "output_limit_exceeded")  # 1300 > 48 and 300 > 1
    # Unconfigured cloud models MUST NOT invent prices
    assert by_id["google/gemini-2.5-flash-lite"]["pricing_status"] == "unverified"
    assert by_id["google/gemini-2.5-flash-lite"]["estimated_monthly_cost_usd"] is None


def test_module1_live_disc_vs_gen_demo():
    res = module1_lab.run_discriminative_vs_generative_demo("What is photosynthesis?")
    assert res["discriminative"]["available"] is True
    assert res["generative"]["available"] is True
    assert len(res["generative"]["next_token_candidates"]) == 5


# ---------------------------------------------------------------------------
# MODULE II — Foundations of Generative Models (Real PyTorch Checkpoints)
# ---------------------------------------------------------------------------

def test_module2_real_attention_extraction_all_three_models():
    for mtype in ("encoder", "decoder", "seq2seq_cross"):
        res = module2_lab.visualize_attention("what is photosynthesis", model_type=mtype, layer_index=0)
        assert len(res["heads"]) == res["n_heads"]
        w = res["heads"][0]["attention_weights"]
        assert len(w) == len(res["query_tokens"])
        # Each softmax row sums close to 1.0
        assert abs(sum(v or 0.0 for v in w[-1]) - 1.0) < 0.05


def test_module2_next_token_and_decoding_playground():
    ntp = module2_lab.inspect_next_token_prediction("what is gravity", steps=4, greedy=True)
    assert len(ntp["steps"]) == 4
    assert ntp["steps"][0]["strategy"] == "greedy"
    assert len(ntp["steps"][0]["top_candidates"]) >= 3

    dec = module2_lab.decoding_playground("what is gravity", max_new_tokens=10)
    assert len(dec["comparisons"]) == 5
    assert dec["comparisons"][0]["greedy"] is True


def test_module2_architecture_comparison_and_lifecycle():
    comp = module2_lab.compare_architectures("explain binary search")
    assert len(comp["architectures"]) == 3
    for a in comp["architectures"]:
        assert a["live_output"] is not None

    lc = module2_lab.get_training_lifecycle()
    assert len(lc["stages"]) == 5
    assert "encoder_optimized" in lc["real_training_curves"]


# ---------------------------------------------------------------------------
# MODULE III — Embeddings, Vector Stores, RAG & Evaluation
# ---------------------------------------------------------------------------

def test_module3_ingestion_ownership_citation_eval_and_ivf(tmp_path):
    rag = LocalRAGPlatform(store_dir=str(tmp_path / "vs"))
    rag.store.create_collection("custom_notes")
    ing = rag.ingest_document(
        filename="alice_notes.txt",
        raw_bytes=b"Mitochondria generate ATP energy in eukaryotic cells through aerobic respiration.",
        owner_id="user_alice",
        collection="custom_notes",
        chunk_size=300,
        chunk_overlap=50,
    )
    assert ing["chunks_indexed"] >= 1

    # Bob cannot delete Alice's file
    assert rag.store.delete_document("custom_notes", "alice_notes.txt", owner_id="user_bob") == 0
    # Alice can delete her own file
    assert rag.store.delete_document("custom_notes", "alice_notes.txt", owner_id="user_alice") == 1

    # Default corpus query & strict citation verification
    q_res = rag.rag_query("What does photosynthesis do in chloroplasts?", collection="default", top_k=5)
    assert q_res["sources"]
    assert q_res["citation_report"]["valid_markers"] >= 1

    # Out-of-range citation flagged
    bad_cite = validate_citations_strict("Fact [99].", q_res["sources"])
    assert bad_cite["valid_markers"] == 0
    assert bad_cite["details"][0]["status"] == "invalid_out_of_range"

    # Sparse vs Dense comparison
    cmp_res = rag.compare_retrieval_methods("binary search complexity")
    assert {"tfidf_sparse", "bm25_sparse", "dense_cosine"} == set(cmp_res["methods"].keys())

    # Full evaluation metrics incl. NDCG@K
    ev = rag.run_evaluation(top_k=5)
    assert 0.5 <= ev["hit_rate_at_k"] <= 1.0
    assert 0.0 <= ev["ndcg_at_k"] <= 1.0
    assert 0.0 <= ev["mrr"] <= 1.0

    # IVF vs Exact Flat benchmark
    bn = rag.benchmark_index_tradeoffs(n_clusters=3, n_probe=1)
    assert 0.0 <= bn["ivf_recall_vs_exact"] <= 1.0

    # Cosine pair
    cp = compute_cosine_pair("plants absorb sunlight", "plants use sunlight")
    assert cp["tfidf_cosine_similarity"] > 0.2


# ---------------------------------------------------------------------------
# MODULE IV — Prompt Engineering, Versioning, Structured Outputs, Tools & Injection
# ---------------------------------------------------------------------------

def test_module4_prompt_versions_structured_tools_and_red_team():
    saved = module4_lab.save_prompt_version(
        prompt_id="pytest_prompt",
        title="Pytest Prompt",
        system_prompt="You are a concise tutor.",
        instructions="Use clear short sentences.",
        output_format="spoken",
        strategy="role",
        author="pytest",
        notes="v1",
    )
    v1 = saved["saved_version"]["version"]
    saved2 = module4_lab.save_prompt_version(
        prompt_id="pytest_prompt",
        title="Pytest Prompt",
        system_prompt="You are a very concise STEM tutor.",
        instructions="Use clear short sentences.",
        output_format="spoken",
        strategy="context_based",
        author="pytest",
        notes="v2",
    )
    v2 = saved2["saved_version"]["version"]
    diff = module4_lab.compare_prompt_versions("pytest_prompt", v1, v2)
    assert any(line.startswith("+") for line in diff["diff_lines"])
    restored = module4_lab.restore_prompt_version("pytest_prompt", v1, author="pytest")
    assert restored["saved_version"]["version"] == v2 + 1

    # Structured output with markdown fences repair
    good = module4_lab.validate_structured_output(
        "study_explanation",
        '```json\n{"topic":"DNA","summary":"Carries genetic instructions.","key_points":["Double helix",],"difficulty":"beginner"}\n```',
    )
    assert good["valid"] is True and good["used_fallback"] is False

    # Bad JSON safely returns fallback
    bad = module4_lab.validate_structured_output("quiz_item", "not valid json at all")
    assert bad["valid"] is False and bad["used_fallback"] is True

    # Red-team prompt injection suite
    rt = module4_lab.run_injection_red_team_suite()
    assert rt["accuracy"] >= 0.9, rt


@pytest.mark.asyncio
async def test_module4_safe_tool_execution_and_allowlist():
    ok = await module4_lab.execute_safe_tool("calculator", {"expression": "sqrt(144) + 25 * 4"})
    assert ok["ok"] is True and str(ok["result"]["result"]) == "112"

    blocked = await module4_lab.execute_safe_tool("shell_exec", {"cmd": "whoami"})
    assert blocked["ok"] is False and "allow-list" in blocked["error"]


# ---------------------------------------------------------------------------
# MODULE V — Fine-Tuning, Adaptation, DPO Math & Resumable LoRA Checkpoint
# ---------------------------------------------------------------------------

def test_module5_memory_dpo_datasets_and_resumable_lora(tmp_path):
    mem_qlora = module5_lab.estimate_training_memory(params_billions=7.0, method="qlora", precision="int4")
    assert mem_qlora["requires_cuda_gpu"] is True

    mem_small = module5_lab.estimate_training_memory(params_billions=0.5, method="lora", precision="fp16")
    assert mem_small["fits_16gb_cpu_laptop"] is True

    dpo = module5_lab.compute_dpo_loss(-12.0, -16.0, -13.0, -14.0, beta=0.1)
    assert dpo["dpo_loss"] > 0 and dpo["reward_margin"] > 0

    ds = module5_lab.inspect_all_datasets()
    assert ds["openfrontier_manifest"]["total_rows"] == 10051

    ckpt_dir = str(tmp_path / "lora_ckpt")
    r1 = module5_lab.run_resumable_lora_smoke_experiment(checkpoint_dir=ckpt_dir, steps=5, resume=False)
    assert r1["resumed_from_checkpoint"] is False and r1["end_step"] == 5
    r2 = module5_lab.run_resumable_lora_smoke_experiment(checkpoint_dir=ckpt_dir, steps=5, resume=True)
    assert r2["resumed_from_checkpoint"] is True and r2["start_step"] == 5 and r2["end_step"] == 10


# ---------------------------------------------------------------------------
# MODULE VI — Platform Ops, Observability, Kill Switch, MCP & End-to-End API
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_module6_platform_ops_mcp_and_kill_switch(isolated_client):
    student_h = _login(isolated_client, "student@voicemate.ai", "Student@123!")
    admin_h = _login(isolated_client, "admin@voicemate.ai", "Admin@123!")

    # Model policy selector enforces privacy
    sel = reliability.select_optimal_model(task="classification", privacy_required=True)
    assert "voicemate-encoder" == sel["recommended"]["model_id"]

    # Privacy-first trace redaction
    assert "test@example.com" not in observability.redact_pii("email test@example.com")
    tr = observability.record_trace("/test", "local", "m", 12.3, prompt_text="secret prompt")
    assert "redacted_prompt_preview" not in tr and tr["prompt_sha256_prefix"]

    # MCP initialize, tools/list, tools/call via HTTP API
    init_r = isolated_client.post("/api/v1/platform/mcp", headers=student_h, json={"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_r.status_code == 200 and init_r.json()["result"]["serverInfo"]["name"] == "voicemate-ai-safe-mcp"

    call_r = isolated_client.post(
        "/api/v1/platform/mcp",
        headers=student_h,
        json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "calculator", "arguments": {"expression": "2**10"}}},
    )
    assert call_r.status_code == 200
    assert "1024" in call_r.json()["result"]["content"][0]["text"]

    # Student cannot activate kill switch (RBAC)
    forbid = isolated_client.post("/api/v1/platform/kill-switch", headers=student_h, json={"enabled": True, "reason": "hack"})
    assert forbid.status_code == 403

    # Admin activates kill switch -> tool call pauses cleanly
    on = isolated_client.post("/api/v1/platform/kill-switch", headers=admin_h, json={"enabled": True, "reason": "maintenance"})
    assert on.status_code == 200 and on.json()["enabled"] is True

    paused = isolated_client.post("/api/v1/platform/mcp", headers=student_h, json={"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "utc_timestamp"}})
    assert "error" in paused.json()

    # Dynamic model registry reflects real disk artifacts
    reg = isolated_client.get("/api/v1/models/registry", headers=student_h)
    assert reg.status_code == 200
    assert len(reg.json()["models"]) >= 6
