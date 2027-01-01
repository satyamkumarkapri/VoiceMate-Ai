"""Unified FastAPI Router exposing Modules I–VI Generative AI & AI Platform Engineering Labs."""
from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from services.labs_service import module1_lab, module2_lab, module4_lab, module5_lab
from services.labs_service.module3_lab import compute_cosine_pair, rag_platform
from services.module3_service.vector_stores import get_vector_store_catalog
from services.platform_ops import mcp_server, observability, reliability
from services.shared.config import get_settings
from services.shared.schemas import TokenUser, UserRole
from services.shared.security import get_current_user, require_roles

router = APIRouter(prefix="/api/v1", tags=["Six-Module GenAI Labs"])


def _trace(route: str, provider: str, model: str, t0: float, in_tok: int = 0, out_tok: int = 0, req: Optional[Request] = None, err: Optional[str] = None, prompt: str = ""):
    cid = req.headers.get("X-Correlation-ID", "") if req else ""
    observability.record_trace(
        route=route,
        provider=provider,
        model=model,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        input_tokens=in_tok,
        output_tokens=out_tok,
        status="error" if err else "ok",
        error_type=err,
        prompt_text=prompt,
        correlation_id=cid,
    )


def _check_kill_switch():
    if reliability.is_kill_switch_active():
        raise HTTPException(
            status_code=503,
            detail={
                "code": "KILL_SWITCH_ACTIVE",
                "message": "Emergency kill switch is enabled by administrator. AI lab execution is temporarily paused.",
            },
        )


# ===========================================================================
# MODULE I — Generative AI, Model Comparison, Tokenization & Economics
# ===========================================================================

class TokenizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    tokenizer_id: str = Field(default="bpe")
    context_window: int = Field(default=4096, ge=16, le=2000000)
    estimated_output_tokens: int = Field(default=250, ge=0, le=64000)
    model_id: str = Field(default="voicemate-decoder")


class TokenEconomicsRequest(BaseModel):
    input_tokens: int = Field(..., ge=0, le=2000000)
    output_tokens: int = Field(..., ge=0, le=200000)
    requests_per_day: int = Field(default=100, ge=1, le=10000000)
    days_per_month: int = Field(default=30, ge=1, le=31)


class TextInputRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


@router.get("/module1-lab/concepts")
async def m1_concepts(current_user: TokenUser = Depends(get_current_user)) -> dict:
    return {"concepts": module1_lab.AI_CONCEPTS, "sample_texts": module1_lab.SAMPLE_MULTILINGUAL_TEXTS}


@router.post("/module1-lab/disc-vs-gen")
async def m1_disc_vs_gen(payload: TextInputRequest, request: Request, current_user: TokenUser = Depends(get_current_user)) -> dict:
    t0 = time.perf_counter()
    res = module1_lab.run_discriminative_vs_generative_demo(payload.text)
    _trace("/module1-lab/disc-vs-gen", "local_pytorch", "encoder+decoder", t0, req=request, prompt=payload.text)
    return res


@router.get("/module1-lab/models")
async def m1_models(current_user: TokenUser = Depends(get_current_user)) -> dict:
    return {"models": module1_lab.get_model_catalog()}


@router.post("/module1-lab/tokenize")
async def m1_tokenize(payload: TokenizeRequest, request: Request, current_user: TokenUser = Depends(get_current_user)) -> dict:
    t0 = time.perf_counter()
    try:
        res = module1_lab.tokenize_text(
            text=payload.text,
            tokenizer_id=payload.tokenizer_id,
            context_window=payload.context_window,
            estimated_output_tokens=payload.estimated_output_tokens,
            model_id=payload.model_id,
        )
        _trace("/module1-lab/tokenize", "local_tokenizers", payload.tokenizer_id, t0, in_tok=res["token_count"], req=request, prompt=payload.text)
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"code": "INVALID_TOKENIZER", "message": str(exc)})


@router.post("/module1-lab/tokenize/compare")
async def m1_tokenize_compare(payload: TextInputRequest, current_user: TokenUser = Depends(get_current_user)) -> dict:
    return module1_lab.compare_tokenizers(payload.text)


@router.post("/module1-lab/economics")
async def m1_economics(payload: TokenEconomicsRequest, current_user: TokenUser = Depends(get_current_user)) -> dict:
    return module1_lab.calculate_token_economics(
        input_tokens=payload.input_tokens,
        output_tokens=payload.output_tokens,
        requests_per_day=payload.requests_per_day,
        days_per_month=payload.days_per_month,
    )


# ===========================================================================
# MODULE II — Foundations of Generative Models (Real PyTorch Attention & Logits)
# ===========================================================================

class NextTokenRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=500)
    steps: int = Field(default=5, ge=1, le=16)
    top_k_display: int = Field(default=8, ge=3, le=15)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_k_sample: int = Field(default=20, ge=0, le=100)
    top_p: float = Field(default=0.9, ge=0.1, le=1.0)
    greedy: bool = True


class AttentionRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=400)
    model_type: str = Field(default="encoder", pattern="^(encoder|decoder|seq2seq_cross)$")
    layer_index: int = Field(default=0, ge=0, le=5)
    target_text: str = Field(default="the answer is", max_length=200)


class DecodingRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=500)
    max_new_tokens: int = Field(default=20, ge=4, le=48)
    temperature: float = Field(default=0.8, ge=0.05, le=2.0)
    top_k: int = Field(default=20, ge=0, le=100)
    top_p: float = Field(default=0.9, ge=0.1, le=1.0)


@router.post("/module2-lab/next-token")
async def m2_next_token(payload: NextTokenRequest, request: Request, current_user: TokenUser = Depends(get_current_user)) -> dict:
    t0 = time.perf_counter()
    try:
        res = module2_lab.inspect_next_token_prediction(**payload.model_dump())
        _trace("/module2-lab/next-token", "local_pytorch", "DecoderLMTransformer", t0, out_tok=len(res["steps"]), req=request, prompt=payload.prompt)
        return res
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail={"code": "MODEL_MISSING", "message": str(exc)})


@router.post("/module2-lab/attention")
async def m2_attention(payload: AttentionRequest, request: Request, current_user: TokenUser = Depends(get_current_user)) -> dict:
    t0 = time.perf_counter()
    try:
        res = module2_lab.visualize_attention(**payload.model_dump())
        _trace("/module2-lab/attention", "local_pytorch", payload.model_type, t0, req=request, prompt=payload.text)
        return res
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail={"code": "ATTENTION_ERROR", "message": str(exc)})


@router.post("/module2-lab/architecture-trace")
async def m2_trace(payload: Dict[str, Any], current_user: TokenUser = Depends(get_current_user)) -> dict:
    text = str(payload.get("text", "What is photosynthesis?"))[:400]
    mtype = str(payload.get("model_type", "encoder"))
    if mtype not in ("encoder", "decoder", "seq2seq"):
        raise HTTPException(status_code=400, detail={"code": "INVALID_MODEL", "message": "model_type must be encoder, decoder, or seq2seq"})
    return module2_lab.inspect_architecture_trace(text, mtype)


@router.post("/module2-lab/compare-architectures")
async def m2_compare(payload: TextInputRequest, current_user: TokenUser = Depends(get_current_user)) -> dict:
    return module2_lab.compare_architectures(payload.text)


@router.post("/module2-lab/decoding-playground")
async def m2_decoding(payload: DecodingRequest, current_user: TokenUser = Depends(get_current_user)) -> dict:
    return module2_lab.decoding_playground(**payload.model_dump())


@router.get("/module2-lab/lifecycle")
async def m2_lifecycle(current_user: TokenUser = Depends(get_current_user)) -> dict:
    return module2_lab.get_training_lifecycle()


# ===========================================================================
# MODULE III — Embeddings, Vector Stores & Grounded RAG Platform
# ===========================================================================

class CollectionCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=64)


class LabRAGQueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    collection: str = Field(default="default")
    top_k: int = Field(default=5, ge=1, le=12)
    similarity_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    document_filter: str = ""


class CosinePairRequest(BaseModel):
    text_a: str = Field(..., min_length=1, max_length=2000)
    text_b: str = Field(..., min_length=1, max_length=2000)


@router.get("/module3-lab/vector-stores")
async def m3_vector_stores(current_user: TokenUser = Depends(get_current_user)) -> dict:
    return {"vector_stores": get_vector_store_catalog(), "active_local_backend": rag_platform.store.backend_id}


@router.get("/module3-lab/collections")
async def m3_list_collections(current_user: TokenUser = Depends(get_current_user)) -> dict:
    rag_platform.ensure_default_corpus_indexed()
    return {"collections": rag_platform.store.list_collections()}


@router.post("/module3-lab/collections", status_code=201)
async def m3_create_collection(payload: CollectionCreateRequest, current_user: TokenUser = Depends(get_current_user)) -> dict:
    rag_platform.store.create_collection(payload.name)
    return {"created": True, "collections": rag_platform.store.list_collections()}


@router.delete("/module3-lab/collections/{collection}")
async def m3_delete_collection(collection: str, current_user: TokenUser = Depends(get_current_user)) -> dict:
    ok = rag_platform.store.delete_collection(collection)
    if not ok:
        raise HTTPException(status_code=400, detail={"code": "DELETE_FAILED", "message": "Cannot delete 'default' or missing collection."})
    return {"deleted": True, "collection": collection}


@router.post("/module3-lab/upload")
async def m3_upload(
    file: UploadFile = File(...),
    collection: str = Form(default="default"),
    chunk_size: int = Form(default=500),
    chunk_overlap: int = Form(default=80),
    current_user: TokenUser = Depends(get_current_user),
) -> dict:
    settings = get_settings()
    raw = await file.read()
    if len(raw) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail={"code": "FILE_TOO_LARGE", "message": "File exceeds configured upload limit."})
    try:
        return rag_platform.ingest_document(
            filename=os.path.basename(file.filename or "document.txt"),
            raw_bytes=raw,
            owner_id=current_user.user_id,
            collection=collection,
            chunk_size=max(100, min(chunk_size, 2000)),
            chunk_overlap=max(0, min(chunk_overlap, 500)),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"code": "INGEST_ERROR", "message": str(exc)})


@router.get("/module3-lab/documents")
async def m3_list_docs(collection: str = "default", current_user: TokenUser = Depends(get_current_user)) -> dict:
    rag_platform.ensure_default_corpus_indexed()
    owner_filter = None if current_user.role == UserRole.ADMIN else current_user.user_id
    return {"collection": collection, "documents": rag_platform.store.list_documents(collection, owner_id=owner_filter)}


@router.delete("/module3-lab/documents/{collection}/{filename}")
async def m3_delete_doc(collection: str, filename: str, current_user: TokenUser = Depends(get_current_user)) -> dict:
    owner_filter = None if current_user.role == UserRole.ADMIN else current_user.user_id
    deleted = rag_platform.store.delete_document(collection, os.path.basename(filename), owner_id=owner_filter)
    if deleted == 0:
        raise HTTPException(status_code=404, detail={"code": "NOT_FOUND_OR_FORBIDDEN", "message": "Document not found or you do not own it."})
    return {"deleted_chunks": deleted, "filename": filename, "collection": collection}


@router.post("/module3-lab/query")
async def m3_query(payload: LabRAGQueryRequest, request: Request, current_user: TokenUser = Depends(get_current_user)) -> dict:
    t0 = time.perf_counter()
    owner_filter = None if current_user.role == UserRole.ADMIN else current_user.user_id
    res = rag_platform.rag_query(
        question=payload.question,
        collection=payload.collection,
        top_k=payload.top_k,
        similarity_threshold=payload.similarity_threshold,
        document_filter=payload.document_filter,
        owner_id=owner_filter,
    )
    _trace("/module3-lab/query", res["vector_store"], res["embedding_backend"], t0, req=request, prompt=payload.question)
    return res


@router.post("/module3-lab/compare-retrieval")
async def m3_compare_retrieval(payload: LabRAGQueryRequest, current_user: TokenUser = Depends(get_current_user)) -> dict:
    owner_filter = None if current_user.role == UserRole.ADMIN else current_user.user_id
    return rag_platform.compare_retrieval_methods(payload.question, collection=payload.collection, top_k=payload.top_k, owner_id=owner_filter)


@router.post("/module3-lab/cosine")
async def m3_cosine(payload: CosinePairRequest, current_user: TokenUser = Depends(get_current_user)) -> dict:
    return compute_cosine_pair(payload.text_a, payload.text_b)


@router.get("/module3-lab/evaluate")
async def m3_evaluate(top_k: int = 5, current_user: TokenUser = Depends(get_current_user)) -> dict:
    return rag_platform.run_evaluation(top_k=max(1, min(top_k, 10)))


@router.get("/module3-lab/index-benchmark")
async def m3_index_benchmark(n_clusters: int = 3, n_probe: int = 1, current_user: TokenUser = Depends(get_current_user)) -> dict:
    return rag_platform.benchmark_index_tradeoffs(n_clusters=n_clusters, n_probe=n_probe)


# ===========================================================================
# MODULE IV — Prompt Engineering Studio, Versioning, Structured Outputs & Safety
# ===========================================================================

class PromptBuildRequest(BaseModel):
    system_prompt: str = ""
    user_prompt: str = Field(..., min_length=1, max_length=4000)
    context: str = ""
    instructions: str = ""
    output_format: str = Field(default="markdown")
    strategy: str = Field(default="zero_shot")
    sanitize_context: bool = True


class PromptSaveRequest(BaseModel):
    prompt_id: str = Field(..., min_length=2, max_length=80)
    title: str = Field(..., min_length=2, max_length=120)
    system_prompt: str
    instructions: str = ""
    output_format: str = "markdown"
    strategy: str = "zero_shot"
    notes: str = ""


class StructuredValidateRequest(BaseModel):
    schema_name: str
    raw_output: str


class SafeToolRequest(BaseModel):
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)


class HumanEvalRequest(BaseModel):
    prompt: str
    response_text: str
    human_label: str = Field(..., pattern="^(pass|fail)$")
    notes: str = ""
    must_include: List[str] = Field(default_factory=list)


@router.get("/module4-lab/strategies")
async def m4_strategies(current_user: TokenUser = Depends(get_current_user)) -> dict:
    return {"strategies": module4_lab.STRATEGIES, "schemas": sorted(module4_lab.SCHEMA_REGISTRY.keys()), "tools": module4_lab.SAFE_TOOL_ALLOWLIST}


@router.post("/module4-lab/build")
async def m4_build(payload: PromptBuildRequest, current_user: TokenUser = Depends(get_current_user)) -> dict:
    _check_kill_switch()
    return module4_lab.build_prompt(**payload.model_dump())


@router.get("/module4-lab/prompts")
async def m4_list_prompts(current_user: TokenUser = Depends(get_current_user)) -> dict:
    return {"prompts": module4_lab.list_prompt_templates()}


@router.post("/module4-lab/prompts", status_code=201)
async def m4_save_prompt(payload: PromptSaveRequest, current_user: TokenUser = Depends(get_current_user)) -> dict:
    return module4_lab.save_prompt_version(**payload.model_dump(), author=current_user.email)


@router.get("/module4-lab/prompts/{prompt_id}")
async def m4_prompt_history(prompt_id: str, current_user: TokenUser = Depends(get_current_user)) -> dict:
    try:
        return module4_lab.get_prompt_history(prompt_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": str(exc)})


@router.get("/module4-lab/prompts/{prompt_id}/diff")
async def m4_prompt_diff(prompt_id: str, v_from: int, v_to: int, current_user: TokenUser = Depends(get_current_user)) -> dict:
    try:
        return module4_lab.compare_prompt_versions(prompt_id, v_from, v_to)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": str(exc)})


@router.post("/module4-lab/prompts/{prompt_id}/restore/{version}")
async def m4_prompt_restore(prompt_id: str, version: int, current_user: TokenUser = Depends(get_current_user)) -> dict:
    try:
        return module4_lab.restore_prompt_version(prompt_id, version, author=current_user.email)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": str(exc)})


@router.post("/module4-lab/prompts/{prompt_id}/regression")
async def m4_prompt_regression(prompt_id: str, current_user: TokenUser = Depends(get_current_user)) -> dict:
    try:
        return module4_lab.run_regression_suite(prompt_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": str(exc)})


@router.post("/module4-lab/structured/validate")
async def m4_validate_structured(payload: StructuredValidateRequest, current_user: TokenUser = Depends(get_current_user)) -> dict:
    try:
        return module4_lab.validate_structured_output(payload.schema_name, payload.raw_output)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"code": "INVALID_SCHEMA", "message": str(exc)})


@router.post("/module4-lab/tools/execute")
async def m4_execute_tool(payload: SafeToolRequest, current_user: TokenUser = Depends(get_current_user)) -> dict:
    _check_kill_switch()
    return await module4_lab.execute_safe_tool(payload.tool_name, payload.arguments, user_role=current_user.role.value)


@router.post("/module4-lab/evaluations/human", status_code=201)
async def m4_record_human_eval(payload: HumanEvalRequest, current_user: TokenUser = Depends(get_current_user)) -> dict:
    return module4_lab.record_human_evaluation(**payload.model_dump())


@router.get("/module4-lab/evaluations/agreement")
async def m4_agreement(current_user: TokenUser = Depends(get_current_user)) -> dict:
    return module4_lab.get_agreement_report()


@router.post("/module4-lab/injection/check")
async def m4_check_injection(payload: TextInputRequest, current_user: TokenUser = Depends(get_current_user)) -> dict:
    return module4_lab.detect_prompt_injection(payload.text)


@router.get("/module4-lab/injection/red-team")
async def m4_red_team(current_user: TokenUser = Depends(get_current_user)) -> dict:
    return module4_lab.run_injection_red_team_suite()


# ===========================================================================
# MODULE V — Fine-Tuning, Adaptation, Datasets & Alignment Math
# ===========================================================================

class MemoryEstimateRequest(BaseModel):
    params_billions: float = Field(default=0.5, gt=0.01, le=200.0)
    method: str = Field(default="lora", pattern="^(inference|full|lora|qlora|adapters)$")
    precision: str = Field(default="fp16", pattern="^(fp32|fp16|bf16|int8|int4)$")
    lora_rank: int = Field(default=8, ge=1, le=128)
    batch_size: int = Field(default=1, ge=1, le=64)
    seq_len: int = Field(default=256, ge=32, le=8192)


class DPOLossRequest(BaseModel):
    logp_chosen: float = -12.5
    logp_rejected: float = -15.0
    ref_logp_chosen: float = -13.0
    ref_logp_rejected: float = -14.2
    beta: float = Field(default=0.1, gt=0.0, le=2.0)


@router.get("/module5-lab/approaches")
async def m5_approaches(current_user: TokenUser = Depends(get_current_user)) -> dict:
    return {"approaches": module5_lab.ADAPTATION_MATRIX, "alignment_concepts": module5_lab.ALIGNMENT_CONCEPTS}


@router.post("/module5-lab/memory-estimate")
async def m5_memory(payload: MemoryEstimateRequest, current_user: TokenUser = Depends(get_current_user)) -> dict:
    return module5_lab.estimate_training_memory(**payload.model_dump())


@router.get("/module5-lab/datasets")
async def m5_datasets(current_user: TokenUser = Depends(get_current_user)) -> dict:
    return module5_lab.inspect_all_datasets()


@router.post("/module5-lab/dpo-loss")
async def m5_dpo(payload: DPOLossRequest, current_user: TokenUser = Depends(get_current_user)) -> dict:
    return module5_lab.compute_dpo_loss(**payload.model_dump())


@router.post("/module5-lab/lora-smoke-run")
async def m5_lora_smoke(steps: int = 8, resume: bool = True, current_user: TokenUser = Depends(get_current_user)) -> dict:
    _check_kill_switch()
    return module5_lab.run_resumable_lora_smoke_experiment(steps=steps, resume=resume)


@router.get("/module5-lab/comparison")
async def m5_comparison(current_user: TokenUser = Depends(get_current_user)) -> dict:
    return module5_lab.get_model_comparison_report()


# ===========================================================================
# MODULE VI — AI Platform Engineering: Routing, Observability, Reliability, HITL & MCP
# ===========================================================================

class ModelPolicyRequest(BaseModel):
    task: str = "general_qa"
    language: str = "english"
    privacy_required: bool = False
    context_tokens_needed: int = Field(default=512, ge=16, le=2000000)
    prefer_low_latency: bool = False
    prefer_low_cost: bool = True


class KillSwitchRequest(BaseModel):
    enabled: bool
    reason: str = ""


class HITLCreateRequest(BaseModel):
    item_type: str = "prompt_safety_review"
    summary: str = Field(..., min_length=3, max_length=300)
    risk_reason: str = Field(..., min_length=3, max_length=200)


class HITLResolveRequest(BaseModel):
    decision: str = Field(..., pattern="^(approved|rejected)$")
    note: str = ""


@router.post("/platform/select-model")
async def p_select_model(payload: ModelPolicyRequest, current_user: TokenUser = Depends(get_current_user)) -> dict:
    return reliability.select_optimal_model(**payload.model_dump())


@router.get("/platform/observability")
async def p_observability(limit: int = 30, current_user: TokenUser = Depends(get_current_user)) -> dict:
    return {
        "summary": observability.get_observability_summary(),
        "recent_traces": observability.get_recent_traces(limit=limit),
        "circuit_breakers": {k: cb.status() for k, cb in reliability.circuit_breakers.items()},
        "kill_switch": reliability.get_kill_switch_status(),
    }


@router.get("/platform/kill-switch")
async def p_get_kill_switch(current_user: TokenUser = Depends(get_current_user)) -> dict:
    return reliability.get_kill_switch_status()


@router.post("/platform/kill-switch")
async def p_set_kill_switch(payload: KillSwitchRequest, current_user: TokenUser = Depends(require_roles([UserRole.ADMIN]))) -> dict:
    return reliability.set_kill_switch(payload.enabled, payload.reason, actor=current_user.email)


@router.get("/platform/hitl")
async def p_list_hitl(current_user: TokenUser = Depends(require_roles([UserRole.MENTOR, UserRole.ADMIN]))) -> dict:
    return {"items": reliability.list_hitl_reviews()}


@router.post("/platform/hitl", status_code=201)
async def p_create_hitl(payload: HITLCreateRequest, current_user: TokenUser = Depends(get_current_user)) -> dict:
    return reliability.enqueue_hitl_review(payload.item_type, payload.summary, payload.risk_reason, submitted_by=current_user.email)


@router.post("/platform/hitl/{item_id}/resolve")
async def p_resolve_hitl(item_id: str, payload: HITLResolveRequest, current_user: TokenUser = Depends(require_roles([UserRole.MENTOR, UserRole.ADMIN]))) -> dict:
    try:
        return reliability.resolve_hitl_review(item_id, payload.decision, reviewer=current_user.email, note=payload.note)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": str(exc)})


@router.post("/platform/mcp")
async def p_mcp(payload: Dict[str, Any], current_user: TokenUser = Depends(get_current_user)) -> dict:
    return await mcp_server.handle_mcp_request(payload, user_role=current_user.role.value)


@router.get("/platform/status")
async def p_status(current_user: TokenUser = Depends(get_current_user)) -> dict:
    settings = get_settings()
    return {
        "app_env": settings.APP_ENV,
        "kill_switch": reliability.get_kill_switch_status(),
        "exporters": observability.get_exporter_status(),
        "vector_stores": get_vector_store_catalog(),
        "external_providers": {
            "gemini_configured": bool(settings.GEMINI_API_KEY),
            "openai_configured": bool(settings.OPENAI_API_KEY),
            "firecrawl_configured": bool(settings.FIRECRAWL_API_KEY),
            "supabase_configured": bool(settings.SUPABASE_DB_URL),
            "langfuse_configured": bool(settings.LANGFUSE_PUBLIC_KEY and settings.LANGFUSE_SECRET_KEY),
            "langsmith_configured": bool(settings.LANGSMITH_API_KEY),
        },
        "infrastructure_files": {
            "docker_compose_prod": os.path.exists("docker/docker-compose.prod.yml"),
            "ci_workflow": os.path.exists(".github/workflows/ci.yml"),
            "security_workflow": os.path.exists(".github/workflows/security.yml"),
            "terraform_root": os.path.exists("terraform/main.tf"),
        },
    }
