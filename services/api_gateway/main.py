"""API Gateway for VoiceMate AI: routing, rate limiting, CORS, and health aggregation."""
from collections import defaultdict, deque
import time
from typing import Dict

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import httpx

from services.ai_engine.api import router as ai_platform_router
from services.labs_service.router import router as labs_router
from services.shared.config import get_settings
from services.shared.database import check_mongodb_health
from services.shared.logging_utils import configure_logging, register_exception_handlers
from services.shared.schemas import HealthResponse

logger = configure_logging("api_gateway")
settings = get_settings()

app = FastAPI(
    title="VoiceMate AI - API Gateway",
    version="1.0.0",
    description="Unified API Gateway for VoiceMate AI microservices.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
register_exception_handlers(app)
app.include_router(ai_platform_router)
app.include_router(labs_router)

# Simple sliding-window rate limiter per client IP
_rate_buckets: Dict[str, deque] = defaultdict(deque)


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    if request.url.path in ("/health", "/api/v1/health", "/docs", "/openapi.json"):
        return await call_next(request)
    client_ip = request.client.host if request.client else "unknown"
    now = time.time()
    bucket = _rate_buckets[client_ip]
    while bucket and now - bucket[0] > 60.0:
        bucket.popleft()
    if len(bucket) >= settings.RATE_LIMIT_REQUESTS_PER_MINUTE:
        return JSONResponse(
            status_code=429,
            content={"error": {"code": "RATE_LIMITED", "message": "Too many requests. Please slow down."}},
        )
    bucket.append(now)
    return await call_next(request)


def _service_map() -> Dict[str, str]:
    return {
        "auth": settings.AUTH_SERVICE_URL,
        "module1": settings.MODULE1_SERVICE_URL,
        "module2": settings.MODULE2_SERVICE_URL,
        "module3": settings.MODULE3_SERVICE_URL,
        "module4": settings.MODULE4_SERVICE_URL,
    }


@app.get("/health", response_model=HealthResponse)
@app.get("/api/v1/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    deps: Dict[str, str] = {}
    async with httpx.AsyncClient(timeout=3.0) as client:
        for name, base_url in _service_map().items():
            try:
                resp = await client.get(f"{base_url}/health")
                if resp.status_code == 200:
                    data = resp.json()
                    deps[name] = data.get("status", "ok")
                else:
                    deps[name] = f"unhealthy ({resp.status_code})"
            except Exception:
                deps[name] = "unreachable"
    overall = "ok" if all(v == "ok" for v in deps.values()) else "degraded"
    return HealthResponse(status=overall, service="api_gateway", dependencies=deps)


@app.get("/api/v1/health/database")
async def database_health() -> dict:
    return await check_mongodb_health()


async def _proxy_request(request: Request, target_base: str, forward_path: str) -> Response:
    url = f"{target_base}{forward_path}"
    if request.url.query:
        url = f"{url}?{request.url.query}"

    headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length")
    }
    body = await request.body()

    async with httpx.AsyncClient(timeout=300.0) as client:
        try:
            upstream = await client.request(
                method=request.method,
                url=url,
                headers=headers,
                content=body,
            )
        except httpx.RequestError as exc:
            logger.error("Upstream error calling %s: %s", url, exc)
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "code": "SERVICE_UNAVAILABLE",
                        "message": f"Upstream service unavailable: {type(exc).__name__}",
                    }
                },
            )

    excluded = {"content-encoding", "transfer-encoding", "connection", "content-length"}
    resp = Response(content=upstream.content, status_code=upstream.status_code)
    for k_bytes, v_bytes in upstream.headers.raw:
        k_str = k_bytes.decode("latin-1")
        if k_str.lower() not in excluded:
            resp.headers.append(k_str, v_bytes.decode("latin-1"))
    return resp


@app.api_route("/api/v1/auth/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def proxy_auth(path: str, request: Request) -> Response:
    return await _proxy_request(request, settings.AUTH_SERVICE_URL, f"/auth/{path}")


@app.api_route("/api/v1/users/{path:path}", methods=["GET", "PUT", "PATCH"])
async def proxy_users(path: str, request: Request) -> Response:
    return await _proxy_request(request, settings.AUTH_SERVICE_URL, f"/users/{path}")


@app.get("/api/v1/documents")
async def proxy_documents(request: Request) -> Response:
    return await _proxy_request(request, settings.AUTH_SERVICE_URL, "/documents")


@app.get("/api/v1/history")
async def proxy_history(request: Request) -> Response:
    return await _proxy_request(request, settings.AUTH_SERVICE_URL, "/history")


@app.get("/api/v1/models/registry")
async def proxy_model_registry(request: Request) -> Response:
    return await _proxy_request(request, settings.AUTH_SERVICE_URL, "/models/registry")


@app.get("/api/v1/admin/analytics")
async def proxy_admin_analytics(request: Request) -> Response:
    return await _proxy_request(request, settings.AUTH_SERVICE_URL, "/admin/analytics")


@app.api_route("/api/v1/module1/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def proxy_module1(path: str, request: Request) -> Response:
    return await _proxy_request(request, settings.MODULE1_SERVICE_URL, f"/api/v1/module1/{path}")


@app.api_route("/api/v1/module2/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def proxy_module2(path: str, request: Request) -> Response:
    return await _proxy_request(request, settings.MODULE2_SERVICE_URL, f"/api/v1/module2/{path}")


@app.api_route("/api/v1/module3/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def proxy_module3(path: str, request: Request) -> Response:
    return await _proxy_request(request, settings.MODULE3_SERVICE_URL, f"/api/v1/module3/{path}")


@app.api_route("/api/v1/module4/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def proxy_module4(path: str, request: Request) -> Response:
    return await _proxy_request(request, settings.MODULE4_SERVICE_URL, f"/api/v1/module4/{path}")


# Unified /api/ai/* and /api/rag/* endpoints
@app.post("/api/ai/classify")
async def ai_classify(request: Request) -> Response:
    return await _proxy_request(request, settings.MODULE2_SERVICE_URL, "/api/v1/module2/classify")


@app.post("/api/ai/explain")
async def ai_explain(request: Request) -> Response:
    return await _proxy_request(request, settings.MODULE1_SERVICE_URL, "/api/v1/module1/text")


@app.post("/api/ai/simplify")
async def ai_simplify(request: Request) -> Response:
    return await _proxy_request(request, settings.MODULE2_SERVICE_URL, "/api/v1/module2/simplify")


@app.post("/api/ai/diagram")
async def ai_diagram(request: Request) -> Response:
    return await _proxy_request(request, settings.MODULE1_SERVICE_URL, "/api/v1/module1/image")


@app.post("/api/ai/transcribe")
async def ai_transcribe(request: Request) -> Response:
    return await _proxy_request(request, settings.MODULE1_SERVICE_URL, "/api/v1/module1/audio")


@app.post("/api/ai/summarize")
async def ai_summarize(request: Request) -> Response:
    return await _proxy_request(request, settings.MODULE1_SERVICE_URL, "/api/v1/module1/video")


@app.post("/api/rag/upload")
async def rag_upload(request: Request) -> Response:
    return await _proxy_request(request, settings.MODULE3_SERVICE_URL, "/api/v1/module3/upload")


@app.post("/api/rag/query")
async def rag_query(request: Request) -> Response:
    return await _proxy_request(request, settings.MODULE3_SERVICE_URL, "/api/v1/module3/query")


@app.post("/api/rag/compare")
async def rag_compare(request: Request) -> Response:
    return await _proxy_request(request, settings.MODULE3_SERVICE_URL, "/api/v1/module3/compare")


@app.post("/api/rag/study-notes")
async def rag_study_notes(request: Request) -> Response:
    return await _proxy_request(request, settings.MODULE3_SERVICE_URL, "/api/v1/module3/study-notes")


@app.post("/api/ai/offline")
async def ai_offline(request: Request) -> Response:
    return await _proxy_request(request, settings.MODULE4_SERVICE_URL, "/api/v1/module4/explain")
