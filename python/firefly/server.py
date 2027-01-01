"""FastAPI + WebSocket telemetry server for the Firefly Observatory."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.gzip import GZipMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .dist_runner import DistRunConfig, run_distributed_ddp
from .engine import (
    get_capabilities,
    parse_chrome_trace_json,
    events_to_chrome_trace_json,
    run_bandwidth_sweep,
    run_collective,
    run_cuda_benchmarks,
    run_kernels,
    simulate_training,
)
from dataclasses import asdict

from .logging_setup import configure_logging
from .checkpoint import estimate_checkpoint
from .context_parallel import estimate_context_parallel
from .inference import estimate_inference
from .sequence_parallel import estimate_sequence_parallel
from .lora import estimate_lora
from .moe import estimate_expert_parallel
from .fp8_training import estimate_fp8_training
from .hsdp import estimate_hsdp
from .offload import estimate_offload
from .planner import MODEL_PRESETS, plan_parallelism
from .presets import CLUSTER_PRESETS
from .schemas import (
    BandwidthSweepRequest,
    ClusterPreset,
    CollectiveRunRequest,
    CudaBenchRequest,
    DistRunRequest,
    CheckpointRequest,
    ContextParallelRequest,
    SequenceParallelRequest,
    InferenceRequest,
    LoraRequest,
    KernelSuiteRequest,
    MoeRequest,
    Fp8TrainingRequest,
    HsdpRequest,
    OffloadRequest,
    PlanRequest,
    TraceExportRequest,
    TrainingSimRequest,
)


class TraceUploadJsonRequest(BaseModel):
    trace_json: str


logger = logging.getLogger("firefly.api")

OPENAPI_TAGS = [
    {"name": "probes", "description": "Liveness, readiness, ops snapshot, and Prometheus metrics."},
    {"name": "catalog", "description": "Hardware capabilities, cluster presets, and model presets."},
    {"name": "collectives", "description": "Collective simulation and bandwidth sweeps."},
    {"name": "simulation", "description": "3D parallelism, memory, and pipeline simulation."},
    {"name": "training", "description": "Live PyTorch DDP, ZeRO-2, and FSDP runs."},
    {"name": "kernels", "description": "Host and CUDA kernel benchmarks."},
    {"name": "planners", "description": "Parallelism, serving, and memory estimators."},
    {"name": "traces", "description": "Chrome trace export, upload, and parse."},
]

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Content-Security-Policy": (
        "default-src 'self'; base-uri 'self'; frame-ancestors 'none'; form-action 'self'; "
        "img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; "
        "connect-src 'self' ws: wss:; object-src 'none'"
    ),
}
DOCS_PATHS = {"/docs", "/redoc", "/docs/oauth2-redirect"}
DOCS_CSP = (
    "default-src 'self'; base-uri 'self'; frame-ancestors 'none'; form-action 'self'; "
    "img-src 'self' data: https://fastapi.tiangolo.com https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com; "
    "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "connect-src 'self' ws: wss:; object-src 'none'; worker-src 'self' blob:"
)


def _with_security_headers(response: Response, request_id: str, path: str = "") -> Response:
    response.headers["X-Request-ID"] = request_id
    for key, value in SECURITY_HEADERS.items():
        response.headers[key] = value
    if path in DOCS_PATHS:
        response.headers["Content-Security-Policy"] = DOCS_CSP
    if os.environ.get("FIREFLY_HSTS", "0") != "0":
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


def _with_cache_headers(response: Response, path: str) -> Response:
    if response.status_code != 200:
        return response
    if path.startswith("/assets/"):
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    elif path in {"/", "/index.html"}:
        response.headers["Cache-Control"] = "no-cache"
    elif path in {"/favicon.ico", "/favicon.svg", "/robots.txt"}:
        response.headers["Cache-Control"] = "public, max-age=86400"
    return response


def _without_body(response: Response) -> Response:
    headers = dict(response.headers)
    return Response(status_code=response.status_code, headers=headers, media_type=response.media_type)


def _cors_origins() -> list[str]:
    raw = os.environ.get("FIREFLY_CORS_ORIGINS", "*").strip()
    if raw == "*":
        return ["*"]
    return [item.strip() for item in raw.split(",") if item.strip()]


def _allowed_hosts() -> list[str] | None:
    raw = os.environ.get("FIREFLY_ALLOWED_HOSTS", "").strip()
    if not raw:
        return None
    return [item.strip() for item in raw.split(",") if item.strip()]


def _docs_enabled() -> bool:
    return os.environ.get("FIREFLY_DOCS", "1") != "0"


def _rss_bytes() -> int | None:
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(ProcessMemoryCounters)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(ProcessMemoryCounters),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            handle = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return int(counters.WorkingSetSize)
        except (AttributeError, OSError, ValueError):
            return None
        return None
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(usage * 1024) if sys.platform != "darwin" else int(usage)
    except (ImportError, OSError, ValueError):
        return None


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    logger.info("firefly startup")
    yield
    logger.info("firefly shutdown")


def create_app(web_dist_dir: Path | None = None) -> FastAPI:
    configure_logging()
    docs_enabled = _docs_enabled()
    app = FastAPI(
        title="Firefly GPU AI Infrastructure Observatory",
        version="0.1.0",
        description="C++20/CUDA distributed collectives, memory roofline, and PyTorch DDP telemetry API.",
        lifespan=_lifespan,
        openapi_tags=OPENAPI_TAGS,
        docs_url="/docs" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
        openapi_url="/openapi.json" if docs_enabled else None,
    )

    origins = _cors_origins()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=origins != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "Server-Timing"],
    )
    allowed_hosts = _allowed_hosts()
    if allowed_hosts:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)

    started_mono = time.monotonic()
    request_counts: Counter[tuple[str, str, int]] = Counter()
    latency_sum: dict[str, float] = defaultdict(float)
    latency_count: dict[str, int] = defaultdict(int)

    def uptime_seconds() -> float:
        return round(time.monotonic() - started_mono, 3)
    rate_limit = int(os.environ.get("FIREFLY_RATE_LIMIT_PER_MIN", "0") or 0)
    max_body_bytes = int(os.environ.get("FIREFLY_MAX_BODY_BYTES", "1000000") or 1000000)
    request_timeout_s = float(os.environ.get("FIREFLY_REQUEST_TIMEOUT_S", "0") or 0)
    ws_idle_timeout_s = float(os.environ.get("FIREFLY_WS_IDLE_TIMEOUT_S", "60") or 0)
    rate_windows: dict[str, list[float]] = defaultdict(list)
    probe_paths = {"/api/health", "/api/ready", "/metrics"}

    @app.middleware("http")
    async def observe_requests(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = request_id
        started = time.perf_counter()
        original_method = request.method
        if original_method == "HEAD":
            request.scope["method"] = "GET"

        def finish(response: Response) -> Response:
            _with_security_headers(response, request_id, request.url.path)
            _with_cache_headers(response, request.url.path)
            if original_method == "HEAD":
                return _without_body(response)
            return response

        content_length = request.headers.get("content-length")
        if content_length and content_length.isdigit() and int(content_length) > max_body_bytes:
            return finish(
                JSONResponse(
                    status_code=413,
                    content={"detail": "request body too large", "request_id": request_id},
                )
            )
        if rate_limit > 0 and request.url.path not in probe_paths:
            client = request.client.host if request.client else "unknown"
            now = time.time()
            window = [stamp for stamp in rate_windows[client] if now - stamp < 60.0]
            if len(window) >= rate_limit:
                rate_windows[client] = window
                blocked = JSONResponse(
                    status_code=429,
                    content={"detail": "rate limit exceeded", "request_id": request_id},
                    headers={"Retry-After": "60"},
                )
                return finish(blocked)
            window.append(now)
            rate_windows[client] = window
        try:
            if request_timeout_s > 0 and request.url.path not in probe_paths:
                response = await asyncio.wait_for(call_next(request), timeout=request_timeout_s)
            else:
                response = await call_next(request)
        except asyncio.TimeoutError:
            return finish(
                JSONResponse(
                    status_code=504,
                    content={"detail": "request timed out", "request_id": request_id},
                )
            )
        elapsed = time.perf_counter() - started
        path = request.url.path
        request_counts[(original_method, path, response.status_code)] += 1
        latency_sum[path] += elapsed
        latency_count[path] += 1
        finished = finish(response)
        finished.headers["Server-Timing"] = f"app;dur={elapsed * 1e3:.2f}"
        logger.info(
            "request method=%s path=%s status=%s duration_ms=%.2f request_id=%s",
            original_method,
            path,
            finished.status_code,
            elapsed * 1e3,
            request_id,
        )
        return finished

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        request_id = getattr(request.state, "request_id", uuid.uuid4().hex)
        headers = dict(exc.headers or {})
        return _with_security_headers(
            JSONResponse(
                status_code=exc.status_code,
                content={"detail": exc.detail, "request_id": request_id},
                headers=headers,
            ),
            request_id,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", uuid.uuid4().hex)
        return _with_security_headers(
            JSONResponse(
                status_code=422,
                content={"detail": jsonable_encoder(exc.errors()), "request_id": request_id},
            ),
            request_id,
        )

    @app.exception_handler(Exception)
    async def unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        if isinstance(exc, HTTPException):
            raise exc
        request_id = getattr(request.state, "request_id", uuid.uuid4().hex)
        logger.exception("unhandled error request_id=%s", request_id)
        return _with_security_headers(
            JSONResponse(
                status_code=500,
                content={"detail": "internal server error", "request_id": request_id},
            ),
            request_id,
        )

    @app.get("/api/health", tags=["probes"])
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "firefly",
            "version": "0.1.0",
            "uptime_seconds": uptime_seconds(),
        }

    @app.get("/api/ready", tags=["probes"])
    def ready() -> dict[str, Any]:
        caps = get_capabilities()
        if not caps.get("cpp_core_loaded"):
            raise HTTPException(status_code=503, detail="C++ core is not loaded")
        return {
            "status": "ready",
            "service": "firefly",
            "cpp_core_loaded": True,
            "version": "0.1.0",
            "uptime_seconds": uptime_seconds(),
        }

    @app.get("/api/ops", tags=["probes"])
    def ops() -> dict[str, Any]:
        caps = get_capabilities()
        ready_ok = bool(caps.get("cpp_core_loaded"))
        requests = [
            {"method": method, "path": path, "status": status, "count": count}
            for (method, path, status), count in sorted(request_counts.items())
        ]
        latency = []
        for path in sorted(latency_count):
            count = latency_count[path]
            latency.append(
                {
                    "path": path,
                    "count": count,
                    "avg_ms": (latency_sum[path] / count) * 1e3 if count else 0.0,
                }
            )
        return {
            "status": "ready" if ready_ok else "not_ready",
            "health": "ok",
            "cpp_core_loaded": ready_ok,
            "cuda_compiled": bool(caps.get("cuda_compiled")),
            "torch_cuda_available": bool(caps.get("torch_cuda_available")),
            "torch_version": caps.get("torch_version"),
            "version": caps.get("version", "0.1.0"),
            "uptime_seconds": uptime_seconds(),
            "rss_bytes": _rss_bytes(),
            "requests": requests,
            "latency": latency,
        }

    @app.get("/metrics", tags=["probes"])
    def metrics() -> Response:
        lines = [
            "# HELP firefly_up 1 if the API process is serving.",
            "# TYPE firefly_up gauge",
            "firefly_up 1",
            "# HELP firefly_uptime_seconds Process uptime in seconds.",
            "# TYPE firefly_uptime_seconds gauge",
            f"firefly_uptime_seconds {uptime_seconds():.3f}",
            "# HELP firefly_build_info Build metadata.",
            "# TYPE firefly_build_info gauge",
            'firefly_build_info{version="0.1.0"} 1',
        ]
        rss = _rss_bytes()
        if rss is not None:
            lines.extend(
                [
                    "# HELP firefly_process_resident_memory_bytes Resident set size of the API process.",
                    "# TYPE firefly_process_resident_memory_bytes gauge",
                    f"firefly_process_resident_memory_bytes {rss}",
                ]
            )
        lines.extend(
            [
                "# HELP firefly_http_requests_total HTTP requests by method, path, and status.",
                "# TYPE firefly_http_requests_total counter",
            ]
        )
        for (method, path, status), count in sorted(request_counts.items()):
            lines.append(
                f'firefly_http_requests_total{{method="{method}",path="{path}",status="{status}"}} {count}'
            )
        lines.extend(
            [
                "# HELP firefly_http_request_duration_seconds Request latency by path.",
                "# TYPE firefly_http_request_duration_seconds summary",
            ]
        )
        for path in sorted(latency_count):
            lines.append(f'firefly_http_request_duration_seconds_sum{{path="{path}"}} {latency_sum[path]:.6f}')
            lines.append(f'firefly_http_request_duration_seconds_count{{path="{path}"}} {latency_count[path]}')
        return Response("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    @app.get("/robots.txt", include_in_schema=False)
    def robots() -> Response:
        body = "User-agent: *\nAllow: /\nDisallow: /api/\nDisallow: /metrics\nDisallow: /docs\nDisallow: /redoc\n"
        return Response(body, media_type="text/plain")

    @app.get("/api/capabilities", tags=["catalog"])
    def capabilities() -> dict[str, Any]:
        return get_capabilities()

    @app.get("/api/presets", response_model=list[ClusterPreset], tags=["catalog"])
    def presets() -> list[ClusterPreset]:
        return CLUSTER_PRESETS

    @app.post("/api/collectives/run", tags=["collectives"])
    def api_run_collective(req: CollectiveRunRequest) -> dict[str, Any]:
        try:
            return run_collective(req)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/collectives/sweep", tags=["collectives"])
    def api_sweep_bandwidth(req: BandwidthSweepRequest) -> dict[str, Any]:
        try:
            return run_bandwidth_sweep(req)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/simulation/step", tags=["simulation"])
    def api_simulate_training(req: TrainingSimRequest) -> dict[str, Any]:
        try:
            return simulate_training(req)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/dist/run", tags=["training"])
    async def api_dist_run(req: DistRunRequest) -> dict[str, Any]:
        cfg = DistRunConfig(
            world_size=req.world_size,
            backend=req.backend,
            model_dim=req.model_dim,
            layers=req.layers,
            num_heads=req.num_heads,
            seq_len=req.seq_len,
            batch_size=req.batch_size,
            steps=req.steps,
            lr=req.lr,
            grad_accum_steps=req.grad_accum_steps,
            comm_dtype=req.comm_dtype,
            bucket_cap_mb=req.bucket_cap_mb,
            zero1=req.zero1,
            activation_checkpointing=req.activation_checkpointing,
            strategy=req.strategy,
        )
        try:
            return await asyncio.to_thread(run_distributed_ddp, cfg)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Distributed DDP run failed: {exc}") from exc

    @app.post("/api/cuda/benchmark", tags=["kernels"])
    def api_cuda_benchmark(req: CudaBenchRequest) -> dict[str, Any]:
        return run_cuda_benchmarks(req)

    @app.post("/api/kernels/run", tags=["kernels"])
    def api_kernel_suite(req: KernelSuiteRequest) -> dict[str, Any]:
        try:
            return run_kernels(req)
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/models", tags=["catalog"])
    def models() -> list[dict[str, Any]]:
        return [asdict(m) for m in MODEL_PRESETS.values()]

    @app.post("/api/plan", tags=["planners"])
    def api_plan(req: PlanRequest) -> dict[str, Any]:
        return plan_parallelism(req)

    @app.post("/api/inference/estimate", tags=["planners"])
    def api_inference(req: InferenceRequest) -> dict[str, Any]:
        return estimate_inference(req)

    @app.post("/api/fp8-training/estimate", tags=["planners"])
    def api_fp8_training(req: Fp8TrainingRequest) -> dict[str, Any]:
        try:
            return estimate_fp8_training(req)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/hsdp/estimate", tags=["planners"])
    def api_hsdp(req: HsdpRequest) -> dict[str, Any]:
        try:
            return estimate_hsdp(req)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/offload/estimate", tags=["planners"])
    def api_offload(req: OffloadRequest) -> dict[str, Any]:
        try:
            return estimate_offload(req)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/lora/estimate", tags=["planners"])
    def api_lora(req: LoraRequest) -> dict[str, Any]:
        try:
            return estimate_lora(req)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/checkpoint/estimate", tags=["planners"])
    def api_checkpoint(req: CheckpointRequest) -> dict[str, Any]:
        return estimate_checkpoint(req)

    @app.post("/api/moe/estimate", tags=["planners"])
    def api_moe(req: MoeRequest) -> dict[str, Any]:
        try:
            return estimate_expert_parallel(req)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/context-parallel/estimate", tags=["planners"])
    def api_context_parallel(req: ContextParallelRequest) -> dict[str, Any]:
        try:
            return estimate_context_parallel(req)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/sequence-parallel/estimate", tags=["planners"])
    def api_sequence_parallel(req: SequenceParallelRequest) -> dict[str, Any]:
        try:
            return estimate_sequence_parallel(req)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/traces/chrome", tags=["traces"])
    def api_export_chrome_trace(req: TraceExportRequest) -> Response:
        payload = events_to_chrome_trace_json(req.events)
        return Response(
            content=payload,
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="firefly_trace.json"'},
        )

    @app.post("/api/traces/upload", tags=["traces"])
    async def api_upload_trace(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = (await file.read()).decode("utf-8")
        try:
            return parse_chrome_trace_json(raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid Chrome trace JSON: {exc}") from exc

    @app.post("/api/traces/parse", tags=["traces"])
    def api_parse_trace(req: TraceUploadJsonRequest) -> dict[str, Any]:
        try:
            return parse_chrome_trace_json(req.trace_json)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid Chrome trace JSON: {exc}") from exc

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            await websocket.send_json({"type": "connected", "capabilities": get_capabilities()})
            while True:
                try:
                    if ws_idle_timeout_s > 0:
                        msg = await asyncio.wait_for(websocket.receive_json(), timeout=ws_idle_timeout_s)
                    else:
                        msg = await websocket.receive_json()
                except asyncio.TimeoutError:
                    await websocket.close(code=1001)
                    return
                msg_type = msg.get("type")
                if msg_type == "ping":
                    await websocket.send_json({"type": "pong"})
                elif msg_type == "pong":
                    continue
                elif msg_type == "stream_collective":
                    req = CollectiveRunRequest(**(msg.get("payload") or {}))
                    res = run_collective(req)
                    rounds: dict[int, list[dict[str, Any]]] = {}
                    for pkt in res["packets"]:
                        rounds.setdefault(int(pkt["round"]), []).append(pkt)
                    await websocket.send_json(
                        {
                            "type": "collective_start",
                            "summary": {k: v for k, v in res.items() if k not in {"packets", "trace_events"}},
                            "topology": res["topology"],
                            "total_rounds": len(rounds),
                        }
                    )
                    for round_idx in sorted(rounds):
                        await websocket.send_json(
                            {
                                "type": "collective_round",
                                "round": round_idx,
                                "packets": rounds[round_idx],
                            }
                        )
                        await asyncio.sleep(0.08)
                    await websocket.send_json(
                        {
                            "type": "collective_complete",
                            "result": res,
                        }
                    )
                elif msg_type == "run_dist":
                    req = DistRunRequest(**(msg.get("payload") or {}))
                    await websocket.send_json({"type": "dist_started", "world_size": req.world_size})
                    cfg = DistRunConfig(
                        world_size=req.world_size,
                        backend=req.backend,
                        model_dim=req.model_dim,
                        layers=req.layers,
                        num_heads=req.num_heads,
                        seq_len=req.seq_len,
                        batch_size=req.batch_size,
                        steps=req.steps,
                        lr=req.lr,
                    )
                    res = await asyncio.to_thread(run_distributed_ddp, cfg)
                    await websocket.send_json({"type": "dist_complete", "result": res})
                else:
                    await websocket.send_json({"type": "error", "detail": f"Unknown message type: {msg_type}"})
        except WebSocketDisconnect:
            return
        except json.JSONDecodeError as exc:
            await websocket.send_json({"type": "error", "detail": str(exc)})

    @app.api_route(
        "/api/{path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
        include_in_schema=False,
    )
    def unknown_api(path: str) -> None:
        full_path = f"/api/{path}"
        allowed: set[str] = set()
        for route in app.router.routes:
            if getattr(route, "path", None) == full_path:
                allowed.update(getattr(route, "methods", set()) or set())
        allowed.discard("HEAD")
        if allowed:
            if "GET" in allowed:
                allowed.add("HEAD")
            raise HTTPException(
                status_code=405,
                detail="method not allowed",
                headers={"Allow": ", ".join(sorted(allowed))},
            )
        raise HTTPException(status_code=404, detail="not found")

    candidates = []
    if web_dist_dir is not None:
        candidates.append(web_dist_dir)
    candidates.extend(
        [
            Path(__file__).resolve().parents[2] / "web" / "dist",
            Path.cwd() / "web" / "dist",
            Path("/app/web/dist"),
        ]
    )
    dist_path = next((path for path in candidates if path.exists() and path.is_dir()), None)
    if dist_path is not None:
        app.mount("/", StaticFiles(directory=str(dist_path), html=True), name="observatory-ui")

    app.add_middleware(GZipMiddleware, minimum_size=1024)
    return app


app = create_app()
