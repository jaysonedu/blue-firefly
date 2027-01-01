"""Tests for FastAPI REST & WebSocket telemetry server."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from firefly.server import app, create_app

client = TestClient(app)


def test_lifespan_logs_startup_and_shutdown(capsys) -> None:
    with TestClient(create_app()) as live:
        assert live.get("/api/health").status_code == 200
    captured = capsys.readouterr()
    text = captured.out + captured.err
    assert "firefly startup" in text
    assert "firefly shutdown" in text


def test_robots_txt() -> None:
    resp = client.get("/robots.txt")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/plain")
    assert "Disallow: /api/" in resp.text
    assert "Disallow: /metrics" in resp.text
    assert resp.headers["Cache-Control"] == "public, max-age=86400"
    head = client.head("/robots.txt")
    assert head.status_code == 200
    assert head.content == b""


def test_favicon_assets_exist() -> None:
    from pathlib import Path

    public = Path(__file__).resolve().parents[1] / "web" / "public"
    assert (public / "favicon.svg").is_file()
    assert (public / "favicon.ico").stat().st_size > 0
    html = (public.parent / "index.html").read_text(encoding="utf-8")
    assert 'href="/favicon.svg"' in html
    assert 'href="/favicon.ico"' in html


def test_health_endpoint() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "firefly"
    assert body["version"] == "0.1.0"
    assert body["uptime_seconds"] >= 0.0
    assert resp.headers["X-Request-ID"]
    assert resp.headers["Server-Timing"].startswith("app;dur=")


def test_ready_endpoint() -> None:
    resp = client.get("/api/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["cpp_core_loaded"] is True


def test_openapi_tags_group_public_routes() -> None:
    spec = client.get("/openapi.json").json()
    assert "/api/{path}" not in spec["paths"]
    assert spec["paths"]["/api/health"]["get"]["tags"] == ["probes"]
    assert spec["paths"]["/api/collectives/run"]["post"]["tags"] == ["collectives"]
    assert spec["paths"]["/api/plan"]["post"]["tags"] == ["planners"]
    tagged = {
        tag
        for path in spec["paths"].values()
        for operation in path.values()
        if isinstance(operation, dict)
        for tag in operation.get("tags", [])
    }
    assert tagged == {
        "probes",
        "catalog",
        "collectives",
        "simulation",
        "training",
        "kernels",
        "planners",
        "traces",
    }
    names = [item["name"] for item in spec.get("tags", [])]
    assert names[:3] == ["probes", "catalog", "collectives"]


def test_head_probes_match_get_without_body() -> None:
    for path in ("/api/health", "/api/ready", "/metrics", "/api/ops"):
        get = client.get(path)
        head = client.head(path)
        assert get.status_code == 200
        assert head.status_code == get.status_code
        assert head.content == b""
        assert head.headers["X-Request-ID"]
        assert head.headers["X-Content-Type-Options"] == "nosniff"
        assert "firefly_up" not in head.text
    missing = client.head("/api/does-not-exist")
    assert missing.status_code == 404
    assert missing.content == b""


def test_request_id_is_echoed() -> None:
    resp = client.get("/api/health", headers={"X-Request-ID": "resume-bench-1"})
    assert resp.headers["X-Request-ID"] == "resume-bench-1"


def test_gzip_compresses_large_responses() -> None:
    large = client.get("/api/capabilities", headers={"Accept-Encoding": "gzip"})
    assert large.status_code == 200
    assert large.headers.get("content-encoding") == "gzip"
    assert large.json()["cpp_core_loaded"] is True
    plain = client.get("/api/capabilities", headers={"Accept-Encoding": "identity"})
    assert plain.status_code == 200
    assert plain.headers.get("content-encoding") != "gzip"


def test_validation_errors_include_request_id() -> None:
    resp = client.post("/api/kernels/run", json={"gemm_dim": 100000})
    assert resp.status_code == 422
    body = resp.json()
    assert body["request_id"] == resp.headers["X-Request-ID"]
    assert isinstance(body["detail"], list)


def test_unknown_api_returns_json_404(tmp_path) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><title>spa</title>", encoding="utf-8")
    live = TestClient(create_app(dist))
    missing = live.get("/api/does-not-exist")
    assert missing.status_code == 404
    assert missing.json()["detail"] == "not found"
    assert missing.json()["request_id"] == missing.headers["X-Request-ID"]
    spa = live.get("/")
    assert spa.status_code == 200
    assert "spa" in spa.text


def test_wrong_method_returns_json_405() -> None:
    health = client.post("/api/health")
    assert health.status_code == 405
    body = health.json()
    assert body["detail"] == "method not allowed"
    assert body["request_id"] == health.headers["X-Request-ID"]
    assert "GET" in health.headers["Allow"]
    metrics = client.delete("/metrics")
    assert metrics.status_code == 405
    assert metrics.json()["request_id"] == metrics.headers["X-Request-ID"]
    missing = client.post("/api/does-not-exist")
    assert missing.status_code == 404
    assert missing.json()["detail"] == "not found"


def test_static_cache_headers(tmp_path) -> None:
    dist = tmp_path / "dist"
    assets = dist / "assets"
    assets.mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>firefly</title>", encoding="utf-8")
    (assets / "index-abc.js").write_text("console.log(1)", encoding="utf-8")
    (dist / "favicon.svg").write_text("<svg></svg>", encoding="utf-8")
    live = TestClient(create_app(dist))
    index = live.get("/")
    assert index.status_code == 200
    assert index.headers["Cache-Control"] == "no-cache"
    asset = live.get("/assets/index-abc.js")
    assert asset.status_code == 200
    assert asset.headers["Cache-Control"] == "public, max-age=31536000, immutable"
    icon = live.get("/favicon.svg")
    assert icon.status_code == 200
    assert icon.headers["Cache-Control"] == "public, max-age=86400"
    health = live.get("/api/health")
    assert "Cache-Control" not in health.headers


def test_trusted_hosts(monkeypatch) -> None:
    monkeypatch.setenv("FIREFLY_ALLOWED_HOSTS", "observatory.example,127.0.0.1")
    allowed = TestClient(create_app(), base_url="http://observatory.example")
    assert allowed.get("/api/health").status_code == 200
    blocked = TestClient(create_app(), base_url="http://evil.example")
    resp = blocked.get("/api/health")
    assert resp.status_code == 400
    assert "Invalid host header" in resp.text


def test_hsts_is_opt_in(monkeypatch) -> None:
    plain = client.get("/api/health")
    assert "Strict-Transport-Security" not in plain.headers
    monkeypatch.setenv("FIREFLY_HSTS", "1")
    live = TestClient(create_app())
    secured = live.get("/api/health")
    assert secured.headers["Strict-Transport-Security"] == "max-age=31536000; includeSubDomains"


def test_security_headers() -> None:
    resp = client.get("/api/health")
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["X-Frame-Options"] == "DENY"
    assert resp.headers["Referrer-Policy"] == "no-referrer"
    assert "camera=()" in resp.headers["Permissions-Policy"]
    assert "frame-ancestors 'none'" in resp.headers["Content-Security-Policy"]
    assert "script-src 'self'" in resp.headers["Content-Security-Policy"]
    assert "cdn.jsdelivr.net" not in resp.headers["Content-Security-Policy"]


def test_docs_can_be_disabled(monkeypatch) -> None:
    monkeypatch.setenv("FIREFLY_DOCS", "0")
    live = TestClient(create_app())
    assert live.get("/docs").status_code == 404
    assert live.get("/redoc").status_code == 404
    assert live.get("/openapi.json").status_code == 404
    assert live.get("/api/health").status_code == 200


def test_docs_csp_allows_swagger_assets() -> None:
    docs = client.get("/docs")
    assert docs.status_code == 200
    csp = docs.headers["Content-Security-Policy"]
    assert "https://cdn.jsdelivr.net" in csp
    assert "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net" in csp
    redoc = client.get("/redoc")
    assert redoc.status_code == 200
    assert "https://fonts.googleapis.com" in redoc.headers["Content-Security-Policy"]
    health = client.get("/api/health")
    assert "unsafe-inline" not in health.headers["Content-Security-Policy"].split("script-src", 1)[1]


def test_json_log_formatter() -> None:
    import logging

    from firefly.logging_setup import JsonFormatter

    record = logging.LogRecord("firefly.api", logging.INFO, __file__, 1, "ready", (), None)
    payload = json.loads(JsonFormatter().format(record))
    assert payload["level"] == "INFO"
    assert payload["message"] == "ready"
    assert payload["logger"] == "firefly.api"


def test_request_timeout(monkeypatch) -> None:
    monkeypatch.setenv("FIREFLY_REQUEST_TIMEOUT_S", "0.000001")
    timed = TestClient(create_app())
    resp = timed.post("/api/collectives/run", json={"world_size": 8, "num_elements": 1_048_576})
    assert resp.status_code == 504
    assert resp.json()["detail"] == "request timed out"
    assert resp.headers["X-Request-ID"]


def test_rate_limit_and_body_limit(monkeypatch) -> None:
    monkeypatch.setenv("FIREFLY_RATE_LIMIT_PER_MIN", "2")
    monkeypatch.setenv("FIREFLY_MAX_BODY_BYTES", "32")
    from firefly.server import create_app

    limited = TestClient(create_app())
    assert limited.get("/api/health").status_code == 200
    assert limited.post("/api/plan", json={"num_gpus": 8}).status_code == 200
    assert limited.post("/api/plan", json={"num_gpus": 8}).status_code == 200
    blocked = limited.post("/api/plan", json={"num_gpus": 8})
    assert blocked.status_code == 429
    assert blocked.headers["Retry-After"] == "60"

    too_big = limited.post(
        "/api/inference/estimate",
        content=b"{" + b"x" * 64 + b"}",
        headers={"Content-Type": "application/json"},
    )
    assert too_big.status_code == 413


def test_ops_snapshot() -> None:
    client.get("/api/health")
    resp = client.get("/api/ops")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["health"] == "ok"
    assert body["cpp_core_loaded"] is True
    assert body["uptime_seconds"] >= 0.0
    assert body["rss_bytes"] is None or body["rss_bytes"] > 0
    assert any(row["path"] == "/api/health" for row in body["requests"])
    assert any(row["path"] == "/api/health" and row["avg_ms"] >= 0.0 for row in body["latency"])


def test_prometheus_metrics() -> None:
    client.get("/api/health")
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "text/plain" in resp.headers["content-type"]
    assert "firefly_up 1" in resp.text
    assert "firefly_uptime_seconds" in resp.text
    assert 'firefly_build_info{version="0.1.0"} 1' in resp.text
    assert "firefly_process_resident_memory_bytes" in resp.text
    assert 'firefly_http_requests_total{method="GET",path="/api/health"' in resp.text
    assert "firefly_http_request_duration_seconds_count" in resp.text


def test_collectives_and_sweep_endpoints() -> None:
    r1 = client.post(
        "/api/collectives/run",
        json={"world_size": 4, "num_elements": 4096, "algorithm": "RingAllReduce"},
    )
    assert r1.status_code == 200
    assert r1.json()["passed_verification"] is True

    r2 = client.post("/api/collectives/sweep", json={"world_size": 8})
    assert r2.status_code == 200
    assert len(r2.json()["points"]) >= 8


def test_training_simulate_and_trace_export() -> None:
    sim_resp = client.post(
        "/api/simulation/step",
        json={"model_params_billions": 7.0, "dp_size": 4, "tp_size": 1, "pp_size": 2, "strategy": "ZeRO2"},
    )
    assert sim_resp.status_code == 200
    events = sim_resp.json()["trace_events"]
    assert len(events) > 0

    export_resp = client.post("/api/traces/chrome", json={"events": events})
    assert export_resp.status_code == 200
    parsed = json.loads(export_resp.text)
    assert len(parsed["traceEvents"]) == len(events)


def test_websocket_telemetry() -> None:
    with client.websocket_connect("/ws/telemetry") as ws:
        assert ws.receive_json()["type"] == "connected"
        ws.send_json(
            {
                "type": "stream_collective",
                "payload": {"world_size": 4, "num_elements": 1024, "algorithm": "RingAllReduce"},
            }
        )
        assert ws.receive_json()["type"] == "collective_start"
        while True:
            msg = ws.receive_json()
            if msg["type"] == "collective_complete":
                assert msg["result"]["passed_verification"] is True
                break


def test_websocket_ping_pong() -> None:
    with client.websocket_connect("/ws/telemetry") as ws:
        assert ws.receive_json()["type"] == "connected"
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}


def test_websocket_idle_timeout(monkeypatch) -> None:
    monkeypatch.setenv("FIREFLY_WS_IDLE_TIMEOUT_S", "0.2")
    live = TestClient(create_app())
    with live.websocket_connect("/ws/telemetry") as ws:
        assert ws.receive_json()["type"] == "connected"
        try:
            ws.receive_json()
            raise AssertionError("idle websocket stayed open")
        except WebSocketDisconnect:
            pass
