from __future__ import annotations

import json

from fastapi.testclient import TestClient

from firefly.server import create_app


def test_api_endpoints_and_websocket() -> None:
    app = create_app()
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    caps = client.get("/api/capabilities")
    assert caps.status_code == 200
    caps_data = caps.json()
    assert caps_data["cpp_core_loaded"] is True
    assert len(caps_data["gpu_catalog"]) >= 4

    col = client.post(
        "/api/collectives/run",
        json={"world_size": 4, "num_elements": 4096, "algorithm": "RingAllReduce"},
    )
    assert col.status_code == 200
    col_data = col.json()
    assert col_data["passed_verification"] is True
    assert len(col_data["packets"]) == 2 * 3 * 4

    sweep = client.post("/api/collectives/sweep", json={"world_size": 8})
    assert sweep.status_code == 200
    assert len(sweep.json()["points"]) > 0

    sim = client.post(
        "/api/simulation/step",
        json={"model_params_billions": 7.0, "dp_size": 4, "tp_size": 1, "pp_size": 2, "strategy": "ZeRO2"},
    )
    assert sim.status_code == 200
    sim_data = sim.json()
    assert sim_data["mfu_percent"] > 0
    assert len(sim_data["strategy_comparisons"]) == 4

    chrome = client.post("/api/traces/chrome", json={"events": sim_data["trace_events"][:8]})
    assert chrome.status_code == 200
    parsed = client.post("/api/traces/parse", json={"trace_json": chrome.text})
    assert parsed.status_code == 200
    assert parsed.json()["event_count"] == 8

    cuda = client.post("/api/cuda/benchmark", json={"num_elements": 4096, "matrix_dim": 64})
    assert cuda.status_code == 200
    assert "ring_reduce" in cuda.json()

    with client.websocket_connect("/ws/telemetry") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "connected"
        ws.send_json({"type": "stream_collective", "payload": {"world_size": 4, "num_elements": 1024}})
        msg_start = ws.receive_json()
        assert msg_start["type"] == "collective_start"
        seen_complete = False
        for _ in range(30):
            msg = ws.receive_json()
            if msg["type"] == "collective_complete":
                seen_complete = True
                break
        assert seen_complete
