from __future__ import annotations

from fastapi.testclient import TestClient

from firefly.server import create_app


def test_ring_allgather_reducescatter_and_alltoall() -> None:
    client = TestClient(create_app())
    for op, elements in (("AllGather", 4099), ("ReduceScatter", 4099), ("AllToAll", 4096)):
        resp = client.post(
            "/api/collectives/run",
            json={"world_size": 8, "num_elements": elements, "op": op, "gpu_sku": "H100_SXM5_80GB"},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["op"] == op
        assert body["passed_verification"]
        assert body["busbw_gbps"] > 0
        assert len(body["packets"]) == 7 * 8


def test_alltoall_rejects_uneven_buffers() -> None:
    client = TestClient(create_app())
    resp = client.post("/api/collectives/run", json={"world_size": 8, "num_elements": 100, "op": "AllToAll"})
    assert resp.status_code == 400
