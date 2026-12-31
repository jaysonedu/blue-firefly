from __future__ import annotations

from fastapi.testclient import TestClient

from firefly.server import create_app


def test_kernel_suite_endpoint() -> None:
    client = TestClient(create_app())
    resp = client.post(
        "/api/kernels/run",
        json={"gemm_dim": 64, "rows": 32, "cols": 128, "iterations": 2, "prefer_cuda": False},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["device"] == "cpu"
    ids = {r["id"] for r in body["results"]}
    assert {"gemm_naive", "gemm_blocked", "rmsnorm", "softmax", "adamw", "attn_naive", "attn_flash"} <= ids
    assert all(r["verified"] for r in body["results"])


def test_kernel_suite_rejects_oversized_gemm() -> None:
    client = TestClient(create_app())
    assert client.post("/api/kernels/run", json={"gemm_dim": 100000}).status_code == 422
