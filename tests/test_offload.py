from __future__ import annotations

from fastapi.testclient import TestClient

from firefly.offload import estimate_offload
from firefly.schemas import OffloadRequest
from firefly.server import create_app


def test_cpu_offload_frees_optimizer_memory() -> None:
    baseline = estimate_offload(OffloadRequest(target="none"))
    cpu = estimate_offload(OffloadRequest(target="cpu"))
    assert cpu["gpu_memory_gb"] < baseline["gpu_memory_gb"]
    assert cpu["host_memory_gb"] > 0.0
    assert cpu["transfer_ms"] > 0.0
    assert baseline["transfer_ms"] == 0.0


def test_nvme_offload_is_slower_than_cpu() -> None:
    cpu = estimate_offload(OffloadRequest(target="cpu"))
    nvme = estimate_offload(OffloadRequest(target="nvme"))
    assert nvme["gpu_memory_gb"] < cpu["gpu_memory_gb"]
    assert nvme["nvme_memory_gb"] > 0.0
    assert nvme["transfer_ms"] > cpu["transfer_ms"]


def test_offload_api() -> None:
    client = TestClient(create_app())
    res = client.post("/api/offload/estimate", json={"target": "cpu", "world_size": 8})
    assert res.status_code == 200
    body = res.json()
    assert body["target"] == "cpu"
    assert body["fits_in_vram"] in {True, False}
