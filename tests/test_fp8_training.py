from __future__ import annotations

from fastapi.testclient import TestClient

from firefly.fp8_training import estimate_fp8_training
from firefly.schemas import Fp8TrainingRequest
from firefly.server import create_app


def test_fp8_reduces_weight_memory_and_speeds_native_gpus() -> None:
    h100 = estimate_fp8_training(Fp8TrainingRequest(gpu_sku="H100_SXM5_80GB", world_size=8))
    a100 = estimate_fp8_training(Fp8TrainingRequest(gpu_sku="A100_SXM4_80GB", world_size=8))
    assert h100["fp8_native"] is True
    assert a100["fp8_native"] is False
    assert h100["fp8_memory_gb"] > h100["bf16_memory_gb"]
    assert h100["throughput_speedup"] == 2.0
    assert a100["throughput_speedup"] == 1.0
    compact = estimate_fp8_training(Fp8TrainingRequest(gpu_sku="H100_SXM5_80GB", world_size=8, keep_bf16_master=False))
    assert compact["fp8_memory_gb"] < compact["bf16_memory_gb"]


def test_dropping_bf16_master_saves_more_memory() -> None:
    with_master = estimate_fp8_training(Fp8TrainingRequest(keep_bf16_master=True))
    without = estimate_fp8_training(Fp8TrainingRequest(keep_bf16_master=False))
    assert without["fp8_memory_gb"] < with_master["fp8_memory_gb"]


def test_fp8_training_api() -> None:
    client = TestClient(create_app())
    res = client.post("/api/fp8-training/estimate", json={"gpu_sku": "H100_SXM5_80GB", "world_size": 8})
    assert res.status_code == 200
    body = res.json()
    assert body["fp8_native"] is True
    assert body["throughput_speedup"] == 2.0
