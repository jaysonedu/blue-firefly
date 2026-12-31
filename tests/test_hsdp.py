from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from firefly.hsdp import estimate_hsdp
from firefly.schemas import HsdpRequest
from firefly.server import create_app


def test_hsdp_uses_less_memory_than_ddp_and_more_than_fsdp() -> None:
    hsdp = estimate_hsdp(HsdpRequest(world_size=64, shard_group_size=8))
    assert hsdp["replica_groups"] == 8
    assert hsdp["params_per_rank"] == pytest.approx(70.6e9 / 8)
    assert hsdp["gpu_memory_gb"] < hsdp["ddp_gpu_memory_gb"]
    assert hsdp["gpu_memory_gb"] > hsdp["fsdp_gpu_memory_gb"]
    assert hsdp["fsdp_comm_ms"] > 0.0
    assert hsdp["replica_comm_ms"] > 0.0


def test_hsdp_requires_divisible_world_size() -> None:
    with pytest.raises(ValueError, match="divisible"):
        estimate_hsdp(HsdpRequest(world_size=60, shard_group_size=8))


def test_hsdp_api() -> None:
    client = TestClient(create_app())
    res = client.post("/api/hsdp/estimate", json={"world_size": 64, "shard_group_size": 8})
    assert res.status_code == 200
    assert res.json()["replica_groups"] == 8

    bad = client.post("/api/hsdp/estimate", json={"world_size": 60, "shard_group_size": 8})
    assert bad.status_code == 400
