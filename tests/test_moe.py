from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from firefly.moe import estimate_expert_parallel
from firefly.schemas import MoeRequest
from firefly.server import create_app


def test_expert_parallel_shards_weights_and_adds_alltoall() -> None:
    local = estimate_expert_parallel(MoeRequest(expert_parallel=1))
    sharded = estimate_expert_parallel(MoeRequest(expert_parallel=8))
    assert sharded["experts_per_rank"] == 1
    assert sharded["expert_weights_gb"] < local["expert_weights_gb"]
    assert local["alltoall_time_us"] == 0.0
    assert sharded["alltoall_time_us"] > 0.0
    assert sharded["active_params_billions"] < sharded["expert_params_billions"]


def test_longer_sequences_increase_dispatch_traffic() -> None:
    short = estimate_expert_parallel(MoeRequest(seq_len=2048))
    long = estimate_expert_parallel(MoeRequest(seq_len=8192))
    assert long["dispatch_bytes"] > short["dispatch_bytes"]
    assert long["step_comm_us"] > short["step_comm_us"]


def test_invalid_expert_layout_is_rejected() -> None:
    with pytest.raises(Exception):
        estimate_expert_parallel(MoeRequest(num_experts=7, expert_parallel=8))


def test_moe_api() -> None:
    client = TestClient(create_app())
    res = client.post("/api/moe/estimate", json={"expert_parallel": 8, "num_experts": 8})
    assert res.status_code == 200
    body = res.json()
    assert body["bottleneck"] in {"alltoall", "expert_gemm"}
    assert body["fits_capacity"] is True
