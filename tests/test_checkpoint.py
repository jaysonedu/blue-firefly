from __future__ import annotations

from fastapi.testclient import TestClient

from firefly.checkpoint import estimate_checkpoint
from firefly.schemas import CheckpointRequest
from firefly.server import create_app


def test_optimizer_state_dominates_checkpoint_size() -> None:
    weights = estimate_checkpoint(CheckpointRequest(include_optimizer=False))
    full = estimate_checkpoint(CheckpointRequest(include_optimizer=True))
    assert full["checkpoint_gb"] > weights["checkpoint_gb"]
    assert full["optimizer_gb"] > full["weight_gb"]


def test_sharding_and_async_writes_cut_exposed_overhead() -> None:
    replicated = estimate_checkpoint(CheckpointRequest(sharded=False, async_write=False))
    sharded = estimate_checkpoint(CheckpointRequest(sharded=True, async_write=False))
    hidden = estimate_checkpoint(CheckpointRequest(sharded=True, async_write=True, checkpoint_every_steps=1000))
    assert sharded["save_s"] < replicated["save_s"]
    assert hidden["async_hidden"] is True
    assert hidden["exposed_save_s"] == 0.0


def test_checkpoint_api() -> None:
    client = TestClient(create_app())
    res = client.post("/api/checkpoint/estimate", json={"model_params_billions": 7.0, "world_size": 8})
    assert res.status_code == 200
    assert res.json()["checkpoint_gb"] > 0
