from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from firefly.lora import estimate_lora
from firefly.schemas import LoraRequest
from firefly.server import create_app


def test_qlora_fits_where_full_finetune_does_not() -> None:
    lora = estimate_lora(LoraRequest(base_dtype="bf16"))
    qlora = estimate_lora(LoraRequest(base_dtype="nf4"))
    assert qlora["adapter_params"] == pytest.approx(lora["adapter_params"])
    assert qlora["frozen_gb"] < lora["frozen_gb"]
    assert qlora["total_gb"] < qlora["full_finetune_gb"]
    assert qlora["trainable_fraction"] < 0.01
    assert qlora["qlora"] is True
    assert not qlora["full_finetune_fits"]


def test_higher_rank_grows_adapters_and_checkpoints() -> None:
    small = estimate_lora(LoraRequest(rank=8))
    large = estimate_lora(LoraRequest(rank=64))
    assert large["adapter_params"] == pytest.approx(small["adapter_params"] * 8)
    assert large["checkpoint_gb"] > small["checkpoint_gb"]
    assert large["adapter_optimizer_gb"] > small["adapter_optimizer_gb"]


def test_sharding_frozen_weights_reduces_per_gpu_memory() -> None:
    local = estimate_lora(LoraRequest(world_size=8, shard_frozen=False, base_dtype="bf16"))
    sharded = estimate_lora(LoraRequest(world_size=8, shard_frozen=True, base_dtype="bf16"))
    assert sharded["frozen_gb"] == pytest.approx(local["frozen_gb"] / 8)
    assert sharded["total_gb"] < local["total_gb"]


def test_lora_api() -> None:
    client = TestClient(create_app())
    res = client.post("/api/lora/estimate", json={"rank": 16, "base_dtype": "nf4"})
    assert res.status_code == 200
    body = res.json()
    assert body["adapter_params_millions"] > 0
    assert "fits_in_vram" in body
