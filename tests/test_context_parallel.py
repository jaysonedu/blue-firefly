from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from firefly.context_parallel import estimate_context_parallel
from firefly.schemas import ContextParallelRequest
from firefly.server import create_app


def test_context_parallel_shards_activations_and_adds_ring_traffic() -> None:
    local = estimate_context_parallel(ContextParallelRequest(context_parallel=1, seq_len=32768))
    sharded = estimate_context_parallel(ContextParallelRequest(context_parallel=8, seq_len=32768))
    assert local["step_comm_us"] == 0.0
    assert local["local_seq"] == 32768
    assert sharded["local_seq"] == 4096
    assert sharded["ring_hops"] == 7
    assert sharded["activation_gb"] == pytest.approx(local["activation_gb"] / 8)
    assert sharded["step_comm_us"] > 0.0
    assert sharded["attn_tflops"] == pytest.approx(local["attn_tflops"] / 8)
    assert sharded["global_attn_tflops"] == pytest.approx(local["global_attn_tflops"])


def test_longer_sequences_increase_ring_hops_payload() -> None:
    short = estimate_context_parallel(ContextParallelRequest(seq_len=16384, context_parallel=8))
    long = estimate_context_parallel(ContextParallelRequest(seq_len=65536, context_parallel=8))
    assert long["comm_bytes"] > short["comm_bytes"]
    assert long["step_comm_us"] > short["step_comm_us"]


def test_ulysses_matches_ring_attention_flops() -> None:
    ring = estimate_context_parallel(ContextParallelRequest(algorithm="ring", context_parallel=8, seq_len=32768))
    ulysses = estimate_context_parallel(ContextParallelRequest(algorithm="ulysses", context_parallel=8, seq_len=32768))
    assert ulysses["attn_tflops"] == pytest.approx(ring["attn_tflops"])
    assert ulysses["global_attn_tflops"] == pytest.approx(ring["global_attn_tflops"])
    assert ulysses["activation_gb"] == pytest.approx(ring["activation_gb"])
    assert ulysses["step_comm_us"] > 0.0
    assert ulysses["ring_hops"] == 0


def test_invalid_context_layouts_are_rejected() -> None:
    with pytest.raises(ValueError, match="divisible"):
        estimate_context_parallel(ContextParallelRequest(seq_len=32767, context_parallel=8))
    with pytest.raises(ValueError, match="Ulysses"):
        estimate_context_parallel(
            ContextParallelRequest(algorithm="ulysses", num_heads=12, context_parallel=8, seq_len=32768)
        )


def test_context_parallel_api() -> None:
    client = TestClient(create_app())
    res = client.post("/api/context-parallel/estimate", json={"context_parallel": 8, "seq_len": 32768})
    assert res.status_code == 200
    body = res.json()
    assert body["local_seq"] == 4096
    assert body["bottleneck"] in {"communication", "attention"}

    bad = client.post("/api/context-parallel/estimate", json={"context_parallel": 8, "seq_len": 32767})
    assert bad.status_code == 400
