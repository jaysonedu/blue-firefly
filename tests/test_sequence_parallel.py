from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from firefly.schemas import SequenceParallelRequest
from firefly.sequence_parallel import estimate_sequence_parallel
from firefly.server import create_app


def test_sequence_parallel_shards_layernorm_activations() -> None:
    tp_only = estimate_sequence_parallel(SequenceParallelRequest(tensor_parallel=8, sequence_parallel=False, seq_len=8192))
    sp = estimate_sequence_parallel(SequenceParallelRequest(tensor_parallel=8, sequence_parallel=True, seq_len=8192))
    assert tp_only["local_seq"] == 8192
    assert sp["local_seq"] == 1024
    assert sp["activation_gb"] < tp_only["activation_gb"]
    assert sp["activation_savings"] > 0.0
    assert sp["collectives_per_layer"] == 4
    assert tp_only["collectives_per_layer"] == 2
    assert sp["step_comm_us"] > tp_only["step_comm_us"]


def test_sequence_parallel_requires_tensor_parallel() -> None:
    with pytest.raises(ValueError, match="tensor_parallel"):
        estimate_sequence_parallel(SequenceParallelRequest(tensor_parallel=1, sequence_parallel=True, seq_len=8192))
    with pytest.raises(ValueError, match="divisible"):
        estimate_sequence_parallel(SequenceParallelRequest(tensor_parallel=8, sequence_parallel=True, seq_len=8191))


def test_sequence_parallel_api() -> None:
    client = TestClient(create_app())
    res = client.post("/api/sequence-parallel/estimate", json={"tensor_parallel": 8, "seq_len": 8192})
    assert res.status_code == 200
    body = res.json()
    assert body["local_seq"] == 1024
    assert body["sequence_parallel"] is True

    bad = client.post("/api/sequence-parallel/estimate", json={"tensor_parallel": 8, "seq_len": 8191})
    assert bad.status_code == 400
