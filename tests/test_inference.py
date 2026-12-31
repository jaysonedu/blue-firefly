from __future__ import annotations

import pytest

from firefly.inference import estimate_inference
from firefly.schemas import InferenceRequest


def test_llama3_70b_kv_cache_size() -> None:
    # 2 (K, V) * 80 layers * 8 heads * 128 dim * 2 bytes = 320 KiB per token.
    assert estimate_inference(InferenceRequest())["kv_bytes_per_token"] == 320 * 1024


def test_single_stream_decode_is_memory_bound() -> None:
    res = estimate_inference(InferenceRequest(batch_size=1))
    assert res["decode_regime"] == "memory_bound"
    # 141 GB of weights over 4 * 3.35 TB/s * 0.75 is about 14 ms.
    assert res["current"]["tpot_ms"] == pytest.approx(15.0, abs=3.0)


def test_quantization_increases_capacity() -> None:
    bf16 = estimate_inference(InferenceRequest())
    fp8 = estimate_inference(InferenceRequest(weight_dtype="fp8", kv_dtype="fp8"))
    assert fp8["max_batch_size"] > bf16["max_batch_size"]
    assert fp8["current"]["tpot_ms"] < bf16["current"]["tpot_ms"]


def test_recommendation_respects_slo() -> None:
    rec = estimate_inference(InferenceRequest(tpot_slo_ms=30))["recommended"]
    assert rec is not None and rec["meets_slo"]


def test_model_too_large_for_one_gpu() -> None:
    res = estimate_inference(InferenceRequest(tp_size=1))
    assert res["max_batch_size"] == 0
    assert res["recommended"] is None
    assert not res["current"]["fits"]
