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


def test_paged_kv_raises_capacity_when_sequences_are_short() -> None:
    contiguous = estimate_inference(InferenceRequest(kv_allocator="contiguous", max_seq_len=8192))
    paged = estimate_inference(InferenceRequest(kv_allocator="paged", max_seq_len=8192))
    assert paged["reserved_tokens"] < contiguous["reserved_tokens"]
    assert paged["max_batch_size"] > contiguous["max_batch_size"]


def test_continuous_batching_and_speculation_raise_throughput() -> None:
    base = estimate_inference(InferenceRequest())
    runtime = estimate_inference(
        InferenceRequest(continuous_batching=True, speculative_tokens=4, draft_acceptance=0.7)
    )
    assert runtime["current"]["tokens_per_second"] > base["current"]["tokens_per_second"]
    assert runtime["current"]["tpot_ms"] < base["current"]["tpot_ms"]
    assert runtime["speculative_speedup"] > 1.0


def test_prefix_cache_cuts_prefill_and_raises_capacity() -> None:
    cold = estimate_inference(InferenceRequest(kv_allocator="paged"))
    warm = estimate_inference(InferenceRequest(kv_allocator="paged", prefix_cache_hit_rate=0.75))
    assert warm["uncached_prompt_tokens"] == 512
    assert warm["current"]["ttft_ms"] < cold["current"]["ttft_ms"]
    assert warm["max_batch_size"] > cold["max_batch_size"]
    assert warm["current"]["tpot_ms"] == pytest.approx(cold["current"]["tpot_ms"])


def test_disaggregation_bills_both_pools() -> None:
    colocated = estimate_inference(InferenceRequest(tp_size=4))
    split = estimate_inference(InferenceRequest(disaggregated=True, prefill_gpus=8, decode_gpus=4))
    assert split["billed_gpus"] == 12
    assert split["prefill_gpus"] == 8
    assert colocated["current"]["kv_transfer_ms"] == 0.0
    assert split["current"]["kv_transfer_ms"] > 0.0
    assert split["current"]["ttft_ms"] > split["current"]["kv_transfer_ms"]
    assert split["current"]["usd_per_million_tokens"] != colocated["current"]["usd_per_million_tokens"]


def test_prefix_cache_reduces_disaggregated_kv_transfer() -> None:
    cold = estimate_inference(InferenceRequest(disaggregated=True, prefill_gpus=4, decode_gpus=4))
    warm = estimate_inference(
        InferenceRequest(disaggregated=True, prefill_gpus=4, decode_gpus=4, prefix_cache_hit_rate=0.75)
    )
    assert warm["kv_transfer_tokens"] < cold["kv_transfer_tokens"]
    assert warm["current"]["kv_transfer_ms"] < cold["current"]["kv_transfer_ms"]


def test_model_too_large_for_one_gpu() -> None:
    res = estimate_inference(InferenceRequest(tp_size=1))
    assert res["max_batch_size"] == 0
    assert res["recommended"] is None
    assert not res["current"]["fits"]
