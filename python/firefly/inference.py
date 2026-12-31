"""Roofline-based capacity model for LLM inference serving."""

from __future__ import annotations

from typing import Any

from .engine import build_topology
from .planner import DEFAULT_GPU_HOURLY_USD
from .schemas import InferenceRequest

DTYPE_BYTES = {"bf16": 2.0, "fp8": 1.0, "int4": 0.5}
KV_DTYPE_BYTES = {"bf16": 2.0, "fp8": 1.0}

# GPUs with native FP8 tensor cores run FP8 matmuls at twice the BF16 rate.
FP8_NATIVE = {"H100_SXM5_80GB", "H200_SXM_141GB", "B200_180GB", "L40S_48GB"}

COMPUTE_EFFICIENCY = 0.60
MEMORY_EFFICIENCY = 0.75
RUNTIME_OVERHEAD_GB = 1.5  # CUDA context, activations, and workspace per GPU
STATIC_BATCH_EFFICIENCY = 1.0
CONTINUOUS_BATCH_EFFICIENCY = 1.28


def _reserved_tokens(req: InferenceRequest, seq_total: int) -> int:
    if req.kv_allocator == "paged":
        pages = (seq_total + req.page_size - 1) // req.page_size
        return pages * req.page_size
    return max(seq_total, req.max_seq_len)


def _speculative_speedup(req: InferenceRequest) -> float:
    k = req.speculative_tokens
    if k <= 0:
        return 1.0
    accept = req.draft_acceptance
    if accept >= 1.0:
        accepted = float(k)
    else:
        accepted = accept * (1.0 - accept**k) / (1.0 - accept)
    tokens = 1.0 + accepted
    cost = 1.0 + k * req.draft_cost_ratio
    return tokens / cost


def _allreduce_s(nbytes: float, tp: int, bw_gbps: float, lat_us: float) -> float:
    if tp <= 1:
        return 0.0
    return (2 * (tp - 1) * lat_us * 1e-6) + 2 * (tp - 1) / tp * nbytes / (bw_gbps * 1e9)


def _pool(req: InferenceRequest, tp: int) -> dict[str, Any]:
    topo = build_topology(max(tp, 2), req.gpus_per_node, req.gpu_sku, req.intra_node_link, req.inter_node_link)
    gpu = topo.gpu
    link = topo.link_between(0, max(tp, 2) - 1)
    params = req.model_params_billions * 1e9
    wbytes = DTYPE_BYTES[req.weight_dtype]
    kvbytes = KV_DTYPE_BYTES[req.kv_dtype]
    head_dim = req.hidden_dim / req.num_heads
    kv_heads_per_gpu = max(1.0, req.num_kv_heads / tp)
    kv_per_token_gpu = 2 * req.num_layers * kv_heads_per_gpu * head_dim * kvbytes
    kv_per_token = 2 * req.num_layers * req.num_kv_heads * head_dim * kvbytes
    weights_gpu = params * wbytes / tp
    capacity_gpu = gpu.vram_gb * 1e9 * req.memory_fraction
    kv_budget_gpu = max(0.0, capacity_gpu - weights_gpu - RUNTIME_OVERHEAD_GB * 1e9)
    peak = gpu.fp16_tflops * 1e12 * tp
    if req.weight_dtype == "fp8" and req.gpu_sku in FP8_NATIVE:
        peak *= 2.0
    return {
        "gpu": gpu,
        "link": link,
        "tp": tp,
        "params": params,
        "kv_per_token_gpu": kv_per_token_gpu,
        "kv_per_token": kv_per_token,
        "weights_gpu": weights_gpu,
        "capacity_gpu": capacity_gpu,
        "kv_budget_gpu": kv_budget_gpu,
        "peak": peak,
        "compute": peak * COMPUTE_EFFICIENCY,
        "bandwidth": gpu.hbm_bandwidth_gbps * 1e9 * tp * MEMORY_EFFICIENCY,
        "weights_total": weights_gpu * tp,
        "kv_total_per_token": kv_per_token_gpu * tp,
    }


def estimate_inference(req: InferenceRequest) -> dict[str, Any]:
    prefill_tp = req.prefill_gpus if req.disaggregated else req.tp_size
    decode_tp = req.decode_gpus if req.disaggregated else req.tp_size
    billed_gpus = prefill_tp + decode_tp if req.disaggregated else req.tp_size
    prefill = _pool(req, prefill_tp)
    decode = _pool(req, decode_tp)
    gpu = decode["gpu"]
    price = req.usd_per_gpu_hour or DEFAULT_GPU_HOURLY_USD[req.gpu_sku]

    hit = req.prefix_cache_hit_rate
    cached_tokens = req.prompt_tokens * hit
    uncached_prompt = req.prompt_tokens * (1.0 - hit)
    unique_tokens = uncached_prompt + req.output_tokens
    reserved_tokens = _reserved_tokens(req, int(round(unique_tokens)) if hit > 0 else req.prompt_tokens + req.output_tokens)

    def pool_batch(pool: dict[str, Any]) -> int:
        shared = pool["kv_per_token_gpu"] * cached_tokens
        budget = max(0.0, pool["kv_budget_gpu"] - shared)
        denom = pool["kv_per_token_gpu"] * reserved_tokens
        return int(budget // denom) if denom > 0 else 0

    max_batch = min(pool_batch(prefill), pool_batch(decode))
    act_per_token = req.hidden_dim * 2.0
    collectives = 2 * req.num_layers
    transfer_tokens = uncached_prompt if hit > 0 else float(req.prompt_tokens)
    transfer_bytes_per_seq = transfer_tokens * decode["kv_per_token"]
    transfer_link = None
    if req.disaggregated:
        span = max(2, prefill_tp + decode_tp)
        xfer_topo = build_topology(span, req.gpus_per_node, req.gpu_sku, req.intra_node_link, req.inter_node_link)
        transfer_link = xfer_topo.link_between(0, span - 1)

    def kv_transfer_s(batch: int) -> float:
        if transfer_link is None or transfer_bytes_per_seq <= 0:
            return 0.0
        nbytes = batch * transfer_bytes_per_seq
        # Prefill and decode pools can stripe the copy across min(P, D) NICs.
        nics = max(1, min(prefill_tp, decode_tp))
        bw = transfer_link.bandwidth_gbps * 1e9 * nics
        return transfer_link.latency_us * 1e-6 + nbytes / bw

    def prefill_s(batch: int) -> float:
        tokens = batch * uncached_prompt
        ctx = cached_tokens + uncached_prompt
        attn = 2.0 * req.num_layers * req.hidden_dim * ctx * tokens
        flops = 2.0 * prefill["params"] * tokens + attn
        mem = prefill["weights_total"] + prefill["kv_total_per_token"] * (tokens + batch * cached_tokens)
        comm = collectives * _allreduce_s(
            max(tokens, 1.0) * act_per_token, prefill["tp"], prefill["link"].bandwidth_gbps, prefill["link"].latency_us
        )
        if tokens <= 0:
            comm = 0.0
        return max(flops / prefill["compute"], mem / prefill["bandwidth"]) + comm

    def decode_s(batch: int) -> tuple[float, float]:
        """Return (step seconds, arithmetic intensity) at the average context length."""
        ctx = req.prompt_tokens + req.output_tokens / 2
        flops = batch * (2.0 * decode["params"] + 4.0 * req.num_layers * req.hidden_dim * ctx)
        mem = decode["weights_total"] + decode["kv_total_per_token"] * ctx * batch
        comm = collectives * _allreduce_s(
            batch * act_per_token, decode["tp"], decode["link"].bandwidth_gbps, decode["link"].latency_us
        )
        return max(flops / decode["compute"], mem / decode["bandwidth"]) + comm, flops / mem

    spec_speedup = _speculative_speedup(req)
    batch_efficiency = CONTINUOUS_BATCH_EFFICIENCY if req.continuous_batching else STATIC_BATCH_EFFICIENCY
    kv_per_token_gpu = decode["kv_per_token_gpu"]
    seq_total = req.prompt_tokens + req.output_tokens

    def point(batch: int) -> dict[str, Any]:
        xfer = kv_transfer_s(batch)
        ttft = prefill_s(batch) + xfer
        tpot, intensity = decode_s(batch)
        tpot = tpot / spec_speedup
        e2e = ttft + tpot * req.output_tokens
        tps = batch * req.output_tokens / e2e * batch_efficiency
        live_kv_tokens = unique_tokens if hit > 0 else seq_total
        return {
            "batch_size": batch,
            "fits": batch <= max_batch,
            "ttft_ms": ttft * 1e3,
            "kv_transfer_ms": xfer * 1e3,
            "tpot_ms": tpot * 1e3,
            "e2e_latency_s": e2e,
            "tokens_per_second": tps,
            "tokens_per_second_per_user": 1.0 / tpot,
            "kv_cache_gb_per_gpu": kv_per_token_gpu * (live_kv_tokens * batch + cached_tokens) / 1e9,
            "decode_intensity": intensity,
            "usd_per_million_tokens": price * billed_gpus / (tps * 3600) * 1e6,
            "meets_slo": batch <= max_batch and tpot * 1e3 <= req.tpot_slo_ms,
        }

    sizes = sorted({b for b in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512) if b <= max(1, max_batch)} | ({max_batch} if 0 < max_batch < 512 else set()))
    sweep = [point(b) for b in sizes]
    current = point(req.batch_size)
    ridge = decode["peak"] / (gpu.hbm_bandwidth_gbps * 1e9 * decode["tp"])

    lo, hi = 0, min(max_batch, 4096)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if decode_s(mid)[0] * 1e3 <= req.tpot_slo_ms:
            lo = mid
        else:
            hi = mid - 1

    return {
        "gpu_name": gpu.name,
        "tp_size": req.tp_size,
        "prefill_gpus": prefill_tp,
        "decode_gpus": decode_tp,
        "billed_gpus": billed_gpus,
        "disaggregated": req.disaggregated,
        "weights_gb_per_gpu": decode["weights_gpu"] / 1e9,
        "overhead_gb_per_gpu": RUNTIME_OVERHEAD_GB,
        "capacity_gb_per_gpu": decode["capacity_gpu"] / 1e9,
        "kv_budget_gb_per_gpu": decode["kv_budget_gpu"] / 1e9,
        "kv_bytes_per_token": decode["kv_per_token"],
        "max_batch_size": max_batch,
        "kv_allocator": req.kv_allocator,
        "reserved_tokens": reserved_tokens,
        "continuous_batching": req.continuous_batching,
        "batch_efficiency": batch_efficiency,
        "speculative_tokens": req.speculative_tokens,
        "speculative_speedup": spec_speedup,
        "prefix_cache_hit_rate": hit,
        "cached_prompt_tokens": cached_tokens,
        "uncached_prompt_tokens": uncached_prompt,
        "kv_transfer_tokens": transfer_tokens if req.disaggregated else 0.0,
        "kv_transfer_bytes_per_seq": transfer_bytes_per_seq if req.disaggregated else 0.0,
        "kv_transfer_link": transfer_link.kind.name if transfer_link is not None else None,
        "kv_transfer_bandwidth_gbps": (
            transfer_link.bandwidth_gbps * max(1, min(prefill_tp, decode_tp)) if transfer_link is not None else 0.0
        ),
        "ridge_point": ridge,
        "decode_regime": "compute_bound" if current["decode_intensity"] >= ridge else "memory_bound",
        "current": current,
        "recommended": point(lo) if lo > 0 else None,
        "sweep": sweep,
    }
