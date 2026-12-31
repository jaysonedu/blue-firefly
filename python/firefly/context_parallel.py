"""Context-parallel estimators for ring attention and DeepSpeed-Ulysses."""

from __future__ import annotations

from typing import Any

from .engine import build_topology
from .schemas import ContextParallelRequest

DTYPE_BYTES = 2.0
COMPUTE_EFFICIENCY = 0.45
ACTIVATION_FACTOR = 10.0  # residual, QKV, attention output, and MLP intermediates


def _ring_comm_s(hops: int, nbytes: float, bw_gbps: float, lat_us: float) -> float:
    if hops <= 0:
        return 0.0
    hop_s = lat_us * 1e-6 + nbytes / (bw_gbps * 1e9)
    return hops * hop_s


def _alltoall_s(nbytes: float, ranks: int, bw_gbps: float, lat_us: float) -> float:
    if ranks <= 1:
        return 0.0
    bus = (ranks - 1) / ranks
    return lat_us * 1e-6 + bus * nbytes / (bw_gbps * 1e9)


def estimate_context_parallel(req: ContextParallelRequest) -> dict[str, Any]:
    cp = req.context_parallel
    if req.seq_len % cp:
        raise ValueError("seq_len must be divisible by context_parallel")
    if req.algorithm == "ulysses" and req.num_heads % cp:
        raise ValueError("Ulysses requires num_heads divisible by context_parallel")

    topo = build_topology(max(cp, 2), req.gpus_per_node, req.gpu_sku, req.intra_node_link, req.inter_node_link)
    gpu = topo.gpu
    link = topo.link_between(0, max(cp, 2) - 1)
    local_seq = req.seq_len // cp
    head_dim = req.hidden_dim / req.num_heads
    batch = req.micro_batch_size

    kv_block = batch * local_seq * 2 * req.num_kv_heads * head_dim * DTYPE_BYTES
    q_bytes = batch * req.seq_len * req.hidden_dim * DTYPE_BYTES
    kv_bytes = batch * req.seq_len * req.num_kv_heads * head_dim * DTYPE_BYTES
    ulysses_payload = q_bytes + 2 * kv_bytes + q_bytes  # Q, K, V, then the attention output

    if cp == 1:
        hops = 0
        comm_bytes = 0.0
        fwd_comm_s = 0.0
    elif req.algorithm == "ring":
        hops = cp - 1
        comm_bytes = kv_block
        fwd_comm_s = _ring_comm_s(hops, kv_block, link.bandwidth_gbps, link.latency_us)
    else:
        hops = 0
        comm_bytes = ulysses_payload
        # Scatter QKV, then gather the output: two AllToAlls per attention.
        fwd_comm_s = 2 * _alltoall_s(ulysses_payload, cp, link.bandwidth_gbps, link.latency_us)

    # Ring keeps local queries and streams the full key/value sequence.
    # Ulysses AllToAlls to a head shard and runs attention on the full sequence.
    if req.algorithm == "ulysses" and cp > 1:
        q_tokens = req.seq_len
        head_scale = 1.0 / cp
    else:
        q_tokens = local_seq
        head_scale = 1.0
    attn_flops = 4.0 * batch * q_tokens * req.seq_len * req.hidden_dim * head_scale * req.num_layers
    peak = gpu.fp16_tflops * 1e12 * COMPUTE_EFFICIENCY
    compute_s = attn_flops / peak
    step_comm_s = fwd_comm_s * 2.0  # backward repeats the same traffic
    step_compute_s = compute_s * 3.0  # backward attention is roughly twice the forward FLOPs
    overlapped_s = max(step_compute_s, step_comm_s)
    serialized_s = step_compute_s + step_comm_s

    activation_gb = batch * local_seq * req.hidden_dim * req.num_layers * DTYPE_BYTES * ACTIVATION_FACTOR / 1e9
    baseline_activation_gb = batch * req.seq_len * req.hidden_dim * req.num_layers * DTYPE_BYTES * ACTIVATION_FACTOR / 1e9
    bottleneck = "communication" if step_comm_s > step_compute_s else "attention"

    return {
        "gpu_name": gpu.name,
        "algorithm": req.algorithm,
        "context_parallel": cp,
        "seq_len": req.seq_len,
        "local_seq": local_seq,
        "ring_hops": hops,
        "comm_bytes": comm_bytes,
        "link_bandwidth_gbps": link.bandwidth_gbps,
        "link_latency_us": link.latency_us,
        "attn_tflops": attn_flops / 1e12,
        "global_attn_tflops": attn_flops * cp / 1e12,
        "step_compute_us": step_compute_s * 1e6,
        "step_comm_us": step_comm_s * 1e6,
        "overlapped_step_us": overlapped_s * 1e6,
        "serialized_step_us": serialized_s * 1e6,
        "activation_gb": activation_gb,
        "baseline_activation_gb": baseline_activation_gb,
        "activation_savings": 1.0 - (activation_gb / baseline_activation_gb) if baseline_activation_gb else 0.0,
        "fits_in_vram": activation_gb <= gpu.vram_gb * req.memory_fraction,
        "vram_gb": gpu.vram_gb,
        "bottleneck": bottleneck,
        "overlap_efficiency": step_compute_s / overlapped_s if overlapped_s else 1.0,
    }
