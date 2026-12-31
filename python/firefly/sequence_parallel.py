"""Megatron-style sequence-parallel estimator for tensor-parallel Transformer training."""

from __future__ import annotations

from typing import Any

from .engine import build_topology
from .schemas import SequenceParallelRequest

DTYPE_BYTES = 2.0
COMPUTE_EFFICIENCY = 0.45
# Residual, LayerNorm, QKV, attention output, and MLP intermediates.
ACTIVATION_FACTOR = 10.0
# LayerNorm, dropout, and residual tensors that sequence parallelism shards.
SEQUENCE_SHARDED_FRACTION = 0.4


def _allreduce_s(nbytes: float, ranks: int, bw_gbps: float, lat_us: float) -> float:
    if ranks <= 1:
        return 0.0
    bus = 2.0 * (ranks - 1) / ranks
    return lat_us * 1e-6 + bus * nbytes / (bw_gbps * 1e9)


def _allgather_s(nbytes: float, ranks: int, bw_gbps: float, lat_us: float) -> float:
    if ranks <= 1:
        return 0.0
    bus = (ranks - 1) / ranks
    return lat_us * 1e-6 + bus * nbytes / (bw_gbps * 1e9)


def estimate_sequence_parallel(req: SequenceParallelRequest) -> dict[str, Any]:
    tp = req.tensor_parallel
    if req.sequence_parallel and tp < 2:
        raise ValueError("sequence_parallel requires tensor_parallel >= 2")
    if req.sequence_parallel and req.seq_len % tp:
        raise ValueError("seq_len must be divisible by tensor_parallel")

    topo = build_topology(max(tp, 2), req.gpus_per_node, req.gpu_sku, req.intra_node_link, req.inter_node_link)
    gpu = topo.gpu
    link = topo.link_between(0, max(tp, 2) - 1)
    batch = req.micro_batch_size
    tokens = batch * req.seq_len
    act_bytes = tokens * req.hidden_dim * DTYPE_BYTES
    local_seq = req.seq_len // tp if req.sequence_parallel else req.seq_len

    # TP already shards heads and MLP width. Sequence parallelism additionally
    # shards LayerNorm, dropout, and residual activations along the sequence.
    baseline_activation_gb = (
        batch * req.seq_len * req.hidden_dim * req.num_layers * DTYPE_BYTES * ACTIVATION_FACTOR / max(tp, 1) / 1e9
    )
    if req.sequence_parallel:
        activation_gb = baseline_activation_gb * (1.0 - SEQUENCE_SHARDED_FRACTION * (1.0 - 1.0 / tp))
    else:
        activation_gb = baseline_activation_gb

    # Each Transformer layer runs attention and MLP. Tensor parallel AllReduces
    # both outputs. Sequence parallel replaces each AllReduce with AllGather +
    # ReduceScatter of the same activation volume.
    collectives_per_layer = 4 if req.sequence_parallel else 2
    if tp <= 1:
        fwd_comm_s = 0.0
        comm_bytes = 0.0
    elif req.sequence_parallel:
        # AllGather reconstructs the full sequence; ReduceScatter writes the shard.
        ag = _allgather_s(act_bytes, tp, link.bandwidth_gbps, link.latency_us)
        rs = _allgather_s(act_bytes, tp, link.bandwidth_gbps, link.latency_us)
        fwd_comm_s = req.num_layers * 2 * (ag + rs)
        comm_bytes = req.num_layers * 2 * 2 * act_bytes * (tp - 1) / tp
    else:
        ar = _allreduce_s(act_bytes, tp, link.bandwidth_gbps, link.latency_us)
        fwd_comm_s = req.num_layers * 2 * ar
        comm_bytes = req.num_layers * 2 * 2 * act_bytes * (tp - 1) / tp

    params_per_gpu = req.model_params_billions * 1e9 / max(tp, 1)
    flops = 6.0 * params_per_gpu * tokens  # forward + backward training FLOPs, roughly 6ND
    peak = gpu.fp16_tflops * 1e12 * COMPUTE_EFFICIENCY
    compute_s = flops / peak
    step_comm_s = fwd_comm_s * 2.0
    overlapped_s = max(compute_s, step_comm_s)
    serialized_s = compute_s + step_comm_s
    bottleneck = "communication" if step_comm_s > compute_s else "compute"

    return {
        "gpu_name": gpu.name,
        "tensor_parallel": tp,
        "sequence_parallel": req.sequence_parallel,
        "seq_len": req.seq_len,
        "local_seq": local_seq,
        "collectives_per_layer": collectives_per_layer,
        "comm_bytes": comm_bytes,
        "link_bandwidth_gbps": link.bandwidth_gbps,
        "link_latency_us": link.latency_us,
        "step_compute_us": compute_s * 1e6,
        "step_comm_us": step_comm_s * 1e6,
        "overlapped_step_us": overlapped_s * 1e6,
        "serialized_step_us": serialized_s * 1e6,
        "activation_gb": activation_gb,
        "baseline_activation_gb": baseline_activation_gb,
        "activation_savings": 1.0 - (activation_gb / baseline_activation_gb) if baseline_activation_gb else 0.0,
        "fits_in_vram": activation_gb <= gpu.vram_gb * req.memory_fraction,
        "vram_gb": gpu.vram_gb,
        "bottleneck": bottleneck,
        "overlap_efficiency": compute_s / overlapped_s if overlapped_s else 1.0,
    }
