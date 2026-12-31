"""Hybrid sharded data parallel estimator: FSDP inside a replica group, DDP across groups."""

from __future__ import annotations

from typing import Any

from .engine import build_topology
from .schemas import HsdpRequest

WEIGHT_BYTES = 2.0
GRAD_BYTES = 2.0
OPTIMIZER_BYTES = 12.0
RUNTIME_OVERHEAD_GB = 1.5
COMPUTE_EFFICIENCY = 0.45


def _allgather_s(nbytes: float, ranks: int, bw_gbps: float, lat_us: float) -> float:
    if ranks <= 1:
        return 0.0
    bus = (ranks - 1) / ranks
    return lat_us * 1e-6 + bus * nbytes / (bw_gbps * 1e9)


def _allreduce_s(nbytes: float, ranks: int, bw_gbps: float, lat_us: float) -> float:
    if ranks <= 1:
        return 0.0
    bus = 2.0 * (ranks - 1) / ranks
    return lat_us * 1e-6 + bus * nbytes / (bw_gbps * 1e9)


def estimate_hsdp(req: HsdpRequest) -> dict[str, Any]:
    if req.world_size % req.shard_group_size:
        raise ValueError("world_size must be divisible by shard_group_size")
    replica_groups = req.world_size // req.shard_group_size
    params = req.model_params_billions * 1e9
    shard_params = params / req.shard_group_size

    weights_gb = shard_params * WEIGHT_BYTES / 1e9
    grads_gb = shard_params * GRAD_BYTES / 1e9
    optimizer_gb = shard_params * OPTIMIZER_BYTES / 1e9
    activations_gb = (
        req.micro_batch_size * req.seq_len * req.hidden_dim * req.num_layers * WEIGHT_BYTES * 10.0 / 1e9
    )
    gpu_gb = weights_gb + grads_gb + optimizer_gb + activations_gb + RUNTIME_OVERHEAD_GB
    fsdp_gpu_gb = (params / req.world_size) * (WEIGHT_BYTES + GRAD_BYTES + OPTIMIZER_BYTES) / 1e9
    fsdp_gpu_gb += activations_gb + RUNTIME_OVERHEAD_GB
    ddp_gpu_gb = params * (WEIGHT_BYTES + GRAD_BYTES + OPTIMIZER_BYTES) / 1e9 + activations_gb + RUNTIME_OVERHEAD_GB

    topo = build_topology(req.world_size, req.gpus_per_node, req.gpu_sku, req.intra_node_link, req.inter_node_link)
    gpu = topo.gpu
    intra = topo.link_between(0, min(req.shard_group_size, req.gpus_per_node) - 1 if req.shard_group_size > 1 else 0)
    inter = topo.link_between(0, req.world_size - 1)

    param_bytes = params * WEIGHT_BYTES
    shard_bytes = shard_params * WEIGHT_BYTES
    # FULL_SHARD AllGather twice plus ReduceScatter inside the shard group.
    fsdp_s = 3.0 * _allgather_s(param_bytes, req.shard_group_size, intra.bandwidth_gbps, intra.latency_us)
    # Replicated shard gradients AllReduce across replica groups.
    replica_s = _allreduce_s(shard_bytes, replica_groups, inter.bandwidth_gbps, inter.latency_us)
    comm_s = fsdp_s + replica_s

    tokens = req.micro_batch_size * req.seq_len
    flops = 6.0 * params * tokens
    compute_s = flops / (gpu.fp16_tflops * 1e12 * COMPUTE_EFFICIENCY)
    step_s = max(compute_s, comm_s)
    bottleneck = "communication" if comm_s > compute_s else "compute"

    return {
        "gpu_name": gpu.name,
        "world_size": req.world_size,
        "shard_group_size": req.shard_group_size,
        "replica_groups": replica_groups,
        "params_per_rank": shard_params,
        "gpu_memory_gb": gpu_gb,
        "fsdp_gpu_memory_gb": fsdp_gpu_gb,
        "ddp_gpu_memory_gb": ddp_gpu_gb,
        "intra_link": intra.kind.name,
        "inter_link": inter.kind.name,
        "fsdp_comm_ms": fsdp_s * 1e3,
        "replica_comm_ms": replica_s * 1e3,
        "comm_ms": comm_s * 1e3,
        "compute_ms": compute_s * 1e3,
        "step_ms": step_s * 1e3,
        "fits_in_vram": gpu_gb <= gpu.vram_gb * req.memory_fraction,
        "vram_gb": gpu.vram_gb,
        "bottleneck": bottleneck,
    }
