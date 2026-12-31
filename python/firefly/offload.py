"""CPU and NVMe offload estimator for ZeRO-Offload and ZeRO-Infinity style training."""

from __future__ import annotations

from typing import Any

from .engine import build_topology
from .schemas import OffloadRequest

WEIGHT_BYTES = 2.0
GRAD_BYTES = 2.0
OPTIMIZER_BYTES = 12.0
RUNTIME_OVERHEAD_GB = 1.5


def estimate_offload(req: OffloadRequest) -> dict[str, Any]:
    params = req.model_params_billions * 1e9 / max(req.world_size, 1)
    weights_gb = params * WEIGHT_BYTES / 1e9
    grads_gb = params * GRAD_BYTES / 1e9
    optimizer_gb = params * OPTIMIZER_BYTES / 1e9
    activations_gb = (
        req.micro_batch_size * req.seq_len * req.hidden_dim * req.num_layers * WEIGHT_BYTES * 10.0 / 1e9
    )

    gpu_weights = weights_gb
    gpu_grads = grads_gb
    gpu_optimizer = optimizer_gb
    host_gb = 0.0
    nvme_gb = 0.0
    transfer_bytes = 0.0
    link_gbps = req.cpu_bandwidth_gbps

    if req.target == "cpu":
        gpu_optimizer = 0.0
        host_gb = optimizer_gb
        if req.offload_gradients:
            gpu_grads = 0.0
            host_gb += grads_gb
        # Gradients move to the host; updated weights return to the GPU.
        transfer_bytes = params * (GRAD_BYTES + WEIGHT_BYTES)
        link_gbps = req.cpu_bandwidth_gbps
    elif req.target == "nvme":
        gpu_optimizer = 0.0
        gpu_grads = 0.0
        gpu_weights = weights_gb * req.nvme_resident_fraction
        host_gb = optimizer_gb + grads_gb
        nvme_gb = weights_gb
        transfer_bytes = params * (GRAD_BYTES + WEIGHT_BYTES)
        link_gbps = req.nvme_bandwidth_gbps

    gpu_gb = gpu_weights + gpu_grads + gpu_optimizer + activations_gb + RUNTIME_OVERHEAD_GB
    baseline_gpu_gb = weights_gb + grads_gb + optimizer_gb + activations_gb + RUNTIME_OVERHEAD_GB
    transfer_s = 0.0 if transfer_bytes <= 0 else transfer_bytes / (link_gbps * 1e9)
    step_s = req.compute_step_s + transfer_s
    topo = build_topology(max(req.world_size, 2), req.gpus_per_node, req.gpu_sku, req.intra_node_link, req.inter_node_link)
    gpu = topo.gpu

    return {
        "gpu_name": gpu.name,
        "target": req.target,
        "world_size": req.world_size,
        "params_per_rank": params,
        "gpu_memory_gb": gpu_gb,
        "baseline_gpu_memory_gb": baseline_gpu_gb,
        "gpu_savings": 1.0 - (gpu_gb / baseline_gpu_gb) if baseline_gpu_gb else 0.0,
        "host_memory_gb": host_gb,
        "nvme_memory_gb": nvme_gb,
        "transfer_bytes": transfer_bytes,
        "transfer_bandwidth_gbps": link_gbps if req.target != "none" else 0.0,
        "transfer_ms": transfer_s * 1e3,
        "compute_step_ms": req.compute_step_s * 1e3,
        "step_ms": step_s * 1e3,
        "fits_in_vram": gpu_gb <= gpu.vram_gb * req.memory_fraction,
        "vram_gb": gpu.vram_gb,
        "bottleneck": "offload" if transfer_s > req.compute_step_s else "compute",
    }
