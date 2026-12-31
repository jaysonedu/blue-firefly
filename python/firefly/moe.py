"""Expert-parallel MoE estimator over the C++ AllToAll cost model."""

from __future__ import annotations

from typing import Any

from ._firefly_core import MoeConfig, estimate_moe
from .engine import build_topology
from .schemas import MoeRequest


def estimate_expert_parallel(req: MoeRequest) -> dict[str, Any]:
    topo = build_topology(
        max(req.expert_parallel, 2),
        req.gpus_per_node,
        req.gpu_sku,
        req.intra_node_link,
        req.inter_node_link,
    )
    cfg = MoeConfig()
    cfg.num_experts = req.num_experts
    cfg.top_k = req.top_k
    cfg.expert_parallel = req.expert_parallel
    cfg.num_layers = req.num_layers
    cfg.hidden_dim = req.hidden_dim
    cfg.expert_ffn_dim = req.expert_ffn_dim
    cfg.micro_batch_size = req.micro_batch_size
    cfg.seq_len = req.seq_len
    cfg.mixed_precision_bf16 = req.mixed_precision_bf16
    cfg.capacity_factor = req.capacity_factor
    est = estimate_moe(cfg, topo)
    return {
        "gpu_name": topo.gpu.name,
        "experts_per_rank": est.experts_per_rank,
        "expert_params_billions": est.expert_params_billions,
        "active_params_billions": est.active_params_billions,
        "expert_weights_gb": est.expert_weights_gb,
        "dispatch_bytes": est.dispatch_bytes,
        "alltoall_time_us": est.alltoall_time_us,
        "expert_compute_us": est.expert_compute_us,
        "step_comm_us": est.step_comm_us,
        "step_compute_us": est.step_compute_us,
        "tokens_per_expert": est.tokens_per_expert,
        "capacity_tokens": est.capacity_tokens,
        "capacity_factor": est.imbalance,
        "fits_capacity": est.fits_capacity,
        "bottleneck": est.bottleneck,
        "fits_in_vram": est.expert_weights_gb <= topo.gpu.vram_gb * req.memory_fraction,
        "vram_gb": topo.gpu.vram_gb,
    }
