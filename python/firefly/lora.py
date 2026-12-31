"""LoRA and QLoRA training-memory estimator."""

from __future__ import annotations

from typing import Any

from .engine import build_topology
from .schemas import LoraRequest

WEIGHT_BYTES = {"bf16": 2.0, "fp32": 4.0, "nf4": 0.5}
ADAPTER_BYTES = 2.0
GRAD_BYTES = 2.0
OPTIMIZER_BYTES = 12.0
FULL_FT_BYTES = 16.0  # BF16 weights + grads + AdamW states
RUNTIME_OVERHEAD_GB = 1.5


def _ffn_dim(req: LoraRequest) -> int:
    return req.ffn_dim if req.ffn_dim > 0 else 4 * req.hidden_dim


def _adapter_params(req: LoraRequest) -> float:
    hidden = float(req.hidden_dim)
    kv_dim = hidden * req.num_kv_heads / req.num_heads
    ffn = float(_ffn_dim(req))
    rank = float(req.rank)
    per_layer = 0.0
    if req.adapt_attention:
        per_layer += rank * (hidden + hidden)  # Q
        per_layer += rank * (hidden + kv_dim)  # K
        per_layer += rank * (hidden + kv_dim)  # V
        per_layer += rank * (hidden + hidden)  # O
    if req.adapt_mlp:
        per_layer += 3.0 * rank * (hidden + ffn)  # SwiGLU gate, up, down
    return per_layer * req.num_layers


def estimate_lora(req: LoraRequest) -> dict[str, Any]:
    if req.num_heads % req.num_kv_heads and req.num_kv_heads > req.num_heads:
        raise ValueError("num_kv_heads cannot exceed num_heads")
    topo = build_topology(max(req.world_size, 2), req.gpus_per_node, req.gpu_sku, req.intra_node_link, req.inter_node_link)
    gpu = topo.gpu
    params = req.model_params_billions * 1e9
    adapters = _adapter_params(req)
    base_bytes = WEIGHT_BYTES[req.base_dtype]
    frozen_bytes = params * base_bytes
    if req.shard_frozen:
        frozen_bytes /= req.world_size
    adapter_weight_bytes = adapters * ADAPTER_BYTES
    adapter_grad_bytes = adapters * GRAD_BYTES
    adapter_opt_bytes = adapters * OPTIMIZER_BYTES
    trainable_bytes = adapter_weight_bytes + adapter_grad_bytes + adapter_opt_bytes
    total_bytes = frozen_bytes + trainable_bytes + RUNTIME_OVERHEAD_GB * 1e9
    full_ft_bytes = params * FULL_FT_BYTES / (req.world_size if req.shard_frozen else 1) + RUNTIME_OVERHEAD_GB * 1e9
    capacity = gpu.vram_gb * 1e9 * req.memory_fraction
    checkpoint_bytes = adapter_weight_bytes + (adapter_opt_bytes if req.checkpoint_optimizer else 0.0)

    return {
        "gpu_name": gpu.name,
        "adapter_params": adapters,
        "adapter_params_millions": adapters / 1e6,
        "trainable_fraction": adapters / params,
        "frozen_gb": frozen_bytes / 1e9,
        "adapter_weights_gb": adapter_weight_bytes / 1e9,
        "adapter_optimizer_gb": (adapter_grad_bytes + adapter_opt_bytes) / 1e9,
        "runtime_overhead_gb": RUNTIME_OVERHEAD_GB,
        "total_gb": total_bytes / 1e9,
        "full_finetune_gb": full_ft_bytes / 1e9,
        "memory_savings": 1.0 - (total_bytes / full_ft_bytes) if full_ft_bytes else 0.0,
        "checkpoint_gb": checkpoint_bytes / 1e9,
        "fits_in_vram": total_bytes <= capacity,
        "full_finetune_fits": full_ft_bytes <= capacity,
        "vram_gb": gpu.vram_gb,
        "capacity_gb": capacity / 1e9,
        "base_dtype": req.base_dtype,
        "rank": req.rank,
        "world_size": req.world_size,
        "shard_frozen": req.shard_frozen,
        "qlora": req.base_dtype == "nf4",
    }
