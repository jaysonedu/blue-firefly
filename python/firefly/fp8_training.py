"""FP8 training estimator for Transformer Engine style mixed precision."""

from __future__ import annotations

from typing import Any

from .engine import build_topology
from .inference import FP8_NATIVE
from .schemas import Fp8TrainingRequest

COMPUTE_EFFICIENCY = 0.45
RUNTIME_OVERHEAD_GB = 1.5
# BF16 weights + BF16 grads + FP32 AdamW = 16 bytes. FP8 keeps a BF16 master copy
# for the optimizer in Transformer Engine recipes, so static state stays similar
# unless master weights are omitted.
BF16_STATIC_BYTES = 16.0
FP8_WEIGHT_BYTES = 1.0
BF16_WEIGHT_BYTES = 2.0
GRAD_BYTES = 2.0
OPTIMIZER_BYTES = 12.0
MASTER_BYTES = 2.0


def estimate_fp8_training(req: Fp8TrainingRequest) -> dict[str, Any]:
    params = req.model_params_billions * 1e9 / max(req.world_size, 1)
    activations_gb = (
        req.micro_batch_size * req.seq_len * req.hidden_dim * req.num_layers * 2.0 * 10.0 / 1e9
    )
    bf16_weights = params * BF16_WEIGHT_BYTES
    fp8_weights = params * FP8_WEIGHT_BYTES
    grads = params * GRAD_BYTES
    optimizer = params * OPTIMIZER_BYTES
    master = params * MASTER_BYTES if req.keep_bf16_master else 0.0

    bf16_gb = (bf16_weights + grads + optimizer) / 1e9 + activations_gb + RUNTIME_OVERHEAD_GB
    fp8_static = fp8_weights + grads + optimizer + master
    fp8_gb = fp8_static / 1e9 + activations_gb + RUNTIME_OVERHEAD_GB

    topo = build_topology(max(req.world_size, 2), req.gpus_per_node, req.gpu_sku, req.intra_node_link, req.inter_node_link)
    gpu = topo.gpu
    native = req.gpu_sku in FP8_NATIVE
    peak_bf16 = gpu.fp16_tflops * 1e12 * COMPUTE_EFFICIENCY
    peak_fp8 = peak_bf16 * (2.0 if native else 1.0)
    tokens = req.micro_batch_size * req.seq_len * req.world_size
    flops = 6.0 * req.model_params_billions * 1e9 * tokens
    bf16_step_s = flops / (peak_bf16 * req.world_size)
    fp8_step_s = flops / (peak_fp8 * req.world_size)
    tokens_per_s_bf16 = tokens / bf16_step_s
    tokens_per_s_fp8 = tokens / fp8_step_s

    return {
        "gpu_name": gpu.name,
        "fp8_native": native,
        "world_size": req.world_size,
        "keep_bf16_master": req.keep_bf16_master,
        "bf16_memory_gb": bf16_gb,
        "fp8_memory_gb": fp8_gb,
        "memory_savings": 1.0 - (fp8_gb / bf16_gb) if bf16_gb else 0.0,
        "weight_bytes_saved_gb": (bf16_weights - fp8_weights) / 1e9,
        "bf16_step_ms": bf16_step_s * 1e3,
        "fp8_step_ms": fp8_step_s * 1e3,
        "throughput_speedup": tokens_per_s_fp8 / tokens_per_s_bf16 if tokens_per_s_bf16 else 1.0,
        "bf16_tokens_per_s": tokens_per_s_bf16,
        "fp8_tokens_per_s": tokens_per_s_fp8,
        "fits_in_vram": fp8_gb <= gpu.vram_gb * req.memory_fraction,
        "bf16_fits_in_vram": bf16_gb <= gpu.vram_gb * req.memory_fraction,
        "vram_gb": gpu.vram_gb,
    }
