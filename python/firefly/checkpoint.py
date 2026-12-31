"""Checkpoint size, write time, and training-step overhead estimator."""

from __future__ import annotations

from typing import Any

from .schemas import CheckpointRequest

# Bytes per parameter for a mixed-precision AdamW checkpoint.
WEIGHT_BYTES = {"bf16": 2.0, "fp32": 4.0}
OPTIMIZER_BYTES = 12.0  # FP32 master weights + momentum + variance


def estimate_checkpoint(req: CheckpointRequest) -> dict[str, Any]:
    params = req.model_params_billions * 1e9
    weight_bytes = params * WEIGHT_BYTES[req.weight_dtype]
    optimizer_bytes = params * OPTIMIZER_BYTES if req.include_optimizer else 0.0
    total_bytes = weight_bytes + optimizer_bytes
    shard_bytes = total_bytes / req.world_size if req.sharded else total_bytes
    write_bw = req.storage_gbps * 1e9
    # Sharded checkpoints write in parallel; the step waits on the slowest rank.
    save_s = shard_bytes / write_bw
    load_s = save_s
    interval_s = req.step_time_s * req.checkpoint_every_steps
    overhead = save_s / interval_s if interval_s > 0 else 1.0
    async_hidden = req.async_write and save_s < interval_s
    exposed_s = 0.0 if async_hidden else save_s
    return {
        "weight_gb": weight_bytes / 1e9,
        "optimizer_gb": optimizer_bytes / 1e9,
        "checkpoint_gb": total_bytes / 1e9,
        "bytes_per_rank_gb": shard_bytes / 1e9,
        "save_s": save_s,
        "load_s": load_s,
        "exposed_save_s": exposed_s,
        "overhead_fraction": exposed_s / interval_s if interval_s > 0 else 1.0,
        "uninterrupted_overhead_fraction": overhead,
        "async_write": req.async_write,
        "async_hidden": async_hidden,
        "storage_gbps": req.storage_gbps,
        "world_size": req.world_size,
        "sharded": req.sharded,
    }
