"""Search over 3D parallelism layouts for a fixed GPU budget."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from . import CollectiveEngine, MemoryAndTrainingModel, ParallelismConfig
from .engine import build_topology
from .schemas import PlanRequest

# Approximate on-demand USD per GPU-hour. Override with PlanRequest.usd_per_gpu_hour.
DEFAULT_GPU_HOURLY_USD = {
    "B200_180GB": 5.50,
    "H200_SXM_141GB": 3.80,
    "H100_SXM5_80GB": 2.90,
    "A100_SXM4_80GB": 1.80,
    "L40S_48GB": 1.00,
    "RTX_4090_24GB": 0.45,
    "SimulatedCPU": 0.10,
}

STRATEGIES = ("DDP", "ZeRO1", "ZeRO2", "ZeRO3_FSDP")


@dataclass(frozen=True)
class ModelPreset:
    id: str
    label: str
    params_b: float
    layers: int
    hidden: int
    heads: int
    kv_heads: int


MODEL_PRESETS: dict[str, ModelPreset] = {
    m.id: m
    for m in (
        ModelPreset("llama3-8b", "Llama 3 8B", 8.0, 32, 4096, 32, 8),
        ModelPreset("qwen2.5-32b", "Qwen2.5 32B", 32.5, 64, 5120, 40, 8),
        ModelPreset("llama3-70b", "Llama 3 70B", 70.6, 80, 8192, 64, 8),
        ModelPreset("gpt3-175b", "GPT-3 175B", 175.0, 96, 12288, 96, 96),
        ModelPreset("llama3-405b", "Llama 3.1 405B", 405.0, 126, 16384, 128, 8),
    )
}


def _divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


def enumerate_layouts(num_gpus: int, gpus_per_node: int, layers: int, heads: int, max_pp: int) -> list[tuple[int, int, int]]:
    """Return (dp, tp, pp) layouts that use every GPU.

    Tensor parallelism stays inside a node, following Megatron-LM practice.
    """
    layouts = []
    for tp in _divisors(num_gpus):
        if tp > gpus_per_node or heads % tp or (tp & (tp - 1)):
            continue
        for pp in _divisors(num_gpus // tp):
            if pp > max_pp or pp > layers:
                continue
            layouts.append((num_gpus // (tp * pp), tp, pp))
    return layouts


def plan_parallelism(req: PlanRequest) -> dict[str, Any]:
    started = time.perf_counter()
    price = req.usd_per_gpu_hour or DEFAULT_GPU_HOURLY_USD[req.gpu_sku]
    topo = build_topology(req.num_gpus, req.gpus_per_node, req.gpu_sku, req.intra_node_link, req.inter_node_link)
    budget_gb = topo.gpu.vram_gb * req.memory_fraction

    layouts = enumerate_layouts(req.num_gpus, req.gpus_per_node, req.num_layers, req.num_heads, req.max_pp)
    cfg = ParallelismConfig()
    cfg.model_params_billions = req.model_params_billions
    cfg.num_layers = req.num_layers
    cfg.hidden_dim = req.hidden_dim
    cfg.num_heads = req.num_heads
    cfg.seq_len = req.seq_len
    cfg.collective_algo = CollectiveEngine.parse_algo("Auto")
    cfg.mixed_precision_bf16 = True
    cfg.overlap_comm_backward = True

    evaluated = 0
    candidates: list[dict[str, Any]] = []
    smallest_gb = float("inf")

    for dp, tp, pp in layouts:
        if req.global_batch_size % dp:
            continue
        per_replica = req.global_batch_size // dp
        cfg.dp_size, cfg.tp_size, cfg.pp_size = dp, tp, pp
        # The cost model has no GEMM-shape term, so use the largest micro-batch that
        # keeps the pipeline fed and cap accumulation to bound search time.
        options = [m for m in (1, 2, 4, 8, 16) if per_replica % m == 0 and per_replica // m <= 128]
        if not options:
            continue
        fed = [m for m in options if per_replica // m >= min(per_replica, 4 * pp)]
        mbs = max(fed) if fed else min(options)
        for mbs in sorted({min(options), mbs}):
            accum = per_replica // mbs
            cfg.micro_batch_size, cfg.num_micro_batches = mbs, accum
            for ckpt in (False, True):
                cfg.activation_checkpointing = ckpt
                for strat in STRATEGIES if dp > 1 else ("DDP",):
                    cfg.strategy = MemoryAndTrainingModel.parse_strategy(strat)
                    evaluated += 1
                    mem = MemoryAndTrainingModel.compute_memory_breakdown(cfg, topo.gpu, cfg.strategy)
                    smallest_gb = min(smallest_gb, mem.total_gb)
                    if mem.total_gb > budget_gb:
                        continue
                    sim = MemoryAndTrainingModel.simulate_training_step(cfg, topo)
                    tps = sim.tokens_per_second
                    candidates.append(
                        {
                            "dp_size": dp,
                            "tp_size": tp,
                            "pp_size": pp,
                            "strategy": strat,
                            "strategy_label": mem.strategy,
                            "micro_batch_size": mbs,
                            "num_micro_batches": accum,
                            "activation_checkpointing": ckpt,
                            "memory_gb": mem.total_gb,
                            "mfu_percent": sim.mfu_percent,
                            "tokens_per_second": tps,
                            "step_time_ms": sim.total_step_time_us / 1e3,
                            "exposed_comm_ms": sim.exposed_comm_time_us / 1e3,
                            "bubble_fraction": sim.pipeline_bubble_fraction,
                            "usd_per_billion_tokens": price * req.num_gpus / (tps * 3600) * 1e9,
                        }
                    )

    candidates.sort(key=lambda c: (-c["tokens_per_second"], c["memory_gb"]))

    # Keep the best configuration per (layout, strategy) so the ranking stays diverse.
    ranked: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for c in candidates:
        key = (c["dp_size"], c["tp_size"], c["pp_size"], c["strategy"])
        if key not in seen:
            seen.add(key)
            ranked.append(c)

    best = ranked[0] if ranked else None
    projection = None
    if best:
        hours = req.train_tokens_billions * 1e9 / best["tokens_per_second"] / 3600
        projection = {
            "train_hours": hours,
            "gpu_hours": hours * req.num_gpus,
            "cost_usd": hours * req.num_gpus * price,
        }

    return {
        "num_gpus": req.num_gpus,
        "gpu_name": topo.gpu.name,
        "memory_budget_gb": budget_gb,
        "usd_per_gpu_hour": price,
        "evaluated": evaluated,
        "feasible": len(candidates),
        "min_memory_gb": smallest_gb if evaluated else None,
        "search_ms": (time.perf_counter() - started) * 1e3,
        "best": best,
        "projection": projection,
        "candidates": ranked[: req.top_k],
    }
