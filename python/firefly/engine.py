"""High-level Python orchestration over Firefly's C++20/CUDA core."""

from __future__ import annotations

import json
from typing import Any

import torch

from . import (
    ClusterTopology,
    CollectiveAlgo,
    CollectiveEngine,
    CollectiveOp,
    GpuSku,
    InterconnectKind,
    MemoryAndTrainingModel,
    ParallelismConfig,
    ShardingStrategy,
    parse_pipeline_schedule,
    TraceEvent,
    TraceRecorder,
    is_cuda_compiled,
    probe_cuda_devices,
    run_cuda_ring_reduce_benchmark,
    run_cuda_roofline_gemm_benchmark,
)
from ._firefly_core import run_kernel_suite
from .schemas import (
    KernelSuiteRequest,
    BandwidthSweepRequest,
    CollectiveRunRequest,
    CudaBenchRequest,
    TrainingSimRequest,
)

DEFAULT_SWEEP_SIZES: list[int] = [
    1024,
    4096,
    16384,
    65536,
    262144,
    1048576,
    4194304,
    16777216,
    67108864,
    268435456,
]


def _trace_event_to_dict(ev: TraceEvent) -> dict[str, Any]:
    return {
        "rank": ev.rank,
        "stream": ev.stream,
        "name": ev.name,
        "category": ev.category,
        "start_us": ev.start_us,
        "duration_us": ev.duration_us,
        "bytes": ev.bytes,
        "src_rank": ev.src_rank,
        "dst_rank": ev.dst_rank,
        "chunk_id": ev.chunk_id,
        "step_idx": ev.step_idx,
    }


def _memory_to_dict(mb: Any) -> dict[str, Any]:
    return {
        "strategy": mb.strategy,
        "weights_gb": mb.weights_gb,
        "gradients_gb": mb.gradients_gb,
        "optimizer_states_gb": mb.optimizer_states_gb,
        "activations_gb": mb.activations_gb,
        "comm_buffers_gb": mb.comm_buffers_gb,
        "total_gb": mb.total_gb,
        "vram_capacity_gb": mb.vram_capacity_gb,
        "fits_in_vram": mb.fits_in_vram,
        "headroom_gb": mb.headroom_gb,
        "comm_volume_gb_per_step": mb.comm_volume_gb_per_step,
    }


def build_topology(
    world_size: int,
    gpus_per_node: int,
    gpu_sku: str,
    intra_node_link: str,
    inter_node_link: str,
) -> ClusterTopology:
    return ClusterTopology.build(
        world_size,
        gpus_per_node,
        ClusterTopology.parse_gpu_sku(gpu_sku),
        ClusterTopology.parse_interconnect(intra_node_link),
        ClusterTopology.parse_interconnect(inter_node_link),
    )


def topology_to_dict(topo: ClusterTopology) -> dict[str, Any]:
    return {
        "world_size": topo.world_size,
        "gpus_per_node": topo.gpus_per_node,
        "gpu": {
            "sku": topo.gpu.sku.name,
            "name": topo.gpu.name,
            "vram_gb": topo.gpu.vram_gb,
            "fp16_tflops": topo.gpu.fp16_tflops,
            "fp32_tflops": topo.gpu.fp32_tflops,
            "hbm_bandwidth_gbps": topo.gpu.hbm_bandwidth_gbps,
        },
        "intra_node_link": topo.intra_node_link.name,
        "inter_node_link": topo.inter_node_link.name,
        "links": [
            {
                "src_rank": link.src_rank,
                "dst_rank": link.dst_rank,
                "kind": link.kind.name,
                "bandwidth_gbps": link.bandwidth_gbps,
                "latency_us": link.latency_us,
            }
            for link in topo.links
        ],
    }


def get_capabilities() -> dict[str, Any]:
    gpu_catalog = []
    for sku in [
        GpuSku.B200_180GB,
        GpuSku.H200_SXM_141GB,
        GpuSku.H100_SXM5_80GB,
        GpuSku.A100_SXM4_80GB,
        GpuSku.L40S_48GB,
        GpuSku.RTX_4090_24GB,
        GpuSku.SimulatedCPU,
    ]:
        t = ClusterTopology.build(1, 1, sku, InterconnectKind.NVLink4, InterconnectKind.InfiniBandNDR)
        gpu_catalog.append(
            {
                "id": sku.name,
                "name": t.gpu.name,
                "vram_gb": t.gpu.vram_gb,
                "fp16_tflops": t.gpu.fp16_tflops,
                "fp32_tflops": t.gpu.fp32_tflops,
                "hbm_bandwidth_gbps": t.gpu.hbm_bandwidth_gbps,
            }
        )

    interconnect_catalog = []
    for kind in [
        InterconnectKind.NVLink5,
        InterconnectKind.NVLink4,
        InterconnectKind.NVLink3,
        InterconnectKind.PCIeGen5,
        InterconnectKind.PCIeGen4,
        InterconnectKind.InfiniBandXDR,
        InterconnectKind.InfiniBandNDR,
        InterconnectKind.RoCEv2,
        InterconnectKind.SharedMemory,
    ]:
        t = ClusterTopology.build(2, 1, GpuSku.H100_SXM5_80GB, kind, kind)
        link = t.link_between(0, 1)
        interconnect_catalog.append(
            {
                "id": kind.name,
                "label": ClusterTopology.interconnect_name(kind),
                "bandwidth_gbps": link.bandwidth_gbps,
                "latency_us": link.latency_us,
            }
        )

    cuda_devices = [
        {
            "device_id": d.device_id,
            "name": d.name,
            "total_vram_gb": d.total_vram_gb,
            "sm_count": d.sm_count,
            "compute_capability": f"{d.compute_capability_major}.{d.compute_capability_minor}",
            "memory_clock_mhz": d.memory_clock_mhz,
            "memory_bus_width_bits": d.memory_bus_width_bits,
        }
        for d in probe_cuda_devices()
    ]

    torch_cuda = torch.cuda.is_available()
    nccl_available = bool(
        torch_cuda and hasattr(torch.distributed, "is_nccl_available") and torch.distributed.is_nccl_available()
    )

    return {
        "version": "0.1.0",
        "cpp_core_loaded": True,
        "cuda_compiled": is_cuda_compiled(),
        "cuda_devices": cuda_devices,
        "torch_version": torch.__version__,
        "torch_cuda_available": torch_cuda,
        "nccl_available": nccl_available,
        "gloo_available": bool(
            hasattr(torch.distributed, "is_gloo_available") and torch.distributed.is_gloo_available()
        ),
        "gpu_catalog": gpu_catalog,
        "interconnect_catalog": interconnect_catalog,
    }


def run_collective(req: CollectiveRunRequest) -> dict[str, Any]:
    topo = build_topology(
        req.world_size,
        req.gpus_per_node,
        req.gpu_sku,
        req.intra_node_link,
        req.inter_node_link,
    )
    op = CollectiveEngine.parse_op(req.op)
    if op == CollectiveOp.AllReduce:
        algo = CollectiveEngine.parse_algo(req.algorithm)
        res = CollectiveEngine.run_allreduce(req.world_size, req.num_elements, algo, topo)
    else:
        res = CollectiveEngine.run_collective_op(op, req.world_size, req.num_elements, topo)
    return {
        "op": res.op,
        "algorithm": res.algorithm,
        "world_size": res.world_size,
        "tensor_elements": res.tensor_elements,
        "tensor_bytes": res.tensor_bytes,
        "wall_time_us": res.wall_time_us,
        "simulated_time_us": res.simulated_time_us,
        "algbw_gbps": res.algbw_gbps,
        "busbw_gbps": res.busbw_gbps,
        "max_abs_error": res.max_abs_error,
        "passed_verification": res.passed_verification,
        "topology": topology_to_dict(topo),
        "packets": [
            {
                "round": p.round,
                "phase": p.phase,
                "src_rank": p.src_rank,
                "dst_rank": p.dst_rank,
                "chunk_id": p.chunk_id,
                "bytes": p.bytes,
                "start_us": p.start_us,
                "duration_us": p.duration_us,
                "link_kind": p.link_kind,
                "link_bandwidth_gbps": p.link_bandwidth_gbps,
            }
            for p in res.packets
        ],
        "trace_events": [_trace_event_to_dict(ev) for ev in res.trace_events],
    }


def run_bandwidth_sweep(req: BandwidthSweepRequest) -> dict[str, Any]:
    topo = build_topology(
        req.world_size,
        req.gpus_per_node,
        req.gpu_sku,
        req.intra_node_link,
        req.inter_node_link,
    )
    sizes = req.message_sizes_bytes or DEFAULT_SWEEP_SIZES
    points = CollectiveEngine.sweep_bandwidth(topo, sizes)

    crossover_bytes: int | None = None
    for pt in points:
        if pt.tree_time_us > 0 and pt.ring_time_us < pt.tree_time_us:
            crossover_bytes = pt.bytes
            break

    return {
        "world_size": req.world_size,
        "gpu_sku": req.gpu_sku,
        "intra_node_link": req.intra_node_link,
        "inter_node_link": req.inter_node_link,
        "crossover_bytes": crossover_bytes,
        "points": [
            {
                "bytes": pt.bytes,
                "ring_time_us": pt.ring_time_us,
                "ring_algbw_gbps": pt.ring_algbw_gbps,
                "ring_busbw_gbps": pt.ring_busbw_gbps,
                "tree_time_us": pt.tree_time_us,
                "tree_algbw_gbps": pt.tree_algbw_gbps,
                "tree_busbw_gbps": pt.tree_busbw_gbps,
                "hier_time_us": pt.hier_time_us,
                "hier_algbw_gbps": pt.hier_algbw_gbps,
                "hier_busbw_gbps": pt.hier_busbw_gbps,
                "best_algorithm": pt.best_algorithm,
            }
            for pt in points
        ],
    }


def simulate_training(req: TrainingSimRequest) -> dict[str, Any]:
    world_size = req.dp_size * req.tp_size * req.pp_size
    topo = build_topology(
        world_size,
        req.gpus_per_node,
        req.gpu_sku,
        req.intra_node_link,
        req.inter_node_link,
    )
    cfg = ParallelismConfig()
    cfg.model_params_billions = req.model_params_billions
    cfg.num_layers = req.num_layers
    cfg.hidden_dim = req.hidden_dim
    cfg.num_heads = req.num_heads
    cfg.seq_len = req.seq_len
    cfg.micro_batch_size = req.micro_batch_size
    cfg.num_micro_batches = req.num_micro_batches
    cfg.dp_size = req.dp_size
    cfg.tp_size = req.tp_size
    cfg.pp_size = req.pp_size
    cfg.strategy = MemoryAndTrainingModel.parse_strategy(req.strategy)
    cfg.collective_algo = CollectiveEngine.parse_algo(req.collective_algo)
    cfg.activation_checkpointing = req.activation_checkpointing
    cfg.mixed_precision_bf16 = req.mixed_precision_bf16
    cfg.overlap_comm_backward = req.overlap_comm_backward
    cfg.pipeline_schedule = parse_pipeline_schedule(req.pipeline_schedule)
    cfg.virtual_pipeline_stages = req.virtual_pipeline_stages

    sim = MemoryAndTrainingModel.simulate_training_step(cfg, topo)
    return {
        "world_size": world_size,
        "topology": topology_to_dict(topo),
        "memory": _memory_to_dict(sim.memory),
        "strategy_comparisons": [_memory_to_dict(m) for m in sim.strategy_comparisons],
        "roofline": {
            "label": sim.roofline.label,
            "arithmetic_intensity_flop_per_byte": sim.roofline.arithmetic_intensity_flop_per_byte,
            "achieved_tflops": sim.roofline.achieved_tflops,
            "peak_tflops": sim.roofline.peak_tflops,
            "ridge_point_flop_per_byte": sim.roofline.ridge_point_flop_per_byte,
            "regime": sim.roofline.regime,
        },
        "forward_time_us": sim.forward_time_us,
        "backward_time_us": sim.backward_time_us,
        "comm_time_us": sim.comm_time_us,
        "exposed_comm_time_us": sim.exposed_comm_time_us,
        "optimizer_time_us": sim.optimizer_time_us,
        "bubble_time_us": sim.bubble_time_us,
        "total_step_time_us": sim.total_step_time_us,
        "pipeline_bubble_fraction": sim.pipeline_bubble_fraction,
        "pipeline_schedule": sim.pipeline_schedule,
        "mfu_percent": sim.mfu_percent,
        "tokens_per_second": sim.tokens_per_second,
        "trace_events": [_trace_event_to_dict(ev) for ev in sim.trace_events],
    }


def run_cuda_benchmarks(req: CudaBenchRequest) -> dict[str, Any]:
    ring = run_cuda_ring_reduce_benchmark(req.num_elements, req.num_virtual_ranks)
    gemm = run_cuda_roofline_gemm_benchmark(req.matrix_dim)
    return {
        "cuda_compiled": is_cuda_compiled(),
        "devices": [
            {
                "device_id": d.device_id,
                "name": d.name,
                "total_vram_gb": d.total_vram_gb,
                "sm_count": d.sm_count,
                "compute_capability": f"{d.compute_capability_major}.{d.compute_capability_minor}",
            }
            for d in probe_cuda_devices()
        ],
        "ring_reduce": {
            "cuda_available": ring.cuda_available,
            "backend": ring.backend,
            "elements": ring.elements,
            "kernel_time_ms": ring.kernel_time_ms,
            "achieved_bandwidth_gbps": ring.achieved_bandwidth_gbps,
            "message": ring.message,
        },
        "roofline_gemm": {
            "cuda_available": gemm.cuda_available,
            "backend": gemm.backend,
            "elements": gemm.elements,
            "kernel_time_ms": gemm.kernel_time_ms,
            "achieved_tflops": gemm.achieved_tflops,
            "message": gemm.message,
        },
    }


_KERNEL_FIELDS = (
    "id", "name", "technique", "device", "shape", "time_ms", "gflops",
    "bandwidth_gbps", "arithmetic_intensity", "max_abs_error", "verified",
)


def run_kernels(req: KernelSuiteRequest) -> dict[str, Any]:
    suite = run_kernel_suite(**req.model_dump())
    return {
        "device": suite.device,
        "device_name": suite.device_name,
        "results": [{f: getattr(r, f) for f in _KERNEL_FIELDS} for r in suite.results],
    }


def events_to_chrome_trace_json(events: list[dict[str, Any]]) -> str:
    recorder = TraceRecorder()
    for raw in events:
        ev = TraceEvent()
        ev.rank = int(raw.get("rank", 0))
        ev.stream = str(raw.get("stream", "compute"))
        ev.name = str(raw.get("name", "op"))
        ev.category = str(raw.get("category", "trace"))
        ev.start_us = float(raw.get("start_us", 0.0))
        ev.duration_us = float(raw.get("duration_us", 0.0))
        ev.bytes = int(raw.get("bytes", 0))
        ev.src_rank = int(raw.get("src_rank", -1))
        ev.dst_rank = int(raw.get("dst_rank", -1))
        ev.chunk_id = int(raw.get("chunk_id", -1))
        ev.step_idx = int(raw.get("step_idx", 0))
        recorder.record(ev)
    return recorder.to_chrome_trace_json()


def parse_chrome_trace_json(raw_json: str) -> dict[str, Any]:
    data = json.loads(raw_json)
    if isinstance(data, list):
        raw_events = data
    elif isinstance(data, dict):
        raw_events = data.get("traceEvents", [])
    else:
        raise ValueError("Chrome trace JSON must be an object or an event list")

    normalized: list[dict[str, Any]] = []
    min_ts: float | None = None
    for item in raw_events:
        if not isinstance(item, dict) or item.get("ph", "X") != "X":
            continue
        ts = float(item.get("ts", 0.0))
        min_ts = ts if min_ts is None else min(min_ts, ts)

    offset = min_ts or 0.0
    ranks: set[int] = set()
    total_comm_us = 0.0
    total_compute_us = 0.0
    max_end_us = 0.0

    for item in raw_events:
        if not isinstance(item, dict) or item.get("ph", "X") != "X":
            continue
        args = item.get("args", {}) if isinstance(item.get("args"), dict) else {}
        rank = int(item.get("pid", 0)) if str(item.get("pid", 0)).lstrip("-").isdigit() else 0
        stream = str(item.get("tid", "compute"))
        cat = str(item.get("cat", "trace"))
        start_us = max(0.0, float(item.get("ts", 0.0)) - offset)
        dur_us = max(0.0, float(item.get("dur", 0.0)))
        ranks.add(rank)
        max_end_us = max(max_end_us, start_us + dur_us)

        if "comm" in stream.lower() or "reduce" in cat.lower() or "gather" in cat.lower():
            total_comm_us += dur_us
        else:
            total_compute_us += dur_us

        normalized.append(
            {
                "rank": rank,
                "stream": stream,
                "name": str(item.get("name", "event")),
                "category": cat,
                "start_us": start_us,
                "duration_us": dur_us,
                "bytes": int(args.get("bytes", 0)),
                "src_rank": int(args.get("src_rank", -1)),
                "dst_rank": int(args.get("dst_rank", -1)),
                "chunk_id": int(args.get("chunk_id", -1)),
                "step_idx": int(args.get("step", args.get("step_idx", 0))),
            }
        )

    return {
        "event_count": len(normalized),
        "world_size": max(len(ranks), 1),
        "total_duration_us": max_end_us,
        "total_compute_us": total_compute_us,
        "total_comm_us": total_comm_us,
        "trace_events": normalized,
    }
