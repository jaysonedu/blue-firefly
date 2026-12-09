"""Tests for C++20 pybind11 bindings (`_firefly_core`) and `FireflyEngine`."""

from __future__ import annotations

import json

import pytest

from firefly.engine import (
    events_to_chrome_trace_json,
    run_bandwidth_sweep,
    run_collective,
    run_cuda_benchmarks,
    simulate_training,
)
from firefly.schemas import (
    BandwidthSweepRequest,
    CollectiveRunRequest,
    CudaBenchRequest,
    TrainingSimRequest,
)


def test_ring_allreduce_bindings_and_accuracy() -> None:
    res = run_collective(
        CollectiveRunRequest(
            world_size=8,
            gpus_per_node=8,
            gpu_sku="H100_SXM5_80GB",
            intra_node_link="NVLink4",
            inter_node_link="InfiniBandNDR",
            num_elements=65539,
            algorithm="RingAllReduce",
        )
    )
    assert res["passed_verification"] is True
    assert res["max_abs_error"] < 1e-3
    assert res["world_size"] == 8
    assert len(res["packets"]) == 2 * 7 * 8
    # 65539 floats (~262 KB) is latency-bound on 8x H100 (~27.9 GB/s busbw);
    # 4M floats (16 MB) enters the bandwidth-bound NVLink4 regime (>300 GB/s).
    assert res["busbw_gbps"] > 20.0
    assert res["topology"]["world_size"] == 8

    large_res = run_collective(
        CollectiveRunRequest(
            world_size=8,
            gpus_per_node=8,
            gpu_sku="H100_SXM5_80GB",
            intra_node_link="NVLink4",
            inter_node_link="InfiniBandNDR",
            num_elements=4_194_304,
            algorithm="RingAllReduce",
        )
    )
    assert large_res["passed_verification"] is True
    assert large_res["busbw_gbps"] > 300.0


def test_tree_halving_doubling_bindings() -> None:
    res = run_collective(
        CollectiveRunRequest(
            world_size=8,
            gpus_per_node=4,
            gpu_sku="A100_SXM4_80GB",
            intra_node_link="NVLink3",
            inter_node_link="InfiniBandNDR",
            num_elements=32768,
            algorithm="RecursiveHalvingDoubling",
        )
    )
    assert res["passed_verification"] is True
    assert res["max_abs_error"] < 1e-3
    assert len(res["packets"]) == 6 * 8


def test_bandwidth_sweep_crossover() -> None:
    sweep = run_bandwidth_sweep(
        BandwidthSweepRequest(
            world_size=8,
            gpus_per_node=8,
            gpu_sku="H100_SXM5_80GB",
            intra_node_link="NVLink4",
            inter_node_link="InfiniBandNDR",
        )
    )
    pts = sweep["points"]
    assert len(pts) >= 8
    # Small message: Tree O(log P) beats Ring O(P)
    assert pts[0]["tree_time_us"] < pts[0]["ring_time_us"]
    # Large message: busbw climbs substantially
    assert pts[-1]["ring_busbw_gbps"] > pts[0]["ring_busbw_gbps"]


def test_training_simulation_and_zero_comparison() -> None:
    sim = simulate_training(
        TrainingSimRequest(
            gpus_per_node=8,
            gpu_sku="A100_SXM4_80GB",
            model_params_billions=7.0,
            dp_size=4,
            tp_size=1,
            pp_size=2,
            num_micro_batches=8,
            strategy="ZeRO3_FSDP",
        )
    )
    comps = {c["strategy"]: c for c in sim["strategy_comparisons"]}
    assert comps["DDP"]["total_gb"] > comps["ZeRO-1"]["total_gb"]
    assert comps["ZeRO-1"]["total_gb"] > comps["ZeRO-2"]["total_gb"]
    assert comps["ZeRO-2"]["total_gb"] > comps["ZeRO-3 / FSDP"]["total_gb"]
    assert sim["pipeline_bubble_fraction"] == pytest.approx(1.0 / 9.0, rel=1e-5)
    assert 0.0 < sim["mfu_percent"] <= 100.0
    assert len(sim["trace_events"]) > 0

    chrome_json = json.loads(events_to_chrome_trace_json(sim["trace_events"]))
    assert "traceEvents" in chrome_json
    assert len(chrome_json["traceEvents"]) == len(sim["trace_events"])


def test_cuda_status_and_fallback() -> None:
    bench = run_cuda_benchmarks(
        CudaBenchRequest(num_elements=1024, matrix_dim=64)
    )
    assert "cuda_compiled" in bench
    assert "ring_reduce" in bench
    assert "roofline_gemm" in bench
