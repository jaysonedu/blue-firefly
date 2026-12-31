from __future__ import annotations

import pytest

from firefly.engine import run_bandwidth_sweep, run_collective, simulate_training
from firefly.schemas import BandwidthSweepRequest, CollectiveRunRequest, TrainingSimRequest


def test_auto_selects_hierarchical_across_nodes() -> None:
    res = run_collective(
        CollectiveRunRequest(world_size=16, gpus_per_node=8, num_elements=1 << 18, algorithm="Auto")
    )
    assert res["algorithm"] == "HierarchicalAllReduce"
    assert res["passed_verification"]
    names = {ev["name"] for ev in res["trace_events"]}
    assert {"Intra-node ReduceScatter", "Intra-node AllGather"} <= names


def test_sweep_reports_best_algorithm() -> None:
    pts = run_bandwidth_sweep(BandwidthSweepRequest(world_size=32, gpus_per_node=8))["points"]
    last = pts[-1]
    assert last["best_algorithm"] == "HierarchicalAllReduce"
    assert last["hier_time_us"] < last["ring_time_us"] / 4


def test_ragged_topology_rejected() -> None:
    with pytest.raises(ValueError):
        run_collective(
            CollectiveRunRequest(world_size=12, gpus_per_node=8, algorithm="HierarchicalAllReduce")
        )


def test_training_uses_hierarchical_cost() -> None:
    base = dict(dp_size=32, pp_size=1, gpu_sku="B200_180GB", intra_node_link="NVLink5")
    ring = simulate_training(TrainingSimRequest(**base, collective_algo="RingAllReduce"))
    hier = simulate_training(TrainingSimRequest(**base, collective_algo="HierarchicalAllReduce"))
    assert hier["comm_time_us"] < ring["comm_time_us"]
