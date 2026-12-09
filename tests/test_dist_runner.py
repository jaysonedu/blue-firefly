from __future__ import annotations

import json
from pathlib import Path

from firefly.dist_runner import DistRunConfig, run_distributed_ddp


def test_real_gloo_ddp_two_ranks(tmp_path: Path) -> None:
    trace_path = tmp_path / "ddp_trace.json"
    cfg = DistRunConfig(
        world_size=2,
        backend="gloo",
        model_dim=64,
        layers=2,
        num_heads=4,
        seq_len=16,
        batch_size=4,
        steps=2,
    )
    summary = run_distributed_ddp(cfg, trace_out=trace_path)
    assert summary["world_size"] == 2
    assert summary["backend"] == "gloo"
    assert len(summary["step_metrics"]) == 2
    assert summary["avg_step_time_us"] > 0.0
    assert summary["total_comm_bytes"] > 0

    categories = {ev["category"] for ev in summary["trace_events"]}
    assert {"forward", "backward", "allreduce", "optimizer"}.issubset(categories)

    assert trace_path.exists()
    chrome = json.loads(trace_path.read_text(encoding="utf-8"))
    assert len(chrome["traceEvents"]) == len(summary["trace_events"])
