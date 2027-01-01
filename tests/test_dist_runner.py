from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from firefly.dist_runner import DistRunConfig, run_distributed_ddp


def _run_strategy_isolated(strategy: str) -> dict:
    """Run one Gloo strategy in a fresh interpreter.

    FSDP teardown can abort the next spawn when both strategies share a process.
    """
    python_dir = Path(__file__).resolve().parents[1] / "python"
    script = f"""
import json
import sys
sys.path.insert(0, {str(python_dir)!r})
from firefly.dist_runner import DistRunConfig, run_distributed_ddp
summary = run_distributed_ddp(DistRunConfig(
    world_size=2, backend="gloo", model_dim=64, layers=2, num_heads=4,
    seq_len=16, batch_size=4, steps=2, strategy={strategy!r},
))
print(json.dumps({{
    "strategy": summary["strategy"],
    "comm_fused": summary["comm_fused"],
    "shard_param_count": summary.get("shard_param_count"),
    "param_count": summary["param_count"],
    "avg_step_time_us": summary["avg_step_time_us"],
    "total_comm_bytes": summary["total_comm_bytes"],
    "categories": sorted({{event["category"] for event in summary["trace_events"]}}),
}}))
"""
    proc = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    return json.loads(proc.stdout.strip().splitlines()[-1])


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


def test_gradient_accumulation_and_bf16_compression(tmp_path: Path) -> None:
    def run(comm_dtype: str) -> dict:
        cfg = DistRunConfig(
            world_size=2, backend="gloo", model_dim=64, layers=2, num_heads=4,
            seq_len=16, batch_size=4, steps=2, grad_accum_steps=2, comm_dtype=comm_dtype,
        )
        return run_distributed_ddp(cfg)

    fp32, bf16 = run("fp32"), run("bf16")
    assert bf16["total_comm_bytes"] * 2 == fp32["total_comm_bytes"]
    assert bf16["grad_accum_steps"] == 2
    # Two micro-batches per step double the tokens processed.
    assert bf16["step_metrics"][0]["tokens_per_second"] > 0
    forwards = [e for e in bf16["trace_events"] if e["category"] == "forward" and e["rank"] == 0]
    assert len(forwards) == 4


def test_real_gloo_fsdp_two_ranks() -> None:
    summary = _run_strategy_isolated("fsdp")
    assert summary["strategy"] == "fsdp"
    assert summary["comm_fused"] is True
    assert summary["shard_param_count"] < summary["param_count"]
    assert summary["avg_step_time_us"] > 0.0
    assert summary["total_comm_bytes"] > 0
    assert {"forward", "backward", "allgather", "reducescatter", "optimizer"} <= set(summary["categories"])


def test_real_gloo_zero2_two_ranks() -> None:
    summary = _run_strategy_isolated("zero2")
    assert summary["strategy"] == "zero2"
    assert summary["comm_fused"] is True
    assert summary["avg_step_time_us"] > 0.0
    assert summary["total_comm_bytes"] > 0
    assert {"forward", "backward", "allgather", "reducescatter", "optimizer"} <= set(summary["categories"])
