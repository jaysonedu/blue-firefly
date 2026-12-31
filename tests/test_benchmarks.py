from __future__ import annotations

from firefly.benchmarks import run_benchmarks


def test_quick_benchmarks_record_verified_measurements() -> None:
    report = run_benchmarks(quick=True, collective_repeats=1, api_repeats=2)
    assert report["host"]["cpu_count"]
    assert len(report["collectives"]) == 6
    assert all(row["passed_verification"] for row in report["collectives"])
    assert all(row["wall_time_us_median"] > 0.0 for row in report["collectives"])
    assert report["kernels"]["device"] == "cpu"
    assert any(k["id"] == "gemm_blocked" and k["verified"] for k in report["kernels"]["kernels"])
    strategies = {row["strategy"] for row in report["distributed"]}
    assert strategies == {"ddp", "zero2", "fsdp"}
    assert all(row["avg_step_time_us"] > 0.0 for row in report["distributed"])
    assert all(row["status"] == 200 for row in report["api"]["endpoints"])
