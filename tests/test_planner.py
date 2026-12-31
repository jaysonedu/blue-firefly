from __future__ import annotations

from firefly.planner import enumerate_layouts, plan_parallelism
from firefly.schemas import PlanRequest


def test_layouts_use_all_gpus_and_keep_tp_in_node() -> None:
    layouts = enumerate_layouts(64, 8, 80, 64, 16)
    assert (8, 8, 1) in layouts
    assert all(dp * tp * pp == 64 and tp <= 8 for dp, tp, pp in layouts)


def test_plan_is_feasible_and_ranked() -> None:
    plan = plan_parallelism(PlanRequest(num_gpus=32, global_batch_size=256))
    best = plan["best"]
    assert best is not None
    assert best["memory_gb"] <= plan["memory_budget_gb"]
    assert best["dp_size"] * best["micro_batch_size"] * best["num_micro_batches"] == 256
    speeds = [c["tokens_per_second"] for c in plan["candidates"]]
    assert speeds == sorted(speeds, reverse=True)
    assert plan["projection"]["cost_usd"] > 0


def test_infeasible_plan_reports_minimum_memory() -> None:
    plan = plan_parallelism(PlanRequest(num_gpus=2, gpu_sku="RTX_4090_24GB"))
    assert plan["best"] is None
    assert plan["min_memory_gb"] > plan["memory_budget_gb"]
