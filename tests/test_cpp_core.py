from __future__ import annotations

import json

import firefly
from firefly.engine import events_to_chrome_trace_json, parse_chrome_trace_json


def test_topology_and_collectives() -> None:
    topo = firefly.ClusterTopology.build(
        8,
        4,
        firefly.GpuSku.H100_SXM5_80GB,
        firefly.InterconnectKind.NVLink4,
        firefly.InterconnectKind.InfiniBandNDR,
    )
    assert topo.world_size == 8
    assert topo.gpus_per_node == 4
    assert topo.gpu.vram_gb == 80.0

    ring = firefly.CollectiveEngine.run_allreduce(
        8, 8192, firefly.CollectiveAlgo.RingAllReduce, topo
    )
    assert ring.passed_verification
    assert ring.max_abs_error < 1e-3
    assert ring.busbw_gbps > 0
    assert len(ring.packets) == 2 * 7 * 8

    tree = firefly.CollectiveEngine.run_allreduce(
        8, 8192, firefly.CollectiveAlgo.RecursiveHalvingDoubling, topo
    )
    assert tree.passed_verification
    assert len(tree.packets) == 2 * 3 * 8


def test_memory_and_chrome_trace_roundtrip() -> None:
    topo = firefly.ClusterTopology.build(
        8,
        8,
        firefly.GpuSku.A100_SXM4_80GB,
        firefly.InterconnectKind.NVLink3,
        firefly.InterconnectKind.InfiniBandNDR,
    )
    cfg = firefly.ParallelismConfig()
    cfg.model_params_billions = 7.0
    cfg.dp_size = 4
    cfg.tp_size = 1
    cfg.pp_size = 2
    cfg.strategy = firefly.ShardingStrategy.ZeRO3_FSDP

    sim = firefly.MemoryAndTrainingModel.simulate_training_step(cfg, topo)
    assert sim.memory.fits_in_vram
    assert len(sim.strategy_comparisons) == 4
    assert sim.mfu_percent > 0.0

    raw_events = [
        {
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
        for ev in sim.trace_events[:10]
    ]
    chrome_json = events_to_chrome_trace_json(raw_events)
    parsed = json.loads(chrome_json)
    assert len(parsed["traceEvents"]) == 10

    reimported = parse_chrome_trace_json(chrome_json)
    assert reimported["event_count"] == 10
    assert reimported["total_duration_us"] > 0.0


def test_parse_chrome_trace_event_list() -> None:
    parsed = parse_chrome_trace_json(
        json.dumps(
            [
                {
                    "name": "AllReduce",
                    "cat": "communication",
                    "ph": "X",
                    "pid": 2,
                    "tid": "comm",
                    "ts": 100.0,
                    "dur": 25.0,
                    "args": {"bytes": 128},
                }
            ]
        )
    )

    assert parsed["event_count"] == 1
    assert parsed["trace_events"][0]["rank"] == 2
    assert parsed["trace_events"][0]["bytes"] == 128
    assert parsed["total_comm_us"] == 25.0
