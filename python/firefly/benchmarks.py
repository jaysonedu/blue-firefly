"""Measured Firefly benchmarks for collectives, kernels, distributed training, and the API."""

from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any

from .engine import run_collective, run_kernels
from .schemas import CollectiveRunRequest, KernelSuiteRequest
from .server import create_app


def _median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def _cpu_name() -> str:
    if platform.system() == "Windows":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return str(name).strip()
        except OSError:
            pass
    return platform.processor()


def _ram_gb() -> float | None:
    if platform.system() == "Windows":
        try:
            import ctypes

            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatusEx()
            status.dwLength = ctypes.sizeof(MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return round(status.ullTotalPhys / (1024**3), 1)
        except (AttributeError, OSError, ValueError):
            return None
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return round((pages * page_size) / (1024**3), 1)
    except (AttributeError, OSError, ValueError):
        return None


def _host_info() -> dict[str, Any]:
    cuda = False
    try:
        import torch

        cuda = bool(torch.cuda.is_available())
    except Exception:
        cuda = False
    info: dict[str, Any] = {
        "hostname": platform.node(),
        "system": platform.system(),
        "release": platform.release(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpu_name": _cpu_name(),
        "cuda": cuda,
    }
    ram_gb = _ram_gb()
    if ram_gb is not None:
        info["ram_gb"] = ram_gb
    return info


def _time_collective(op: str, algorithm: str, world_size: int, elements: int, repeats: int) -> dict[str, Any]:
    walls: list[float] = []
    last: dict[str, Any] = {}
    for _ in range(repeats):
        last = run_collective(
            CollectiveRunRequest(
                world_size=world_size,
                num_elements=elements,
                op=op,  # type: ignore[arg-type]
                algorithm=algorithm,  # type: ignore[arg-type]
                gpu_sku="SimulatedCPU",
            )
        )
        walls.append(float(last["wall_time_us"]))
    return {
        "op": op,
        "algorithm": algorithm,
        "world_size": world_size,
        "elements": elements,
        "tensor_bytes": last["tensor_bytes"],
        "repeats": repeats,
        "wall_time_us_median": _median(walls),
        "wall_time_us_min": min(walls),
        "simulated_time_us": last["simulated_time_us"],
        "algbw_gbps": last["algbw_gbps"],
        "busbw_gbps": last["busbw_gbps"],
        "passed_verification": last["passed_verification"],
        "max_abs_error": last["max_abs_error"],
    }


def _time_kernels(gemm_dim: int, iterations: int) -> dict[str, Any]:
    suite = run_kernels(
        KernelSuiteRequest(gemm_dim=gemm_dim, rows=gemm_dim, cols=gemm_dim, iterations=iterations, prefer_cuda=False)
    )
    kernels = []
    for row in suite["results"]:
        kernels.append(
            {
                "id": row["id"],
                "gflops": row.get("gflops"),
                "bandwidth_gbps": row.get("bandwidth_gbps"),
                "time_ms": row.get("time_ms"),
                "verified": row.get("verified"),
            }
        )
    return {"device": suite["device"], "device_name": suite["device_name"], "kernels": kernels}


def _time_distributed(strategy: str, steps: int) -> dict[str, Any]:
    # Isolate each Gloo/FSDP spawn in a fresh interpreter so process-group teardown
    # from one strategy cannot abort the next run.
    script = f"""
import json
from firefly.dist_runner import DistRunConfig, run_distributed_ddp
summary = run_distributed_ddp(DistRunConfig(
    world_size=2, backend="gloo", model_dim=128, layers=2, num_heads=4,
    seq_len=32, batch_size=8, steps={steps}, strategy={strategy!r},
))
keep = ("strategy", "backend", "world_size", "param_count", "shard_param_count",
        "avg_step_time_us", "avg_tokens_per_second", "total_comm_bytes")
print(json.dumps({{k: summary.get(k, summary["param_count"] if k == "shard_param_count" else None) for k in keep}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{strategy} benchmark failed: {proc.stderr.strip() or proc.stdout.strip()}")
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    return {
        "strategy": strategy,
        "backend": summary["backend"],
        "world_size": summary["world_size"],
        "param_count": summary["param_count"],
        "shard_param_count": summary.get("shard_param_count", summary["param_count"]),
        "steps": steps,
        "avg_step_time_us": summary["avg_step_time_us"],
        "avg_tokens_per_second": summary["avg_tokens_per_second"],
        "total_comm_bytes": summary["total_comm_bytes"],
    }


def _time_api(repeats: int) -> dict[str, Any]:
    from fastapi.testclient import TestClient

    client = TestClient(create_app())
    endpoints = [
        ("GET", "/api/health", None),
        ("GET", "/api/ready", None),
        ("POST", "/api/collectives/run", {"world_size": 4, "num_elements": 4096, "algorithm": "RingAllReduce"}),
        ("POST", "/api/inference/estimate", {"tp_size": 4, "batch_size": 8}),
    ]
    rows = []
    for method, path, payload in endpoints:
        samples: list[float] = []
        status = 0
        for _ in range(repeats):
            t0 = time.perf_counter()
            resp = client.get(path) if method == "GET" else client.post(path, json=payload)
            samples.append((time.perf_counter() - t0) * 1e3)
            status = resp.status_code
        samples.sort()
        p95 = samples[min(len(samples) - 1, int(round(0.95 * (len(samples) - 1))))]
        rows.append(
            {
                "method": method,
                "path": path,
                "status": status,
                "repeats": repeats,
                "p50_ms": _median(samples),
                "p95_ms": p95,
                "min_ms": samples[0],
            }
        )
    return {"transport": "in-process TestClient", "endpoints": rows}


def run_benchmarks(
    *,
    quick: bool = False,
    collective_repeats: int | None = None,
    api_repeats: int | None = None,
) -> dict[str, Any]:
    repeats = collective_repeats if collective_repeats is not None else (1 if quick else 5)
    api_n = api_repeats if api_repeats is not None else (3 if quick else 21)
    elements = 65536 if quick else 1_048_576
    gemm_dim = 128 if quick else 512
    kernel_iters = 2 if quick else 8
    dist_steps = 2 if quick else 8

    collectives = [
        _time_collective("AllReduce", "RingAllReduce", 8, elements, repeats),
        _time_collective("AllReduce", "RecursiveHalvingDoubling", 8, elements, repeats),
        _time_collective("AllReduce", "HierarchicalAllReduce", 8, elements, repeats),
        _time_collective("AllGather", "RingAllReduce", 8, elements, repeats),
        _time_collective("ReduceScatter", "RingAllReduce", 8, elements, repeats),
        _time_collective("AllToAll", "RingAllReduce", 8, elements, repeats),
    ]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "quick": quick,
        "host": _host_info(),
        "collectives": collectives,
        "kernels": _time_kernels(gemm_dim, kernel_iters),
        "distributed": [
            _time_distributed("ddp", dist_steps),
            _time_distributed("zero2", dist_steps),
            _time_distributed("fsdp", dist_steps),
        ],
        "api": _time_api(api_n),
    }
