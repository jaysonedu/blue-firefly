# Measured benchmarks

These numbers were recorded on 2026-12-31 with `firefly bench` plus a live uvicorn process. The host is a Windows 11 laptop: 13th Gen Intel Core i7-1365U, 12 logical CPUs, 16 GB RAM, Python 3.12.3, PyTorch 2.15.0 CPU. There is no NVIDIA GPU on this machine, so kernel timings are the host path.

Raw output: [benchmarks/local_cpu.json](../benchmarks/local_cpu.json).

Reproduce:

```powershell
firefly bench --out benchmarks/local_cpu.json
```

## What is measured

| Quantity | Source |
| --- | --- |
| Collective `wall_time_us` | C++20 multithreaded execution on this CPU |
| Collective verification | FP64 reference reduction |
| Kernel GFLOP/s | Host kernel lab, 512³ GEMM, 8 iterations |
| DDP / FSDP step time | Real 2-process Gloo training |
| HTTP latency | Live uvicorn on `127.0.0.1:8080`, 31 requests |

Collective `algbw` and `busbw` in the JSON are topology-model figures for the selected SKU. They are **not** measured NVLink or InfiniBand bandwidth. Resume claims should use wall time, verification error, kernel GFLOP/s, tokens/s, and HTTP latency.

## Collectives

8 ranks, 1,048,576 FP32 elements (4 MiB), median of 5 runs. Every run passed FP64 verification.

| Op | Algorithm | Median wall time | Max abs error |
| --- | --- | ---: | ---: |
| AllReduce | Ring | 13.78 ms | 1.97e-6 |
| AllReduce | Recursive halving-doubling | 16.46 ms | 8.34e-7 |
| AllReduce | Hierarchical | 24.18 ms | 1.97e-6 |
| AllGather | Ring | 5.55 ms | 0 |
| ReduceScatter | Ring | 6.03 ms | 1.97e-6 |
| AllToAll | Pairwise | 13.51 ms | 0 |

## Host kernels

| Kernel | Time | Throughput |
| --- | ---: | ---: |
| GEMM naive | 13.06 ms | 8.67 GFLOP/s |
| GEMM tiled | 2.97 ms | 38.12 GFLOP/s |
| GEMM register-blocked | 2.66 ms | 42.51 GFLOP/s |
| RMSNorm | 1.30 ms | 1.61 GB/s |
| Softmax | 1.75 ms | 1.20 GB/s |
| AdamW | 1.50 ms | 4.89 GB/s |
| Attention naive | 1.28 ms | 1.65 GFLOP/s |
| Attention Flash-style | 1.41 ms | 1.50 GFLOP/s |

Register-blocked GEMM is **4.90×** faster than the naive kernel on this CPU (42.51 / 8.67). All kernels verified against FP64 references.

## Distributed training

2 ranks, Gloo, micro-Transformer with 531,968 parameters, 8 steps.

| Strategy | Step time | Throughput | Local parameters |
| --- | ---: | ---: | ---: |
| DDP | 65.22 ms | 8,029 tokens/s | 531,968 |
| FSDP FULL_SHARD | 94.35 ms | 6,145 tokens/s | 265,984 |

FSDP kept exactly half the parameters on each rank.

## HTTP API

Live uvicorn, 31 requests per endpoint:

| Endpoint | p50 | p95 |
| --- | ---: | ---: |
| `GET /api/health` | 6.60 ms | 8.85 ms |
| `GET /api/ready` | 5.55 ms | 9.28 ms |
| `POST /api/collectives/run` | 7.73 ms | 16.35 ms |
| `POST /api/inference/estimate` | 4.64 ms | 6.32 ms |

## Test suites

- `pytest`: 67 passed in 45.05 s
- `ctest` Release: 7/7 passed in 1.40 s
