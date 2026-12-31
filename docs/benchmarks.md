# Measured benchmarks

These numbers were recorded on 2026-12-31 with `firefly bench` plus a live uvicorn process. The host is a Windows 11 laptop: 13th Gen Intel Core i7-1365U, 12 logical CPUs, 16 GB RAM, Python 3.12.3, PyTorch 2.15.0 CPU. There is no NVIDIA GPU on this machine, so kernel timings are the host path.

Collective, kernel, and distributed figures were refreshed after the live ZeRO-2 runner landed. HTTP figures are the live uvicorn measurement from earlier the same day.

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
| DDP / ZeRO-2 / FSDP step time | Real 2-process Gloo training |
| HTTP latency | Live uvicorn on `127.0.0.1:8080`, 31 requests |

Collective `algbw` and `busbw` in the JSON are topology-model figures for the selected SKU. They are **not** measured NVLink or InfiniBand bandwidth. Resume claims should use wall time, verification error, kernel GFLOP/s, tokens/s, and HTTP latency.

## Collectives

8 ranks, 1,048,576 FP32 elements (4 MiB), median of 5 runs. Every run passed FP64 verification.

| Op | Algorithm | Median wall time | Max abs error |
| --- | --- | ---: | ---: |
| AllReduce | Ring | 16.97 ms | 1.97e-6 |
| AllReduce | Recursive halving-doubling | 12.84 ms | 8.34e-7 |
| AllReduce | Hierarchical | 22.77 ms | 1.97e-6 |
| AllGather | Ring | 5.64 ms | 0 |
| ReduceScatter | Ring | 6.34 ms | 1.97e-6 |
| AllToAll | Pairwise | 10.03 ms | 0 |

## Host kernels

| Kernel | Time | Throughput |
| --- | ---: | ---: |
| GEMM naive | 12.05 ms | 9.40 GFLOP/s |
| GEMM tiled | 2.62 ms | 43.29 GFLOP/s |
| GEMM register-blocked | 2.18 ms | 51.99 GFLOP/s |
| RMSNorm | 1.21 ms | 1.73 GB/s |
| Softmax | 1.23 ms | 1.70 GB/s |
| AdamW | 1.31 ms | 5.62 GB/s |
| Attention naive | 1.11 ms | 1.91 GFLOP/s |
| Attention Flash-style | 1.20 ms | 1.76 GFLOP/s |

Register-blocked GEMM is **5.53×** faster than the naive kernel on this CPU (51.99 / 9.40). All kernels verified against FP64 references.

## Distributed training

2 ranks, Gloo, micro-Transformer with 531,968 parameters, 8 steps.

| Strategy | Step time | Throughput | Local parameters | Comm bytes |
| --- | ---: | ---: | ---: | ---: |
| DDP | 87.53 ms | 6,784 tokens/s | 531,968 | 17,022,976 |
| ZeRO-2 SHARD_GRAD_OP | 83.86 ms | 6,553 tokens/s | 265,984 | 17,022,976 |
| FSDP FULL_SHARD | 79.87 ms | 6,832 tokens/s | 265,984 | 25,534,464 |

FSDP and ZeRO-2 both reported a 50% local parameter shard on this PyTorch build (265,984 / 531,968). ZeRO-2 billed the ReduceScatter + AllGather volume, two-thirds of the FULL_SHARD protocol.

## HTTP API

Live uvicorn, 31 requests per endpoint:

| Endpoint | p50 | p95 |
| --- | ---: | ---: |
| `GET /api/health` | 6.60 ms | 8.85 ms |
| `GET /api/ready` | 5.55 ms | 9.28 ms |
| `POST /api/collectives/run` | 7.73 ms | 16.35 ms |
| `POST /api/inference/estimate` | 4.64 ms | 6.32 ms |

## Test suites

- `pytest`: 77 passed in 82.21 s
- `ctest` Release: 7/7 passed in 0.98 s
