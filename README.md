# Firefly

**Distributed-training observatory for collectives, memory, and serving.**

Firefly executes C++20 collectives on the local machine, prices those packets on a GPU topology model, runs real multi-process PyTorch training, and shows the result in a live web dashboard.

[![CI](https://github.com/jaysonedu/firefly/actions/workflows/ci.yml/badge.svg)](https://github.com/jaysonedu/firefly/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB.svg)](pyproject.toml)

| Start here | Then |
| --- | --- |
| [Quick start](#quick-start) | [How Firefly works](#how-firefly-works) |
| [Example run](#example-run) | [Observatory tour](#observatory-tour) |
| [Measured vs modeled](#measured-vs-modeled) | [Documentation](#documentation) |

---

## How Firefly works

A request moves through four layers. The C++ core does the math. Python orchestrates training and planning. FastAPI serves the result. The observatory draws it.

```mermaid
flowchart LR
    CLI["CLI / Observatory"] --> API["FastAPI + WebSocket"]
    API --> CPP["C++20 collective engine"]
    API --> PY["PyTorch DDP / ZeRO-2 / FSDP"]
    API --> PLAN["Training and serving planners"]
    CPP --> VERIFY["FP64 verification"]
    CPP --> MODEL["H100 / NVLink topology model"]
    VERIFY --> UI["React observatory"]
    MODEL --> UI
    PY --> UI
    PLAN --> UI
```

| Layer | What it does | What you see |
| --- | --- | --- |
| **C++20 core** | Runs Ring, Tree, Hierarchical, and Auto AllReduce, plus AllGather, ReduceScatter, and AllToAll, on CPU threads | Wall time, packet trace, FP64 error |
| **Hardware model** | Prices the same packets on H100, H200, B200, A100, L40S, or RTX 4090 over NVLink, PCIe, or InfiniBand | Simulated latency, `algbw`, `busbw`, roofline |
| **Python runtime** | Spawns real Gloo or NCCL workers and searches DP × TP × PP, ZeRO, MoE, serving, LoRA, and checkpoint layouts | Step time, loss, VRAM, tokens/s, cost |
| **Observatory** | Calls the API and renders topology, timelines, VRAM, and Ops | [http://127.0.0.1:8080](http://127.0.0.1:8080) |

On a CPU-only laptop, collectives and DDP run on the host CPU. H100 TFLOP/s, NVLink bandwidth, and serving cost stay hardware-model figures.

---

## Measured vs modeled

Use this table when reading JSON, the UI, or resume bullets.

| Quantity | Source | Resume-safe |
| --- | --- | --- |
| Collective `wall_time_us` | C++20 execution on this CPU | Yes |
| Collective `max_abs_error` | FP64 reference reduction | Yes |
| Kernel GFLOP/s | Host kernel lab | Yes |
| DDP / ZeRO-2 / FSDP step time and tokens/s | Real multi-process PyTorch | Yes |
| HTTP p50 / p95 | Live uvicorn | Yes |
| `simulated_time_us`, `algbw_gbps`, `busbw_gbps` | Topology model for the selected SKU | No |
| Training MFU, planner cost, inference TTFT | H100 hardware model | No |

Full host measurements: [docs/benchmarks.md](docs/benchmarks.md) and [docs/resume.md](docs/resume.md).

---

## Example run

These commands were run on a Windows 11 laptop: Intel Core i7-1365U, 12 threads, 16 GB RAM, Python 3.12, CPU PyTorch. Wall times below are from that single demo. Resume claims should use the median figures in [docs/benchmarks.md](docs/benchmarks.md).

### 1. Ring AllReduce

```powershell
firefly collective --world-size 8 --elements 1048576 --op AllReduce --algo RingAllReduce --gpu H100_SXM5_80GB
```

Eight ranks reduce a **4 MiB** FP32 tensor. Ring AllReduce splits it into 8 chunks, Reduce-Scatters for 7 rounds, then AllGathers for 7 rounds.

| Field | Demo value | Meaning |
| --- | ---: | --- |
| `wall_time_us` | **16,800.4** | Measured C++ execution on this CPU |
| `passed_verification` | **true** | Result matched the FP64 reference |
| `max_abs_error` | **1.97e-6** | Largest absolute difference vs FP64 |
| `simulated_time_us` | 31.7 | Modeled H100 + NVLink 4 latency |
| `busbw_gbps` | 231.5 | Modeled H100 + NVLink 4 bus bandwidth |

In the observatory, click **Run C++ Collective Engine**. The default payload is 16 MiB, so the UI wall time is higher than the 4 MiB CLI run. That UI run showed **EXACT PASS**, max \|err\| **1.97e-6**, **112** packet transfers, and **53.98 ms** C++ wall execution.

### 2. 7B ZeRO-2 training step

```powershell
firefly simulate --params-b 7 --dp 4 --tp 1 --pp 2 --strategy ZeRO2 --schedule 1F1B --gpu H100_SXM5_80GB
```

This prices one step on **8 H100s**: data parallel 4, tensor parallel 1, pipeline parallel 2, ZeRO-2, 1F1B.

| Strategy | VRAM / GPU | Comm / step | Fits in 80 GB |
| --- | ---: | ---: | --- |
| DDP | 58.96 GB | 10.50 GB | Yes |
| ZeRO-1 | 27.46 GB | 10.50 GB | Yes |
| **ZeRO-2** | **22.21 GB** | **10.50 GB** | Yes |
| ZeRO-3 / FSDP | 17.11 GB | 15.75 GB | Yes |

ZeRO-2 shards gradients and optimizer state, so it uses less memory than DDP. FSDP also shards weights and pays more communication.

| Step metric | Demo value |
| --- | ---: |
| MFU | 37.1% |
| Throughput | 69,898 tok/s |
| Step time | 1.875 s |
| 1F1B bubble | 11.1% |
| Roofline | compute-bound, 367 / 989 TFLOP/s |

Open **3D Parallelism, ZeRO & Roofline** and click **Simulate 3D Parallel Step** to see the same VRAM bars and per-rank pipeline.

### 3. Live 2-rank DDP

```powershell
firefly ddp --world-size 2 --backend gloo --steps 2 --strategy ddp
```

This is real multi-process training. Two CPU ranks train a 1,540,800-parameter micro-Transformer over Gloo.

| Field | Demo value |
| --- | ---: |
| Average step | **272 ms** |
| Throughput | **2,839 tok/s** |
| Loss | 6.371 → 6.204 |
| AllReduce volume | 6,163,200 bytes / step |

Use `--strategy zero2` or `--strategy fsdp` for the sharded runners. Details: [docs/fsdp.md](docs/fsdp.md).

### 4. Planner and serving

```powershell
firefly plan --model llama3-70b --gpus 64 --gpu H100_SXM5_80GB --batch 512
firefly infer --model llama3-70b --gpu H100_SXM5_80GB --tp 4 --dtype bf16 --batch 32 --paged-kv --continuous-batching
```

| Planner, Llama 3 70B on 64 H100s | Demo value |
| --- | ---: |
| Layouts evaluated / feasible | 280 / 92 |
| Best layout | DP=64, TP=1, PP=1, ZeRO-3 / FSDP |
| Memory | 42.91 GB |
| MFU / throughput | 42.0% / 62,738 tok/s |
| Cost | $822 / billion tokens |
| Projected train | 8,855 h · $1.64M |

| Inference, TP=4, BF16, batch 32, paged KV | Demo value |
| --- | ---: |
| Fits | Yes |
| TTFT / TPOT | 4,546 ms / 17.79 ms |
| Throughput | 1,536 tok/s |
| Cost | $2.10 / million tokens |
| Decode regime | memory-bound |
| Recommended batch | 167 |

These planner and serving figures are hardware-model estimates.

---

## Observatory tour

```powershell
firefly serve
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080). The left rail sets cluster, collective, and 3D-parallelism controls. The tabs cover the rest of the stack.

| Tab | Use it to |
| --- | --- |
| **Collectives & Bandwidth** | Run the C++ engine, watch the ring, and inspect the packet timeline |
| **3D Parallelism, ZeRO & Roofline** | Compare DDP / ZeRO / FSDP VRAM and pipeline bubbles |
| **Live PyTorch Distributed Runner** | Launch real Gloo or NCCL workers |
| **Planner** | Search DP × TP × PP layouts that fit in memory |
| **MoE / Context / Sequence** | Price expert, long-context, and sequence-parallel layouts |
| **Inference** | Estimate TTFT, TPOT, KV cache, and serving cost |
| **LoRA / FP8 / HSDP / Offload / Checkpoint** | Compare fine-tune, precision, hybrid shard, offload, and I/O plans |
| **Kernel Lab** | Benchmark GEMM, RMSNorm, softmax, AdamW, and attention |
| **Ops** | Watch health, readiness, uptime, RSS, and request latency |

API docs: [http://127.0.0.1:8080/docs](http://127.0.0.1:8080/docs).

---

## Quick start

Requirements: Python 3.10–3.12, a C++20 compiler, and CMake 3.20+. CUDA Toolkit 12.x is optional.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -c constraints.txt -e ".[dev]"
firefly serve
```

When the `firefly` script is missing from `PATH`, use `python -m firefly.cli serve`.

Run the dashboard separately during UI work:

```powershell
cd web
npm ci
npm run dev
```

A CPU container image is available with `docker compose up --build`. See [docs/containers.md](docs/containers.md).

### CLI map

| Command | Purpose |
| --- | --- |
| `firefly serve` | Start the API and observatory |
| `firefly collective` | Run and verify a C++ collective |
| `firefly simulate` | Price a 3D-parallel training step |
| `firefly ddp` | Run live DDP, ZeRO-2, or FSDP |
| `firefly plan` | Search the fastest layout that fits |
| `firefly infer` | Estimate serving latency and cost |
| `firefly kernels` | Benchmark the kernel lab |
| `firefly bench` | Record measured host numbers |
| `firefly moe` / `context-parallel` / `sequence-parallel` | Parallelism estimators |
| `firefly lora` / `fp8-training` / `hsdp` / `offload` / `checkpoint` | Training-plan estimators |

`firefly --help` lists every flag.

---

## What Firefly covers

| Area | Capabilities |
| --- | --- |
| Collectives | Ring, recursive halving-doubling, hierarchical, and Auto AllReduce; AllGather; ReduceScatter; AllToAll |
| Pipelines | GPipe, 1F1B, interleaved 1F1B, bubble fraction from the executed trace |
| Memory | DDP, ZeRO-1/2/3, FSDP, activation checkpointing, CPU/NVMe offload, HSDP |
| Parallelism | DP × TP × PP, MoE expert parallel, ring/Ulysses context parallel, Megatron sequence parallel |
| Training extras | LoRA / QLoRA, FP8 vs BF16, sharded AdamW checkpoint I/O |
| Serving | Paged KV, continuous batching, speculative decoding, prefix cache, prefill/decode disaggregation |
| Kernels | Naive, tiled, and register-blocked GEMM; RMSNorm; softmax; AdamW; causal attention |
| Runtime | FastAPI, WebSocket telemetry, Prometheus metrics, Docker healthchecks, tagged OpenAPI |

---

## Build and test

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build --output-on-failure
python -m pytest
```

Compile the optional CUDA backend with `-DFIREFLY_ENABLE_CUDA=ON`.

See [docs/architecture.md](docs/architecture.md) for the system design and [CONTRIBUTING.md](CONTRIBUTING.md) for development setup.

---

## Documentation

| Topic | Doc |
| --- | --- |
| System design | [Architecture](docs/architecture.md) |
| Collective algorithms | [Collectives math](docs/collectives_math.md) |
| VRAM and 3D parallel | [Memory and parallelism](docs/memory_parallelism.md) |
| Live DDP / ZeRO-2 / FSDP | [FSDP runner](docs/fsdp.md) |
| Serving | [Serving runtime](docs/serving.md) |
| Kernels | [Kernel lab](docs/kernels.md) |
| MoE, context, sequence | [MoE](docs/moe.md) · [Context](docs/context_parallel.md) · [Sequence](docs/sequence_parallel.md) |
| LoRA, FP8, HSDP, offload, checkpoint | [LoRA](docs/lora.md) · [FP8](docs/fp8_training.md) · [HSDP](docs/hsdp.md) · [Offload](docs/offload.md) · [Checkpoint](docs/checkpoint.md) |
| Deploy and operate | [Containers](docs/containers.md) · [Metrics](docs/metrics.md) · [Operations](docs/operations.md) · [Security](SECURITY.md) |
| Numbers | [Measured benchmarks](docs/benchmarks.md) · [Resume bullets](docs/resume.md) |
| GPU hosts | [Cloud GPU notes](docs/cloud_gpu_guide.md) |

## License

[MIT](LICENSE)
