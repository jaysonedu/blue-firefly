# Firefly

Firefly is a distributed-training observatory with a C++20 collective simulator, an optional CUDA backend, PyTorch DDP telemetry, a FastAPI service, and a React dashboard. It is designed to make communication, memory use, and training-step timing inspectable on a local workstation or GPU host.

## Features

- Simulate ring, recursive-halving/doubling, and topology-aware hierarchical AllReduce, plus AllGather, ReduceScatter, and AllToAll, with automatic algorithm selection.
- Schedule GPipe, 1F1B, and interleaved 1F1B pipelines and report bubble fraction from the executed trace.
- Estimate Mixtral-style expert-parallel memory, AllToAll dispatch, and compute-communication overlap.
- Estimate ring-attention and Ulysses context-parallel layouts for long sequences.
- Estimate Megatron sequence-parallel activation sharding on top of tensor parallelism.
- Benchmark GEMM variants, fused RMSNorm, softmax, AdamW, and causal attention (naive and Flash-style online softmax), verified against FP64 references.
- Search DP × TP × PP layouts and sharding strategies for the fastest training configuration that fits in memory.
- Estimate LLM serving latency, throughput, and cost with paged KV cache, continuous batching, speculative decoding, prefix cache, prefill/decode disaggregation, and KV-cache transfer.
- Estimate AdamW checkpoint size, sharded save time, and async-write stall.
- Estimate LoRA and QLoRA training memory against a full fine-tune.
- Estimate CPU and NVMe offload memory savings and transfer time.
- Estimate hybrid sharded data parallel layouts that FSDP inside a replica group and AllReduce across groups.
- Estimate FP8 training memory and throughput against a BF16 baseline.
- Estimate sharded training memory, communication time, pipeline bubbles, and roofline performance.
- Run a real multi-process PyTorch DDP, ZeRO-2, or FSDP micro-Transformer with Gloo or NCCL and export Chrome trace JSON.
- Explore simulation results and traces in the web observatory.
- Build CUDA kernels optionally with a CUDA-enabled CMake toolchain, or run the CPU observatory in Docker as a non-root user with a readiness healthcheck.
- Export Prometheus metrics for API liveness, readiness, uptime, resident memory, request counts, and latency, accept `HEAD` probes on those routes, and inspect them in the Ops tab.
- Emit optional JSON logs, enforce request timeouts, close idle telemetry sockets, drain in-flight requests on shutdown, attach browser security headers, optionally send HSTS behind HTTPS, cache hashed observatory assets, serve `/robots.txt`, gzip responses, return JSON 404s for unknown API paths, return JSON 405s for the wrong method, include request IDs in error bodies, report `Server-Timing`, publish a tagged OpenAPI schema, optionally disable `/docs` in production, optionally restrict Host headers, and honor forwarded proxy headers from trusted addresses.
- Record measured collective, kernel, DDP/ZeRO-2/FSDP, and HTTP benchmarks with `firefly bench`.
- Pin API and test dependencies in `constraints.txt` for CI and the container image.

## Quick start

Requirements: Python 3.10-3.12, a C++20 compiler, and CMake 3.20+. CUDA Toolkit 12.x is optional.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -c constraints.txt -e ".[dev]"
firefly serve
```

Open `http://127.0.0.1:8080` for the observatory, or `http://127.0.0.1:8080/docs` for the tagged OpenAPI UI. Run the dashboard separately with:

```powershell
cd web
npm ci
npm run dev
```

The CLI also supports `firefly collective`, `firefly simulate`, `firefly kernels`, `firefly plan`, `firefly moe`, `firefly context-parallel`, `firefly sequence-parallel`, `firefly infer`, `firefly lora`, `firefly fp8-training`, `firefly hsdp`, `firefly offload`, `firefly checkpoint`, `firefly ddp`, and `firefly bench`. Use `firefly --help` for options.

Measured host numbers, including resume-ready figures, are in [docs/benchmarks.md](docs/benchmarks.md) and [docs/resume.md](docs/resume.md).

A CPU container image is available with `docker compose up --build`. See [docs/containers.md](docs/containers.md).

## Build and test

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build --output-on-failure
python -m pytest
```

To compile the optional CUDA backend, configure CMake with `-DFIREFLY_ENABLE_CUDA=ON`.

See [docs/architecture.md](docs/architecture.md) for the system design and [CONTRIBUTING.md](CONTRIBUTING.md) for development setup.

## Documentation

- [Architecture](docs/architecture.md)
- [Collectives math](docs/collectives_math.md)
- [Memory and parallelism](docs/memory_parallelism.md)
- [MoE expert parallel](docs/moe.md)
- [Context parallelism](docs/context_parallel.md)
- [Sequence parallelism](docs/sequence_parallel.md)
- [Serving runtime](docs/serving.md)
- [Kernel lab](docs/kernels.md)
- [LoRA and QLoRA](docs/lora.md)
- [CPU and NVMe offload](docs/offload.md)
- [Hybrid sharded data parallel](docs/hsdp.md)
- [FP8 training](docs/fp8_training.md)
- [Checkpoint I/O](docs/checkpoint.md)
- [Containers](docs/containers.md)
- [Metrics](docs/metrics.md)
- [Operations](docs/operations.md)
- [Security policy](SECURITY.md)
- [Measured benchmarks](docs/benchmarks.md)
- [Resume bullets](docs/resume.md)
- [Live FSDP and ZeRO-2 runner](docs/fsdp.md)
- [Cloud GPU notes](docs/cloud_gpu_guide.md)
