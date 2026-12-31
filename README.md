# Firefly

Firefly is a distributed-training observatory with a C++20 collective simulator, an optional CUDA backend, PyTorch DDP telemetry, a FastAPI service, and a React dashboard. It is designed to make communication, memory use, and training-step timing inspectable on a local workstation or GPU host.

## Features

- Simulate ring, recursive-halving/doubling, and topology-aware hierarchical AllReduce, with automatic algorithm selection.
- Benchmark GEMM variants and fused RMSNorm, softmax, and AdamW kernels, verified against FP64 references.
- Search DP × TP × PP layouts and sharding strategies for the fastest training configuration that fits in memory.
- Estimate LLM serving latency, throughput, and cost from a roofline model with grouped-query KV cache.
- Estimate sharded training memory, communication time, pipeline bubbles, and roofline performance.
- Run a real multi-process PyTorch DDP micro-Transformer with Gloo or NCCL and export Chrome trace JSON.
- Explore simulation results and traces in the web observatory.
- Build CUDA kernels optionally with a CUDA-enabled CMake toolchain.

## Quick start

Requirements: Python 3.10-3.12, a C++20 compiler, and CMake 3.20+. CUDA Toolkit 12.x is optional.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
firefly serve
```

Open `http://127.0.0.1:8080` for the API, or run the dashboard separately:

```powershell
cd web
npm ci
npm run dev
```

The CLI also supports `firefly collective`, `firefly simulate`, `firefly kernels`, `firefly plan`, `firefly infer`, and `firefly ddp`. Use `firefly --help` for options.

## Build and test

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build --output-on-failure
python -m pytest
```

To compile the optional CUDA backend, configure CMake with `-DFIREFLY_ENABLE_CUDA=ON`.

See [docs/architecture.md](docs/architecture.md) for the system design and [CONTRIBUTING.md](CONTRIBUTING.md) for development setup.
