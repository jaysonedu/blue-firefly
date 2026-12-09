# Running Firefly on Cloud Multi-GPU Nodes (CUDA + NCCL)

While Firefly runs out-of-the-box on any CPU workstation (using C++20 multithreaded collectives, PyTorch `gloo`, and hardware-calibrated GPU models), its C++ core and PyTorch runner support **native CUDA & NCCL** on Linux GPU servers (e.g., AWS `p4d`/`p5`, Lambda Labs, RunPod, Modal, or multi-GPU university clusters).

## 1. Building with CUDA Support

Ensure CUDA Toolkit 12.x (`nvcc`), CMake 3.20+, and NCCL are installed:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DFIREFLY_ENABLE_CUDA=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

When `FIREFLY_ENABLE_CUDA=ON`:
- `cpp/src/cuda_kernels.cu` compiles:
  - `firefly_ring_reduce_kernel`: element-wise FP32/BF16-ready CUDA reduction kernel for ring chunks.
  - `firefly_roofline_gemm_kernel`: tiled shared-memory matrix multiply benchmark to measure achieved vs theoretical HBM bandwidth & Tensor/CUDA core FLOP/s on your GPU.
- `firefly::cuda::probe_devices()` queries real CUDA device properties (`cudaGetDeviceProperties`, SM count, HBM capacity, compute capability).

## 2. Launching Real Multi-GPU PyTorch DDP Telemetry

On an $N$-GPU node (e.g., 4× A100 or 8× H100), run Firefly's distributed runner via `torchrun`:

```bash
torchrun --nproc_per_node=4 -m firefly.dist_runner \
  --backend nccl \
  --model-dim 1024 \
  --layers 8 \
  --steps 20 \
  --trace-out traces/ddp_4gpu_nccl.json
```

You can then load `traces/ddp_4gpu_nccl.json` directly into the **Firefly Web Observatory** (or inspect it in `https://ui.perfetto.dev`) to compare real NCCL AllReduce overlap against Firefly's analytical Ring/Tree predictions.
