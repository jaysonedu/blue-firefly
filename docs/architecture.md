# Firefly System Architecture

Firefly is a **hybrid C++20/CUDA distributed systems engine, PyTorch training orchestrator, and real-time web observatory** designed to make distributed AI training mechanics—collective communication, memory sharding, compute-communication overlap, and interconnect bottlenecks—measurable and visually inspectable.

## High-Level Dataflow

```mermaid
flowchart LR
    subgraph Engine["C++20 / CUDA Core (cpp/)"]
        TOP["Topology Graph\n(NVLink / PCIe / RoCE)"]
        COL["Collectives Engine\n(Ring & Tree AllReduce,\nReduceScatter, AllGather)"]
        MEM["Memory & Roofline Model\n(DDP, ZeRO-1/2/3, FSDP, TP, PP)"]
        PRF["Microsecond Trace Profiler\n(Chrome/Nsight Event Stream)"]
        CUDA["CUDA Backend\n(Optional nvcc / NCCL)"]
    end

    subgraph Runtime["Python Orchestration (python/firefly/)"]
        PYB["pybind11 Zero-Copy Bridge\n(_firefly_core)"]
        TORCH["PyTorch Distributed Runner\n(Gloo CPU / NCCL GPU DDP)"]
        API["FastAPI + WebSocket Server"]
    end

    subgraph UI["Web Observatory (web/)"]
        ANIM["Topology & Packet Flow Canvas"]
        GANTT["Nsight-Style Timeline Trace"]
        VRAM["VRAM Sharding Breakdown"]
        ROOF["Roofline & Scaling Charts"]
    end

    TOP --> COL
    COL --> PRF
    MEM --> PRF
    CUDA -.-> COL
    PRF --> PYB
    PYB --> API
    TORCH --> API
    API -->|WebSocket JSON Frames| ANIM
    API -->|Trace Events| GANTT
    API -->|Memory Snapshots| VRAM
    API -->|Metrics| ROOF
```

## Design Principles

1. **Real Execution + Hardware-Calibrated Modeling**
   - **Native C++20 Collectives**: Firefly actually executes multi-threaded Ring AllReduce, Recursive Halving-Doubling (Tree) AllReduce, ReduceScatter, and AllGather across simulated rank buffers with bit-level / floating-point accuracy verification against sequential reference reductions.
   - **Real Multi-Process PyTorch DDP**: Spawns actual worker ranks using `torch.distributed` (`gloo` on CPU workstations, `nccl` on NVIDIA GPU clusters) training a micro-Transformer and capturing real gradient-sync, forward, backward, and optimizer step timings.
   - **Hardware Topology & Roofline Simulator**: Models real GPU SKUs (H100 SXM5, A100 80GB, L40S, RTX 4090) and interconnects (NVLink 4.0, PCIe Gen5, InfiniBand NDR) to project bus bandwidth (`busbw`), algorithm bandwidth (`algbw`), and compute-vs-memory-bound regimes.
   - **CUDA & NCCL Ready**: Ships real CUDA kernels (`cpp/src/cuda_kernels.cu`) for device-side ring reduction and GEMM roofline benchmarking when compiled with `-DFIREFLY_ENABLE_CUDA=ON`.

2. **Zero-Overhead Telemetry Schema**
   - Every collective step and training iteration emits structured microsecond trace events (`rank`, `stream`, `phase`, `start_us`, `duration_us`, `bytes`, `src_rank`, `dst_rank`, `chunk_id`).
   - This unified schema drives both **Chrome Trace export** (`chrome://tracing` / Perfetto) and the **live React Observatory** without needing separate instrumentation.

3. **Portability**
   - Runs smoothly on a laptop (Windows/macOS/Linux without an NVIDIA GPU) for interactive learning and algorithmic benchmarking, while compiling natively with CUDA/NCCL on Linux GPU nodes for real cluster profiling.
