# Firefly System Architecture

Firefly is a **hybrid C++20/CUDA distributed systems engine, PyTorch training orchestrator, and real-time web observatory** designed to make distributed AI training mechanics—collective communication, memory sharding, compute-communication overlap, and interconnect bottlenecks—measurable and visually inspectable.

## High-Level Dataflow

```mermaid
flowchart LR
    subgraph Engine["C++20 / CUDA Core (cpp/)"]
        TOP["Topology Graph\n(NVLink / PCIe / RoCE)"]
        COL["Collectives Engine\n(AllReduce, AllGather,\nReduceScatter, AllToAll)"]
        MEM["Memory & Roofline Model\n(DDP, ZeRO-1/2/3, FSDP, TP, PP,\nGPipe / 1F1B / interleaved)"]
        KERN["Kernel Lab\n(GEMM, RMSNorm, Softmax, AdamW,\nNaive & Flash Attention)"]
        PRF["Microsecond Trace Profiler\n(Chrome/Nsight Event Stream)"]
        CUDA["CUDA Backend\n(Optional nvcc / NCCL)"]
    end

    subgraph Runtime["Python Orchestration (python/firefly/)"]
        PYB["pybind11 Zero-Copy Bridge\n(_firefly_core)"]
        TORCH["PyTorch Distributed Runner\n(Gloo CPU / NCCL GPU DDP)"]
        PLAN["Planner, MoE, Context, Sequence, Serving, Checkpoint\n(DP×TP×PP, AllToAll, ring/Ulysses, SP, KV, I/O)"]
        API["FastAPI + WebSocket Server"]
    end

    subgraph UI["Web Observatory (web/)"]
        ANIM["Topology & Packet Flow Canvas"]
        GANTT["Nsight-Style Timeline Trace"]
        VRAM["VRAM Sharding Breakdown"]
        ROOF["Roofline & Scaling Charts"]
        VIEWS["Planner, MoE, Context, Sequence, Serving, Checkpoint, Kernel Lab"]
    end

    TOP --> COL
    COL --> PRF
    MEM --> PRF
    KERN --> PRF
    CUDA -.-> COL
    CUDA -.-> KERN
    PRF --> PYB
    PYB --> API
    TORCH --> API
    PLAN --> API
    API -->|WebSocket JSON Frames| ANIM
    API -->|Trace Events| GANTT
    API -->|Memory Snapshots| VRAM
    API -->|Metrics| ROOF
    API -->|Plan / Estimate / Kernels| VIEWS
```

## Design Principles

1. **Real Execution + Hardware-Calibrated Modeling**
   - **Native C++20 Collectives**: Firefly actually executes multi-threaded Ring AllReduce, Recursive Halving-Doubling (Tree) AllReduce, topology-aware Hierarchical AllReduce, AllGather, ReduceScatter, and AllToAll across simulated rank buffers with floating-point accuracy verification against sequential reference reductions. `Auto` selects the cheapest AllReduce algorithm from the analytical cost model. Pipeline traces cover GPipe, 1F1B, and interleaved 1F1B. MoE dispatch is modeled with AllToAll on the topology link. Context parallelism shards long sequences with ring attention or Ulysses AllToAll.
   - **Real Multi-Process PyTorch DDP**: Spawns actual worker ranks using `torch.distributed` (`gloo` on CPU workstations, `nccl` on NVIDIA GPU clusters) training a micro-Transformer. Runs can enable gradient accumulation, BF16 gradient compression, ZeRO-1 optimizer sharding, and activation checkpointing while capturing gradient-sync, forward, backward, and optimizer timings.
   - **Hardware Topology & Roofline Simulator**: Models GPU SKUs (H100, H200, B200, A100, L40S, RTX 4090) and interconnects (NVLink 4/5, PCIe Gen5, InfiniBand NDR/XDR) to project bus bandwidth (`busbw`), algorithm bandwidth (`algbw`), and compute-vs-memory-bound regimes.
   - **Kernel Lab**: Benchmarks naive, tiled, and register-blocked GEMM plus fused RMSNorm, online softmax, AdamW, and causal attention (materialized scores versus Flash-style online softmax), then checks every result against an FP64 reference. CUDA kernels run when compiled with `-DFIREFLY_ENABLE_CUDA=ON`; otherwise the same suite runs on the CPU.
   - **Capacity Planning**: Searches DP × TP × PP layouts, ZeRO/FSDP sharding, micro-batch size, and activation checkpointing; estimates Mixtral-style expert parallel; estimates ring-attention and Ulysses context parallel; estimates LLM serving latency, paged KV-cache memory, continuous batching, speculative decoding, and cost against a latency SLO; and estimates sharded AdamW checkpoint I/O.

2. **Zero-Overhead Telemetry Schema**
   - Every collective step and training iteration emits structured microsecond trace events (`rank`, `stream`, `phase`, `start_us`, `duration_us`, `bytes`, `src_rank`, `dst_rank`, `chunk_id`).
   - This unified schema drives both **Chrome Trace export** (`chrome://tracing` / Perfetto) and the **live React Observatory** without needing separate instrumentation.

3. **Portability**
   - Runs smoothly on a laptop (Windows/macOS/Linux without an NVIDIA GPU) for interactive learning and algorithmic benchmarking, while compiling natively with CUDA/NCCL on Linux GPU nodes for real cluster profiling.
