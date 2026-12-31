# Resume bullets

Use these only with the host note. They are measured results from [benchmarks.md](benchmarks.md), not cluster projections.

Host: 13th Gen Intel Core i7-1365U, 12 threads, 16 GB RAM, Windows 11, no NVIDIA GPU.

- Built a C++20 multithreaded collective engine that completed an 8-rank, 4 MiB AllReduce in **16.97 ms** median wall time and passed FP64 verification (max abs error **1.97e-6**).
- Optimized host GEMM from **9.40 GFLOP/s** (naive) to **51.99 GFLOP/s** (register-blocked), a **5.53×** speedup on 512³ matrices, with every kernel checked against an FP64 reference.
- Ran real 2-process PyTorch Gloo training of a 531,968-parameter micro-Transformer at **6,784 tokens/s** (DDP, **87.53 ms**/step), **6,553 tokens/s** with ZeRO-2 SHARD_GRAD_OP, and **6,832 tokens/s** with FSDP FULL_SHARD. ZeRO-2 and FSDP each kept a **50%** parameter shard (265,984 / 531,968).
- Shipped a FastAPI observatory whose live `/api/health` p50 latency was **6.60 ms** and `/api/inference/estimate` p50 was **4.64 ms** over 31 local HTTP requests.
- Kept the suite green at **77** Python tests and **7/7** C++ tests on the measurement host.

Do not list the JSON `busbw_gbps` values as achieved interconnect bandwidth. Those fields come from the hardware topology model.
