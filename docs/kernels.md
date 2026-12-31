# Kernel Lab

`firefly kernels` (or `POST /api/kernels/run`) benchmarks nine FP32 kernels that cover the main costs of a Transformer training step. Every result is checked against an FP64 reference on a sample of rows.

| Kernel | Implementation | Bound |
| :--- | :--- | :--- |
| Vector add | `float4` vectorized loads in a grid-stride loop | Memory |
| GEMM (naive) | One output element per thread, global loads only | Memory |
| GEMM (tiled) | 32×32 tiles staged in shared memory | Mixed |
| GEMM (register blocked) | 64×64×16 block tiles, 4×4 outputs per thread in registers, A tile stored transposed | Compute |
| Fused RMSNorm | Warp-shuffle sum of squares, one block per row | Memory |
| Fused softmax | Online max/sum reduction ([Milakov & Gimelshein](https://arxiv.org/abs/1805.02867)) | Memory |
| Fused AdamW | One pass over parameters, gradients, and both moments | Memory |
| Attention (naive) | Causal `softmax(QK^T / sqrt(d)) V` with a materialized score row | Memory |
| Attention (tiled online) | Flash-style online softmax over 32-token tiles, no full score matrix | Mixed |

## Methodology

- Inputs come from a fixed-seed generator so runs are comparable.
- GPU timings use CUDA events around repeated launches after one warmup launch. Host-device copies are excluded.
- Device memory and events are owned by RAII wrappers, and every CUDA call is checked.
- FLOP and byte counts are the algorithmic minimum, so `arithmetic_intensity` places each kernel on a roofline.

## CPU fallback

Without a CUDA device the same driver runs multithreaded host implementations. GEMM is capped at 384×384 and elementwise work at 2M elements, and the fastest iteration is reported. The `device` field always says where a number was measured.

## Layout

- `cpp/src/kernel_lab.cpp`: inputs, reference checks, cost accounting, host kernels
- `cpp/src/kernel_lab_cuda.cu`: CUDA kernels and launch harness
