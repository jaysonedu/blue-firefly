# CPU and NVMe Offload

ZeRO-Offload keeps AdamW states in host DRAM. ZeRO-Infinity can also spill parameters to NVMe. Firefly prices the GPU memory that remains and the bytes that cross PCIe or storage each step.

The GPU-only baseline stores BF16 weights, BF16 gradients, and FP32 AdamW states, 16 bytes per parameter, plus activations and a 1.5 GB runtime reserve. Parameters are divided by `world_size`.

| Target | GPU keeps | Host / NVMe | Transfer each step |
| --- | --- | --- | --- |
| `none` | weights, grads, optimizer, activations | — | 0 |
| `cpu` | weights, activations, optional grads | optimizer (+ grads) | BF16 grads to host, BF16 weights back |
| `nvme` | a resident weight fraction plus activations | optimizer and grads on host, weights on NVMe | same byte count over NVMe bandwidth |

Default links are 32 GB/s host and 7 GB/s NVMe. The step is compute-bound when the modeled compute time exceeds the transfer.
