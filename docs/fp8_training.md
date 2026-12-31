# FP8 Training

Transformer Engine style FP8 training stores weights in FP8 and typically keeps BF16 gradients plus FP32 AdamW states. Firefly also keeps an optional BF16 master copy, which is the common recipe when the optimizer still updates high-precision weights.

Static bytes per parameter:

| Recipe | Weights | Master | Grads | AdamW | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 2 | 0 | 2 | 12 | 16 |
| FP8 + master | 1 | 2 | 2 | 12 | 17 |
| FP8, no master | 1 | 0 | 2 | 12 | 15 |

The default keeps the master copy, so static memory is slightly higher than BF16. The gain on native FP8 GPUs is throughput. Dropping the master copy shrinks the static footprint below BF16.

H100, H200, B200, and L40S have native FP8 tensor cores. On those SKUs Firefly prices FP8 matmuls at twice the BF16 peak. Other GPUs keep the BF16 compute rate.
