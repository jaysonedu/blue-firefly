# Checkpoint I/O

A training checkpoint is usually larger than the live BF16 weights. Firefly sizes a mixed-precision AdamW checkpoint as:

```
weights    = params · {2 or 4} bytes
optimizer  = params · 12 bytes     # FP32 master, momentum, variance
```

A replicated checkpoint writes the full image from every rank, so save time is `checkpoint_bytes / storage_bandwidth`. A sharded checkpoint writes `checkpoint_bytes / world_size` per rank in parallel, and the step waits on that per-rank write.

Async writes hide the stall when the save finishes before the next checkpoint interval. The exposed overhead is then zero; otherwise it is `save_time / (step_time · checkpoint_every_steps)`.

```powershell
firefly checkpoint --params-b 70.6 --world-size 64 --storage-gbps 25 --every 100
```
