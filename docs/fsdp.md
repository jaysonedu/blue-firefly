# Live FSDP and ZeRO-2 Runner

`firefly ddp --strategy fsdp` wraps the micro-Transformer in PyTorch `FullyShardedDataParallel` with `FULL_SHARD`. Each rank keeps a parameter shard, AllGathers weights for the forward and backward passes, and ReduceScatters gradients.

`firefly ddp --strategy zero2` uses `SHARD_GRAD_OP`, the ZeRO-2 layout: parameters stay available for compute, while gradients and optimizer state are sharded. The step ReduceScatters gradients and AllGathers the updated weights.

On CPU hosts the runner passes `device_id=torch.device("cpu")` so FSDP can run over Gloo. CUDA hosts pass the local device index and use NCCL when it is available.

FSDP and ZeRO-2 communication is fused into the measured forward and backward times. Firefly still reports the protocol volume

```
FULL_SHARD: 3 · param_count · 4 bytes · (world_size - 1) / world_size
ZeRO-2:     2 · param_count · 4 bytes · (world_size - 1) / world_size
```

and records AllGather / ReduceScatter events on the timeline. ZeRO-1 optimizer sharding applies only to the DDP path; ZeRO-2 and FSDP already shard optimizer state.
