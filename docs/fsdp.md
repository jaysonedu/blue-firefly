# Live FSDP Runner

`firefly ddp --strategy fsdp` wraps the micro-Transformer in PyTorch `FullyShardedDataParallel` with `FULL_SHARD`. Each rank keeps a parameter shard, AllGathers weights for the forward and backward passes, and ReduceScatters gradients.

On CPU hosts the runner passes `device_id=torch.device("cpu")` so FSDP can run over Gloo. CUDA hosts pass the local device index and use NCCL when it is available.

FSDP communication is fused into the measured forward and backward times. Firefly still reports the FULL_SHARD protocol volume

```
3 · param_count · 4 bytes · (world_size - 1) / world_size
```

and records AllGather / ReduceScatter events on the timeline. ZeRO-1 optimizer sharding applies only to the DDP path; FSDP already shards optimizer state with the parameters.
