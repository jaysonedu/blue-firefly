# Context Parallelism

Long-context training shards the sequence across ranks so activation memory grows with `seq_len / context_parallel` instead of the full window. Firefly models two layouts.

## Ring attention

Each rank keeps queries for `seq_len / CP` tokens and rotates key/value blocks around a ring. After `CP - 1` hops every query has attended to the full sequence. The payload of one hop is

```
micro_batch · local_seq · 2 · kv_heads · head_dim · dtype_bytes
```

Hop time is link latency plus payload over the topology bandwidth between rank 0 and rank `CP - 1`. A training step pays the ring once in the forward pass and once in backward.

## Ulysses

DeepSpeed-Ulysses AllToAlls QKV so each rank holds a shard of heads and the full sequence, runs local attention, then AllToAlls the output back. Firefly prices two AllToAlls in the forward pass and two in backward, using the NCCL bus factor `(P-1)/P`. Ulysses requires `num_heads` to be divisible by `CP`.

Both layouts keep the same total attention FLOPs. Ring traffic grows with the local KV block; Ulysses traffic grows with the full QKV tensors.

```powershell
firefly context-parallel --cp 8 --algo ring --seq-len 32768
```
