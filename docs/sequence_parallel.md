# Sequence Parallelism

Megatron-style sequence parallelism sits on top of tensor parallelism. Tensor parallel already shards attention heads and MLP width. Sequence parallel additionally shards LayerNorm, dropout, and residual activations along the token axis, so those tensors occupy `seq_len / TP` instead of the full sequence.

## Collectives

Without sequence parallel, each Transformer layer AllReduces the attention and MLP outputs. With sequence parallel, each of those AllReduces becomes an AllGather of the sequence shard followed by a ReduceScatter of the result:

```
activation_bytes = micro_batch · seq_len · hidden · dtype_bytes
```

Firefly prices four collectives per layer with sequence parallel and two AllReduces without it. The AllGather/ReduceScatter pair moves the same activation volume as one AllReduce, but the extra launches add latency on the tensor-parallel link.

## Memory

Activation memory starts from the tensor-parallel baseline

```
micro_batch · seq_len · hidden · layers · dtype_bytes · 10 / TP
```

Sequence parallel then shards the LayerNorm/dropout/residual fraction of that footprint by `TP`. The estimator rejects `tensor_parallel < 2` and sequence lengths that are not divisible by `TP`.
