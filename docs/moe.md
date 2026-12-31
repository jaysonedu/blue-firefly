# Expert Parallelism

Mixture-of-experts layers replace the dense feed-forward block with a router and a bank of SwiGLU experts. Firefly models the expert-parallel layout used by Mixtral-style training:

- Each expert stores three projections, so one expert has `3 · hidden · expert_ffn` parameters.
- Expert weights are sharded evenly across `expert_parallel` ranks.
- Every token is sent to `top_k` experts. The dispatch volume per rank is

```
tokens · top_k · hidden · dtype_bytes
```

- Dispatch and combine are AllToAll collectives. Firefly uses the NCCL bus factor `(P-1)/P` and the topology link between rank 0 and rank `P-1`.
- A training step pays four AllToAlls per MoE layer: dispatch and combine in the forward pass, then the same pair in backward.

`capacity_factor` is the usual dropless/capacity knob. With balanced routing the expected tokens per expert are `tokens · EP · top_k / experts`, and the expert is sized for `capacity_factor` times that load.

The estimator reports whether AllToAll or expert GEMM dominates the step, and whether the local expert shard fits in VRAM.

```powershell
firefly moe --experts 8 --top-k 2 --ep 8 --gpu H100_SXM5_80GB
```
