# Hybrid Sharded Data Parallel

HSDP shards parameters inside a replica group and replicates those shards across groups. A common layout is FSDP within a node (`shard_group_size = gpus_per_node`) and DDP across nodes.

Each rank stores `params / shard_group_size` weights, gradients, and AdamW states. That footprint sits between full FSDP (`params / world_size`) and DDP (full replica).

Communication has two parts:

1. FULL_SHARD AllGather in forward, AllGather in backward, and ReduceScatter of gradients, priced on the intra-group link.
2. AllReduce of the local gradient shard across `world_size / shard_group_size` replica groups, priced on the inter-group link.

`world_size` must be divisible by `shard_group_size`.
