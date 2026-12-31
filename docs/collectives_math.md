# Collective Communication Algorithms & Bandwidth Math

Distributed data-parallel (DDP) and sharded (ZeRO / FSDP) training spend a major fraction of step time synchronizing gradients and parameters across ranks. Firefly implements and visualizes these collectives in `cpp/src/collectives.cpp`.

## 1. Latency-Bandwidth ($\alpha$-$\beta$) Cost Model

Transferring $m$ bytes across a point-to-point link with latency $\alpha$ (seconds) and unidirectional bandwidth $B$ (bytes/s, $\beta = 1/B$) takes:

$$T_{\text{send}}(m) = \alpha + \frac{m}{B}$$

For $P$ ranks (GPUs) synchronizing a tensor of total size $M$ bytes:

## 2. Ring AllReduce (Bandwidth-Optimal)

Ring AllReduce decomposes the tensor of size $M$ into $P$ chunks of size $M/P$ and runs two phases of $P - 1$ synchronous steps around a logical ring:

1. **Reduce-Scatter** ($P-1$ steps): Every rank sends one chunk of size $M/P$ to its right neighbor and reduces the incoming chunk from its left neighbor. After $P-1$ steps, rank $r$ holds the fully summed $(r+1)\bmod P$-th chunk.
2. **AllGather** ($P-1$ steps): Every rank forwards its finalized chunk around the ring for $P-1$ steps until all ranks hold the complete reduced tensor.

Total bytes sent per rank:

$$S_{\text{ring}} = 2 \cdot \frac{P - 1}{P} M$$

Total time (assuming bidirectional ring links of bandwidth $B$):

$$T_{\text{ring}} = 2(P - 1)\alpha + 2 \cdot \frac{P - 1}{P} \cdot \frac{M}{B}$$

### Why Bus Bandwidth (`busbw`) Matters

In NCCL benchmarks (`nccl-tests`), **algorithm bandwidth** is:

$$\text{algbw} = \frac{M}{T}$$

Because Ring AllReduce transfers $2\frac{P-1}{P}M$ bytes per rank across the network, **bus bandwidth** normalizes to hardware link utilization:

$$\text{busbw} = \text{algbw} \cdot \frac{2(P - 1)}{P}$$

When $\text{busbw}$ approaches the physical NVLink / PCIe / NIC link bandwidth, the collective is **bandwidth-bound** (optimal for large gradient tensors). When $M$ is small, the $2(P-1)\alpha$ term dominates (**latency-bound**).

## 3. Recursive Halving-Doubling (Tree / Butterfly AllReduce)

For small/medium messages where $2(P-1)\alpha$ dominates, **Recursive Halving-Doubling** (and double binary trees in NCCL 2.4+) reduces latency steps from $O(P)$ to $O(\log_2 P)$:

1. **Reduce-Scatter (Halving)**: In $\log_2 P$ rounds ($d = 1, 2, 4, \dots$), rank $r$ exchanges half of its active buffer with peer $r \oplus d$ and reduces locally.
2. **AllGather (Doubling)**: In $\log_2 P$ rounds in reverse, peers exchange their finalized shards to reconstruct the full tensor.

Total time (for power-of-2 $P$):

$$T_{\text{tree}} = 2 \log_2(P) \cdot \alpha + 2 \cdot \frac{P - 1}{P} \cdot \frac{M}{B}$$

Firefly automatically lets you switch between **Ring** and **Halving-Doubling** in C++ and compare their step count, packet traces, and crossover tensor size $M^*$ where Ring overtakes Tree!

## 4. Hierarchical (Topology-Aware) AllReduce

A flat ring across several nodes is paced by its slowest hop. With $G$ GPUs per node and $N$ nodes, `cpp/src/schedule.cpp` splits the work into three stages:

1. **Intra-node ReduceScatter** over NVLink, leaving each GPU with an $M/G$ shard.
2. **Inter-node AllReduce** between GPUs with the same local index, so all $G$ NICs work in parallel. The scheduler picks recursive doubling ($O(\log N)$ latency) or a ring ($O(M)$ volume), whichever the cost model prefers.
3. **Intra-node AllGather** to rebuild the full tensor.

$$T_{\text{hier}} = 2(G-1)\left(\alpha_{\text{intra}} + \frac{M/G}{B_{\text{intra}}}\right) + 2(N-1)\left(\alpha_{\text{inter}} + \frac{M/(GN)}{B_{\text{inter}}}\right)$$

Inter-node traffic per GPU drops by a factor of $G$, which is why `busbw` can exceed the bandwidth of a single NIC on multi-node clusters.

## 5. Automatic Algorithm Selection

`CollectiveAlgo::Auto` evaluates the ring, halving-doubling, and hierarchical cost models for the given topology and message size and runs the cheapest one. Every point returned by `sweep_bandwidth` reports the winner in `best_algorithm`.

## 6. AllGather, ReduceScatter, and AllToAll

ZeRO, tensor parallelism, and mixture-of-experts routing need more than AllReduce. `run_collective_op` executes the missing primitives on the same rank buffers and verifies them against an independent reference:

- **ReduceScatter** is the first half of ring AllReduce. Each rank sends $M/P$ bytes for $P-1$ steps and finishes with one reduced shard. Bus bandwidth uses the $(P-1)/P$ factor.
- **AllGather** is the second half. Each rank starts with an $M/P$ shard and finishes with the full tensor of size $M$.
- **AllToAll** exchanges a distinct $M/P$ block with every peer. Rank $r$ sends block $j$ to rank $j$ and receives rank $j$'s block destined for $r$. This is the dispatch/combine pattern used by expert parallelism.

All three primitives currently run as rings, which is the bandwidth-optimal schedule for large messages.
