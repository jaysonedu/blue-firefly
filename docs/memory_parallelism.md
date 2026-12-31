# Distributed Memory Sharding & 3D Parallelism

Firefly models and compares VRAM allocation and communication overhead across standard distributed training strategies (`cpp/src/memory_model.cpp`).

Let $\Psi$ be the total parameter count of a model (in parameters), trained in mixed precision (`FP16`/`BF16` weights & gradients = $2\Psi$ bytes each) with **AdamW** (`FP32` master weights + `FP32` momentum + `FP32` variance = $12\Psi$ bytes).

## Static Model State Memory per GPU ($P$ Data-Parallel Ranks)

| Strategy | Parameters | Gradients | Optimizer States (AdamW) | Total Static State / GPU | Extra Comm Volume vs DDP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DDP** | $2\Psi$ | $2\Psi$ | $12\Psi$ | $16\Psi$ | $2\Psi_{\text{bytes}}$ (AllReduce) |
| **ZeRO-1** | $2\Psi$ | $2\Psi$ | $\frac{12\Psi}{P}$ | $4\Psi + \frac{12\Psi}{P}$ | $2\Psi_{\text{bytes}}$ (ReduceScatter + AllGather) |
| **ZeRO-2** | $2\Psi$ | $\frac{2\Psi}{P}$ | $\frac{12\Psi}{P}$ | $2\Psi + \frac{14\Psi}{P}$ | $2\Psi_{\text{bytes}}$ (ReduceScatter + AllGather) |
| **ZeRO-3 / FSDP** | $\frac{2\Psi}{P}$ | $\frac{2\Psi}{P}$ | $\frac{12\Psi}{P}$ | $\frac{16\Psi}{P}$ | $3\Psi_{\text{bytes}}$ (2x AllGather + ReduceScatter) |

*Note*: With `FULL_SHARD` (ZeRO-3 / FSDP), parameters are gathered on-the-fly before each layer's forward and backward pass and freed immediately afterward, trading **1.5× communication volume** for **$P\times$ static VRAM reduction**.

## Activation Memory & 3D Parallelism

For a Transformer with $L$ layers, hidden dimension $h$, sequence length $s$, micro-batch size $b$, and attention heads $a$:

- Standard activation memory scales as $O(L \cdot b \cdot s \cdot h)$ (plus $O(s^2)$ attention score matrices unless FlashAttention is active).
- **Activation Checkpointing** trades ~33% extra forward compute to reduce activation VRAM from $O(L)$ to $O(\sqrt{L})$ or $O(1)$ per layer boundary.
- **Tensor Parallelism ($N_{\text{TP}}$)**: Shards MLP and Attention heads intra-node across fast NVLink, dividing both weights and activations by $N_{\text{TP}}$ at the cost of 2 AllReduce collectives per Transformer layer (forward & backward).
- **Pipeline Parallelism ($N_{\text{PP}}$ with 1F1B schedule)**: Partitions $L$ layers across pipeline stages. With $M_{\text{mb}}$ micro-batches, pipeline bubble fraction is:

$$\text{Bubble Fraction} = \frac{N_{\text{PP}} - 1}{M_{\text{mb}} + N_{\text{PP}} - 1}$$

Firefly's timeline tracer visualizes this exact **1F1B warmup / steady-state / cooldown bubble** alongside DDP/FSDP overlap!
