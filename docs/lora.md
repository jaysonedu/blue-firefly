# LoRA and QLoRA Memory

Full fine-tuning stores BF16 weights, BF16 gradients, and AdamW states, about 16 bytes per parameter. LoRA freezes the base model and trains rank-`r` adapters on the attention and SwiGLU projections.

For a linear map `in → out`, one adapter stores `r · (in + out)` parameters. Firefly counts Q, K, V, O, and the three SwiGLU matrices on every layer. Grouped-query attention uses `hidden · kv_heads / heads` for K and V.

QLoRA keeps the frozen base in NF4 (0.5 bytes per parameter). Adapter weights stay BF16, with BF16 gradients and FP32 AdamW states. Optional FSDP-style sharding divides only the frozen base across ranks; adapters stay replicated, which matches common LoRA data-parallel practice.

The checkpoint contains adapter weights and, by default, adapter optimizer state.

```powershell
firefly lora --model llama3-70b --rank 16 --dtype nf4
```
