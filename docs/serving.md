# Inference Serving Runtime

The inference estimator starts from a roofline prefill/decode model, then applies three serving-runtime effects.

## KV allocation

A contiguous allocator reserves `max_seq_len` tokens for every sequence, even when the live prompt plus generation is shorter. A paged allocator stores KV in fixed `page_size` blocks (16 tokens by default), so reserved capacity is the live length rounded up to a page.

```
contiguous_tokens = max(prompt + output, max_seq_len)
paged_tokens      = ceil((prompt + output) / page_size) * page_size
```

Paged allocation raises the maximum batch whenever requests are shorter than the configured context window.

## Continuous batching

Static batches stall when short requests finish. Continuous batching admits new requests at iteration boundaries and keeps the decode batch full. Firefly models that as a 1.28× throughput factor over a static batch of the same size. Per-token latency is unchanged; the GPU simply spends less time under-filled.

## Speculative decoding

A draft model proposes `k` tokens and the target model verifies them in one step. With acceptance rate `a`, the expected accepted draft tokens are

```
a + a^2 + ... + a^k
```

The target still emits one bonus token, so tokens per target step are `1 + accepted`. The step costs `1 + k * draft_cost_ratio` target-decode equivalents. Time per output token falls by that speedup.

## Prefix cache

A prefix-cache hit rate `h` skips prefill for `h · prompt_tokens`. Uncached queries still attend over the cached prefix, so attention work falls with the uncached suffix while decode still sees the full context. Shared prefix KV is stored once; per-request capacity uses the uncached prompt plus generated tokens. Paged allocation turns that shorter live length into a larger batch; a contiguous reservation of `max_seq_len` does not.

## Prefill/decode disaggregation

Colocated serving runs prefill and decode on the same tensor-parallel group. Disaggregated serving bills `prefill_gpus + decode_gpus` and sizes each phase on its own pool, so a wider prefill pool can cut TTFT without changing decode TPOT.

After prefill, the prompt KV cache moves to the decode pool. Transfer bytes are `batch · transfer_tokens · kv_bytes_per_token`, where `transfer_tokens` is the uncached suffix when a prefix cache hits. The copy uses the topology link between the pools and stripes across `min(prefill_gpus, decode_gpus)` NICs. TTFT includes this transfer; TPOT does not.

```powershell
firefly infer --paged-kv --continuous-batching --speculative-tokens 4 --prefix-hit-rate 0.5 --disaggregated --prefill-gpus 8 --decode-gpus 4
```
