"""Real multi-process PyTorch Distributed (DDP / ZeRO-2 / FSDP) micro-Transformer runner.

Supports both:
1. ``torchrun --nproc_per_node=N -m firefly.dist_runner --backend nccl ...``
2. Local spawning via ``python -m firefly.dist_runner --world-size N --backend gloo``
   or programmatic ``run_distributed_ddp(...)``.
"""

import argparse
import contextlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy
from torch.nn.parallel import DistributedDataParallel as DDP

from .engine import events_to_chrome_trace_json


@dataclass
class DistRunConfig:
    world_size: int = 2
    backend: str = "auto"
    model_dim: int = 192
    layers: int = 3
    num_heads: int = 4
    seq_len: int = 48
    batch_size: int = 8
    steps: int = 5
    lr: float = 1e-3
    vocab_size: int = 512
    grad_accum_steps: int = 1
    comm_dtype: str = "fp32"  # "fp32" or "bf16" gradient compression
    bucket_cap_mb: float = 25.0
    zero1: bool = False  # shard optimizer state across ranks
    activation_checkpointing: bool = False
    strategy: str = "ddp"  # "ddp", "zero2", or "fsdp"


class FireflyMicroTransformer(nn.Module):
    """Lightweight causal-style Transformer block for real DDP telemetry."""

    def __init__(
        self,
        vocab_size: int,
        model_dim: int,
        layers: int,
        num_heads: int,
        seq_len: int,
        checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.checkpoint = checkpoint
        self.tok_emb = nn.Embedding(vocab_size, model_dim)
        self.pos_emb = nn.Embedding(seq_len, model_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=model_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            encoder_layer,
            num_layers=layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(model_dim)
        self.head = nn.Linear(model_dim, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq = input_ids.shape
        pos = torch.arange(seq, device=input_ids.device).unsqueeze(0).expand(bsz, seq)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(seq, device=input_ids.device)
        if self.checkpoint and self.training:
            for layer in self.blocks.layers:
                x = torch.utils.checkpoint.checkpoint(layer, x, mask, use_reentrant=False)
        else:
            x = self.blocks(x, mask=mask, is_causal=True)
        x = self.norm(x)
        return self.head(x)


def _resolve_backend(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available() and hasattr(dist, "is_nccl_available") and dist.is_nccl_available():
        return "nccl"
    return "gloo"


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _worker_main(
    rank: int,
    world_size: int,
    backend: str,
    init_method: str,
    cfg: DistRunConfig,
    result_dir: str,
    gather: bool = False,
) -> None:
    if os.name == "nt":
        # Windows gloo TCP store works reliably without libuv in single-node multi-process spawns.
        os.environ.setdefault("USE_LIBUV", "0")

    use_cuda = backend == "nccl" and torch.cuda.is_available()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if use_cuda:
        device_idx = local_rank % torch.cuda.device_count()
        torch.cuda.set_device(device_idx)
        device = torch.device("cuda", device_idx)
    else:
        device = torch.device("cpu")

    initialized_pg = False
    if world_size > 1:
        dist.init_process_group(
            backend=backend,
            init_method=init_method,
            rank=rank,
            world_size=world_size,
        )
        initialized_pg = True

    try:
        torch.manual_seed(1337 + rank)
        model = FireflyMicroTransformer(
            vocab_size=cfg.vocab_size,
            model_dim=cfg.model_dim,
            layers=cfg.layers,
            num_heads=cfg.num_heads,
            seq_len=cfg.seq_len,
            checkpoint=cfg.activation_checkpointing,
        ).to(device)
        param_count = sum(p.numel() for p in model.parameters())
        strategy = cfg.strategy.lower()
        if strategy not in {"ddp", "zero2", "fsdp"}:
            raise ValueError("strategy must be 'ddp', 'zero2', or 'fsdp'")
        if strategy in {"zero2", "fsdp"} and world_size < 2:
            raise ValueError("ZeRO-2 and FSDP require world_size >= 2")

        comm_records: list[dict[str, float]] = []
        active_step = {"idx": 0}
        run_t0 = time.perf_counter()
        shard_param_count = param_count
        comm_fused = False

        if world_size > 1 and strategy in {"zero2", "fsdp"}:
            fsdp_kwargs: dict[str, Any] = {"use_orig_params": True}
            fsdp_kwargs["device_id"] = device.index if use_cuda else torch.device("cpu")
            if strategy == "zero2":
                fsdp_kwargs["sharding_strategy"] = ShardingStrategy.SHARD_GRAD_OP
            ddp_model: nn.Module = FSDP(model, **fsdp_kwargs)
            shard_param_count = sum(p.numel() for p in ddp_model.parameters())
            comm_fused = True
        elif world_size > 1:
            ddp_kwargs: dict[str, Any] = {"bucket_cap_mb": cfg.bucket_cap_mb}
            if use_cuda:
                ddp_kwargs["device_ids"] = [device.index]
            ddp_model = DDP(model, **ddp_kwargs)

            def timed_allreduce_hook(state: Any, bucket: dist.GradBucket) -> torch.futures.Future[torch.Tensor]:
                t_comm_start = time.perf_counter()
                tensor = bucket.buffer()
                compress = cfg.comm_dtype == "bf16"
                wire = tensor.to(torch.bfloat16) if compress else tensor
                nbytes = wire.numel() * wire.element_size()
                group = dist.group.WORLD
                work = dist.all_reduce(wire, op=dist.ReduceOp.SUM, group=group, async_op=True)
                fut = work.get_future()

                def on_complete(f: torch.futures.Future[Any]) -> torch.Tensor:
                    _sync_device(device)
                    t_comm_end = time.perf_counter()
                    out = f.value()[0] if isinstance(f.value(), list) else wire
                    if compress:
                        out = tensor.copy_(out)
                    out.div_(world_size)
                    comm_records.append(
                        {
                            "step": float(active_step["idx"]),
                            "start_us": (t_comm_start - run_t0) * 1e6,
                            "duration_us": max(1.0, (t_comm_end - t_comm_start) * 1e6),
                            "bytes": float(nbytes),
                        }
                    )
                    return out

                return fut.then(on_complete)

            ddp_model.register_comm_hook(state=None, hook=timed_allreduce_hook)  # type: ignore[arg-type]
        else:
            ddp_model = model

        if cfg.zero1 and world_size > 1 and strategy == "ddp":
            from torch.distributed.optim import ZeroRedundancyOptimizer

            optimizer: torch.optim.Optimizer = ZeroRedundancyOptimizer(
                ddp_model.parameters(), optimizer_class=torch.optim.AdamW, lr=cfg.lr
            )
        else:
            optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=cfg.lr)
        loss_fn = nn.CrossEntropyLoss()

        trace_events: list[dict[str, Any]] = []
        step_metrics: list[dict[str, Any]] = []

        if world_size > 1:
            dist.barrier()
        run_t0 = time.perf_counter()

        accum = max(1, cfg.grad_accum_steps)
        for step_idx in range(cfg.steps):
            active_step["idx"] = step_idx
            # Learnable synthetic task: each next token is a fixed offset of the previous one.
            start = torch.randint(0, cfg.vocab_size, (accum, cfg.batch_size, 1), device=device)
            ramp = torch.arange(cfg.seq_len + 1, device=device) * 7
            seqs = (start + ramp) % cfg.vocab_size

            optimizer.zero_grad(set_to_none=True)
            fwd_us = bwd_us = 0.0
            step_t0 = time.perf_counter()

            for micro in range(accum):
                inputs, targets = seqs[micro, :, :-1], seqs[micro, :, 1:]
                sync = micro == accum - 1 or world_size == 1
                no_sync = getattr(ddp_model, "no_sync", None)
                with contextlib.nullcontext() if sync or no_sync is None else no_sync():
                    t_fwd0 = time.perf_counter()
                    logits = ddp_model(inputs)
                    loss = loss_fn(logits.reshape(-1, cfg.vocab_size), targets.reshape(-1))
                    _sync_device(device)
                    t_fwd1 = time.perf_counter()

                    t_bwd0 = time.perf_counter()
                    (loss / accum).backward()
                    _sync_device(device)
                    t_bwd1 = time.perf_counter()

                fwd_us += (t_fwd1 - t_fwd0) * 1e6
                bwd_us += (t_bwd1 - t_bwd0) * 1e6
                suffix = f".{micro}" if accum > 1 else ""
                for name, cat, t0, t1 in (("FWD", "forward", t_fwd0, t_fwd1), ("BWD", "backward", t_bwd0, t_bwd1)):
                    trace_events.append(
                        {
                            "rank": rank,
                            "stream": "compute",
                            "name": f"{name} step {step_idx}{suffix}",
                            "category": cat,
                            "start_us": (t0 - run_t0) * 1e6,
                            "duration_us": (t1 - t0) * 1e6,
                            "bytes": 0,
                            "src_rank": -1,
                            "dst_rank": -1,
                            "chunk_id": step_idx,
                            "step_idx": step_idx,
                        }
                    )

            t_opt0 = time.perf_counter()
            optimizer.step()
            _sync_device(device)
            t_opt1 = time.perf_counter()

            opt_us = (t_opt1 - t_opt0) * 1e6
            step_us = (t_opt1 - step_t0) * 1e6

            step_comm = [c for c in comm_records if int(c["step"]) == step_idx]
            comm_us = sum(c["duration_us"] for c in step_comm)
            comm_bytes = sum(int(c["bytes"]) for c in step_comm)
            if comm_fused:
                param_bytes = param_count * 4
                shard_factor = (world_size - 1) / world_size
                if strategy == "zero2":
                    # ZeRO-2 ReduceScatters gradients, then AllGathers updated parameters.
                    events = (
                        ("ZeRO-2 ReduceScatter", "reducescatter", param_bytes * shard_factor),
                        ("ZeRO-2 AllGather", "allgather", param_bytes * shard_factor),
                    )
                    comm_bytes = int(2 * param_bytes * shard_factor)
                else:
                    # FULL_SHARD AllGathers parameters in forward and backward, then ReduceScatters gradients.
                    events = (
                        ("FSDP AllGather forward", "allgather", param_bytes * shard_factor),
                        ("FSDP AllGather backward", "allgather", param_bytes * shard_factor),
                        ("FSDP ReduceScatter", "reducescatter", param_bytes * shard_factor),
                    )
                    comm_bytes = int(3 * param_bytes * shard_factor)
                comm_us = 0.0
                for name, cat, nbytes in events:
                    step_comm.append({"step": float(step_idx), "start_us": (step_t0 - run_t0) * 1e6, "duration_us": 1.0, "bytes": float(nbytes)})
                    trace_events.append(
                        {
                            "rank": rank,
                            "stream": "comm_tx",
                            "name": f"{name} step {step_idx}",
                            "category": cat,
                            "start_us": (step_t0 - run_t0) * 1e6,
                            "duration_us": 0.0,
                            "bytes": int(nbytes),
                            "src_rank": rank,
                            "dst_rank": (rank + 1) % world_size,
                            "chunk_id": step_idx,
                            "step_idx": step_idx,
                        }
                    )


            for b_idx, c in enumerate([] if comm_fused else step_comm):
                trace_events.append(
                    {
                        "rank": rank,
                        "stream": "comm_tx",
                        "name": f"DDP AllReduce b{b_idx}",
                        "category": "allreduce",
                        "start_us": max(0.0, c["start_us"]),
                        "duration_us": c["duration_us"],
                        "bytes": int(c["bytes"]),
                        "src_rank": rank,
                        "dst_rank": (rank + 1) % world_size,
                        "chunk_id": b_idx,
                        "step_idx": step_idx,
                    }
                )
            trace_events.append(
                {
                    "rank": rank,
                    "stream": "optimizer",
                    "name": f"AdamW step {step_idx}",
                    "category": "optimizer",
                    "start_us": (t_opt0 - run_t0) * 1e6,
                    "duration_us": opt_us,
                    "bytes": 0,
                    "src_rank": -1,
                    "dst_rank": -1,
                    "chunk_id": step_idx,
                    "step_idx": step_idx,
                }
            )

            tokens_per_s = (cfg.batch_size * cfg.seq_len * world_size * accum) / max(step_us * 1e-6, 1e-9)
            step_metrics.append(
                {
                    "step": step_idx,
                    "loss": float(loss.detach().cpu().item()),
                    "forward_us": fwd_us,
                    "backward_us": bwd_us,
                    "comm_us": comm_us,
                    "comm_bytes": comm_bytes,
                    "optimizer_us": opt_us,
                    "step_time_us": step_us,
                    "tokens_per_second": tokens_per_s,
                }
            )

        report = {
            "rank": rank,
            "device": str(device),
            "param_count": param_count,
            "shard_param_count": shard_param_count,
            "strategy": strategy,
            "comm_fused": comm_fused,
            "step_metrics": step_metrics,
            "trace_events": trace_events,
        }
        reports = [report]
        if gather and world_size > 1:
            # Under torchrun each rank has its own temp dir, possibly on another host.
            reports = [None] * world_size  # type: ignore[list-item]
            dist.all_gather_object(reports, report)
        for rep in reports if (rank == 0 or not gather) else []:
            (Path(result_dir) / f"rank_{rep['rank']}.json").write_text(json.dumps(rep), encoding="utf-8")
    finally:
        if initialized_pg and dist.is_initialized():
            dist.destroy_process_group()


def run_distributed_ddp(
    cfg: DistRunConfig,
    trace_out: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Execute a real multi-rank PyTorch DDP training burst and collect unified telemetry."""
    backend = _resolve_backend(cfg.backend)
    if backend == "nccl" and not torch.cuda.is_available():
        backend = "gloo"

    with tempfile.TemporaryDirectory(prefix="firefly_ddp_") as tmpdir:
        if cfg.world_size == 1:
            _worker_main(0, 1, backend, "env://", cfg, tmpdir)
        else:
            store_file = Path(tmpdir) / "ddp_store"
            init_method = store_file.resolve().as_uri()
            mp.spawn(
                _worker_main,
                args=(cfg.world_size, backend, init_method, cfg, tmpdir),
                nprocs=cfg.world_size,
                join=True,
            )

        rank_reports = [
            json.loads((Path(tmpdir) / f"rank_{r}.json").read_text(encoding="utf-8"))
            for r in range(cfg.world_size)
        ]

    return _summarize(cfg, backend, rank_reports, trace_out)


def _summarize(
    cfg: DistRunConfig,
    backend: str,
    rank_reports: list[dict[str, Any]],
    trace_out: Optional[Union[str, Path]],
) -> dict[str, Any]:
    all_events: list[dict[str, Any]] = []
    for rep in rank_reports:
        all_events.extend(rep["trace_events"])
    all_events.sort(key=lambda e: (e["start_us"], e["rank"]))

    rank0_steps = rank_reports[0]["step_metrics"]
    avg_step_us = sum(s["step_time_us"] for s in rank0_steps) / max(len(rank0_steps), 1)
    avg_comm_us = sum(s["comm_us"] for s in rank0_steps) / max(len(rank0_steps), 1)
    avg_tps = sum(s["tokens_per_second"] for s in rank0_steps) / max(len(rank0_steps), 1)
    total_comm_bytes = sum(s["comm_bytes"] for s in rank0_steps)

    summary = {
        "world_size": cfg.world_size,
        "backend": backend,
        "device": rank_reports[0]["device"],
        "param_count": rank_reports[0]["param_count"],
        "model_dim": cfg.model_dim,
        "layers": cfg.layers,
        "steps": cfg.steps,
        "grad_accum_steps": cfg.grad_accum_steps,
        "comm_dtype": cfg.comm_dtype,
        "zero1": cfg.zero1,
        "activation_checkpointing": cfg.activation_checkpointing,
        "strategy": rank_reports[0].get("strategy", cfg.strategy),
        "shard_param_count": rank_reports[0].get("shard_param_count", rank_reports[0]["param_count"]),
        "comm_fused": rank_reports[0].get("comm_fused", False),
        "avg_step_time_us": avg_step_us,
        "avg_comm_time_us": avg_comm_us,
        "avg_tokens_per_second": avg_tps,
        "total_comm_bytes": total_comm_bytes,
        "step_metrics": rank0_steps,
        "trace_events": all_events,
    }

    if trace_out is not None:
        out_file = Path(trace_out)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(events_to_chrome_trace_json(all_events), encoding="utf-8")
        summary["trace_out"] = str(out_file)

    return summary


def add_training_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--grad-accum", type=int, default=1, help="micro-batches per optimizer step")
    parser.add_argument("--comm-dtype", default="fp32", choices=["fp32", "bf16"])
    parser.add_argument("--bucket-cap-mb", type=float, default=25.0)
    parser.add_argument("--zero1", action="store_true", help="shard optimizer state across ranks")
    parser.add_argument("--checkpoint", action="store_true", help="enable activation checkpointing")
    parser.add_argument("--strategy", default="ddp", choices=["ddp", "zero2", "fsdp"], help="DDP, ZeRO-2, or FSDP FULL_SHARD")


def training_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "grad_accum_steps": args.grad_accum,
        "comm_dtype": args.comm_dtype,
        "bucket_cap_mb": args.bucket_cap_mb,
        "zero1": args.zero1,
        "activation_checkpointing": args.checkpoint,
        "strategy": args.strategy,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Firefly Distributed PyTorch DDP Telemetry Runner")
    parser.add_argument("--world-size", type=int, default=int(os.environ.get("WORLD_SIZE", "2")))
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "gloo", "nccl"])
    parser.add_argument("--model-dim", type=int, default=192)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    add_training_args(parser)
    parser.add_argument("--trace-out", type=str, default=None)
    args = parser.parse_args()

    cfg = DistRunConfig(
        world_size=args.world_size,
        backend=args.backend,
        model_dim=args.model_dim,
        layers=args.layers,
        num_heads=args.num_heads,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        steps=args.steps,
        lr=args.lr,
        **training_kwargs(args),
    )

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        backend = _resolve_backend(cfg.backend)
        with tempfile.TemporaryDirectory(prefix="firefly_torchrun_") as tmpdir:
            cfg.world_size = world_size
            _worker_main(rank, world_size, backend, "env://", cfg, tmpdir, gather=True)
            if rank == 0:
                reports = [
                    json.loads((Path(tmpdir) / f"rank_{r}.json").read_text(encoding="utf-8"))
                    for r in range(world_size)
                ]
                summary = _summarize(cfg, backend, reports, args.trace_out)
                print(json.dumps({k: v for k, v in summary.items() if k != "trace_events"}, indent=2))
    else:
        summary = run_distributed_ddp(cfg, trace_out=args.trace_out)
        print(
            json.dumps(
                {
                    k: v
                    for k, v in summary.items()
                    if k != "trace_events"
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
