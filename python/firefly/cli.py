"""Firefly CLI entrypoint for launching the Observatory server or running benchmarks."""

from __future__ import annotations

import argparse
import json
import os

import uvicorn

from .dist_runner import DistRunConfig, add_training_args, run_distributed_ddp, training_kwargs
from .engine import run_collective, run_kernels, simulate_training
from .checkpoint import estimate_checkpoint
from .context_parallel import estimate_context_parallel
from .inference import estimate_inference
from .sequence_parallel import estimate_sequence_parallel
from .lora import estimate_lora
from .moe import estimate_expert_parallel
from .fp8_training import estimate_fp8_training
from .hsdp import estimate_hsdp
from .offload import estimate_offload
from .planner import MODEL_PRESETS, plan_parallelism
from .schemas import (
    CollectiveRunRequest,
    InferenceRequest,
    LoraRequest,
    KernelSuiteRequest,
    CheckpointRequest,
    ContextParallelRequest,
    SequenceParallelRequest,
    MoeRequest,
    Fp8TrainingRequest,
    HsdpRequest,
    OffloadRequest,
    PlanRequest,
    TrainingSimRequest,
)


def _model_fields(model_id: str) -> dict:
    m = MODEL_PRESETS[model_id]
    return {
        "model_params_billions": m.params_b,
        "num_layers": m.layers,
        "hidden_dim": m.hidden,
        "num_heads": m.heads,
    }


def serve_options() -> dict[str, object]:
    return {
        "proxy_headers": os.environ.get("FIREFLY_PROXY_HEADERS", "1") != "0",
        "forwarded_allow_ips": os.environ.get("FIREFLY_FORWARDED_ALLOW_IPS", "127.0.0.1"),
        "timeout_graceful_shutdown": 15,
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="firefly", description="Firefly GPU AI Infrastructure CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Start the Firefly FastAPI + WebSocket Observatory server")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8080)

    bench_p = sub.add_parser("bench", help="Run measured collective, kernel, DDP/ZeRO-2/FSDP, and API benchmarks")
    bench_p.add_argument("--quick", action="store_true", help="smaller sizes for CI smoke runs")
    bench_p.add_argument("--out", default=None, help="write JSON results to this path")

    col_p = sub.add_parser("collective", help="Run a C++20 multithreaded AllReduce benchmark")
    col_p.add_argument("--world-size", type=int, default=8)
    col_p.add_argument("--elements", type=int, default=262144)
    col_p.add_argument("--gpus-per-node", type=int, default=8)
    col_p.add_argument(
        "--op",
        default="AllReduce",
        choices=["AllReduce", "AllGather", "ReduceScatter", "AllToAll"],
    )
    col_p.add_argument(
        "--algo",
        default="RingAllReduce",
        choices=["RingAllReduce", "RecursiveHalvingDoubling", "HierarchicalAllReduce", "Auto"],
    )
    col_p.add_argument("--gpu", default="H100_SXM5_80GB")

    sim_p = sub.add_parser("simulate", help="Simulate 3D parallelism memory, 1F1B pipeline, and Roofline")
    sim_p.add_argument("--params-b", type=float, default=7.0)
    sim_p.add_argument("--dp", type=int, default=4)
    sim_p.add_argument("--tp", type=int, default=1)
    sim_p.add_argument("--pp", type=int, default=2)
    sim_p.add_argument("--strategy", default="ZeRO2", choices=["DDP", "ZeRO1", "ZeRO2", "ZeRO3_FSDP"])
    sim_p.add_argument("--schedule", default="1F1B", choices=["GPipe", "1F1B", "Interleaved1F1B"])
    sim_p.add_argument("--virtual-stages", type=int, default=1)
    sim_p.add_argument("--gpu", default="H100_SXM5_80GB")

    ddp_p = sub.add_parser("ddp", help="Run a real multi-process PyTorch DDP, ZeRO-2, or FSDP micro-Transformer")
    ddp_p.add_argument("--world-size", type=int, default=2)
    ddp_p.add_argument("--backend", default="auto", choices=["auto", "gloo", "nccl"])
    ddp_p.add_argument("--steps", type=int, default=5)
    ddp_p.add_argument("--trace-out", default=None)
    add_training_args(ddp_p)

    ker_p = sub.add_parser("kernels", help="Benchmark GEMM and fused Transformer kernels")
    ker_p.add_argument("--gemm-dim", type=int, default=1024)
    ker_p.add_argument("--cpu", action="store_true", help="force the host implementation")

    plan_p = sub.add_parser("plan", help="Search for the fastest 3D parallelism layout")
    plan_p.add_argument("--model", default="llama3-70b", choices=sorted(MODEL_PRESETS))
    plan_p.add_argument("--gpus", type=int, default=64)
    plan_p.add_argument("--gpu", default="H100_SXM5_80GB")
    plan_p.add_argument("--batch", type=int, default=512)

    inf_p = sub.add_parser("infer", help="Estimate LLM serving latency, throughput, and cost")
    inf_p.add_argument("--model", default="llama3-70b", choices=sorted(MODEL_PRESETS))
    inf_p.add_argument("--gpu", default="H100_SXM5_80GB")
    inf_p.add_argument("--tp", type=int, default=4)
    inf_p.add_argument("--dtype", default="bf16", choices=["bf16", "fp8", "int4"])
    inf_p.add_argument("--batch", type=int, default=32)
    inf_p.add_argument("--paged-kv", action="store_true")
    inf_p.add_argument("--continuous-batching", action="store_true")
    inf_p.add_argument("--speculative-tokens", type=int, default=0)
    inf_p.add_argument("--prefix-hit-rate", type=float, default=0.0)
    inf_p.add_argument("--disaggregated", action="store_true")
    inf_p.add_argument("--prefill-gpus", type=int, default=4)
    inf_p.add_argument("--decode-gpus", type=int, default=4)

    moe_p = sub.add_parser("moe", help="Estimate expert-parallel MoE AllToAll and expert memory")
    moe_p.add_argument("--experts", type=int, default=8)
    moe_p.add_argument("--top-k", type=int, default=2)
    moe_p.add_argument("--ep", type=int, default=8)
    moe_p.add_argument("--gpu", default="H100_SXM5_80GB")
    moe_p.add_argument("--seq-len", type=int, default=4096)

    cp_p = sub.add_parser("context-parallel", help="Estimate ring-attention or Ulysses context parallelism")
    cp_p.add_argument("--cp", type=int, default=8)
    cp_p.add_argument("--algo", default="ring", choices=["ring", "ulysses"])
    cp_p.add_argument("--seq-len", type=int, default=32768)
    cp_p.add_argument("--gpu", default="H100_SXM5_80GB")

    sp_p = sub.add_parser("sequence-parallel", help="Estimate Megatron sequence-parallel activation sharding")
    sp_p.add_argument("--tp", type=int, default=8)
    sp_p.add_argument("--seq-len", type=int, default=8192)
    sp_p.add_argument("--gpu", default="H100_SXM5_80GB")
    sp_p.add_argument("--no-sp", action="store_true", help="price tensor parallel without sequence sharding")

    fp8_p = sub.add_parser("fp8-training", help="Estimate FP8 training memory and throughput")
    fp8_p.add_argument("--model", default="llama3-70b", choices=sorted(MODEL_PRESETS))
    fp8_p.add_argument("--world-size", type=int, default=8)
    fp8_p.add_argument("--gpu", default="H100_SXM5_80GB")
    fp8_p.add_argument("--no-master", action="store_true", help="omit the BF16 master weights")

    hsdp_p = sub.add_parser("hsdp", help="Estimate hybrid sharded data parallel layouts")
    hsdp_p.add_argument("--model", default="llama3-70b", choices=sorted(MODEL_PRESETS))
    hsdp_p.add_argument("--world-size", type=int, default=64)
    hsdp_p.add_argument("--shard-group-size", type=int, default=8)
    hsdp_p.add_argument("--gpu", default="H100_SXM5_80GB")

    off_p = sub.add_parser("offload", help="Estimate CPU or NVMe optimizer offload")
    off_p.add_argument("--model", default="llama3-70b", choices=sorted(MODEL_PRESETS))
    off_p.add_argument("--target", default="cpu", choices=["none", "cpu", "nvme"])
    off_p.add_argument("--world-size", type=int, default=8)
    off_p.add_argument("--gpu", default="H100_SXM5_80GB")

    lora_p = sub.add_parser("lora", help="Estimate LoRA or QLoRA training memory")
    lora_p.add_argument("--model", default="llama3-70b", choices=sorted(MODEL_PRESETS))
    lora_p.add_argument("--rank", type=int, default=16)
    lora_p.add_argument("--dtype", default="nf4", choices=["bf16", "fp32", "nf4"])
    lora_p.add_argument("--gpu", default="H100_SXM5_80GB")
    lora_p.add_argument("--world-size", type=int, default=1)
    lora_p.add_argument("--shard-frozen", action="store_true")

    ckpt_p = sub.add_parser("checkpoint", help="Estimate checkpoint size, save time, and step overhead")
    ckpt_p.add_argument("--params-b", type=float, default=70.6)
    ckpt_p.add_argument("--world-size", type=int, default=64)
    ckpt_p.add_argument("--storage-gbps", type=float, default=25.0)
    ckpt_p.add_argument("--every", type=int, default=100)
    ckpt_p.add_argument("--sync", action="store_true", help="block the training step on the write")

    args = parser.parse_args()

    if args.command == "serve":
        uvicorn.run(
            "firefly.server:app",
            host=args.host,
            port=args.port,
            reload=False,
            **serve_options(),
        )
    elif args.command == "bench":
        from .benchmarks import run_benchmarks

        res = run_benchmarks(quick=args.quick)
        payload = json.dumps(res, indent=2)
        if args.out:
            from pathlib import Path

            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(payload, encoding="utf-8")
        print(payload)
    elif args.command == "collective":
        res = run_collective(
            CollectiveRunRequest(
                world_size=args.world_size,
                gpus_per_node=args.gpus_per_node,
                num_elements=args.elements,
                op=args.op,
                algorithm=args.algo,
                gpu_sku=args.gpu,
            )
        )
        print(json.dumps({k: v for k, v in res.items() if k not in {"packets", "trace_events"}}, indent=2))
    elif args.command == "simulate":
        res = simulate_training(
            TrainingSimRequest(
                model_params_billions=args.params_b,
                dp_size=args.dp,
                tp_size=args.tp,
                pp_size=args.pp,
                strategy=args.strategy,
                pipeline_schedule=args.schedule,
                virtual_pipeline_stages=args.virtual_stages,
                gpu_sku=args.gpu,
            )
        )
        print(json.dumps({k: v for k, v in res.items() if k != "trace_events"}, indent=2))
    elif args.command == "kernels":
        res = run_kernels(KernelSuiteRequest(gemm_dim=args.gemm_dim, prefer_cuda=not args.cpu))
        print(json.dumps(res, indent=2))
    elif args.command == "plan":
        req = PlanRequest(num_gpus=args.gpus, gpu_sku=args.gpu, global_batch_size=args.batch, **_model_fields(args.model))
        print(json.dumps(plan_parallelism(req), indent=2))
    elif args.command == "infer":
        req = InferenceRequest(
            gpu_sku=args.gpu,
            tp_size=args.tp,
            weight_dtype=args.dtype,
            batch_size=args.batch,
            num_kv_heads=MODEL_PRESETS[args.model].kv_heads,
            kv_allocator="paged" if args.paged_kv else "contiguous",
            continuous_batching=args.continuous_batching,
            speculative_tokens=args.speculative_tokens,
            prefix_cache_hit_rate=args.prefix_hit_rate,
            disaggregated=args.disaggregated,
            prefill_gpus=args.prefill_gpus,
            decode_gpus=args.decode_gpus,
            **_model_fields(args.model),
        )
        print(json.dumps(estimate_inference(req), indent=2))
    elif args.command == "moe":
        req = MoeRequest(
            gpu_sku=args.gpu,
            num_experts=args.experts,
            top_k=args.top_k,
            expert_parallel=args.ep,
            seq_len=args.seq_len,
        )
        print(json.dumps(estimate_expert_parallel(req), indent=2))
    elif args.command == "context-parallel":
        req = ContextParallelRequest(
            gpu_sku=args.gpu,
            context_parallel=args.cp,
            algorithm=args.algo,
            seq_len=args.seq_len,
        )
        print(json.dumps(estimate_context_parallel(req), indent=2))
    elif args.command == "sequence-parallel":
        req = SequenceParallelRequest(
            gpu_sku=args.gpu,
            tensor_parallel=args.tp,
            sequence_parallel=not args.no_sp,
            seq_len=args.seq_len,
        )
        print(json.dumps(estimate_sequence_parallel(req), indent=2))
    elif args.command == "fp8-training":
        req = Fp8TrainingRequest(
            gpu_sku=args.gpu,
            world_size=args.world_size,
            keep_bf16_master=not args.no_master,
            **_model_fields(args.model),
        )
        print(json.dumps(estimate_fp8_training(req), indent=2))
    elif args.command == "hsdp":
        req = HsdpRequest(
            gpu_sku=args.gpu,
            world_size=args.world_size,
            shard_group_size=args.shard_group_size,
            **_model_fields(args.model),
        )
        print(json.dumps(estimate_hsdp(req), indent=2))
    elif args.command == "offload":
        req = OffloadRequest(
            gpu_sku=args.gpu,
            target=args.target,
            world_size=args.world_size,
            **_model_fields(args.model),
        )
        print(json.dumps(estimate_offload(req), indent=2))
    elif args.command == "lora":
        req = LoraRequest(
            gpu_sku=args.gpu,
            rank=args.rank,
            base_dtype=args.dtype,
            world_size=args.world_size,
            shard_frozen=args.shard_frozen,
            num_kv_heads=MODEL_PRESETS[args.model].kv_heads,
            **_model_fields(args.model),
        )
        print(json.dumps(estimate_lora(req), indent=2))
    elif args.command == "checkpoint":
        req = CheckpointRequest(
            model_params_billions=args.params_b,
            world_size=args.world_size,
            storage_gbps=args.storage_gbps,
            checkpoint_every_steps=args.every,
            async_write=not args.sync,
        )
        print(json.dumps(estimate_checkpoint(req), indent=2))
    elif args.command == "ddp":
        res = run_distributed_ddp(
            DistRunConfig(world_size=args.world_size, backend=args.backend, steps=args.steps, **training_kwargs(args)),
            trace_out=args.trace_out,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "trace_events"}, indent=2))


if __name__ == "__main__":
    main()
