"""Pydantic v2 request and response schemas for the Firefly telemetry API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

GpuSkuName = Literal[
    "H100_SXM5_80GB",
    "A100_SXM4_80GB",
    "L40S_48GB",
    "RTX_4090_24GB",
    "SimulatedCPU",
    "H200_SXM_141GB",
    "B200_180GB",
]

InterconnectName = Literal[
    "NVLink4",
    "NVLink3",
    "PCIeGen5",
    "PCIeGen4",
    "InfiniBandNDR",
    "RoCEv2",
    "SharedMemory",
    "NVLink5",
    "InfiniBandXDR",
]

CollectiveAlgoName = Literal["RingAllReduce", "RecursiveHalvingDoubling", "HierarchicalAllReduce", "Auto"]
CollectiveOpName = Literal["AllReduce", "AllGather", "ReduceScatter", "AllToAll"]
ShardingStrategyName = Literal["DDP", "ZeRO1", "ZeRO2", "ZeRO3_FSDP"]


class ClusterPreset(BaseModel):
    id: str
    label: str
    world_size: int
    gpus_per_node: int
    gpu_sku: GpuSkuName
    intra_node_link: InterconnectName
    inter_node_link: InterconnectName
    description: str


class CollectiveRunRequest(BaseModel):
    world_size: int = Field(default=8, ge=1, le=64)
    num_elements: int = Field(default=262144, ge=1, le=16_777_216)
    op: CollectiveOpName = "AllReduce"
    algorithm: CollectiveAlgoName = "RingAllReduce"
    gpu_sku: GpuSkuName = "H100_SXM5_80GB"
    gpus_per_node: int = Field(default=8, ge=1, le=64)
    intra_node_link: InterconnectName = "NVLink4"
    inter_node_link: InterconnectName = "InfiniBandNDR"


class BandwidthSweepRequest(BaseModel):
    world_size: int = Field(default=8, ge=2, le=128)
    gpus_per_node: int = Field(default=8, ge=1, le=64)
    gpu_sku: GpuSkuName = "H100_SXM5_80GB"
    intra_node_link: InterconnectName = "NVLink4"
    inter_node_link: InterconnectName = "InfiniBandNDR"
    message_sizes_bytes: list[int] | None = None


class TrainingSimRequest(BaseModel):
    model_params_billions: float = Field(default=7.0, gt=0.001, le=2000.0)
    num_layers: int = Field(default=32, ge=1, le=256)
    hidden_dim: int = Field(default=4096, ge=64, le=32768)
    num_heads: int = Field(default=32, ge=1, le=256)
    seq_len: int = Field(default=2048, ge=16, le=131072)
    micro_batch_size: int = Field(default=2, ge=1, le=256)
    num_micro_batches: int = Field(default=8, ge=1, le=256)
    dp_size: int = Field(default=4, ge=1, le=256)
    tp_size: int = Field(default=1, ge=1, le=64)
    pp_size: int = Field(default=2, ge=1, le=64)
    strategy: ShardingStrategyName = "ZeRO2"
    collective_algo: CollectiveAlgoName = "RingAllReduce"
    activation_checkpointing: bool = True
    mixed_precision_bf16: bool = True
    overlap_comm_backward: bool = True
    pipeline_schedule: Literal["GPipe", "1F1B", "Interleaved1F1B"] = "1F1B"
    virtual_pipeline_stages: int = Field(default=1, ge=1, le=8)
    gpu_sku: GpuSkuName = "H100_SXM5_80GB"
    gpus_per_node: int = Field(default=8, ge=1, le=64)
    intra_node_link: InterconnectName = "NVLink4"
    inter_node_link: InterconnectName = "InfiniBandNDR"


class DistRunRequest(BaseModel):
    world_size: int = Field(default=2, ge=1, le=8)
    backend: Literal["auto", "gloo", "nccl"] = "auto"
    model_dim: int = Field(default=192, ge=32, le=2048)
    layers: int = Field(default=3, ge=1, le=24)
    num_heads: int = Field(default=4, ge=1, le=32)
    seq_len: int = Field(default=48, ge=8, le=1024)
    batch_size: int = Field(default=8, ge=1, le=128)
    steps: int = Field(default=5, ge=1, le=50)
    lr: float = Field(default=1e-3, gt=0.0, le=1.0)
    grad_accum_steps: int = Field(default=1, ge=1, le=16)
    comm_dtype: Literal["fp32", "bf16"] = "fp32"
    bucket_cap_mb: float = Field(default=25.0, gt=0.0, le=512.0)
    zero1: bool = False
    activation_checkpointing: bool = False
    strategy: Literal["ddp", "zero2", "fsdp"] = "ddp"


class CudaBenchRequest(BaseModel):
    num_elements: int = Field(default=1_048_576, ge=1024, le=67_108_864)
    num_virtual_ranks: int = Field(default=8, ge=2, le=64)
    matrix_dim: int = Field(default=512, ge=32, le=4096)


class TraceExportRequest(BaseModel):
    events: list[dict]


class KernelSuiteRequest(BaseModel):
    gemm_dim: int = Field(default=1024, ge=16, le=4096)
    rows: int = Field(default=4096, ge=1, le=16384)
    cols: int = Field(default=4096, ge=16, le=8192)
    iterations: int = Field(default=10, ge=1, le=100)
    prefer_cuda: bool = True


class _ClusterRequest(BaseModel):
    gpu_sku: GpuSkuName = "H100_SXM5_80GB"
    gpus_per_node: int = Field(default=8, ge=1, le=72)
    intra_node_link: InterconnectName = "NVLink4"
    inter_node_link: InterconnectName = "InfiniBandNDR"
    model_params_billions: float = Field(default=70.6, gt=0.01, le=2000.0)
    num_layers: int = Field(default=80, ge=1, le=256)
    hidden_dim: int = Field(default=8192, ge=64, le=32768)
    num_heads: int = Field(default=64, ge=1, le=256)
    usd_per_gpu_hour: float | None = Field(default=None, gt=0.0, le=100.0)


class PlanRequest(_ClusterRequest):
    num_gpus: int = Field(default=64, ge=1, le=512)
    seq_len: int = Field(default=4096, ge=128, le=131072)
    global_batch_size: int = Field(default=512, ge=1, le=65536)
    max_pp: int = Field(default=16, ge=1, le=64)
    memory_fraction: float = Field(default=0.9, gt=0.1, le=1.0)
    train_tokens_billions: float = Field(default=2000.0, gt=0.0, le=1e6)
    top_k: int = Field(default=10, ge=1, le=50)


class MoeRequest(_ClusterRequest):
    num_layers: int = Field(default=32, ge=1, le=256)
    hidden_dim: int = Field(default=4096, ge=64, le=32768)
    num_experts: int = Field(default=8, ge=1, le=256)
    top_k: int = Field(default=2, ge=1, le=16)
    expert_parallel: int = Field(default=8, ge=1, le=256)
    expert_ffn_dim: int = Field(default=14336, ge=64, le=131072)
    micro_batch_size: int = Field(default=2, ge=1, le=256)
    seq_len: int = Field(default=4096, ge=16, le=131072)
    mixed_precision_bf16: bool = True
    capacity_factor: float = Field(default=1.25, ge=0.5, le=4.0)
    memory_fraction: float = Field(default=0.9, gt=0.1, le=1.0)


class ContextParallelRequest(_ClusterRequest):
    num_kv_heads: int = Field(default=8, ge=1, le=256)
    context_parallel: int = Field(default=8, ge=1, le=128)
    algorithm: Literal["ring", "ulysses"] = "ring"
    micro_batch_size: int = Field(default=1, ge=1, le=256)
    seq_len: int = Field(default=32768, ge=16, le=1_048_576)
    memory_fraction: float = Field(default=0.9, gt=0.1, le=1.0)


class SequenceParallelRequest(_ClusterRequest):
    tensor_parallel: int = Field(default=8, ge=1, le=64)
    sequence_parallel: bool = True
    micro_batch_size: int = Field(default=1, ge=1, le=256)
    seq_len: int = Field(default=8192, ge=16, le=131072)
    memory_fraction: float = Field(default=0.9, gt=0.1, le=1.0)


class CheckpointRequest(BaseModel):
    model_params_billions: float = Field(default=70.6, gt=0.01, le=2000.0)
    weight_dtype: Literal["bf16", "fp32"] = "bf16"
    include_optimizer: bool = True
    world_size: int = Field(default=64, ge=1, le=4096)
    sharded: bool = True
    storage_gbps: float = Field(default=25.0, gt=0.1, le=1000.0)
    step_time_s: float = Field(default=1.5, gt=0.001, le=3600.0)
    checkpoint_every_steps: int = Field(default=100, ge=1, le=100000)
    async_write: bool = True


class HsdpRequest(_ClusterRequest):
    world_size: int = Field(default=64, ge=1, le=1024)
    shard_group_size: int = Field(default=8, ge=1, le=256)
    micro_batch_size: int = Field(default=1, ge=1, le=256)
    seq_len: int = Field(default=4096, ge=16, le=131072)
    memory_fraction: float = Field(default=0.9, gt=0.1, le=1.0)


class Fp8TrainingRequest(_ClusterRequest):
    world_size: int = Field(default=8, ge=1, le=1024)
    keep_bf16_master: bool = True
    micro_batch_size: int = Field(default=1, ge=1, le=256)
    seq_len: int = Field(default=4096, ge=16, le=131072)
    memory_fraction: float = Field(default=0.9, gt=0.1, le=1.0)


class OffloadRequest(_ClusterRequest):
    world_size: int = Field(default=8, ge=1, le=1024)
    target: Literal["none", "cpu", "nvme"] = "cpu"
    offload_gradients: bool = True
    micro_batch_size: int = Field(default=1, ge=1, le=256)
    seq_len: int = Field(default=4096, ge=16, le=131072)
    cpu_bandwidth_gbps: float = Field(default=32.0, gt=0.1, le=256.0)
    nvme_bandwidth_gbps: float = Field(default=7.0, gt=0.1, le=64.0)
    nvme_resident_fraction: float = Field(default=0.1, gt=0.0, le=1.0)
    compute_step_s: float = Field(default=1.5, gt=0.001, le=3600.0)
    memory_fraction: float = Field(default=0.9, gt=0.1, le=1.0)


class LoraRequest(_ClusterRequest):
    num_kv_heads: int = Field(default=8, ge=1, le=256)
    ffn_dim: int = Field(default=0, ge=0, le=131072)
    rank: int = Field(default=16, ge=1, le=256)
    base_dtype: Literal["bf16", "fp32", "nf4"] = "nf4"
    adapt_attention: bool = True
    adapt_mlp: bool = True
    world_size: int = Field(default=1, ge=1, le=1024)
    shard_frozen: bool = False
    checkpoint_optimizer: bool = True
    memory_fraction: float = Field(default=0.9, gt=0.1, le=1.0)


class InferenceRequest(_ClusterRequest):
    num_kv_heads: int = Field(default=8, ge=1, le=256)
    tp_size: int = Field(default=4, ge=1, le=64)
    weight_dtype: Literal["bf16", "fp8", "int4"] = "bf16"
    kv_dtype: Literal["bf16", "fp8"] = "bf16"
    batch_size: int = Field(default=32, ge=1, le=4096)
    prompt_tokens: int = Field(default=2048, ge=1, le=131072)
    output_tokens: int = Field(default=512, ge=1, le=32768)
    tpot_slo_ms: float = Field(default=50.0, gt=0.0, le=10000.0)
    memory_fraction: float = Field(default=0.9, gt=0.1, le=1.0)
    kv_allocator: Literal["contiguous", "paged"] = "contiguous"
    max_seq_len: int = Field(default=8192, ge=16, le=131072)
    page_size: int = Field(default=16, ge=1, le=256)
    continuous_batching: bool = False
    speculative_tokens: int = Field(default=0, ge=0, le=16)
    draft_acceptance: float = Field(default=0.7, ge=0.0, le=1.0)
    draft_cost_ratio: float = Field(default=0.15, gt=0.0, le=1.0)
    prefix_cache_hit_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    disaggregated: bool = False
    prefill_gpus: int = Field(default=4, ge=1, le=64)
    decode_gpus: int = Field(default=4, ge=1, le=64)
