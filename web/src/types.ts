export type CollectiveAlgo = "RingAllReduce" | "RecursiveHalvingDoubling" | "HierarchicalAllReduce" | "Auto";
export type CollectiveOp = "AllReduce" | "AllGather" | "ReduceScatter" | "AllToAll";

export interface ClusterPreset {
  id: string;
  label: string;
  world_size: number;
  gpus_per_node: number;
  gpu_sku: string;
  intra_node_link: string;
  inter_node_link: string;
  description: string;
}

export interface TraceEvent {
  rank: number;
  stream: string;
  name: string;
  category: string;
  start_us: number;
  duration_us: number;
  bytes: number;
  src_rank: number;
  dst_rank: number;
  chunk_id: number;
  step_idx: number;
}

export interface CollectivePacket {
  round: number;
  phase: "reduce_scatter" | "all_gather" | string;
  src_rank: number;
  dst_rank: number;
  chunk_id: number;
  bytes: number;
  start_us: number;
  duration_us: number;
  link_kind: string;
  link_bandwidth_gbps: number;
}

export interface LinkSpec {
  src_rank: number;
  dst_rank: number;
  kind: string;
  bandwidth_gbps: number;
  latency_us: number;
}

export interface GpuSpec {
  name: string;
  vram_gb: number;
  fp16_tflops: number;
  fp32_tflops: number;
  hbm_bandwidth_gbps: number;
}

export interface CollectiveRunResult {
  op: string;
  algorithm: string;
  world_size: number;
  tensor_elements: number;
  tensor_bytes: number;
  wall_time_us: number;
  simulated_time_us: number;
  algbw_gbps: number;
  busbw_gbps: number;
  max_abs_error: number;
  passed_verification: boolean;
  packets: CollectivePacket[];
  trace_events: TraceEvent[];
  topology: {
    world_size: number;
    gpus_per_node: number;
    gpu: GpuSpec;
    links: LinkSpec[];
  };
}

export interface BandwidthSweepPoint {
  bytes: number;
  ring_time_us: number;
  ring_algbw_gbps: number;
  ring_busbw_gbps: number;
  tree_time_us: number;
  tree_algbw_gbps: number;
  tree_busbw_gbps: number;
  hier_time_us: number;
  hier_algbw_gbps: number;
  hier_busbw_gbps: number;
  best_algorithm: string;
}

export interface BandwidthSweepResult {
  world_size: number;
  gpu_sku: string;
  intra_node_link: string;
  inter_node_link: string;
  points: BandwidthSweepPoint[];
}

export interface MemoryBreakdown {
  strategy: string;
  weights_gb: number;
  gradients_gb: number;
  optimizer_states_gb: number;
  activations_gb: number;
  comm_buffers_gb: number;
  total_gb: number;
  vram_capacity_gb: number;
  fits_in_vram: boolean;
  headroom_gb: number;
  comm_volume_gb_per_step: number;
}

export interface RooflinePoint {
  label: string;
  arithmetic_intensity_flop_per_byte: number;
  achieved_tflops: number;
  peak_tflops: number;
  ridge_point_flop_per_byte: number;
  regime: string;
}

export interface TrainingSimResult {
  memory: MemoryBreakdown;
  strategy_comparisons: MemoryBreakdown[];
  roofline: RooflinePoint;
  forward_time_us: number;
  backward_time_us: number;
  comm_time_us: number;
  exposed_comm_time_us: number;
  optimizer_time_us: number;
  bubble_time_us: number;
  total_step_time_us: number;
  pipeline_bubble_fraction: number;
  pipeline_schedule: string;
  mfu_percent: number;
  tokens_per_second: number;
  trace_events: TraceEvent[];
  topology: {
    world_size: number;
    gpus_per_node: number;
    gpu: GpuSpec;
  };
}

export interface DistStepSummary {
  step: number;
  loss: number;
  forward_us: number;
  backward_us: number;
  comm_us: number;
  optimizer_us: number;
  step_time_us: number;
  comm_bytes: number;
  tokens_per_second: number;
}

export interface DistRunResult {
  backend: string;
  world_size: number;
  device: string;
  param_count: number;
  steps: number;
  avg_step_time_us: number;
  avg_comm_time_us: number;
  avg_tokens_per_second: number;
  total_comm_bytes: number;
  strategy?: string;
  shard_param_count?: number;
  comm_fused?: boolean;
  step_metrics: DistStepSummary[];
  trace_events: TraceEvent[];
}

export interface ClusterConfig {
  gpu_sku: string;
  gpus_per_node: number;
  intra_node_link: string;
  inter_node_link: string;
}

export interface ModelPreset {
  id: string;
  label: string;
  params_b: number;
  layers: number;
  hidden: number;
  heads: number;
  kv_heads: number;
}

export interface PlanCandidate {
  dp_size: number;
  tp_size: number;
  pp_size: number;
  strategy: "DDP" | "ZeRO1" | "ZeRO2" | "ZeRO3_FSDP";
  strategy_label: string;
  micro_batch_size: number;
  num_micro_batches: number;
  activation_checkpointing: boolean;
  memory_gb: number;
  mfu_percent: number;
  tokens_per_second: number;
  step_time_ms: number;
  exposed_comm_ms: number;
  bubble_fraction: number;
  usd_per_billion_tokens: number;
}

export interface PlanResult {
  num_gpus: number;
  gpu_name: string;
  memory_budget_gb: number;
  usd_per_gpu_hour: number;
  evaluated: number;
  feasible: number;
  min_memory_gb: number | null;
  search_ms: number;
  best: PlanCandidate | null;
  projection: { train_hours: number; gpu_hours: number; cost_usd: number } | null;
  candidates: PlanCandidate[];
}

export interface InferencePoint {
  batch_size: number;
  fits: boolean;
  ttft_ms: number;
  kv_transfer_ms: number;
  tpot_ms: number;
  e2e_latency_s: number;
  tokens_per_second: number;
  tokens_per_second_per_user: number;
  kv_cache_gb_per_gpu: number;
  decode_intensity: number;
  usd_per_million_tokens: number;
  meets_slo: boolean;
}

export interface InferenceResult {
  gpu_name: string;
  tp_size: number;
  weights_gb_per_gpu: number;
  overhead_gb_per_gpu: number;
  capacity_gb_per_gpu: number;
  kv_budget_gb_per_gpu: number;
  kv_bytes_per_token: number;
  max_batch_size: number;
  kv_allocator: string;
  reserved_tokens: number;
  continuous_batching: boolean;
  batch_efficiency: number;
  speculative_tokens: number;
  speculative_speedup: number;
  prefix_cache_hit_rate: number;
  cached_prompt_tokens: number;
  uncached_prompt_tokens: number;
  disaggregated: boolean;
  prefill_gpus: number;
  decode_gpus: number;
  billed_gpus: number;
  kv_transfer_tokens: number;
  kv_transfer_bytes_per_seq: number;
  kv_transfer_link: string | null;
  kv_transfer_bandwidth_gbps: number;
  ridge_point: number;
  decode_regime: string;
  current: InferencePoint;
  recommended: InferencePoint | null;
  sweep: InferencePoint[];
}

export interface LoraResult {
  gpu_name: string;
  adapter_params: number;
  adapter_params_millions: number;
  trainable_fraction: number;
  frozen_gb: number;
  adapter_weights_gb: number;
  adapter_optimizer_gb: number;
  runtime_overhead_gb: number;
  total_gb: number;
  full_finetune_gb: number;
  memory_savings: number;
  checkpoint_gb: number;
  fits_in_vram: boolean;
  full_finetune_fits: boolean;
  vram_gb: number;
  capacity_gb: number;
  base_dtype: string;
  rank: number;
  world_size: number;
  shard_frozen: boolean;
  qlora: boolean;
}

export interface CheckpointResult {
  weight_gb: number;
  optimizer_gb: number;
  checkpoint_gb: number;
  bytes_per_rank_gb: number;
  save_s: number;
  load_s: number;
  exposed_save_s: number;
  overhead_fraction: number;
  uninterrupted_overhead_fraction: number;
  async_write: boolean;
  async_hidden: boolean;
  storage_gbps: number;
  world_size: number;
  sharded: boolean;
}

export interface Fp8TrainingResult {
  gpu_name: string;
  fp8_native: boolean;
  world_size: number;
  keep_bf16_master: boolean;
  bf16_memory_gb: number;
  fp8_memory_gb: number;
  memory_savings: number;
  weight_bytes_saved_gb: number;
  bf16_step_ms: number;
  fp8_step_ms: number;
  throughput_speedup: number;
  bf16_tokens_per_s: number;
  fp8_tokens_per_s: number;
  fits_in_vram: boolean;
  bf16_fits_in_vram: boolean;
  vram_gb: number;
}

export interface HsdpResult {
  gpu_name: string;
  world_size: number;
  shard_group_size: number;
  replica_groups: number;
  params_per_rank: number;
  gpu_memory_gb: number;
  fsdp_gpu_memory_gb: number;
  ddp_gpu_memory_gb: number;
  intra_link: string;
  inter_link: string;
  fsdp_comm_ms: number;
  replica_comm_ms: number;
  comm_ms: number;
  compute_ms: number;
  step_ms: number;
  fits_in_vram: boolean;
  vram_gb: number;
  bottleneck: string;
}

export interface OffloadResult {
  gpu_name: string;
  target: string;
  world_size: number;
  params_per_rank: number;
  gpu_memory_gb: number;
  baseline_gpu_memory_gb: number;
  gpu_savings: number;
  host_memory_gb: number;
  nvme_memory_gb: number;
  transfer_bytes: number;
  transfer_bandwidth_gbps: number;
  transfer_ms: number;
  compute_step_ms: number;
  step_ms: number;
  fits_in_vram: boolean;
  vram_gb: number;
  bottleneck: string;
}

export interface SequenceParallelResult {
  gpu_name: string;
  tensor_parallel: number;
  sequence_parallel: boolean;
  seq_len: number;
  local_seq: number;
  collectives_per_layer: number;
  comm_bytes: number;
  link_bandwidth_gbps: number;
  link_latency_us: number;
  step_compute_us: number;
  step_comm_us: number;
  overlapped_step_us: number;
  serialized_step_us: number;
  activation_gb: number;
  baseline_activation_gb: number;
  activation_savings: number;
  fits_in_vram: boolean;
  vram_gb: number;
  bottleneck: string;
  overlap_efficiency: number;
}

export interface ContextParallelResult {
  gpu_name: string;
  algorithm: string;
  context_parallel: number;
  seq_len: number;
  local_seq: number;
  ring_hops: number;
  comm_bytes: number;
  link_bandwidth_gbps: number;
  link_latency_us: number;
  attn_tflops: number;
  global_attn_tflops: number;
  step_compute_us: number;
  step_comm_us: number;
  overlapped_step_us: number;
  serialized_step_us: number;
  activation_gb: number;
  baseline_activation_gb: number;
  activation_savings: number;
  fits_in_vram: boolean;
  vram_gb: number;
  bottleneck: string;
  overlap_efficiency: number;
}

export interface MoeResult {
  gpu_name: string;
  experts_per_rank: number;
  expert_params_billions: number;
  active_params_billions: number;
  expert_weights_gb: number;
  dispatch_bytes: number;
  alltoall_time_us: number;
  expert_compute_us: number;
  step_comm_us: number;
  step_compute_us: number;
  tokens_per_expert: number;
  capacity_tokens: number;
  capacity_factor: number;
  fits_capacity: boolean;
  bottleneck: string;
  fits_in_vram: boolean;
  vram_gb: number;
}

export interface KernelResult {
  id: string;
  name: string;
  technique: string;
  device: string;
  shape: string;
  time_ms: number;
  gflops: number;
  bandwidth_gbps: number;
  arithmetic_intensity: number;
  max_abs_error: number;
  verified: boolean;
}

export interface KernelSuiteResult {
  device: string;
  device_name: string;
  results: KernelResult[];
}
