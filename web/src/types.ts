export type CollectiveAlgo = "RingAllReduce" | "RecursiveHalvingDoubling" | "HierarchicalAllReduce" | "Auto";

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
  step_metrics: DistStepSummary[];
  trace_events: TraceEvent[];
}
