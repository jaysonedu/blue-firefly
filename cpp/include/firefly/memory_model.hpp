#pragma once

#include "firefly/collectives.hpp"
#include "firefly/pipeline.hpp"
#include "firefly/profiler.hpp"
#include "firefly/topology.hpp"

#include <string>
#include <vector>

namespace firefly {

enum class ShardingStrategy {
    DDP,
    ZeRO1,
    ZeRO2,
    ZeRO3_FSDP
};

struct ParallelismConfig {
    double model_params_billions = 7.0;
    int num_layers = 32;
    int hidden_dim = 4096;
    int num_heads = 32;
    int seq_len = 2048;
    int micro_batch_size = 2;
    int num_micro_batches = 8;
    int dp_size = 4;
    int tp_size = 1;
    int pp_size = 2;
    ShardingStrategy strategy = ShardingStrategy::ZeRO2;
    CollectiveAlgo collective_algo = CollectiveAlgo::RingAllReduce;
    bool activation_checkpointing = true;
    bool mixed_precision_bf16 = true;
    bool overlap_comm_backward = true;
    PipelineSchedule pipeline_schedule = PipelineSchedule::OneFOneB;
    int virtual_pipeline_stages = 1;
};

struct MemoryBreakdown {
    std::string strategy;
    double weights_gb = 0.0;
    double gradients_gb = 0.0;
    double optimizer_states_gb = 0.0;
    double activations_gb = 0.0;
    double comm_buffers_gb = 0.0;
    double total_gb = 0.0;
    double vram_capacity_gb = 0.0;
    bool fits_in_vram = true;
    double headroom_gb = 0.0;
    double comm_volume_gb_per_step = 0.0;
};

struct RooflinePoint {
    std::string label;
    double arithmetic_intensity_flop_per_byte = 0.0;
    double achieved_tflops = 0.0;
    double peak_tflops = 0.0;
    double ridge_point_flop_per_byte = 0.0;
    std::string regime; // "compute_bound" or "memory_bound"
};

struct TrainingStepSimulation {
    ParallelismConfig config;
    MemoryBreakdown memory;
    std::vector<MemoryBreakdown> strategy_comparisons;
    RooflinePoint roofline;
    double forward_time_us = 0.0;
    double backward_time_us = 0.0;
    double comm_time_us = 0.0;
    double exposed_comm_time_us = 0.0;
    double optimizer_time_us = 0.0;
    double bubble_time_us = 0.0;
    double total_step_time_us = 0.0;
    double pipeline_bubble_fraction = 0.0;
    std::string pipeline_schedule = "1F1B";
    double mfu_percent = 0.0; // Model FLOPs Utilization
    double tokens_per_second = 0.0;
    std::vector<TraceEvent> trace_events;
};

class MemoryAndTrainingModel {
public:
    static ShardingStrategy parse_strategy(const std::string& name);
    static std::string strategy_name(ShardingStrategy s);

    static MemoryBreakdown compute_memory_breakdown(
        const ParallelismConfig& cfg,
        const GpuHardwareSpec& gpu,
        ShardingStrategy override_strategy);

    static TrainingStepSimulation simulate_training_step(
        const ParallelismConfig& cfg,
        const ClusterTopology& topology);
};

} // namespace firefly
