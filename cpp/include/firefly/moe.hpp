#pragma once

#include "firefly/topology.hpp"

#include <string>

namespace firefly {

struct MoeConfig {
    int num_experts = 8;
    int top_k = 2;
    int expert_parallel = 8;
    int num_layers = 32;
    int hidden_dim = 4096;
    int expert_ffn_dim = 14336;
    int micro_batch_size = 2;
    int seq_len = 4096;
    bool mixed_precision_bf16 = true;
    double capacity_factor = 1.25;
};

struct MoeEstimate {
    int experts_per_rank = 1;
    double expert_params_billions = 0.0;
    double active_params_billions = 0.0;
    double expert_weights_gb = 0.0;
    double dispatch_bytes = 0.0;
    double alltoall_time_us = 0.0;
    double expert_compute_us = 0.0;
    double step_comm_us = 0.0;
    double step_compute_us = 0.0;
    double tokens_per_expert = 0.0;
    double capacity_tokens = 0.0;
    double imbalance = 1.0;
    bool fits_capacity = true;
    std::string bottleneck;
};

/// Models Mixtral-style expert parallelism: each token is routed to `top_k`
/// experts, dispatched with AllToAll, evaluated by a SwiGLU expert, then
/// combined with a second AllToAll. Expert weights are sharded across
/// `expert_parallel` ranks.
MoeEstimate estimate_moe(const MoeConfig& cfg, const ClusterTopology& topology);

} // namespace firefly
