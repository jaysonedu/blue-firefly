#include "firefly/moe.hpp"

#include <algorithm>
#include <stdexcept>

namespace firefly {

namespace {

double alltoall_time_us(const ClusterTopology& topology, int ranks, double bytes_per_rank) {
    if (ranks <= 1 || bytes_per_rank <= 0.0) return 0.0;
    const LinkSpec link = topology.link_between(0, ranks - 1);
    const double bus_bytes = bytes_per_rank * (static_cast<double>(ranks - 1) / ranks);
    return static_cast<double>(ranks - 1) * link.latency_us + bus_bytes / (link.bandwidth_gbps * 1e3);
}

} // namespace

MoeEstimate estimate_moe(const MoeConfig& cfg, const ClusterTopology& topology) {
    if (cfg.num_experts < 1 || cfg.top_k < 1 || cfg.expert_parallel < 1) {
        throw std::invalid_argument("MoE expert counts must be positive");
    }
    if (cfg.top_k > cfg.num_experts) {
        throw std::invalid_argument("top_k cannot exceed the expert count");
    }
    if (cfg.num_experts % cfg.expert_parallel != 0) {
        throw std::invalid_argument("num_experts must be divisible by expert_parallel");
    }
    if (cfg.hidden_dim < 1 || cfg.expert_ffn_dim < 1 || cfg.num_layers < 1) {
        throw std::invalid_argument("MoE layer shape must be positive");
    }
    if (cfg.micro_batch_size < 1 || cfg.seq_len < 1) {
        throw std::invalid_argument("MoE token counts must be positive");
    }

    MoeEstimate out;
    out.experts_per_rank = cfg.num_experts / cfg.expert_parallel;
    const double dtype = cfg.mixed_precision_bf16 ? 2.0 : 4.0;
    // SwiGLU expert: gate, up, and down projections.
    const double expert_params = 3.0 * static_cast<double>(cfg.hidden_dim) * cfg.expert_ffn_dim;
    out.expert_params_billions = expert_params * cfg.num_experts * cfg.num_layers / 1e9;
    out.active_params_billions = expert_params * cfg.top_k * cfg.num_layers / 1e9;
    out.expert_weights_gb = expert_params * out.experts_per_rank * cfg.num_layers * dtype / 1e9;

    const double tokens = static_cast<double>(cfg.micro_batch_size) * cfg.seq_len;
    out.dispatch_bytes = tokens * cfg.top_k * cfg.hidden_dim * dtype;
    out.tokens_per_expert = tokens * cfg.expert_parallel * cfg.top_k / cfg.num_experts;
    out.capacity_tokens = cfg.capacity_factor * tokens * cfg.expert_parallel * cfg.top_k / cfg.num_experts;
    out.fits_capacity = out.tokens_per_expert <= out.capacity_tokens + 1e-9;
    out.imbalance = cfg.capacity_factor;

    const double one_alltoall = alltoall_time_us(topology, cfg.expert_parallel, out.dispatch_bytes);
    out.alltoall_time_us = one_alltoall;
    // Dispatch + combine in the forward pass, then the same pair in backward.
    out.step_comm_us = 4.0 * one_alltoall * cfg.num_layers;

    const double tokens_on_rank = tokens * cfg.top_k;
    const double fwd_flops = tokens_on_rank * 6.0 * cfg.hidden_dim * cfg.expert_ffn_dim;
    const double peak_tflops = cfg.mixed_precision_bf16 ? topology.gpu.fp16_tflops : topology.gpu.fp32_tflops;
    const double effective = std::max(1.0, peak_tflops * 0.45 * 1e6);
    const double layer_fwd_us = fwd_flops / effective;
    out.expert_compute_us = layer_fwd_us;
    // Backward is about twice the forward expert GEMM work.
    out.step_compute_us = 3.0 * layer_fwd_us * cfg.num_layers;
    out.bottleneck = out.step_comm_us > out.step_compute_us ? "alltoall" : "expert_gemm";
    return out;
}

} // namespace firefly
