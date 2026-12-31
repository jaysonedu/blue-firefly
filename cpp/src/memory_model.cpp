#include "firefly/memory_model.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace firefly {

namespace {
constexpr double kBytesPerGB = 1e9;
} // namespace

ShardingStrategy MemoryAndTrainingModel::parse_strategy(const std::string& name) {
    if (name == "DDP" || name == "ddp") return ShardingStrategy::DDP;
    if (name == "ZeRO1" || name == "zero1" || name == "ZeRO-1") return ShardingStrategy::ZeRO1;
    if (name == "ZeRO2" || name == "zero2" || name == "ZeRO-2") return ShardingStrategy::ZeRO2;
    if (name == "ZeRO3" || name == "zero3" || name == "ZeRO-3" || name == "FSDP" || name == "ZeRO3_FSDP") {
        return ShardingStrategy::ZeRO3_FSDP;
    }
    throw std::invalid_argument("Unknown sharding strategy: " + name);
}

std::string MemoryAndTrainingModel::strategy_name(ShardingStrategy s) {
    switch (s) {
    case ShardingStrategy::DDP: return "DDP";
    case ShardingStrategy::ZeRO1: return "ZeRO-1";
    case ShardingStrategy::ZeRO2: return "ZeRO-2";
    case ShardingStrategy::ZeRO3_FSDP: return "ZeRO-3 / FSDP";
    }
    return "DDP";
}

MemoryBreakdown MemoryAndTrainingModel::compute_memory_breakdown(
    const ParallelismConfig& cfg,
    const GpuHardwareSpec& gpu,
    ShardingStrategy override_strategy) {
    const double psi = cfg.model_params_billions * 1e9;
    const double dp = static_cast<double>(std::max(1, cfg.dp_size));
    const double tp = static_cast<double>(std::max(1, cfg.tp_size));
    const double pp = static_cast<double>(std::max(1, cfg.pp_size));

    // Each GPU holds 1 / (TP * PP) of the model layers/slices before DP sharding.
    const double local_psi = psi / (tp * pp);

    const double weight_bytes_per_param = cfg.mixed_precision_bf16 ? 2.0 : 4.0;
    const double grad_bytes_per_param = cfg.mixed_precision_bf16 ? 2.0 : 4.0;
    // AdamW: FP32 master weights (4B) + m (4B) + v (4B) = 12B per param.
    const double opt_bytes_per_param = 12.0;

    double w_bytes = local_psi * weight_bytes_per_param;
    double g_bytes = local_psi * grad_bytes_per_param;
    double o_bytes = local_psi * opt_bytes_per_param;
    double comm_mult = 2.0; // Total bytes communicated per param in DDP/ZeRO1/ZeRO2

    switch (override_strategy) {
    case ShardingStrategy::DDP:
        break;
    case ShardingStrategy::ZeRO1:
        o_bytes /= dp;
        break;
    case ShardingStrategy::ZeRO2:
        g_bytes /= dp;
        o_bytes /= dp;
        break;
    case ShardingStrategy::ZeRO3_FSDP:
        w_bytes /= dp;
        g_bytes /= dp;
        o_bytes /= dp;
        comm_mult = 3.0; // Forward AllGather + Backward AllGather + ReduceScatter
        break;
    }

    // Standard Transformer activation footprint approximation (Megatron-LM selective checkpointing vs full):
    // ~ (s * b * h * L_local) * (34 + 5 * a * s / h) bytes without checkpointing,
    // reduced to ~ (2 * s * b * h * L_local) + one-layer peak with activation checkpointing.
    const double layers_per_stage = static_cast<double>(std::max(1, cfg.num_layers)) / pp;
    const double s = static_cast<double>(cfg.seq_len);
    const double b = static_cast<double>(cfg.micro_batch_size);
    const double h = static_cast<double>(cfg.hidden_dim);
    const double a = static_cast<double>(cfg.num_heads);

    double act_bytes = 0.0;
    if (cfg.activation_checkpointing) {
        // Checkpointed boundary tensors across layers + peak workspace of 1 full layer.
        const double boundary = 2.0 * s * b * h * layers_per_stage / tp;
        const double one_layer = s * b * h * (34.0 + (5.0 * a * s) / std::max(1.0, h)) / tp;
        act_bytes = boundary + one_layer;
    } else {
        // Stored activations scale with in-flight micro-batches in 1F1B (up to pp stages).
        const double inflight = std::min(static_cast<double>(cfg.num_micro_batches), pp);
        act_bytes = inflight * layers_per_stage * s * b * h * (34.0 + (5.0 * a * s) / std::max(1.0, h)) / tp;
    }

    // Communication bucket / prefetch buffer (e.g., 2x 256MB buckets or 1 layer gather).
    const double comm_buf_bytes = (override_strategy == ShardingStrategy::ZeRO3_FSDP)
        ? std::min(1.5 * kBytesPerGB, (local_psi / std::max(1, cfg.num_layers)) * 6.0)
        : 2.0 * 256e6;

    MemoryBreakdown mb;
    mb.strategy = strategy_name(override_strategy);
    mb.weights_gb = w_bytes / kBytesPerGB;
    mb.gradients_gb = g_bytes / kBytesPerGB;
    mb.optimizer_states_gb = o_bytes / kBytesPerGB;
    mb.activations_gb = act_bytes / kBytesPerGB;
    mb.comm_buffers_gb = comm_buf_bytes / kBytesPerGB;
    mb.total_gb = mb.weights_gb + mb.gradients_gb + mb.optimizer_states_gb + mb.activations_gb + mb.comm_buffers_gb;
    mb.vram_capacity_gb = gpu.vram_gb;
    mb.fits_in_vram = mb.total_gb <= gpu.vram_gb;
    mb.headroom_gb = gpu.vram_gb - mb.total_gb;
    mb.comm_volume_gb_per_step = (local_psi * grad_bytes_per_param * (comm_mult / 2.0) * (2.0 * (dp - 1.0) / dp)) / kBytesPerGB;
    return mb;
}

TrainingStepSimulation MemoryAndTrainingModel::simulate_training_step(
    const ParallelismConfig& cfg,
    const ClusterTopology& topology) {
    const int world = std::max(1, cfg.dp_size * cfg.tp_size * cfg.pp_size);
    const ClusterTopology active_topo = (topology.world_size == world)
        ? topology
        : ClusterTopology::build(
              world,
              topology.gpus_per_node,
              topology.gpu.sku,
              topology.intra_node_link,
              topology.inter_node_link);

    TrainingStepSimulation sim;
    sim.config = cfg;
    sim.memory = compute_memory_breakdown(cfg, active_topo.gpu, cfg.strategy);

    for (auto s : {ShardingStrategy::DDP, ShardingStrategy::ZeRO1, ShardingStrategy::ZeRO2, ShardingStrategy::ZeRO3_FSDP}) {
        sim.strategy_comparisons.push_back(compute_memory_breakdown(cfg, active_topo.gpu, s));
    }

    // Standard Transformer FLOPs per token: ~ 6 * N_params (2N fwd, 4N bwd; +2N if checkpointing).
    const double psi = cfg.model_params_billions * 1e9;
    const double tokens_per_microbatch = static_cast<double>(cfg.micro_batch_size * cfg.seq_len);
    const double global_tokens = tokens_per_microbatch * static_cast<double>(cfg.num_micro_batches * cfg.dp_size);

    const double fwd_flops_per_gpu_mb = (2.0 * psi * tokens_per_microbatch) / static_cast<double>(cfg.tp_size * cfg.pp_size);
    const double bwd_factor = cfg.activation_checkpointing ? 6.0 : 4.0;
    const double bwd_flops_per_gpu_mb = (bwd_factor * psi * tokens_per_microbatch) / static_cast<double>(cfg.tp_size * cfg.pp_size);

    // Realistic achieved compute efficiency (e.g., 45% - 62% of peak TFLOP/s depending on TP/BF16).
    const double peak_tflops = cfg.mixed_precision_bf16 ? active_topo.gpu.fp16_tflops : active_topo.gpu.fp32_tflops;
    const double compute_efficiency = cfg.mixed_precision_bf16 ? 0.56 : 0.48;
    const double effective_flops_per_us = peak_tflops * compute_efficiency * 1e6; // 1 TFLOP/s = 1e6 FLOP/us

    const double mb_fwd_us = fwd_flops_per_gpu_mb / std::max(1.0, effective_flops_per_us);
    const double mb_bwd_us = bwd_flops_per_gpu_mb / std::max(1.0, effective_flops_per_us);

    // Tensor-parallel intra-layer AllReduce overhead per micro-batch (2 AllReduces per layer).
    double tp_comm_us = 0.0;
    if (cfg.tp_size > 1) {
        // Use the analytical model: executing the full activation tensor would cost
        // gigabytes of host memory for large configurations.
        const std::size_t act_tensor_bytes = static_cast<std::size_t>(cfg.micro_batch_size) *
            static_cast<std::size_t>(cfg.seq_len) * static_cast<std::size_t>(cfg.hidden_dim) * 2;
        const int layers_per_stage = std::max(1, cfg.num_layers / cfg.pp_size);
        const ClusterTopology tp_topo = ClusterTopology::build(
            cfg.tp_size, active_topo.gpus_per_node, active_topo.gpu.sku,
            active_topo.intra_node_link, active_topo.inter_node_link);
        const double tp_step_us = CollectiveEngine::sweep_bandwidth(tp_topo, {act_tensor_bytes}).front().ring_time_us;
        tp_comm_us = tp_step_us * 2.0 * static_cast<double>(layers_per_stage);
    }

    const double stage_fwd_us = mb_fwd_us + 0.5 * tp_comm_us;
    const double stage_bwd_us = mb_bwd_us + 0.5 * tp_comm_us;

    // Data-parallel gradient synchronization cost using alpha-beta Ring/Tree model.
    double dp_comm_us = 0.0;
    if (cfg.dp_size > 1) {
        const double local_psi = psi / static_cast<double>(cfg.tp_size * cfg.pp_size);
        const std::size_t grad_bytes = static_cast<std::size_t>(local_psi * (cfg.mixed_precision_bf16 ? 2.0 : 4.0));
        const double comm_mult = (cfg.strategy == ShardingStrategy::ZeRO3_FSDP) ? 1.5 : 1.0;

        // Inter-DP link bandwidth (if DP spans across nodes, use inter_node_link).
        const bool dp_spans_nodes = (cfg.dp_size * cfg.tp_size) > active_topo.gpus_per_node;
        double link_bw = 0.0, link_lat = 0.0;
        ClusterTopology::get_link_defaults(
            dp_spans_nodes ? active_topo.inter_node_link : active_topo.intra_node_link,
            link_bw, link_lat);

        const double p = static_cast<double>(cfg.dp_size);
        const double factor = 2.0 * (p - 1.0) / p;
        const int rounds = (cfg.collective_algo == CollectiveAlgo::RingAllReduce)
            ? 2 * (cfg.dp_size - 1)
            : 2 * static_cast<int>(std::ceil(std::log2(p)));
        dp_comm_us = (static_cast<double>(rounds) * link_lat +
                      (factor * comm_mult * static_cast<double>(grad_bytes)) / (link_bw * 1e3));

        if (cfg.collective_algo == CollectiveAlgo::HierarchicalAllReduce ||
            cfg.collective_algo == CollectiveAlgo::Auto) {
            const int dp_per_node = std::max(1, active_topo.gpus_per_node / std::max(1, cfg.tp_size));
            const ClusterTopology dp_topo = ClusterTopology::build(
                cfg.dp_size, dp_per_node, active_topo.gpu.sku,
                active_topo.intra_node_link, active_topo.inter_node_link);
            const auto pt = CollectiveEngine::sweep_bandwidth(dp_topo, {grad_bytes}).front();
            const CollectiveAlgo chosen = cfg.collective_algo == CollectiveAlgo::Auto
                ? CollectiveEngine::parse_algo(pt.best_algorithm)
                : cfg.collective_algo;
            double modeled = pt.ring_time_us;
            if (chosen == CollectiveAlgo::RecursiveHalvingDoubling) modeled = pt.tree_time_us;
            if (chosen == CollectiveAlgo::HierarchicalAllReduce && pt.hier_time_us > 0.0) modeled = pt.hier_time_us;
            dp_comm_us = modeled * comm_mult;
        }
    }

    // Optimizer step (memory-bandwidth bound over local weights/optimizer states).
    const double opt_bytes_moved = (sim.memory.weights_gb + sim.memory.gradients_gb + sim.memory.optimizer_states_gb) * 2.0 * kBytesPerGB;
    const double opt_us = opt_bytes_moved / (active_topo.gpu.hbm_bandwidth_gbps * 1e3);

    // 1F1B Pipeline schedule across pp_size stages and num_micro_batches.
    const int pp = std::max(1, cfg.pp_size);
    const int m = std::max(1, cfg.num_micro_batches);
    double max_stage_end_us = 0.0;
    double total_compute_active_us = 0.0;

    // Emit realistic 1F1B trace events for every rank in the cluster (capped cleanly at 32 ranks for trace size).
    const int trace_ranks = std::min(world, 32);
    std::vector<double> stage_fwd_end(static_cast<std::size_t>(pp) * static_cast<std::size_t>(m), 0.0);
    std::vector<double> stage_bwd_end(static_cast<std::size_t>(pp) * static_cast<std::size_t>(m), 0.0);

    // Simplified exact 1F1B dependency schedule per pipeline stage:
    // Forward(s, mb) starts after Forward(s-1, mb) and previous work on stage s.
    // Backward(s, mb) starts after Forward(pp-1, mb) (or Backward(s+1, mb)) and previous work on stage s.
    std::vector<double> stage_cursor(static_cast<std::size_t>(pp), 0.0);
    for (int mb = 0; mb < m; ++mb) {
        for (int s_idx = 0; s_idx < pp; ++s_idx) {
            const double prev_stage = (s_idx > 0) ? stage_fwd_end[static_cast<std::size_t>(s_idx - 1) * m + mb] : 0.0;
            const double start = std::max(stage_cursor[static_cast<std::size_t>(s_idx)], prev_stage);
            const double end = start + stage_fwd_us;
            stage_fwd_end[static_cast<std::size_t>(s_idx) * m + mb] = end;
            stage_cursor[static_cast<std::size_t>(s_idx)] = end;
            if (s_idx == 0) total_compute_active_us += stage_fwd_us;
        }
    }
    for (int mb = 0; mb < m; ++mb) {
        for (int s_idx = pp - 1; s_idx >= 0; --s_idx) {
            const double fwd_done = stage_fwd_end[static_cast<std::size_t>(s_idx) * m + mb];
            const double next_stage = (s_idx < pp - 1)
                ? stage_bwd_end[static_cast<std::size_t>(s_idx + 1) * m + mb]
                : fwd_done;
            const double start = std::max(stage_cursor[static_cast<std::size_t>(s_idx)], next_stage);
            const double end = start + stage_bwd_us;
            stage_bwd_end[static_cast<std::size_t>(s_idx) * m + mb] = end;
            stage_cursor[static_cast<std::size_t>(s_idx)] = end;
            if (s_idx == 0) total_compute_active_us += stage_bwd_us;
            max_stage_end_us = std::max(max_stage_end_us, end);
        }
    }

    // Overlap DP AllReduce / ReduceScatter with backward pass if enabled.
    const double total_bwd_window_us = stage_bwd_us * static_cast<double>(m);
    const double overlap_budget_us = cfg.overlap_comm_backward ? (0.85 * total_bwd_window_us) : 0.0;
    const double exposed_comm_us = std::max(0.0, dp_comm_us - overlap_budget_us);

    const double comm_start_us = std::max(0.0, max_stage_end_us - std::min(dp_comm_us, overlap_budget_us));
    const double opt_start_us = std::max(max_stage_end_us, comm_start_us + dp_comm_us);

    for (int r = 0; r < trace_ranks; ++r) {
        const int pp_stage = (r / std::max(1, cfg.tp_size)) % pp;
        for (int mb = 0; mb < m; ++mb) {
            const double f_end = stage_fwd_end[static_cast<std::size_t>(pp_stage) * m + mb];
            const double b_end = stage_bwd_end[static_cast<std::size_t>(pp_stage) * m + mb];
            sim.trace_events.push_back({
                r, "compute", "FWD mb" + std::to_string(mb), "forward",
                f_end - stage_fwd_us, stage_fwd_us, 0, -1, -1, mb, 0
            });
            sim.trace_events.push_back({
                r, "compute", "BWD mb" + std::to_string(mb), "backward",
                b_end - stage_bwd_us, stage_bwd_us, 0, -1, -1, mb, 0
            });
        }
        if (dp_comm_us > 0.0) {
            sim.trace_events.push_back({
                r, "comm_tx", strategy_name(cfg.strategy) + " Sync", "allreduce",
                comm_start_us, dp_comm_us,
                static_cast<std::size_t>(sim.memory.comm_volume_gb_per_step * kBytesPerGB),
                r, (r + 1) % world, 0, 0
            });
        }
        sim.trace_events.push_back({
            r, "optimizer", "AdamW Step", "optimizer",
            opt_start_us, opt_us, 0, -1, -1, 0, 0
        });
    }

    sim.forward_time_us = stage_fwd_us * static_cast<double>(m);
    sim.backward_time_us = stage_bwd_us * static_cast<double>(m);
    sim.comm_time_us = dp_comm_us;
    sim.exposed_comm_time_us = exposed_comm_us;
    sim.optimizer_time_us = opt_us;
    sim.pipeline_bubble_fraction = (pp > 1)
        ? static_cast<double>(pp - 1) / static_cast<double>(m + pp - 1)
        : 0.0;
    sim.bubble_time_us = std::max(0.0, max_stage_end_us - total_compute_active_us);
    sim.total_step_time_us = opt_start_us + opt_us;

    const double total_model_flops = 6.0 * psi * global_tokens;
    const double cluster_peak_flops_per_us = peak_tflops * 1e6 * static_cast<double>(world);
    sim.mfu_percent = 100.0 * total_model_flops /
        std::max(1.0, cluster_peak_flops_per_us * sim.total_step_time_us);
    sim.tokens_per_second = global_tokens / (sim.total_step_time_us * 1e-6);

    // Roofline model point for the GEMM + optimizer + comm step.
    const double bytes_hbm = (sim.memory.weights_gb + sim.memory.gradients_gb +
                              sim.memory.optimizer_states_gb + sim.memory.activations_gb) *
                             kBytesPerGB * static_cast<double>(world);
    const double ai = total_model_flops / std::max(1.0, bytes_hbm);
    const double ridge = (peak_tflops * 1e3) / std::max(1.0, active_topo.gpu.hbm_bandwidth_gbps);
    const double achieved_tflops_per_gpu = (total_model_flops / static_cast<double>(world)) /
                                           (sim.total_step_time_us * 1e6);

    sim.roofline.label = strategy_name(cfg.strategy) + " (" + active_topo.gpu.name + ")";
    sim.roofline.arithmetic_intensity_flop_per_byte = ai;
    sim.roofline.achieved_tflops = achieved_tflops_per_gpu;
    sim.roofline.peak_tflops = peak_tflops;
    sim.roofline.ridge_point_flop_per_byte = ridge;
    sim.roofline.regime = (ai >= ridge) ? "compute_bound" : "memory_bound";

    return sim;
}

} // namespace firefly
