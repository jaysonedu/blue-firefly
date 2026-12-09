#include "firefly/collectives.hpp"
#include "firefly/cuda_backend.cuh"
#include "firefly/memory_model.hpp"
#include "firefly/profiler.hpp"
#include "firefly/topology.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace firefly;

namespace {

void test_ring_allreduce_correctness_and_trace() {
    auto topo = ClusterTopology::build(
        8, 8, GpuSku::H100_SXM5_80GB,
        InterconnectKind::NVLink4, InterconnectKind::InfiniBandNDR);

    // Test non-divisible element count across 8 real C++ threads.
    const auto res = CollectiveEngine::run_allreduce(
        8, 65539, CollectiveAlgo::RingAllReduce, topo);

    assert(res.passed_verification);
    assert(res.max_abs_error < 1e-3);
    assert(res.world_size == 8);
    // Ring AllReduce has 2 * (P - 1) rounds, P packets per round.
    assert(res.packets.size() == static_cast<std::size_t>(2 * 7 * 8));
    assert(res.trace_events.size() == res.packets.size());
    assert(res.busbw_gbps > 0.0);
    assert(res.algbw_gbps > 0.0);
    std::cout << "[PASS] test_ring_allreduce_correctness_and_trace (err="
              << res.max_abs_error << ", busbw=" << res.busbw_gbps << " GB/s)\n";
}

void test_tree_halving_doubling_correctness() {
    auto topo = ClusterTopology::build(
        8, 4, GpuSku::A100_SXM4_80GB,
        InterconnectKind::NVLink3, InterconnectKind::InfiniBandNDR);

    const auto res = CollectiveEngine::run_allreduce(
        8, 32771, CollectiveAlgo::RecursiveHalvingDoubling, topo);

    assert(res.passed_verification);
    assert(res.max_abs_error < 1e-3);
    // 2 * log2(8) = 6 rounds, 8 packets per round = 48 packets.
    assert(res.packets.size() == static_cast<std::size_t>(6 * 8));
    std::cout << "[PASS] test_tree_halving_doubling_correctness (err="
              << res.max_abs_error << ", busbw=" << res.busbw_gbps << " GB/s)\n";
}

void test_bandwidth_crossover_sweep() {
    auto topo = ClusterTopology::build(
        8, 8, GpuSku::H100_SXM5_80GB,
        InterconnectKind::NVLink4, InterconnectKind::InfiniBandNDR);

    const std::vector<std::size_t> sizes = {4096, 65536, 1048576, 67108864};
    const auto sweep = CollectiveEngine::sweep_bandwidth(topo, sizes);
    assert(sweep.size() == sizes.size());
    // For tiny 4KB tensors, Tree (O(log P) alpha) should beat Ring (O(P) alpha).
    assert(sweep[0].tree_time_us < sweep[0].ring_time_us);
    // Bus bandwidth should monotonically increase with tensor size.
    assert(sweep.back().ring_busbw_gbps > sweep.front().ring_busbw_gbps);
    std::cout << "[PASS] test_bandwidth_crossover_sweep\n";
}

void test_zero_memory_monotone_sharding() {
    ParallelismConfig cfg;
    cfg.model_params_billions = 7.0;
    cfg.dp_size = 8;
    cfg.tp_size = 1;
    cfg.pp_size = 1;
    cfg.mixed_precision_bf16 = true;

    const auto gpu = ClusterTopology::get_gpu_spec(GpuSku::A100_SXM4_80GB);
    const auto ddp = MemoryAndTrainingModel::compute_memory_breakdown(cfg, gpu, ShardingStrategy::DDP);
    const auto z1 = MemoryAndTrainingModel::compute_memory_breakdown(cfg, gpu, ShardingStrategy::ZeRO1);
    const auto z2 = MemoryAndTrainingModel::compute_memory_breakdown(cfg, gpu, ShardingStrategy::ZeRO2);
    const auto z3 = MemoryAndTrainingModel::compute_memory_breakdown(cfg, gpu, ShardingStrategy::ZeRO3_FSDP);

    assert(ddp.total_gb > z1.total_gb);
    assert(z1.total_gb > z2.total_gb);
    assert(z2.total_gb > z3.total_gb);
    assert(!ddp.fits_in_vram); // 7B DDP > 80GB (16*7 = 112GB)
    assert(z3.fits_in_vram);  // 7B FSDP on 8x A100 easily fits
    std::cout << "[PASS] test_zero_memory_monotone_sharding (DDP=" << ddp.total_gb
              << "GB, FSDP=" << z3.total_gb << "GB)\n";
}

void test_3d_parallel_simulation_and_trace_json() {
    auto topo = ClusterTopology::build(
        8, 8, GpuSku::H100_SXM5_80GB,
        InterconnectKind::NVLink4, InterconnectKind::InfiniBandNDR);

    ParallelismConfig cfg;
    cfg.dp_size = 2;
    cfg.tp_size = 2;
    cfg.pp_size = 2;
    cfg.num_micro_batches = 6;
    cfg.strategy = ShardingStrategy::ZeRO2;

    const auto sim = MemoryAndTrainingModel::simulate_training_step(cfg, topo);
    assert(sim.total_step_time_us > 0.0);
    assert(sim.mfu_percent > 0.0 && sim.mfu_percent <= 100.0);
    assert(std::abs(sim.pipeline_bubble_fraction - (1.0 / 7.0)) < 1e-6);
    assert(!sim.trace_events.empty());

    TraceRecorder rec;
    for (const auto& ev : sim.trace_events) {
        rec.record(ev);
    }
    const std::string json = rec.to_chrome_trace_json();
    assert(json.find("\"traceEvents\"") != std::string::npos);
    std::cout << "[PASS] test_3d_parallel_simulation_and_trace_json (MFU="
              << sim.mfu_percent << "%)\n";
}

} // namespace

int main() {
    test_ring_allreduce_correctness_and_trace();
    test_tree_halving_doubling_correctness();
    test_bandwidth_crossover_sweep();
    test_zero_memory_monotone_sharding();
    test_3d_parallel_simulation_and_trace_json();
    std::cout << "All Firefly C++20 unit tests passed. CUDA compiled="
              << (firefly::cuda::is_cuda_compiled() ? "true" : "false") << "\n";
    return 0;
}
