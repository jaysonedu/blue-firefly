#include "firefly/collectives.hpp"
#include "firefly/cuda_backend.cuh"
#include "firefly/memory_model.hpp"
#include "firefly/profiler.hpp"
#include "firefly/topology.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void test_topology() {
    const auto topo = firefly::ClusterTopology::build(
        8, 4,
        firefly::GpuSku::H100_SXM5_80GB,
        firefly::InterconnectKind::NVLink4,
        firefly::InterconnectKind::InfiniBandNDR);

    assert(topo.world_size == 8);
    assert(topo.gpus_per_node == 4);
    assert(topo.gpu.vram_gb == 80.0);
    assert(topo.links.size() == 8 * 7);

    const auto intra = topo.link_between(0, 3);
    assert(intra.kind == firefly::InterconnectKind::NVLink4);
    assert(intra.bandwidth_gbps == 450.0);

    const auto inter = topo.link_between(0, 4);
    assert(inter.kind == firefly::InterconnectKind::InfiniBandNDR);
    assert(inter.bandwidth_gbps == 50.0);

    const double t_us = topo.transfer_time_us(0, 1, 450000);
    assert(std::abs(t_us - (1.1 + 1.0)) < 1e-6);
}

void test_collectives_accuracy_and_packets() {
    const auto topo = firefly::ClusterTopology::build(
        8, 8,
        firefly::GpuSku::H100_SXM5_80GB,
        firefly::InterconnectKind::NVLink4,
        firefly::InterconnectKind::InfiniBandNDR);

    const auto ring = firefly::CollectiveEngine::run_allreduce(
        8, 16384, firefly::CollectiveAlgo::RingAllReduce, topo);
    assert(ring.passed_verification);
    assert(ring.max_abs_error < 1e-3);
    assert(ring.packets.size() == 2ULL * 7ULL * 8ULL);
    assert(ring.trace_events.size() == ring.packets.size());
    assert(ring.busbw_gbps > 0.0);
    assert(ring.algbw_gbps > 0.0);

    const auto tree = firefly::CollectiveEngine::run_allreduce(
        8, 16384, firefly::CollectiveAlgo::RecursiveHalvingDoubling, topo);
    assert(tree.passed_verification);
    assert(tree.max_abs_error < 1e-3);
    // 2 * log2(8) = 6 rounds * 8 ranks = 48 packets
    assert(tree.packets.size() == 48);

    bool threw = false;
    try {
        (void)firefly::CollectiveEngine::run_allreduce(
            6, 1024, firefly::CollectiveAlgo::RecursiveHalvingDoubling, topo);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

void test_bandwidth_sweep_crossover() {
    const auto topo = firefly::ClusterTopology::build(
        8, 8,
        firefly::GpuSku::H100_SXM5_80GB,
        firefly::InterconnectKind::NVLink4,
        firefly::InterconnectKind::InfiniBandNDR);

    const std::vector<std::size_t> sizes = {1024, 65536, 1048576, 67108864};
    const auto pts = firefly::CollectiveEngine::sweep_bandwidth(topo, sizes);
    assert(pts.size() == sizes.size());
    // At small message size (1 KiB), Tree (2*log2(8)=6 latency steps) beats Ring (2*7=14 latency steps).
    assert(pts.front().tree_time_us < pts.front().ring_time_us);
    // Bus bandwidth grows with tensor size as latency amortizes.
    assert(pts.back().ring_busbw_gbps > pts.front().ring_busbw_gbps);
}

void test_memory_and_training_simulation() {
    const auto topo = firefly::ClusterTopology::build(
        8, 8,
        firefly::GpuSku::H100_SXM5_80GB,
        firefly::InterconnectKind::NVLink4,
        firefly::InterconnectKind::InfiniBandNDR);

    firefly::ParallelismConfig cfg;
    cfg.model_params_billions = 7.0;
    cfg.dp_size = 4;
    cfg.tp_size = 1;
    cfg.pp_size = 2;
    cfg.num_micro_batches = 8;
    cfg.strategy = firefly::ShardingStrategy::ZeRO2;

    const auto sim = firefly::MemoryAndTrainingModel::simulate_training_step(cfg, topo);
    assert(sim.strategy_comparisons.size() == 4);
    // DDP > ZeRO-1 > ZeRO-2 > ZeRO-3 static state footprint
    assert(sim.strategy_comparisons[0].total_gb > sim.strategy_comparisons[1].total_gb);
    assert(sim.strategy_comparisons[1].total_gb > sim.strategy_comparisons[2].total_gb);
    assert(sim.strategy_comparisons[2].total_gb > sim.strategy_comparisons[3].total_gb);
    assert(std::abs(sim.pipeline_bubble_fraction - (1.0 / 9.0)) < 1e-6);
    assert(sim.total_step_time_us > 0.0);
    assert(sim.mfu_percent > 0.0);
    assert(!sim.trace_events.empty());
}

void test_profiler_chrome_json() {
    firefly::TraceRecorder rec;
    rec.record({0, "compute", "FWD \"layer0\"", "forward", 10.0, 25.5, 0, -1, -1, 0, 0});
    const std::string json = rec.to_chrome_trace_json();
    assert(json.find("\"traceEvents\"") != std::string::npos);
    assert(json.find("FWD \\\"layer0\\\"") != std::string::npos);
    assert(json.find("\"displayTimeUnit\":\"us\"") != std::string::npos);
}

void test_cuda_stub_or_device() {
    const auto res = firefly::cuda::run_cuda_ring_reduce_benchmark(4096, 4);
    assert(res.elements == 4096);
    assert(!res.backend.empty());
}

} // namespace

int main() {
    test_topology();
    test_collectives_accuracy_and_packets();
    test_bandwidth_sweep_crossover();
    test_memory_and_training_simulation();
    test_profiler_chrome_json();
    test_cuda_stub_or_device();
    std::cout << "All Firefly C++ core tests passed.\n";
    return 0;
}
