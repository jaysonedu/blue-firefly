#include "check.hpp"
#include "firefly/collectives.hpp"
#include "firefly/schedule.hpp"
#include "firefly/topology.hpp"

#include <stdexcept>

using namespace firefly;

namespace {

ClusterTopology cluster(int world, int per_node) {
    return ClusterTopology::build(world, per_node, GpuSku::H100_SXM5_80GB,
                                  InterconnectKind::NVLink4, InterconnectKind::InfiniBandNDR);
}

void test_hierarchical_correctness() {
    // 2, 3 (non power of two), and 4 nodes; uneven element counts.
    for (int nodes : {1, 2, 3, 4}) {
        for (std::size_t n : {std::size_t{7}, std::size_t{10007}, std::size_t{400000}}) {
            const auto topo = cluster(nodes * 4, 4);
            const auto res = CollectiveEngine::run_allreduce(
                topo.world_size, n, CollectiveAlgo::HierarchicalAllReduce, topo);
            FIREFLY_CHECK(res.passed_verification);
            FIREFLY_CHECK(res.packets.size() == res.trace_events.size());
        }
    }
}

void test_inter_node_volume() {
    // Each rank should send at most 2*(N-1)/N of its 1/G shard across nodes for a ring.
    const int g = 8, nodes = 3;
    const std::size_t n = 3 * 8 * 1000;
    const auto sched = build_hierarchical_schedule(g * nodes, g, n, InterconnectKind::InfiniBandNDR);
    std::size_t cross = 0;
    for (const auto& round : sched) {
        for (const auto& t : round.transfers) {
            if (t.src == 0 && t.dst / g != 0) cross += t.count;
        }
    }
    FIREFLY_CHECK(cross == 2 * (nodes - 1) * (n / g / nodes));
}

void test_model_matches_execution() {
    const auto topo = cluster(16, 4);
    const std::size_t n = 1 << 16;
    const auto res = CollectiveEngine::run_allreduce(16, n, CollectiveAlgo::HierarchicalAllReduce, topo);
    const double modeled = estimate_hierarchical_us(topo, static_cast<double>(n * 4));
    FIREFLY_CHECK_NEAR(res.simulated_time_us, modeled, 1e-6);
}

void test_auto_selection() {
    FIREFLY_CHECK(CollectiveEngine::select_algorithm(cluster(8, 8), 1024) == CollectiveAlgo::RecursiveHalvingDoubling);
    FIREFLY_CHECK(CollectiveEngine::select_algorithm(cluster(32, 8), 1 << 28) == CollectiveAlgo::HierarchicalAllReduce);
    FIREFLY_CHECK(CollectiveEngine::select_algorithm(cluster(6, 6), 4096) == CollectiveAlgo::RingAllReduce);

    const auto res = CollectiveEngine::run_allreduce(32, 1 << 18, CollectiveAlgo::Auto, cluster(32, 8));
    FIREFLY_CHECK(res.algorithm == "HierarchicalAllReduce");
    FIREFLY_CHECK(res.passed_verification);
}

void test_rejects_ragged_nodes() {
    bool threw = false;
    try {
        (void)CollectiveEngine::run_allreduce(10, 1024, CollectiveAlgo::HierarchicalAllReduce, cluster(10, 4));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    FIREFLY_CHECK(threw);
}

void test_new_hardware() {
    const auto gpu = ClusterTopology::get_gpu_spec(ClusterTopology::parse_gpu_sku("B200"));
    FIREFLY_CHECK(gpu.vram_gb == 180.0);
    FIREFLY_CHECK(ClusterTopology::parse_interconnect("NVLink5") == InterconnectKind::NVLink5);
}

} // namespace

int main() {
    test_hierarchical_correctness();
    test_inter_node_volume();
    test_model_matches_execution();
    test_auto_selection();
    test_rejects_ragged_nodes();
    test_new_hardware();
    std::cout << "All schedule tests passed.\n";
    return 0;
}
