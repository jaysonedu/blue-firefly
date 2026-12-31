#include "check.hpp"
#include "firefly/collectives.hpp"
#include "firefly/topology.hpp"

using namespace firefly;

int main() {
    auto topo = ClusterTopology::build(
        8, 8, GpuSku::H100_SXM5_80GB,
        InterconnectKind::NVLink4, InterconnectKind::InfiniBandNDR);

    const auto gather = CollectiveEngine::run_collective_op(CollectiveOp::AllGather, 8, 65539, topo);
    FIREFLY_CHECK(gather.passed_verification);
    FIREFLY_CHECK(gather.op == "AllGather");
    FIREFLY_CHECK(gather.packets.size() == static_cast<std::size_t>(7 * 8));
    FIREFLY_CHECK(gather.busbw_gbps > 0.0);

    const auto scatter = CollectiveEngine::run_collective_op(CollectiveOp::ReduceScatter, 8, 65539, topo);
    FIREFLY_CHECK(scatter.passed_verification);
    FIREFLY_CHECK(scatter.packets.size() == static_cast<std::size_t>(7 * 8));

    const auto exchange = CollectiveEngine::run_collective_op(CollectiveOp::AllToAll, 8, 65536, topo);
    FIREFLY_CHECK(exchange.passed_verification);
    FIREFLY_CHECK(exchange.op == "AllToAll");
    FIREFLY_CHECK(exchange.packets.size() == static_cast<std::size_t>(7 * 8));

    bool threw = false;
    try {
        (void)CollectiveEngine::run_collective_op(CollectiveOp::AllToAll, 8, 100, topo);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    FIREFLY_CHECK(threw);

    FIREFLY_CHECK(CollectiveEngine::parse_op("allgather") == CollectiveOp::AllGather);
    FIREFLY_CHECK(CollectiveEngine::op_name(CollectiveOp::ReduceScatter) == "ReduceScatter");

    std::cout << "[PASS] test_collectives_ops gather_err=" << gather.max_abs_error
              << " scatter_err=" << scatter.max_abs_error
              << " alltoall_err=" << exchange.max_abs_error << "\n";
    return 0;
}
