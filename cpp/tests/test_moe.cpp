#include "check.hpp"
#include "firefly/moe.hpp"

#include <stdexcept>

using namespace firefly;

int main() {
    const auto topo = ClusterTopology::build(
        8, 8, GpuSku::H100_SXM5_80GB, InterconnectKind::NVLink4, InterconnectKind::InfiniBandNDR);

    MoeConfig mixtral;
    const auto base = estimate_moe(mixtral, topo);
    FIREFLY_CHECK(base.experts_per_rank == 1);
    FIREFLY_CHECK(base.expert_params_billions > base.active_params_billions);
    FIREFLY_CHECK(base.dispatch_bytes > 0.0);
    FIREFLY_CHECK(base.alltoall_time_us > 0.0);
    FIREFLY_CHECK(base.fits_capacity);

    MoeConfig dense = mixtral;
    dense.expert_parallel = 1;
    const auto local = estimate_moe(dense, topo);
    FIREFLY_CHECK(local.alltoall_time_us == 0.0);
    FIREFLY_CHECK(local.expert_weights_gb > base.expert_weights_gb);

    MoeConfig wide = mixtral;
    wide.seq_len = 8192;
    const auto longer = estimate_moe(wide, topo);
    FIREFLY_CHECK(longer.dispatch_bytes > base.dispatch_bytes);
    FIREFLY_CHECK(longer.alltoall_time_us > base.alltoall_time_us);

    bool threw = false;
    try {
        MoeConfig bad = mixtral;
        bad.num_experts = 7;
        (void)estimate_moe(bad, topo);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    FIREFLY_CHECK(threw);

    std::cout << "[PASS] test_moe alltoall_us=" << base.alltoall_time_us
              << " expert_gb=" << base.expert_weights_gb
              << " bottleneck=" << base.bottleneck << "\n";
    return 0;
}
