#pragma once

#include "firefly/collectives.hpp"
#include "firefly/topology.hpp"

#include <cstddef>
#include <vector>

namespace firefly {

/// One point-to-point transfer inside a lock-step collective round.
struct ScheduledTransfer {
    int src = 0;
    int dst = 0;
    int chunk_id = 0;
    std::size_t offset = 0; // in elements
    std::size_t count = 0;  // in elements
};

struct ScheduledRound {
    bool reduce = true; // true: dst += src, false: dst = src
    const char* label = "";
    std::vector<ScheduledTransfer> transfers;
};

using CollectiveSchedule = std::vector<ScheduledRound>;

/// Topology-aware two-level AllReduce:
///   1. ReduceScatter inside each node over the fast intra-node fabric.
///   2. AllReduce of each 1/G shard across nodes between same-index GPUs.
///   3. AllGather inside each node.
/// Requires world_size to be a multiple of gpus_per_node.
CollectiveSchedule build_hierarchical_schedule(
    int world_size, int gpus_per_node, std::size_t num_elements, InterconnectKind inter_link);

bool supports_hierarchical(int world_size, int gpus_per_node);

/// Executes a schedule on real rank buffers, running each round's transfers in parallel.
void execute_schedule(const CollectiveSchedule& schedule, std::vector<std::vector<float>>& ranks);

/// Appends packets and trace events for a schedule and returns its modeled duration.
double emit_schedule_timeline(
    const CollectiveSchedule& schedule,
    const ClusterTopology& topology,
    CollectiveRunResult& result);

/// Closed-form alpha-beta cost of the hierarchical schedule in microseconds.
double estimate_hierarchical_us(const ClusterTopology& topology, double bytes);

} // namespace firefly
