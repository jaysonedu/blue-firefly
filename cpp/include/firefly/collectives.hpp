#pragma once

#include "firefly/profiler.hpp"
#include "firefly/topology.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace firefly {

enum class CollectiveAlgo {
    RingAllReduce,
    RecursiveHalvingDoubling,
    HierarchicalAllReduce,
    Auto // Resolve to the cheapest modeled algorithm for the topology and size
};

enum class CollectiveOp {
    AllReduce,
    AllGather,
    ReduceScatter,
    AllToAll
};

struct CollectivePacket {
    int round = 0;
    std::string phase; // "reduce_scatter" or "all_gather"
    int src_rank = 0;
    int dst_rank = 0;
    int chunk_id = 0;
    std::size_t bytes = 0;
    double start_us = 0.0;
    double duration_us = 0.0;
    std::string link_kind;
    double link_bandwidth_gbps = 0.0;
};

struct CollectiveRunResult {
    std::string op = "AllReduce";
    std::string algorithm;
    int world_size = 0;
    std::size_t tensor_elements = 0;
    std::size_t tensor_bytes = 0;
    double wall_time_us = 0.0;
    double simulated_time_us = 0.0;
    double algbw_gbps = 0.0;
    double busbw_gbps = 0.0;
    double max_abs_error = 0.0;
    bool passed_verification = false;
    std::vector<CollectivePacket> packets;
    std::vector<TraceEvent> trace_events;
};

struct BandwidthSweepPoint {
    std::size_t bytes = 0;
    double ring_time_us = 0.0;
    double ring_algbw_gbps = 0.0;
    double ring_busbw_gbps = 0.0;
    double tree_time_us = 0.0;
    double tree_algbw_gbps = 0.0;
    double tree_busbw_gbps = 0.0;
    double hier_time_us = 0.0;
    double hier_algbw_gbps = 0.0;
    double hier_busbw_gbps = 0.0;
    std::string best_algorithm;
};

class CollectiveEngine {
public:
    static CollectiveAlgo parse_algo(const std::string& name);
    static std::string algo_name(CollectiveAlgo algo);
    static CollectiveOp parse_op(const std::string& name);
    static std::string op_name(CollectiveOp op);

    /// Executes real multi-threaded collective reduction over float32 rank buffers,
    /// verifies numerical accuracy against an independent FP64 reference sum, and
    /// captures hardware-calibrated packet & Chrome-trace timelines.
    static CollectiveRunResult run_allreduce(
        int world_size,
        std::size_t num_elements,
        CollectiveAlgo algo,
        const ClusterTopology& topology);

    /// Executes a ring AllGather, ReduceScatter, or AllToAll over float32 rank
    /// buffers and verifies the result against an independent reference.
    /// `num_elements` is the full tensor size for AllGather/ReduceScatter and the
    /// per-rank buffer size for AllToAll.
    static CollectiveRunResult run_collective_op(
        CollectiveOp op,
        int world_size,
        std::size_t num_elements,
        const ClusterTopology& topology);

    /// Analytical + trace-calibrated sweep across tensor sizes to expose the
    /// latency-bound vs bandwidth-bound crossover between Ring and Halving-Doubling.
    static std::vector<BandwidthSweepPoint> sweep_bandwidth(
        const ClusterTopology& topology,
        const std::vector<std::size_t>& message_sizes_bytes);

    /// Picks the algorithm with the lowest modeled cost, similar to NCCL's tuner.
    static CollectiveAlgo select_algorithm(const ClusterTopology& topology, std::size_t bytes);
};

} // namespace firefly
