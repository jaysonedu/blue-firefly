#include "firefly/collectives.hpp"
#include "firefly/schedule.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace firefly {

namespace {

class ThreadBarrier {
public:
    explicit ThreadBarrier(int count) : threshold_(count), count_(count), generation_(0) {}

    void arrive_and_wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        const std::size_t gen = generation_;
        if (--count_ == 0) {
            ++generation_;
            count_ = threshold_;
            cv_.notify_all();
        } else {
            cv_.wait(lock, [this, gen] { return gen != generation_; });
        }
    }

private:
    const int threshold_;
    int count_;
    std::size_t generation_;
    std::mutex mutex_;
    std::condition_variable cv_;
};

struct ChunkRange {
    std::size_t offset = 0;
    std::size_t count = 0;
};

std::vector<ChunkRange> partition_chunks(std::size_t total_elements, int world_size) {
    std::vector<ChunkRange> chunks(static_cast<std::size_t>(world_size));
    const std::size_t base = total_elements / static_cast<std::size_t>(world_size);
    const std::size_t rem = total_elements % static_cast<std::size_t>(world_size);
    std::size_t cursor = 0;
    for (int i = 0; i < world_size; ++i) {
        const std::size_t len = base + (static_cast<std::size_t>(i) < rem ? 1 : 0);
        chunks[static_cast<std::size_t>(i)] = {cursor, len};
        cursor += len;
    }
    return chunks;
}

bool is_power_of_two(int x) {
    return x > 0 && (x & (x - 1)) == 0;
}

int integer_log2(int x) {
    int k = 0;
    while ((1 << k) < x) {
        ++k;
    }
    return k;
}

} // namespace

CollectiveAlgo CollectiveEngine::parse_algo(const std::string& name) {
    if (name == "ring" || name == "RingAllReduce") {
        return CollectiveAlgo::RingAllReduce;
    }
    if (name == "tree" || name == "halving_doubling" || name == "RecursiveHalvingDoubling") {
        return CollectiveAlgo::RecursiveHalvingDoubling;
    }
    if (name == "hierarchical" || name == "HierarchicalAllReduce") {
        return CollectiveAlgo::HierarchicalAllReduce;
    }
    if (name == "auto" || name == "Auto") {
        return CollectiveAlgo::Auto;
    }
    throw std::invalid_argument("Unknown collective algorithm: " + name);
}

std::string CollectiveEngine::algo_name(CollectiveAlgo algo) {
    switch (algo) {
    case CollectiveAlgo::RingAllReduce: return "RingAllReduce";
    case CollectiveAlgo::RecursiveHalvingDoubling: return "RecursiveHalvingDoubling";
    case CollectiveAlgo::HierarchicalAllReduce: return "HierarchicalAllReduce";
    case CollectiveAlgo::Auto: return "Auto";
    }
    return "Unknown";
}

CollectiveRunResult CollectiveEngine::run_allreduce(
    int world_size,
    std::size_t num_elements,
    CollectiveAlgo algo,
    const ClusterTopology& topology) {
    if (world_size <= 0) {
        throw std::invalid_argument("world_size must be >= 1");
    }
    if (num_elements == 0) {
        throw std::invalid_argument("num_elements must be >= 1");
    }
    if (algo == CollectiveAlgo::RecursiveHalvingDoubling && !is_power_of_two(world_size)) {
        throw std::invalid_argument("RecursiveHalvingDoubling requires power-of-two world_size");
    }

    const std::size_t tensor_bytes = num_elements * sizeof(float);
    if (algo == CollectiveAlgo::Auto) {
        algo = (topology.world_size == world_size) ? select_algorithm(topology, tensor_bytes)
                                                   : CollectiveAlgo::RingAllReduce;
    }
    if (algo == CollectiveAlgo::HierarchicalAllReduce &&
        !supports_hierarchical(world_size, topology.gpus_per_node)) {
        throw std::invalid_argument("HierarchicalAllReduce requires world_size to be a multiple of gpus_per_node");
    }
    CollectiveRunResult result;
    result.op = "AllReduce";
    result.algorithm = algo_name(algo);
    result.world_size = world_size;
    result.tensor_elements = num_elements;
    result.tensor_bytes = tensor_bytes;

    // Initialize rank buffers deterministically and compute FP64 reference sum.
    std::vector<std::vector<float>> ranks(
        static_cast<std::size_t>(world_size),
        std::vector<float>(num_elements, 0.0f));
    std::vector<double> reference(num_elements, 0.0);

    for (int r = 0; r < world_size; ++r) {
        for (std::size_t i = 0; i < num_elements; ++i) {
            const float val = static_cast<float>(0.25 * (r + 1) + 0.01 * static_cast<double>(i % 97));
            ranks[static_cast<std::size_t>(r)][i] = val;
            reference[i] += static_cast<double>(val);
        }
    }

    if (world_size == 1) {
        result.passed_verification = true;
        result.max_abs_error = 0.0;
        return result;
    }

    const auto chunks = partition_chunks(num_elements, world_size);
    std::vector<std::vector<float>> inbox(
        static_cast<std::size_t>(world_size),
        std::vector<float>(num_elements, 0.0f));

    ThreadBarrier barrier(world_size);
    const auto t_start = std::chrono::steady_clock::now();

    if (algo == CollectiveAlgo::RingAllReduce) {
        std::vector<std::thread> workers;
        workers.reserve(static_cast<std::size_t>(world_size));

        for (int r = 0; r < world_size; ++r) {
            workers.emplace_back([&, r]() {
                // Phase 1: Reduce-Scatter (P - 1 rounds)
                for (int s = 0; s < world_size - 1; ++s) {
                    const int send_chunk = (r - s + world_size) % world_size;
                    const int dst = (r + 1) % world_size;
                    const auto& sc = chunks[static_cast<std::size_t>(send_chunk)];
                    for (std::size_t i = 0; i < sc.count; ++i) {
                        inbox[static_cast<std::size_t>(dst)][sc.offset + i] =
                            ranks[static_cast<std::size_t>(r)][sc.offset + i];
                    }
                    barrier.arrive_and_wait();

                    const int recv_chunk = (r - s - 1 + world_size) % world_size;
                    const auto& rc = chunks[static_cast<std::size_t>(recv_chunk)];
                    for (std::size_t i = 0; i < rc.count; ++i) {
                        ranks[static_cast<std::size_t>(r)][rc.offset + i] +=
                            inbox[static_cast<std::size_t>(r)][rc.offset + i];
                    }
                    barrier.arrive_and_wait();
                }

                // Phase 2: AllGather (P - 1 rounds)
                for (int s = 0; s < world_size - 1; ++s) {
                    const int send_chunk = (r - s + 1 + world_size) % world_size;
                    const int dst = (r + 1) % world_size;
                    const auto& sc = chunks[static_cast<std::size_t>(send_chunk)];
                    for (std::size_t i = 0; i < sc.count; ++i) {
                        inbox[static_cast<std::size_t>(dst)][sc.offset + i] =
                            ranks[static_cast<std::size_t>(r)][sc.offset + i];
                    }
                    barrier.arrive_and_wait();

                    const int recv_chunk = (r - s + world_size) % world_size;
                    const auto& rc = chunks[static_cast<std::size_t>(recv_chunk)];
                    for (std::size_t i = 0; i < rc.count; ++i) {
                        ranks[static_cast<std::size_t>(r)][rc.offset + i] =
                            inbox[static_cast<std::size_t>(r)][rc.offset + i];
                    }
                    barrier.arrive_and_wait();
                }
            });
        }
        for (auto& w : workers) {
            w.join();
        }

        // Emit hardware-calibrated packet & trace timeline for Ring AllReduce.
        double clock_us = 0.0;
        int global_round = 0;
        for (int s = 0; s < world_size - 1; ++s, ++global_round) {
            double round_max_us = 0.0;
            for (int r = 0; r < world_size; ++r) {
                const int send_chunk = (r - s + world_size) % world_size;
                const int dst = (r + 1) % world_size;
                const std::size_t bytes = chunks[static_cast<std::size_t>(send_chunk)].count * sizeof(float);
                const LinkSpec link = topology.link_between(r, dst);
                const double dur_us = topology.transfer_time_us(r, dst, bytes);
                round_max_us = std::max(round_max_us, dur_us);

                result.packets.push_back({
                    global_round, "reduce_scatter", r, dst, send_chunk, bytes,
                    clock_us, dur_us, ClusterTopology::interconnect_name(link.kind), link.bandwidth_gbps
                });
                result.trace_events.push_back({
                    r, "comm_tx", "Ring ReduceScatter", "reduce_scatter",
                    clock_us, dur_us, bytes, r, dst, send_chunk, global_round
                });
            }
            clock_us += round_max_us;
        }
        for (int s = 0; s < world_size - 1; ++s, ++global_round) {
            double round_max_us = 0.0;
            for (int r = 0; r < world_size; ++r) {
                const int send_chunk = (r - s + 1 + world_size) % world_size;
                const int dst = (r + 1) % world_size;
                const std::size_t bytes = chunks[static_cast<std::size_t>(send_chunk)].count * sizeof(float);
                const LinkSpec link = topology.link_between(r, dst);
                const double dur_us = topology.transfer_time_us(r, dst, bytes);
                round_max_us = std::max(round_max_us, dur_us);

                result.packets.push_back({
                    global_round, "all_gather", r, dst, send_chunk, bytes,
                    clock_us, dur_us, ClusterTopology::interconnect_name(link.kind), link.bandwidth_gbps
                });
                result.trace_events.push_back({
                    r, "comm_tx", "Ring AllGather", "all_gather",
                    clock_us, dur_us, bytes, r, dst, send_chunk, global_round
                });
            }
            clock_us += round_max_us;
        }
        result.simulated_time_us = clock_us;
    } else if (algo == CollectiveAlgo::HierarchicalAllReduce) {
        const auto schedule = build_hierarchical_schedule(
            world_size, topology.gpus_per_node, num_elements, topology.inter_node_link);
        execute_schedule(schedule, ranks);
        result.simulated_time_us = emit_schedule_timeline(schedule, topology, result);
    } else {
        // Recursive Halving-Doubling (power-of-two world_size)
        const int log_p = integer_log2(world_size);
        std::vector<std::thread> workers;
        workers.reserve(static_cast<std::size_t>(world_size));

        for (int r = 0; r < world_size; ++r) {
            workers.emplace_back([&, r]() {
                // Phase 1: Recursive Halving (Reduce-Scatter)
                for (int k = 0; k < log_p; ++k) {
                    const int b = (log_p - 1) - k;
                    const int half = 1 << b;
                    const int peer = r ^ half;
                    const int block_start = (r >> (b + 1)) << (b + 1);
                    const bool is_lower = (r & half) == 0;
                    const int send_c0 = is_lower ? (block_start + half) : block_start;
                    const int recv_c0 = is_lower ? block_start : (block_start + half);

                    for (int c = 0; c < half; ++c) {
                        const auto& sc = chunks[static_cast<std::size_t>(send_c0 + c)];
                        for (std::size_t i = 0; i < sc.count; ++i) {
                            inbox[static_cast<std::size_t>(peer)][sc.offset + i] =
                                ranks[static_cast<std::size_t>(r)][sc.offset + i];
                        }
                    }
                    barrier.arrive_and_wait();

                    for (int c = 0; c < half; ++c) {
                        const auto& rc = chunks[static_cast<std::size_t>(recv_c0 + c)];
                        for (std::size_t i = 0; i < rc.count; ++i) {
                            ranks[static_cast<std::size_t>(r)][rc.offset + i] +=
                                inbox[static_cast<std::size_t>(r)][rc.offset + i];
                        }
                    }
                    barrier.arrive_and_wait();
                }

                // Phase 2: Recursive Doubling (AllGather)
                for (int k = 0; k < log_p; ++k) {
                    const int b = k;
                    const int half = 1 << b;
                    const int peer = r ^ half;
                    const int send_c0 = (r >> b) << b;
                    const int recv_c0 = (peer >> b) << b;

                    for (int c = 0; c < half; ++c) {
                        const auto& sc = chunks[static_cast<std::size_t>(send_c0 + c)];
                        for (std::size_t i = 0; i < sc.count; ++i) {
                            inbox[static_cast<std::size_t>(peer)][sc.offset + i] =
                                ranks[static_cast<std::size_t>(r)][sc.offset + i];
                        }
                    }
                    barrier.arrive_and_wait();

                    for (int c = 0; c < half; ++c) {
                        const auto& rc = chunks[static_cast<std::size_t>(recv_c0 + c)];
                        for (std::size_t i = 0; i < rc.count; ++i) {
                            ranks[static_cast<std::size_t>(r)][rc.offset + i] =
                                inbox[static_cast<std::size_t>(r)][rc.offset + i];
                        }
                    }
                    barrier.arrive_and_wait();
                }
            });
        }
        for (auto& w : workers) {
            w.join();
        }

        double clock_us = 0.0;
        int global_round = 0;
        for (int k = 0; k < log_p; ++k, ++global_round) {
            const int b = (log_p - 1) - k;
            const int half = 1 << b;
            double round_max_us = 0.0;
            for (int r = 0; r < world_size; ++r) {
                const int peer = r ^ half;
                const int block_start = (r >> (b + 1)) << (b + 1);
                const bool is_lower = (r & half) == 0;
                const int send_c0 = is_lower ? (block_start + half) : block_start;
                std::size_t bytes = 0;
                for (int c = 0; c < half; ++c) {
                    bytes += chunks[static_cast<std::size_t>(send_c0 + c)].count * sizeof(float);
                }
                const LinkSpec link = topology.link_between(r, peer);
                const double dur_us = topology.transfer_time_us(r, peer, bytes);
                round_max_us = std::max(round_max_us, dur_us);

                result.packets.push_back({
                    global_round, "reduce_scatter", r, peer, send_c0, bytes,
                    clock_us, dur_us, ClusterTopology::interconnect_name(link.kind), link.bandwidth_gbps
                });
                result.trace_events.push_back({
                    r, "comm_tx", "Tree ReduceScatter", "reduce_scatter",
                    clock_us, dur_us, bytes, r, peer, send_c0, global_round
                });
            }
            clock_us += round_max_us;
        }
        for (int k = 0; k < log_p; ++k, ++global_round) {
            const int b = k;
            const int half = 1 << b;
            double round_max_us = 0.0;
            for (int r = 0; r < world_size; ++r) {
                const int peer = r ^ half;
                const int send_c0 = (r >> b) << b;
                std::size_t bytes = 0;
                for (int c = 0; c < half; ++c) {
                    bytes += chunks[static_cast<std::size_t>(send_c0 + c)].count * sizeof(float);
                }
                const LinkSpec link = topology.link_between(r, peer);
                const double dur_us = topology.transfer_time_us(r, peer, bytes);
                round_max_us = std::max(round_max_us, dur_us);

                result.packets.push_back({
                    global_round, "all_gather", r, peer, send_c0, bytes,
                    clock_us, dur_us, ClusterTopology::interconnect_name(link.kind), link.bandwidth_gbps
                });
                result.trace_events.push_back({
                    r, "comm_tx", "Tree AllGather", "all_gather",
                    clock_us, dur_us, bytes, r, peer, send_c0, global_round
                });
            }
            clock_us += round_max_us;
        }
        result.simulated_time_us = clock_us;
    }

    const auto t_end = std::chrono::steady_clock::now();
    result.wall_time_us = std::chrono::duration<double, std::micro>(t_end - t_start).count();

    // Verify numerical accuracy across every rank & element.
    double max_err = 0.0;
    for (int r = 0; r < world_size; ++r) {
        for (std::size_t i = 0; i < num_elements; ++i) {
            const double err = std::abs(static_cast<double>(ranks[static_cast<std::size_t>(r)][i]) - reference[i]);
            max_err = std::max(max_err, err);
        }
    }
    result.max_abs_error = max_err;
    // FP32 accumulation error grows with the magnitude of the sum.
    const double magnitude = reference.empty() ? 1.0 : std::max(1.0, std::abs(reference.back()));
    result.passed_verification = (max_err < std::max(1e-3, 1e-5 * magnitude));

    if (result.simulated_time_us > 0.0) {
        // bytes / us == 1e6 bytes/sec; divide by 1e3 -> GB/s (1e9 bytes/sec)
        result.algbw_gbps = (static_cast<double>(tensor_bytes) / result.simulated_time_us) / 1e3;
        const double factor = 2.0 * static_cast<double>(world_size - 1) / static_cast<double>(world_size);
        result.busbw_gbps = result.algbw_gbps * factor;
    }

    return result;
}

std::vector<BandwidthSweepPoint> CollectiveEngine::sweep_bandwidth(
    const ClusterTopology& topology,
    const std::vector<std::size_t>& message_sizes_bytes) {
    const int p = topology.world_size;
    std::vector<BandwidthSweepPoint> out;
    out.reserve(message_sizes_bytes.size());

    // Identify bottleneck link in ring and in halving-doubling topology.
    double ring_bw_gbps = 1e9;
    double ring_lat_us = 0.0;
    for (int r = 0; r < p; ++r) {
        const auto link = topology.link_between(r, (r + 1) % p);
        ring_bw_gbps = std::min(ring_bw_gbps, link.bandwidth_gbps);
        ring_lat_us = std::max(ring_lat_us, link.latency_us);
    }

    const bool can_tree = is_power_of_two(p) && p > 1;
    const int log_p = can_tree ? integer_log2(p) : 0;

    // For tree, cross-node happens whenever bit >= log2(gpus_per_node), while intra-node uses intra link.
    double intra_bw = 0.0, intra_lat = 0.0;
    double inter_bw = 0.0, inter_lat = 0.0;
    ClusterTopology::get_link_defaults(topology.intra_node_link, intra_bw, intra_lat);
    ClusterTopology::get_link_defaults(topology.inter_node_link, inter_bw, inter_lat);

    for (std::size_t bytes : message_sizes_bytes) {
        BandwidthSweepPoint pt;
        pt.bytes = bytes;

        if (p <= 1) {
            out.push_back(pt);
            continue;
        }

        const double ring_chunk = static_cast<double>(bytes) / static_cast<double>(p);
        const double ring_step_us = ring_lat_us + ring_chunk / (ring_bw_gbps * 1e3);
        pt.ring_time_us = 2.0 * static_cast<double>(p - 1) * ring_step_us;
        pt.ring_algbw_gbps = (static_cast<double>(bytes) / pt.ring_time_us) / 1e3;
        const double factor = 2.0 * static_cast<double>(p - 1) / static_cast<double>(p);
        pt.ring_busbw_gbps = pt.ring_algbw_gbps * factor;

        if (can_tree) {
            double tree_us = 0.0;
            for (int k = 0; k < log_p; ++k) {
                const int b = (log_p - 1) - k;
                const int half = 1 << b;
                const bool crosses_node = (0 ^ half) >= topology.gpus_per_node;
                const double bw = crosses_node ? inter_bw : intra_bw;
                const double lat = crosses_node ? inter_lat : intra_lat;
                const double round_bytes = static_cast<double>(bytes) * static_cast<double>(half) / static_cast<double>(p);
                // Reduce-scatter round + symmetric AllGather round
                tree_us += 2.0 * (lat + round_bytes / (bw * 1e3));
            }
            pt.tree_time_us = tree_us;
            pt.tree_algbw_gbps = (static_cast<double>(bytes) / tree_us) / 1e3;
            pt.tree_busbw_gbps = pt.tree_algbw_gbps * factor;
        }

        pt.hier_time_us = estimate_hierarchical_us(topology, static_cast<double>(bytes));
        if (pt.hier_time_us > 0.0) {
            pt.hier_algbw_gbps = (static_cast<double>(bytes) / pt.hier_time_us) / 1e3;
            pt.hier_busbw_gbps = pt.hier_algbw_gbps * factor;
        }

        double best = pt.ring_time_us;
        CollectiveAlgo choice = CollectiveAlgo::RingAllReduce;
        if (pt.tree_time_us > 0.0 && pt.tree_time_us < best) {
            best = pt.tree_time_us;
            choice = CollectiveAlgo::RecursiveHalvingDoubling;
        }
        // On a single node the hierarchical schedule degenerates to a plain ring.
        if (p > topology.gpus_per_node && pt.hier_time_us > 0.0 && pt.hier_time_us < best) {
            choice = CollectiveAlgo::HierarchicalAllReduce;
        }
        pt.best_algorithm = algo_name(choice);

        out.push_back(pt);
    }
    return out;
}

CollectiveAlgo CollectiveEngine::select_algorithm(const ClusterTopology& topology, std::size_t bytes) {
    if (topology.world_size <= 1) return CollectiveAlgo::RingAllReduce;
    return parse_algo(sweep_bandwidth(topology, {bytes}).front().best_algorithm);
}

} // namespace firefly
