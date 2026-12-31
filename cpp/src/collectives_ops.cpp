#include "firefly/collectives.hpp"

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

float rank_value(int rank, std::size_t i) {
    return static_cast<float>(0.25 * (rank + 1) + 0.01 * static_cast<double>(i % 97));
}

void copy_chunk(const std::vector<float>& src, std::vector<float>& dst, const ChunkRange& chunk) {
    for (std::size_t i = 0; i < chunk.count; ++i) {
        dst[chunk.offset + i] = src[chunk.offset + i];
    }
}

void add_chunk(std::vector<float>& dst, const std::vector<float>& src, const ChunkRange& chunk) {
    for (std::size_t i = 0; i < chunk.count; ++i) {
        dst[chunk.offset + i] += src[chunk.offset + i];
    }
}

double bus_factor(CollectiveOp op, int world_size) {
    if (world_size <= 1) return 1.0;
    const double p = static_cast<double>(world_size);
    if (op == CollectiveOp::AllReduce) return 2.0 * (p - 1.0) / p;
    return (p - 1.0) / p;
}

void emit_ring_round(
    CollectiveRunResult& result,
    const ClusterTopology& topology,
    const std::vector<ChunkRange>& chunks,
    int world_size,
    int step,
    int global_round,
    double& clock_us,
    const char* phase,
    const char* trace_name,
    bool send_owns_chunk) {
    double round_max_us = 0.0;
    for (int r = 0; r < world_size; ++r) {
        const int send_chunk = send_owns_chunk
            ? (r - step + world_size) % world_size
            : (r - step + 1 + world_size) % world_size;
        const int dst = (r + 1) % world_size;
        const std::size_t bytes = chunks[static_cast<std::size_t>(send_chunk)].count * sizeof(float);
        const LinkSpec link = topology.link_between(r, dst);
        const double dur_us = topology.transfer_time_us(r, dst, bytes);
        round_max_us = std::max(round_max_us, dur_us);
        result.packets.push_back({
            global_round, phase, r, dst, send_chunk, bytes,
            clock_us, dur_us, ClusterTopology::interconnect_name(link.kind), link.bandwidth_gbps
        });
        result.trace_events.push_back({
            r, "comm_tx", trace_name, phase,
            clock_us, dur_us, bytes, r, dst, send_chunk, global_round
        });
    }
    clock_us += round_max_us;
}

} // namespace

CollectiveOp CollectiveEngine::parse_op(const std::string& name) {
    if (name == "allreduce" || name == "AllReduce") return CollectiveOp::AllReduce;
    if (name == "allgather" || name == "AllGather") return CollectiveOp::AllGather;
    if (name == "reducescatter" || name == "ReduceScatter") return CollectiveOp::ReduceScatter;
    if (name == "alltoall" || name == "AllToAll") return CollectiveOp::AllToAll;
    throw std::invalid_argument("Unknown collective op: " + name);
}

std::string CollectiveEngine::op_name(CollectiveOp op) {
    switch (op) {
    case CollectiveOp::AllReduce: return "AllReduce";
    case CollectiveOp::AllGather: return "AllGather";
    case CollectiveOp::ReduceScatter: return "ReduceScatter";
    case CollectiveOp::AllToAll: return "AllToAll";
    }
    return "Unknown";
}

CollectiveRunResult CollectiveEngine::run_collective_op(
    CollectiveOp op,
    int world_size,
    std::size_t num_elements,
    const ClusterTopology& topology) {
    if (op == CollectiveOp::AllReduce) {
        return run_allreduce(world_size, num_elements, CollectiveAlgo::RingAllReduce, topology);
    }
    if (world_size <= 0) throw std::invalid_argument("world_size must be >= 1");
    if (num_elements == 0) throw std::invalid_argument("num_elements must be >= 1");
    if (op == CollectiveOp::AllToAll && num_elements % static_cast<std::size_t>(world_size) != 0) {
        throw std::invalid_argument("AllToAll requires num_elements divisible by world_size");
    }

    CollectiveRunResult result;
    result.op = op_name(op);
    result.algorithm = "Ring" + op_name(op);
    result.world_size = world_size;
    result.tensor_elements = num_elements;
    result.tensor_bytes = num_elements * sizeof(float);

    if (world_size == 1) {
        result.passed_verification = true;
        return result;
    }

    const auto chunks = partition_chunks(num_elements, world_size);
    std::vector<std::vector<float>> ranks(
        static_cast<std::size_t>(world_size), std::vector<float>(num_elements, 0.0f));
    std::vector<std::vector<float>> inbox(
        static_cast<std::size_t>(world_size), std::vector<float>(num_elements, 0.0f));

    if (op == CollectiveOp::AllGather) {
        for (int r = 0; r < world_size; ++r) {
            const auto& owned = chunks[static_cast<std::size_t>(r)];
            for (std::size_t i = 0; i < owned.count; ++i) {
                ranks[static_cast<std::size_t>(r)][owned.offset + i] = rank_value(r, owned.offset + i);
            }
        }
    } else {
        for (int r = 0; r < world_size; ++r) {
            for (std::size_t i = 0; i < num_elements; ++i) {
                ranks[static_cast<std::size_t>(r)][i] = rank_value(r, i);
            }
        }
    }

    ThreadBarrier barrier(world_size);
    const auto t_start = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(world_size));

    if (op == CollectiveOp::ReduceScatter) {
        for (int r = 0; r < world_size; ++r) {
            workers.emplace_back([&, r]() {
                for (int s = 0; s < world_size - 1; ++s) {
                    const int send_chunk = (r - s + world_size) % world_size;
                    const int dst = (r + 1) % world_size;
                    copy_chunk(ranks[static_cast<std::size_t>(r)], inbox[static_cast<std::size_t>(dst)],
                               chunks[static_cast<std::size_t>(send_chunk)]);
                    barrier.arrive_and_wait();
                    const int recv_chunk = (r - s - 1 + world_size) % world_size;
                    add_chunk(ranks[static_cast<std::size_t>(r)], inbox[static_cast<std::size_t>(r)],
                              chunks[static_cast<std::size_t>(recv_chunk)]);
                    barrier.arrive_and_wait();
                }
            });
        }
    } else if (op == CollectiveOp::AllGather) {
        for (int r = 0; r < world_size; ++r) {
            workers.emplace_back([&, r]() {
                for (int s = 0; s < world_size - 1; ++s) {
                    const int send_chunk = (r - s + world_size) % world_size;
                    const int dst = (r + 1) % world_size;
                    copy_chunk(ranks[static_cast<std::size_t>(r)], inbox[static_cast<std::size_t>(dst)],
                               chunks[static_cast<std::size_t>(send_chunk)]);
                    barrier.arrive_and_wait();
                    const int recv_chunk = (r - s - 1 + world_size) % world_size;
                    copy_chunk(inbox[static_cast<std::size_t>(r)], ranks[static_cast<std::size_t>(r)],
                               chunks[static_cast<std::size_t>(recv_chunk)]);
                    barrier.arrive_and_wait();
                }
            });
        }
    } else {
        const std::size_t block = num_elements / static_cast<std::size_t>(world_size);
        for (int r = 0; r < world_size; ++r) {
            workers.emplace_back([&, r, block]() {
                std::vector<float> local = ranks[static_cast<std::size_t>(r)];
                for (int s = 1; s < world_size; ++s) {
                    const int dst = (r + s) % world_size;
                    const int src = (r - s + world_size) % world_size;
                    for (std::size_t i = 0; i < block; ++i) {
                        inbox[static_cast<std::size_t>(dst)][static_cast<std::size_t>(r) * block + i] =
                            local[static_cast<std::size_t>(dst) * block + i];
                    }
                    barrier.arrive_and_wait();
                    for (std::size_t i = 0; i < block; ++i) {
                        ranks[static_cast<std::size_t>(r)][static_cast<std::size_t>(src) * block + i] =
                            inbox[static_cast<std::size_t>(r)][static_cast<std::size_t>(src) * block + i];
                    }
                    barrier.arrive_and_wait();
                }
                for (std::size_t i = 0; i < block; ++i) {
                    ranks[static_cast<std::size_t>(r)][static_cast<std::size_t>(r) * block + i] =
                        local[static_cast<std::size_t>(r) * block + i];
                }
            });
        }
    }

    for (auto& w : workers) w.join();
    const auto t_end = std::chrono::steady_clock::now();
    result.wall_time_us = std::chrono::duration<double, std::micro>(t_end - t_start).count();

    double clock_us = 0.0;
    if (op == CollectiveOp::ReduceScatter) {
        for (int s = 0; s < world_size - 1; ++s) {
            emit_ring_round(result, topology, chunks, world_size, s, s, clock_us,
                            "reduce_scatter", "Ring ReduceScatter", true);
        }
    } else if (op == CollectiveOp::AllGather) {
        for (int s = 0; s < world_size - 1; ++s) {
            emit_ring_round(result, topology, chunks, world_size, s, s, clock_us,
                            "all_gather", "Ring AllGather", true);
        }
    } else {
        const std::size_t block_bytes = (num_elements / static_cast<std::size_t>(world_size)) * sizeof(float);
        for (int s = 1; s < world_size; ++s) {
            double round_max_us = 0.0;
            for (int r = 0; r < world_size; ++r) {
                const int dst = (r + s) % world_size;
                const LinkSpec link = topology.link_between(r, dst);
                const double dur_us = topology.transfer_time_us(r, dst, block_bytes);
                round_max_us = std::max(round_max_us, dur_us);
                result.packets.push_back({
                    s - 1, "all_to_all", r, dst, dst, block_bytes,
                    clock_us, dur_us, ClusterTopology::interconnect_name(link.kind), link.bandwidth_gbps
                });
                result.trace_events.push_back({
                    r, "comm_tx", "Ring AllToAll", "all_to_all",
                    clock_us, dur_us, block_bytes, r, dst, dst, s - 1
                });
            }
            clock_us += round_max_us;
        }
    }
    result.simulated_time_us = clock_us;

    double max_err = 0.0;
    if (op == CollectiveOp::AllGather) {
        for (int r = 0; r < world_size; ++r) {
            for (int owner = 0; owner < world_size; ++owner) {
                const auto& chunk = chunks[static_cast<std::size_t>(owner)];
                for (std::size_t i = 0; i < chunk.count; ++i) {
                    const double ref = rank_value(owner, chunk.offset + i);
                    max_err = std::max(max_err, std::abs(ranks[static_cast<std::size_t>(r)][chunk.offset + i] - ref));
                }
            }
        }
    } else if (op == CollectiveOp::ReduceScatter) {
        for (int r = 0; r < world_size; ++r) {
            // After ring ReduceScatter, rank r holds the fully reduced chunk (r + 1) % P.
            const auto& owned = chunks[static_cast<std::size_t>((r + 1) % world_size)];
            for (std::size_t i = 0; i < owned.count; ++i) {
                double ref = 0.0;
                for (int src = 0; src < world_size; ++src) ref += rank_value(src, owned.offset + i);
                max_err = std::max(max_err, std::abs(ranks[static_cast<std::size_t>(r)][owned.offset + i] - ref));
            }
        }
    } else {
        const std::size_t block = num_elements / static_cast<std::size_t>(world_size);
        for (int r = 0; r < world_size; ++r) {
            for (int src = 0; src < world_size; ++src) {
                for (std::size_t i = 0; i < block; ++i) {
                    const std::size_t idx = static_cast<std::size_t>(src) * block + i;
                    const double ref = rank_value(src, static_cast<std::size_t>(r) * block + i);
                    max_err = std::max(max_err, std::abs(ranks[static_cast<std::size_t>(r)][idx] - ref));
                }
            }
        }
    }
    result.max_abs_error = max_err;
    result.passed_verification = max_err < 1e-4;

    if (result.simulated_time_us > 0.0) {
        result.algbw_gbps = (static_cast<double>(result.tensor_bytes) / result.simulated_time_us) / 1e3;
        result.busbw_gbps = result.algbw_gbps * bus_factor(op, world_size);
    }
    return result;
}

} // namespace firefly
