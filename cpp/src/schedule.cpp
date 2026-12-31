#include "firefly/schedule.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <thread>
#include <utility>

namespace firefly {

namespace {

struct Range {
    std::size_t offset = 0;
    std::size_t count = 0;
};

std::vector<Range> split(Range whole, int parts) {
    std::vector<Range> out;
    out.reserve(static_cast<std::size_t>(parts));
    const std::size_t base = whole.count / static_cast<std::size_t>(parts);
    const std::size_t rem = whole.count % static_cast<std::size_t>(parts);
    std::size_t cursor = whole.offset;
    for (int i = 0; i < parts; ++i) {
        const std::size_t len = base + (static_cast<std::size_t>(i) < rem ? 1 : 0);
        out.push_back({cursor, len});
        cursor += len;
    }
    return out;
}

bool is_pow2(int x) { return x > 0 && (x & (x - 1)) == 0; }

void push(ScheduledRound& round, int src, int dst, int chunk, Range r) {
    round.transfers.push_back({src, dst, chunk, r.offset, r.count});
}

/// Appends one ring step for `group` to `round`. After the ReduceScatter phase,
/// member i owns chunk (i + 1) % n.
void ring_step(ScheduledRound& round, const std::vector<int>& group, const std::vector<Range>& chunks, int s) {
    const int n = static_cast<int>(group.size());
    for (int i = 0; i < n; ++i) {
        const int c = round.reduce ? (i - s + n) % n : (i - s + 1 + n) % n;
        push(round, group[i], group[(i + 1) % n], c, chunks[c]);
    }
}

void append_ring_phase(
    CollectiveSchedule& out,
    const std::vector<std::vector<int>>& groups,
    const std::vector<std::vector<Range>>& chunks,
    bool reduce,
    const char* label) {
    const int n = static_cast<int>(groups.front().size());
    for (int s = 0; s < n - 1; ++s) {
        ScheduledRound round{reduce, label, {}};
        for (std::size_t g = 0; g < groups.size(); ++g) {
            ring_step(round, groups[g], chunks[g], s);
        }
        out.push_back(std::move(round));
    }
}

/// Recursive doubling over a power-of-two group: log2(n) full-shard exchanges.
void append_doubling(
    CollectiveSchedule& out,
    const std::vector<std::vector<int>>& groups,
    const std::vector<Range>& shards) {
    const int n = static_cast<int>(groups.front().size());
    for (int d = 1; d < n; d <<= 1) {
        ScheduledRound round{true, "Inter-node AllReduce", {}};
        for (std::size_t g = 0; g < groups.size(); ++g) {
            for (int i = 0; i < n; ++i) {
                push(round, groups[g][i], groups[g][i ^ d], static_cast<int>(g), shards[g]);
            }
        }
        out.push_back(std::move(round));
    }
}

struct Link {
    double bw;
    double lat;
    double us(double bytes) const { return lat + bytes / (bw * 1e3); }
};

Link link_of(InterconnectKind kind) {
    Link l{0.0, 0.0};
    ClusterTopology::get_link_defaults(kind, l.bw, l.lat);
    return l;
}

double ring_us(const Link& l, int n, double bytes) {
    return 2.0 * (n - 1) * l.us(bytes / n);
}

double doubling_us(const Link& l, int n, double bytes) {
    return std::log2(static_cast<double>(n)) * l.us(bytes);
}

bool prefer_doubling(const Link& l, int n, double bytes) {
    return is_pow2(n) && doubling_us(l, n, bytes) < ring_us(l, n, bytes);
}

} // namespace

bool supports_hierarchical(int world_size, int gpus_per_node) {
    return gpus_per_node > 0 && world_size % gpus_per_node == 0;
}

CollectiveSchedule build_hierarchical_schedule(
    int world_size, int gpus_per_node, std::size_t num_elements, InterconnectKind inter_link) {
    if (!supports_hierarchical(world_size, gpus_per_node)) {
        throw std::invalid_argument("HierarchicalAllReduce requires world_size to be a multiple of gpus_per_node");
    }
    const int g = gpus_per_node;
    const int nodes = world_size / g;

    std::vector<std::vector<int>> intra(nodes), inter(g);
    for (int r = 0; r < world_size; ++r) {
        intra[r / g].push_back(r);
        inter[r % g].push_back(r);
    }

    const auto chunks = split({0, num_elements}, g);
    const std::vector<std::vector<Range>> intra_chunks(nodes, chunks);
    std::vector<Range> shards(g);
    for (int i = 0; i < g; ++i) shards[i] = chunks[(i + 1) % g];

    CollectiveSchedule out;
    append_ring_phase(out, intra, intra_chunks, true, "Intra-node ReduceScatter");

    if (nodes > 1) {
        const double shard_bytes = static_cast<double>(num_elements) * sizeof(float) / g;
        if (prefer_doubling(link_of(inter_link), nodes, shard_bytes)) {
            append_doubling(out, inter, shards);
        } else {
            std::vector<std::vector<Range>> sub;
            for (const auto& s : shards) sub.push_back(split(s, nodes));
            append_ring_phase(out, inter, sub, true, "Inter-node ReduceScatter");
            append_ring_phase(out, inter, sub, false, "Inter-node AllGather");
        }
    }

    append_ring_phase(out, intra, intra_chunks, false, "Intra-node AllGather");
    return out;
}

void execute_schedule(const CollectiveSchedule& schedule, std::vector<std::vector<float>>& ranks) {
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    for (const auto& round : schedule) {
        const auto& ts = round.transfers;
        std::vector<std::vector<float>> staged(ts.size());
        for (std::size_t i = 0; i < ts.size(); ++i) {
            const auto begin = ranks[ts[i].src].begin() + static_cast<std::ptrdiff_t>(ts[i].offset);
            staged[i].assign(begin, begin + static_cast<std::ptrdiff_t>(ts[i].count));
        }
        // Each destination range is written by exactly one transfer per round.
        auto apply = [&](std::size_t first, std::size_t stride) {
            for (std::size_t i = first; i < ts.size(); i += stride) {
                float* dst = ranks[ts[i].dst].data() + ts[i].offset;
                const float* src = staged[i].data();
                for (std::size_t k = 0; k < ts[i].count; ++k) {
                    dst[k] = round.reduce ? dst[k] + src[k] : src[k];
                }
            }
        };
        const bool small = ts.empty() || ts.front().count * ts.size() < 65536;
        const std::size_t workers = small ? 1 : std::min<std::size_t>(hw, ts.size());
        std::vector<std::thread> pool;
        for (std::size_t w = 1; w < workers; ++w) pool.emplace_back(apply, w, workers);
        apply(0, std::max<std::size_t>(1, workers));
        for (auto& t : pool) t.join();
    }
}

double emit_schedule_timeline(
    const CollectiveSchedule& schedule,
    const ClusterTopology& topology,
    CollectiveRunResult& result) {
    double clock_us = 0.0;
    int idx = 0;
    for (const auto& round : schedule) {
        const char* phase = round.reduce ? "reduce_scatter" : "all_gather";
        double round_us = 0.0;
        for (const auto& t : round.transfers) {
            const std::size_t bytes = t.count * sizeof(float);
            const LinkSpec link = topology.link_between(t.src, t.dst);
            const double dur = topology.transfer_time_us(t.src, t.dst, bytes);
            round_us = std::max(round_us, dur);
            result.packets.push_back({idx, phase, t.src, t.dst, t.chunk_id, bytes, clock_us, dur,
                                      ClusterTopology::interconnect_name(link.kind), link.bandwidth_gbps});
            result.trace_events.push_back({t.src, "comm_tx", round.label, phase, clock_us, dur, bytes,
                                           t.src, t.dst, t.chunk_id, idx});
        }
        clock_us += round_us;
        ++idx;
    }
    return clock_us;
}

double estimate_hierarchical_us(const ClusterTopology& topology, double bytes) {
    const int g = topology.gpus_per_node;
    if (!supports_hierarchical(topology.world_size, g)) return 0.0;
    const int nodes = topology.world_size / g;
    double total = g > 1 ? ring_us(link_of(topology.intra_node_link), g, bytes) : 0.0;
    if (nodes > 1) {
        const Link inter = link_of(topology.inter_node_link);
        const double shard = bytes / g;
        total += prefer_doubling(inter, nodes, shard) ? doubling_us(inter, nodes, shard)
                                                      : ring_us(inter, nodes, shard);
    }
    return total;
}

} // namespace firefly
