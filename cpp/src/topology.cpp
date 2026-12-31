#include "firefly/topology.hpp"

#include <algorithm>
#include <stdexcept>

namespace firefly {

GpuHardwareSpec ClusterTopology::get_gpu_spec(GpuSku sku) {
    switch (sku) {
    case GpuSku::H100_SXM5_80GB:
        return {sku, "NVIDIA H100 SXM5 80GB", 80.0, 989.0, 67.0, 3350.0};
    case GpuSku::A100_SXM4_80GB:
        return {sku, "NVIDIA A100 SXM4 80GB", 80.0, 312.0, 19.5, 2039.0};
    case GpuSku::L40S_48GB:
        return {sku, "NVIDIA L40S 48GB", 48.0, 362.0, 91.6, 864.0};
    case GpuSku::RTX_4090_24GB:
        return {sku, "NVIDIA RTX 4090 24GB", 24.0, 165.0, 82.6, 1008.0};
    case GpuSku::H200_SXM_141GB:
        return {sku, "NVIDIA H200 SXM 141GB", 141.0, 989.0, 67.0, 4800.0};
    case GpuSku::B200_180GB:
        return {sku, "NVIDIA B200 180GB", 180.0, 2250.0, 75.0, 7700.0};
    case GpuSku::SimulatedCPU:
        return {sku, "Host CPU / Gloo Rank", 64.0, 2.5, 2.5, 68.0};
    }
    return {GpuSku::H100_SXM5_80GB, "NVIDIA H100 SXM5 80GB", 80.0, 989.0, 67.0, 3350.0};
}

void ClusterTopology::get_link_defaults(InterconnectKind kind, double& out_bw_gbps, double& out_latency_us) {
    switch (kind) {
    case InterconnectKind::NVLink4:
        out_bw_gbps = 450.0;
        out_latency_us = 1.1;
        return;
    case InterconnectKind::NVLink3:
        out_bw_gbps = 300.0;
        out_latency_us = 1.4;
        return;
    case InterconnectKind::PCIeGen5:
        out_bw_gbps = 64.0;
        out_latency_us = 2.5;
        return;
    case InterconnectKind::PCIeGen4:
        out_bw_gbps = 32.0;
        out_latency_us = 3.2;
        return;
    case InterconnectKind::InfiniBandNDR:
        out_bw_gbps = 50.0; // 400 Gbps
        out_latency_us = 2.0;
        return;
    case InterconnectKind::RoCEv2:
        out_bw_gbps = 25.0; // 200 Gbps
        out_latency_us = 4.5;
        return;
    case InterconnectKind::NVLink5:
        out_bw_gbps = 900.0;
        out_latency_us = 1.0;
        return;
    case InterconnectKind::InfiniBandXDR:
        out_bw_gbps = 100.0; // 800 Gbps
        out_latency_us = 1.8;
        return;
    case InterconnectKind::SharedMemory:
        out_bw_gbps = 45.0;
        out_latency_us = 0.8;
        return;
    }
}

std::string ClusterTopology::interconnect_name(InterconnectKind kind) {
    switch (kind) {
    case InterconnectKind::NVLink4: return "NVLink 4.0 (450 GB/s)";
    case InterconnectKind::NVLink3: return "NVLink 3.0 (300 GB/s)";
    case InterconnectKind::PCIeGen5: return "PCIe Gen5 x16 (64 GB/s)";
    case InterconnectKind::PCIeGen4: return "PCIe Gen4 x16 (32 GB/s)";
    case InterconnectKind::InfiniBandNDR: return "InfiniBand NDR (50 GB/s)";
    case InterconnectKind::RoCEv2: return "RoCEv2 200G (25 GB/s)";
    case InterconnectKind::SharedMemory: return "Host Shared Memory";
    case InterconnectKind::NVLink5: return "NVLink 5.0 (900 GB/s)";
    case InterconnectKind::InfiniBandXDR: return "InfiniBand XDR (100 GB/s)";
    }
    return "Unknown";
}

GpuSku ClusterTopology::parse_gpu_sku(const std::string& name) {
    if (name == "H100" || name == "H100_SXM5_80GB") return GpuSku::H100_SXM5_80GB;
    if (name == "A100" || name == "A100_SXM4_80GB") return GpuSku::A100_SXM4_80GB;
    if (name == "L40S" || name == "L40S_48GB") return GpuSku::L40S_48GB;
    if (name == "RTX4090" || name == "RTX_4090_24GB") return GpuSku::RTX_4090_24GB;
    if (name == "CPU" || name == "SimulatedCPU") return GpuSku::SimulatedCPU;
    if (name == "H200" || name == "H200_SXM_141GB") return GpuSku::H200_SXM_141GB;
    if (name == "B200" || name == "B200_180GB") return GpuSku::B200_180GB;
    throw std::invalid_argument("Unknown GPU SKU: " + name);
}

InterconnectKind ClusterTopology::parse_interconnect(const std::string& name) {
    if (name == "NVLink4") return InterconnectKind::NVLink4;
    if (name == "NVLink3") return InterconnectKind::NVLink3;
    if (name == "PCIeGen5") return InterconnectKind::PCIeGen5;
    if (name == "PCIeGen4") return InterconnectKind::PCIeGen4;
    if (name == "InfiniBandNDR") return InterconnectKind::InfiniBandNDR;
    if (name == "RoCEv2") return InterconnectKind::RoCEv2;
    if (name == "SharedMemory") return InterconnectKind::SharedMemory;
    if (name == "NVLink5") return InterconnectKind::NVLink5;
    if (name == "InfiniBandXDR") return InterconnectKind::InfiniBandXDR;
    throw std::invalid_argument("Unknown interconnect kind: " + name);
}

ClusterTopology ClusterTopology::build(
    int world_size,
    int gpus_per_node,
    GpuSku sku,
    InterconnectKind intra_link,
    InterconnectKind inter_link) {
    if (world_size <= 0) {
        throw std::invalid_argument("world_size must be positive");
    }
    if (gpus_per_node <= 0) {
        gpus_per_node = world_size;
    }

    ClusterTopology topo;
    topo.world_size = world_size;
    topo.gpus_per_node = std::min(gpus_per_node, world_size);
    topo.gpu = get_gpu_spec(sku);
    topo.intra_node_link = intra_link;
    topo.inter_node_link = inter_link;

    double intra_bw = 0.0, intra_lat = 0.0;
    double inter_bw = 0.0, inter_lat = 0.0;
    get_link_defaults(intra_link, intra_bw, intra_lat);
    get_link_defaults(inter_link, inter_bw, inter_lat);

    topo.links.reserve(static_cast<std::size_t>(world_size) * world_size);
    for (int src = 0; src < world_size; ++src) {
        for (int dst = 0; dst < world_size; ++dst) {
            if (src == dst) continue;
            bool same_node = (src / topo.gpus_per_node) == (dst / topo.gpus_per_node);
            LinkSpec link;
            link.src_rank = src;
            link.dst_rank = dst;
            link.kind = same_node ? intra_link : inter_link;
            link.bandwidth_gbps = same_node ? intra_bw : inter_bw;
            link.latency_us = same_node ? intra_lat : inter_lat;
            topo.links.push_back(link);
        }
    }
    return topo;
}

LinkSpec ClusterTopology::link_between(int src_rank, int dst_rank) const {
    if (src_rank == dst_rank) {
        return {src_rank, dst_rank, InterconnectKind::SharedMemory, 1000.0, 0.1};
    }
    bool same_node = (src_rank / gpus_per_node) == (dst_rank / gpus_per_node);
    InterconnectKind kind = same_node ? intra_node_link : inter_node_link;
    double bw = 0.0, lat = 0.0;
    get_link_defaults(kind, bw, lat);
    return {src_rank, dst_rank, kind, bw, lat};
}

double ClusterTopology::transfer_time_us(int src_rank, int dst_rank, std::size_t bytes) const {
    if (src_rank == dst_rank || bytes == 0) {
        return 0.0;
    }
    const LinkSpec link = link_between(src_rank, dst_rank);
    // link.bandwidth_gbps is in 1e9 bytes/sec -> 1e3 bytes/us.
    const double bytes_per_us = link.bandwidth_gbps * 1e3;
    return link.latency_us + static_cast<double>(bytes) / bytes_per_us;
}

} // namespace firefly
