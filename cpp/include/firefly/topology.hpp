#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace firefly {

enum class InterconnectKind {
    NVLink4,       // 450 GB/s unidirectional (900 GB/s bidirectional, H100 SXM5)
    NVLink3,       // 300 GB/s unidirectional (600 GB/s bidirectional, A100 SXM4)
    PCIeGen5,      // 64 GB/s unidirectional x16
    PCIeGen4,      // 32 GB/s unidirectional x16
    InfiniBandNDR, // 50 GB/s unidirectional (400 Gbps)
    RoCEv2,        // 25 GB/s unidirectional (200 Gbps)
    SharedMemory,  // Host CPU memory bus / local Gloo
    NVLink5,       // 900 GB/s unidirectional (1.8 TB/s bidirectional, B200)
    InfiniBandXDR  // 100 GB/s unidirectional (800 Gbps)
};

enum class GpuSku {
    H100_SXM5_80GB,
    A100_SXM4_80GB,
    L40S_48GB,
    RTX_4090_24GB,
    SimulatedCPU,
    H200_SXM_141GB,
    B200_180GB
};

struct GpuHardwareSpec {
    GpuSku sku;
    std::string name;
    double vram_gb;
    double fp16_tflops;
    double fp32_tflops;
    double hbm_bandwidth_gbps;
};

struct LinkSpec {
    int src_rank = 0;
    int dst_rank = 0;
    InterconnectKind kind = InterconnectKind::NVLink4;
    double bandwidth_gbps = 450.0; // Unidirectional GB/s (1e9 bytes/s)
    double latency_us = 1.2;       // Alpha startup latency in microseconds
};

struct ClusterTopology {
    int world_size = 8;
    int gpus_per_node = 8;
    GpuHardwareSpec gpu;
    InterconnectKind intra_node_link = InterconnectKind::NVLink4;
    InterconnectKind inter_node_link = InterconnectKind::InfiniBandNDR;
    std::vector<LinkSpec> links;

    static GpuHardwareSpec get_gpu_spec(GpuSku sku);
    static void get_link_defaults(InterconnectKind kind, double& out_bw_gbps, double& out_latency_us);
    static std::string interconnect_name(InterconnectKind kind);
    static GpuSku parse_gpu_sku(const std::string& name);
    static InterconnectKind parse_interconnect(const std::string& name);

    static ClusterTopology build(
        int world_size,
        int gpus_per_node,
        GpuSku sku,
        InterconnectKind intra_link,
        InterconnectKind inter_link);

    LinkSpec link_between(int src_rank, int dst_rank) const;
    double transfer_time_us(int src_rank, int dst_rank, std::size_t bytes) const;
};

} // namespace firefly
