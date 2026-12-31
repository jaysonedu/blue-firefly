"""Curated cluster presets exposed to the Observatory UI."""

from __future__ import annotations

from .schemas import ClusterPreset

CLUSTER_PRESETS: list[ClusterPreset] = [
    ClusterPreset(
        id="h100_8x_nvlink",
        label="8x H100 SXM5 (1 node)",
        world_size=8,
        gpus_per_node=8,
        gpu_sku="H100_SXM5_80GB",
        intra_node_link="NVLink4",
        inter_node_link="InfiniBandNDR",
        description="Single HGX H100 node with fully connected NVSwitch fabric.",
    ),
    ClusterPreset(
        id="h100_16x_ndr",
        label="16x H100 SXM5 (2 nodes, IB NDR)",
        world_size=16,
        gpus_per_node=8,
        gpu_sku="H100_SXM5_80GB",
        intra_node_link="NVLink4",
        inter_node_link="InfiniBandNDR",
        description="Two HGX H100 nodes joined by 400 Gb/s InfiniBand NDR.",
    ),
    ClusterPreset(
        id="h100_32x_roce",
        label="32x H100 SXM5 (4 nodes, RoCEv2)",
        world_size=32,
        gpus_per_node=8,
        gpu_sku="H100_SXM5_80GB",
        intra_node_link="NVLink4",
        inter_node_link="RoCEv2",
        description="Four H100 nodes on a 200 Gb/s RoCEv2 Ethernet fabric.",
    ),
    ClusterPreset(
        id="a100_16x_ndr",
        label="16x A100 SXM4 (2 nodes, IB NDR)",
        world_size=16,
        gpus_per_node=8,
        gpu_sku="A100_SXM4_80GB",
        intra_node_link="NVLink3",
        inter_node_link="InfiniBandNDR",
        description="Two DGX A100 nodes with NVLink 3 inside each node.",
    ),
    ClusterPreset(
        id="l40s_8x_pcie",
        label="8x L40S (PCIe Gen4)",
        world_size=8,
        gpus_per_node=8,
        gpu_sku="L40S_48GB",
        intra_node_link="PCIeGen4",
        inter_node_link="RoCEv2",
        description="PCIe-only inference and fine-tuning server without NVLink.",
    ),
    ClusterPreset(
        id="rtx4090_4x",
        label="4x RTX 4090 (workstation)",
        world_size=4,
        gpus_per_node=4,
        gpu_sku="RTX_4090_24GB",
        intra_node_link="PCIeGen4",
        inter_node_link="RoCEv2",
        description="Consumer multi-GPU workstation limited by PCIe bandwidth.",
    ),
    ClusterPreset(
        id="cpu_4x_gloo",
        label="4x CPU ranks (Gloo)",
        world_size=4,
        gpus_per_node=4,
        gpu_sku="SimulatedCPU",
        intra_node_link="SharedMemory",
        inter_node_link="SharedMemory",
        description="Host-only ranks communicating through shared memory.",
    ),
]
