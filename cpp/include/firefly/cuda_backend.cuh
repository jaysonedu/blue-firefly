#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace firefly::cuda {

struct CudaDeviceInfo {
    int device_id = 0;
    std::string name;
    double total_vram_gb = 0.0;
    int sm_count = 0;
    int compute_capability_major = 0;
    int compute_capability_minor = 0;
    double memory_clock_mhz = 0.0;
    int memory_bus_width_bits = 0;
};

struct CudaKernelBenchResult {
    bool cuda_available = false;
    std::string backend;
    std::size_t elements = 0;
    double kernel_time_ms = 0.0;
    double achieved_bandwidth_gbps = 0.0;
    double achieved_tflops = 0.0;
    std::string message;
};

bool is_cuda_compiled();
std::vector<CudaDeviceInfo> probe_devices();

CudaKernelBenchResult run_cuda_ring_reduce_benchmark(
    std::size_t num_elements,
    int num_virtual_ranks);

CudaKernelBenchResult run_cuda_roofline_gemm_benchmark(
    int matrix_dim);

} // namespace firefly::cuda
