#include "firefly/cuda_backend.cuh"

#include <algorithm>
#include <chrono>
#include <vector>

#ifdef FIREFLY_HAS_CUDA
#include <cuda_runtime.h>

namespace {

__global__ void firefly_ring_reduce_kernel(float* __restrict__ dst, const float* __restrict__ src, std::size_t n) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] += src[idx];
    }
}

constexpr int kTile = 16;

__global__ void firefly_roofline_gemm_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int n) {
    __shared__ float tile_a[kTile][kTile];
    __shared__ float tile_b[kTile][kTile];

    const int row = blockIdx.y * kTile + threadIdx.y;
    const int col = blockIdx.x * kTile + threadIdx.x;
    float acc = 0.0f;

    for (int t = 0; t < (n + kTile - 1) / kTile; ++t) {
        const int a_col = t * kTile + threadIdx.x;
        const int b_row = t * kTile + threadIdx.y;
        tile_a[threadIdx.y][threadIdx.x] = (row < n && a_col < n) ? a[row * n + a_col] : 0.0f;
        tile_b[threadIdx.y][threadIdx.x] = (b_row < n && col < n) ? b[b_row * n + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < kTile; ++k) {
            acc += tile_a[threadIdx.y][k] * tile_b[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < n && col < n) {
        c[row * n + col] = acc;
    }
}

} // namespace
#endif

namespace firefly::cuda {

bool is_cuda_compiled() {
#ifdef FIREFLY_HAS_CUDA
    return true;
#else
    return false;
#endif
}

std::vector<CudaDeviceInfo> probe_devices() {
    std::vector<CudaDeviceInfo> devices;
#ifdef FIREFLY_HAS_CUDA
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return devices;
    }
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) == cudaSuccess) {
            CudaDeviceInfo info;
            info.device_id = i;
            info.name = prop.name;
            info.total_vram_gb = static_cast<double>(prop.totalGlobalMem) / 1e9;
            info.sm_count = prop.multiProcessorCount;
            info.compute_capability_major = prop.major;
            info.compute_capability_minor = prop.minor;
            info.memory_clock_mhz = static_cast<double>(prop.memoryClockRate) / 1000.0;
            info.memory_bus_width_bits = prop.memoryBusWidth;
            devices.push_back(info);
        }
    }
#endif
    return devices;
}

CudaKernelBenchResult run_cuda_ring_reduce_benchmark(
    std::size_t num_elements,
    int num_virtual_ranks) {
    CudaKernelBenchResult res;
    res.elements = num_elements;
#ifdef FIREFLY_HAS_CUDA
    int count = 0;
    if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
        res.cuda_available = true;
        res.backend = "CUDA Device Kernel";
        float *d_dst = nullptr, *d_src = nullptr;
        const std::size_t bytes = num_elements * sizeof(float);
        cudaMalloc(&d_dst, bytes);
        cudaMalloc(&d_src, bytes);
        cudaMemset(d_dst, 0, bytes);
        cudaMemset(d_src, 0, bytes);

        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        const int threads = 256;
        const int blocks = static_cast<int>((num_elements + threads - 1) / threads);
        cudaEventRecord(start);
        for (int s = 0; s < std::max(1, num_virtual_ranks - 1); ++s) {
            firefly_ring_reduce_kernel<<<blocks, threads>>>(d_dst, d_src, num_elements);
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        res.kernel_time_ms = static_cast<double>(ms);
        // 3 memory ops (read dst, read src, write dst) per step
        const double total_bytes = static_cast<double>(bytes) * 3.0 * std::max(1, num_virtual_ranks - 1);
        res.achieved_bandwidth_gbps = (ms > 0.0f) ? (total_bytes / (ms * 1e6)) : 0.0;
        res.message = "Executed native CUDA ring-reduce kernel";

        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        cudaFree(d_dst);
        cudaFree(d_src);
        return res;
    }
#endif
    res.cuda_available = false;
    res.backend = "Host CPU Fallback";
    res.message = "No active NVIDIA CUDA driver detected; using C++20 host collective engine";
    return res;
}

CudaKernelBenchResult run_cuda_roofline_gemm_benchmark(int matrix_dim) {
    CudaKernelBenchResult res;
    res.elements = static_cast<std::size_t>(matrix_dim) * static_cast<std::size_t>(matrix_dim);
#ifdef FIREFLY_HAS_CUDA
    int count = 0;
    if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
        res.cuda_available = true;
        res.backend = "CUDA Tiled Shared-Memory GEMM";
        const std::size_t bytes = res.elements * sizeof(float);
        float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
        cudaMalloc(&d_a, bytes);
        cudaMalloc(&d_b, bytes);
        cudaMalloc(&d_c, bytes);

        dim3 block(kTile, kTile);
        dim3 grid((matrix_dim + kTile - 1) / kTile, (matrix_dim + kTile - 1) / kTile);

        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        cudaEventRecord(start);
        firefly_roofline_gemm_kernel<<<grid, block>>>(d_a, d_b, d_c, matrix_dim);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        res.kernel_time_ms = static_cast<double>(ms);
        const double flops = 2.0 * static_cast<double>(matrix_dim) * matrix_dim * matrix_dim;
        res.achieved_tflops = (ms > 0.0f) ? (flops / (ms * 1e9)) : 0.0;
        res.message = "Executed CUDA shared-memory tiled GEMM benchmark";

        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
        return res;
    }
#endif
    res.cuda_available = false;
    res.backend = "Host CPU Fallback";
    res.message = "No active NVIDIA CUDA driver detected; compile with -DFIREFLY_ENABLE_CUDA=ON on GPU node";
    return res;
}

} // namespace firefly::cuda
