#include "firefly/cuda_backend.cuh"
#include "firefly/kernel_lab.hpp"

#include <stdexcept>

namespace firefly::kernels {

std::string cuda_device_name() {
    return {};
}

double run_cuda_job(KernelJob&) {
    throw std::runtime_error("Firefly was built without CUDA support");
}

} // namespace firefly::kernels

namespace firefly::cuda {

bool is_cuda_compiled() {
    return false;
}

std::vector<CudaDeviceInfo> probe_devices() {
    return {};
}

CudaKernelBenchResult run_cuda_ring_reduce_benchmark(
    std::size_t num_elements,
    int /*num_virtual_ranks*/) {
    CudaKernelBenchResult res;
    res.cuda_available = false;
    res.backend = "CPU_FALLBACK";
    res.elements = num_elements;
    res.message = "Built without CUDA (-DFIREFLY_ENABLE_CUDA=OFF); using C++20 multithreaded CPU backend.";
    return res;
}

CudaKernelBenchResult run_cuda_roofline_gemm_benchmark(int matrix_dim) {
    CudaKernelBenchResult res;
    res.cuda_available = false;
    res.backend = "CPU_FALLBACK";
    res.elements = static_cast<std::size_t>(matrix_dim) * static_cast<std::size_t>(matrix_dim);
    res.message = "Built without CUDA (-DFIREFLY_ENABLE_CUDA=OFF); roofline GEMM requires an NVIDIA GPU.";
    return res;
}

} // namespace firefly::cuda
