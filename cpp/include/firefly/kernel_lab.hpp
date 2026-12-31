#pragma once

#include <string>
#include <vector>

namespace firefly::kernels {

enum class KernelKind {
    VectorAdd,
    GemmNaive,
    GemmTiled,
    GemmRegisterBlocked,
    RmsNorm,
    Softmax,
    AdamW,
    AttentionNaive,
    AttentionFlash
};

struct KernelSpec {
    KernelKind kind;
    std::string id;
    std::string name;
    std::string technique;
};

struct KernelResult {
    std::string id;
    std::string name;
    std::string technique;
    std::string device; // "cuda" or "cpu"
    std::string shape;
    double time_ms = 0.0;
    double gflops = 0.0;
    double bandwidth_gbps = 0.0;
    double arithmetic_intensity = 0.0;
    double max_abs_error = 0.0;
    bool verified = false;
};

struct KernelSuiteConfig {
    int gemm_dim = 1024;
    int rows = 4096;
    int cols = 4096;
    int iterations = 10;
    bool prefer_cuda = true;
};

struct KernelSuiteResult {
    std::string device;
    std::string device_name;
    std::vector<KernelResult> results;
};

const std::vector<KernelSpec>& kernel_catalog();

/// Runs every kernel in the catalog on deterministic inputs, times it, and checks
/// the output against an independent FP64 reference. Falls back to multithreaded
/// host implementations when no CUDA device is present.
KernelSuiteResult run_kernel_suite(const KernelSuiteConfig& cfg);

// ---- Backend contract -------------------------------------------------------
// Operands by kernel:
//   VectorAdd: out = a + b
//   Gemm*:     out = a[n,n] * b[n,n]
//   RmsNorm:   out = a / rms(row) * b[cols]
//   Softmax:   out = softmax(row of a)
//   AdamW:     out = updated params a, grads b, moments initialized to 0
//   Attention: causal softmax(Q K^T / sqrt(d)) V; a=Q, b=K, c=V, rows=seq, cols=head_dim
struct KernelJob {
    KernelKind kind;
    int rows = 0;
    int cols = 0;
    int iterations = 1;
    const std::vector<float>* a = nullptr;
    const std::vector<float>* b = nullptr;
    const std::vector<float>* c = nullptr;
    std::vector<float> out;
};

constexpr float kRmsEps = 1e-6f;
constexpr float kLr = 1e-2f, kBeta1 = 0.9f, kBeta2 = 0.999f, kAdamEps = 1e-8f, kWeightDecay = 0.01f;

/// Returns the CUDA device name, or an empty string when unavailable.
std::string cuda_device_name();
/// Executes the job on the GPU and returns the mean kernel time in milliseconds.
double run_cuda_job(KernelJob& job);

} // namespace firefly::kernels
