#include "firefly/kernel_lab.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace firefly::kernels {

namespace {

void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}
#define CUDA_CHECK(call) check((call), #call)

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t n) : n_(n) { CUDA_CHECK(cudaMalloc(&ptr_, n * sizeof(float))); }
    explicit DeviceBuffer(const std::vector<float>& host) : DeviceBuffer(host.size()) { upload(host); }
    ~DeviceBuffer() { cudaFree(ptr_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void upload(const std::vector<float>& host) {
        CUDA_CHECK(cudaMemcpy(ptr_, host.data(), n_ * sizeof(float), cudaMemcpyHostToDevice));
    }
    void download(std::vector<float>& host) const {
        CUDA_CHECK(cudaMemcpy(host.data(), ptr_, n_ * sizeof(float), cudaMemcpyDeviceToHost));
    }
    void zero() { CUDA_CHECK(cudaMemset(ptr_, 0, n_ * sizeof(float))); }
    float* get() const { return ptr_; }

private:
    float* ptr_ = nullptr;
    std::size_t n_;
};

class Event {
public:
    Event() { CUDA_CHECK(cudaEventCreate(&e_)); }
    ~Event() { cudaEventDestroy(e_); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    cudaEvent_t get() const { return e_; }

private:
    cudaEvent_t e_{};
};

constexpr int kThreads = 256;

// ---- Memory-bound elementwise ----------------------------------------------

__global__ void vector_add_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                  float* __restrict__ out, int n) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int n4 = n / 4;
    const float4* a4 = reinterpret_cast<const float4*>(a);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    float4* o4 = reinterpret_cast<float4*>(out);
    for (int i = tid; i < n4; i += stride) {
        const float4 x = a4[i];
        const float4 y = b4[i];
        o4[i] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
    }
    for (int i = n4 * 4 + tid; i < n; i += stride) out[i] = a[i] + b[i];
}

__global__ void adamw_kernel(float* __restrict__ p, const float* __restrict__ g,
                             float* __restrict__ m, float* __restrict__ v, int n,
                             float lr, float b1, float b2, float eps, float wd) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gi = g[i];
    const float mi = b1 * m[i] + (1.0f - b1) * gi;
    const float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    p[i] = p[i] * (1.0f - lr * wd) - lr * (mi / (1.0f - b1)) / (sqrtf(vi / (1.0f - b2)) + eps);
}

// ---- GEMM variants -----------------------------------------------------------

__global__ void gemm_naive_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                  float* __restrict__ c, int n) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= n) return;
    float acc = 0.0f;
    for (int k = 0; k < n; ++k) acc += a[row * n + k] * b[k * n + col];
    c[row * n + col] = acc;
}

constexpr int kTile = 32;

__global__ void gemm_tiled_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                  float* __restrict__ c, int n) {
    __shared__ float sa[kTile][kTile];
    __shared__ float sb[kTile][kTile];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * kTile + ty;
    const int col = blockIdx.x * kTile + tx;
    float acc = 0.0f;
    for (int t = 0; t < n; t += kTile) {
        sa[ty][tx] = (row < n && t + tx < n) ? a[row * n + t + tx] : 0.0f;
        sb[ty][tx] = (t + ty < n && col < n) ? b[(t + ty) * n + col] : 0.0f;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kTile; ++k) acc = fmaf(sa[ty][k], sb[k][tx], acc);
        __syncthreads();
    }
    if (row < n && col < n) c[row * n + col] = acc;
}

constexpr int kBM = 64, kBN = 64, kBK = 16, kTM = 4, kTN = 4;

// 256 threads per block; each thread accumulates a 4x4 micro-tile in registers.
__global__ void __launch_bounds__(256)
gemm_blocked_kernel(const float* __restrict__ a, const float* __restrict__ b,
                    float* __restrict__ c, int n) {
    __shared__ float sa[kBK][kBM]; // stored transposed for contiguous reads
    __shared__ float sb[kBK][kBN];
    const int tid = threadIdx.x;
    const int trow = tid / (kBN / kTN);
    const int tcol = tid % (kBN / kTN);
    const int row0 = blockIdx.y * kBM;
    const int col0 = blockIdx.x * kBN;

    float acc[kTM][kTN] = {};
    float ra[kTM], rb[kTN];

    for (int t = 0; t < n; t += kBK) {
        for (int i = tid; i < kBM * kBK; i += 256) {
            const int r = i / kBK, k = i % kBK;
            sa[k][r] = (row0 + r < n && t + k < n) ? a[(row0 + r) * n + t + k] : 0.0f;
        }
        for (int i = tid; i < kBK * kBN; i += 256) {
            const int k = i / kBN, col = i % kBN;
            sb[k][col] = (t + k < n && col0 + col < n) ? b[(t + k) * n + col0 + col] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kBK; ++k) {
#pragma unroll
            for (int i = 0; i < kTM; ++i) ra[i] = sa[k][trow * kTM + i];
#pragma unroll
            for (int j = 0; j < kTN; ++j) rb[j] = sb[k][tcol * kTN + j];
#pragma unroll
            for (int i = 0; i < kTM; ++i)
#pragma unroll
                for (int j = 0; j < kTN; ++j) acc[i][j] = fmaf(ra[i], rb[j], acc[i][j]);
        }
        __syncthreads();
    }

    for (int i = 0; i < kTM; ++i)
        for (int j = 0; j < kTN; ++j) {
            const int r = row0 + trow * kTM + i, col = col0 + tcol * kTN + j;
            if (r < n && col < n) c[r * n + col] = acc[i][j];
        }
}

// ---- Row reductions ----------------------------------------------------------

__device__ float warp_sum(float x) {
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

__device__ float block_sum(float x) {
    __shared__ float partial[kThreads / 32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    x = warp_sum(x);
    if (lane == 0) partial[warp] = x;
    __syncthreads();
    x = lane < kThreads / 32 ? partial[lane] : 0.0f;
    return warp_sum(x);
}

__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                               float* __restrict__ y, int cols, float eps) {
    const float* xr = x + static_cast<std::size_t>(blockIdx.x) * cols;
    float* yr = y + static_cast<std::size_t>(blockIdx.x) * cols;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < cols; c += kThreads) ss += xr[c] * xr[c];
    const float inv = rsqrtf(block_sum(ss) / cols + eps);
    for (int c = threadIdx.x; c < cols; c += kThreads) yr[c] = xr[c] * inv * w[c];
}

struct MaxSum {
    float m;
    float s;
};

__device__ MaxSum merge(MaxSum a, MaxSum b) {
    const float m = fmaxf(a.m, b.m);
    if (m == -INFINITY) return a;
    return {m, a.s * __expf(a.m - m) + b.s * __expf(b.m - m)};
}

__device__ MaxSum warp_merge(MaxSum v) {
    for (int o = 16; o > 0; o >>= 1) {
        const MaxSum other{__shfl_xor_sync(0xffffffffu, v.m, o), __shfl_xor_sync(0xffffffffu, v.s, o)};
        v = merge(v, other);
    }
    return v;
}

// Online softmax: one pass computes both the row max and the normalizer.
__global__ void softmax_kernel(const float* __restrict__ x, float* __restrict__ y, int cols) {
    __shared__ MaxSum partial[kThreads / 32];
    const float* xr = x + static_cast<std::size_t>(blockIdx.x) * cols;
    float* yr = y + static_cast<std::size_t>(blockIdx.x) * cols;

    MaxSum v{-INFINITY, 0.0f};
    for (int c = threadIdx.x; c < cols; c += kThreads) v = merge(v, MaxSum{xr[c], 1.0f});
    v = warp_merge(v);
    const int lane = threadIdx.x % 32;
    if (lane == 0) partial[threadIdx.x / 32] = v;
    __syncthreads();
    v = warp_merge(lane < kThreads / 32 ? partial[lane] : MaxSum{-INFINITY, 0.0f});

    for (int c = threadIdx.x; c < cols; c += kThreads) yr[c] = __expf(xr[c] - v.m) / v.s;
}

__global__ void attention_naive_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                      const float* __restrict__ v, float* __restrict__ out,
                                      int seq, int dim) {
    const int i = blockIdx.x;
    if (i >= seq) return;
    const float scale = rsqrtf(static_cast<float>(dim));
    extern __shared__ float scores[];
    float mx = -INFINITY;
    for (int t = threadIdx.x; t <= i; t += blockDim.x) {
        float dot = 0.0f;
        for (int d = 0; d < dim; ++d) dot += q[i * dim + d] * k[t * dim + d];
        scores[t] = dot * scale;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int t = 0; t <= i; ++t) mx = fmaxf(mx, scores[t]);
        float sum = 0.0f;
        for (int t = 0; t <= i; ++t) {
            scores[t] = expf(scores[t] - mx);
            sum += scores[t];
        }
        scores[seq] = sum;
    }
    __syncthreads();
    const float inv = 1.0f / scores[seq];
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float y = 0.0f;
        for (int t = 0; t <= i; ++t) y += scores[t] * v[t * dim + d];
        out[i * dim + d] = y * inv;
    }
}

__global__ void attention_flash_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                      const float* __restrict__ v, float* __restrict__ out,
                                      int seq, int dim) {
    const int i = blockIdx.x;
    if (i >= seq) return;
    const float scale = rsqrtf(static_cast<float>(dim));
    extern __shared__ float smem[];
    float* scores = smem;
    float* acc = smem + 32;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) acc[d] = 0.0f;
    __shared__ float m_run;
    __shared__ float l_run;
    if (threadIdx.x == 0) {
        m_run = -INFINITY;
        l_run = 0.0f;
    }
    __syncthreads();
    for (int t0 = 0; t0 <= i; t0 += 32) {
        const int t1 = min(i + 1, t0 + 32);
        const int width = t1 - t0;
        if (threadIdx.x < width) {
            const int t = t0 + threadIdx.x;
            float dot = 0.0f;
            for (int d = 0; d < dim; ++d) dot += q[i * dim + d] * k[t * dim + d];
            scores[threadIdx.x] = dot * scale;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float tile_max = -INFINITY;
            for (int t = 0; t < width; ++t) tile_max = fmaxf(tile_max, scores[t]);
            const float m_new = fmaxf(m_run, tile_max);
            const float alpha = expf(m_run - m_new);
            float tile_sum = 0.0f;
            for (int t = 0; t < width; ++t) {
                scores[t] = expf(scores[t] - m_new);
                tile_sum += scores[t];
            }
            for (int d = 0; d < dim; ++d) acc[d] *= alpha;
            for (int t = 0; t < width; ++t) {
                for (int d = 0; d < dim; ++d) acc[d] += scores[t] * v[(t0 + t) * dim + d];
            }
            l_run = l_run * alpha + tile_sum;
            m_run = m_new;
        }
        __syncthreads();
    }
    for (int d = threadIdx.x; d < dim; d += blockDim.x) out[i * dim + d] = acc[d] / l_run;
}

int ceil_div(int a, int b) { return (a + b - 1) / b; }

} // namespace

std::string cuda_device_name() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        cudaGetLastError(); // clear the "no device" status
        return {};
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return {};
    return prop.name;
}

double run_cuda_job(KernelJob& job) {
    const int n = job.rows * job.cols;
    const bool adam = job.kind == KernelKind::AdamW;
    DeviceBuffer a(*job.a), b(*job.b), out(job.a->size());
    DeviceBuffer values(job.c ? *job.c : std::vector<float>(1, 0.0f));
    DeviceBuffer m(adam ? n : 1), v(adam ? n : 1);
    if (adam) {
        out.upload(*job.a);
        m.zero();
        v.zero();
    }

    auto launch = [&] {
        const dim3 naive_block(16, 16), naive_grid(ceil_div(job.cols, 16), ceil_div(job.rows, 16));
        switch (job.kind) {
        case KernelKind::VectorAdd:
            vector_add_kernel<<<std::min(4096, ceil_div(n, 4 * kThreads)), kThreads>>>(a.get(), b.get(), out.get(), n);
            break;
        case KernelKind::GemmNaive:
            gemm_naive_kernel<<<naive_grid, naive_block>>>(a.get(), b.get(), out.get(), job.cols);
            break;
        case KernelKind::GemmTiled:
            gemm_tiled_kernel<<<dim3(ceil_div(job.cols, kTile), ceil_div(job.rows, kTile)), dim3(kTile, kTile)>>>(
                a.get(), b.get(), out.get(), job.cols);
            break;
        case KernelKind::GemmRegisterBlocked:
            gemm_blocked_kernel<<<dim3(ceil_div(job.cols, kBN), ceil_div(job.rows, kBM)), 256>>>(
                a.get(), b.get(), out.get(), job.cols);
            break;
        case KernelKind::RmsNorm:
            rmsnorm_kernel<<<job.rows, kThreads>>>(a.get(), b.get(), out.get(), job.cols, kRmsEps);
            break;
        case KernelKind::Softmax:
            softmax_kernel<<<job.rows, kThreads>>>(a.get(), out.get(), job.cols);
            break;
        case KernelKind::AdamW:
            adamw_kernel<<<ceil_div(n, kThreads), kThreads>>>(out.get(), b.get(), m.get(), v.get(), n,
                                                              kLr, kBeta1, kBeta2, kAdamEps, kWeightDecay);
            break;
        case KernelKind::AttentionNaive:
            attention_naive_kernel<<<job.rows, 128, static_cast<std::size_t>(job.rows + 1) * sizeof(float)>>>(
                a.get(), b.get(), values.get(), out.get(), job.rows, job.cols);
            break;
        case KernelKind::AttentionFlash:
            attention_flash_kernel<<<job.rows, 128, static_cast<std::size_t>(32 + job.cols) * sizeof(float)>>>(
                a.get(), b.get(), values.get(), out.get(), job.rows, job.cols);
            break;
        }
    };

    launch(); // warmup
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    Event start, stop;
    CUDA_CHECK(cudaEventRecord(start.get()));
    for (int i = 0; i < job.iterations; ++i) launch();
    CUDA_CHECK(cudaEventRecord(stop.get()));
    CUDA_CHECK(cudaEventSynchronize(stop.get()));
    CUDA_CHECK(cudaGetLastError());
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start.get(), stop.get()));

    if (adam) { // Recompute a single clean step for verification.
        out.upload(*job.a);
        m.zero();
        v.zero();
        launch();
        CUDA_CHECK(cudaGetLastError());
    }
    out.download(job.out);
    return static_cast<double>(ms) / job.iterations;
}

} // namespace firefly::kernels
