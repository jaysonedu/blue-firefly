#include "firefly/kernel_lab.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <thread>
#include <utility>

namespace firefly::kernels {

namespace {

bool is_gemm(KernelKind k) {
    return k == KernelKind::GemmNaive || k == KernelKind::GemmTiled || k == KernelKind::GemmRegisterBlocked;
}

bool is_attention(KernelKind k) {
    return k == KernelKind::AttentionNaive || k == KernelKind::AttentionFlash;
}

std::vector<float> make_input(std::size_t n, std::uint32_t seed, float lo = -1.0f, float hi = 1.0f) {
    std::vector<float> v(n);
    std::uint32_t s = seed;
    for (auto& x : v) {
        s = s * 1664525u + 1013904223u;
        x = lo + (hi - lo) * static_cast<float>(s >> 8) / static_cast<float>(1u << 24);
    }
    return v;
}

void parallel_for(int n, const std::function<void(int, int)>& fn, bool serial = false) {
    const int workers = serial ? 1 : std::max(1, std::min<int>(n, static_cast<int>(std::thread::hardware_concurrency())));
    if (workers == 1) {
        fn(0, n);
        return;
    }
    std::vector<std::thread> pool;
    for (int w = 0; w < workers; ++w) {
        pool.emplace_back([&fn, n, w, workers] { fn(n * w / workers, n * (w + 1) / workers); });
    }
    for (auto& t : pool) t.join();
}

template <typename T>
T adamw_update(T p, T g) {
    // First step from zero moments with bias correction.
    const T m = (1 - T(kBeta1)) * g / (1 - T(kBeta1));
    const T v = (1 - T(kBeta2)) * g * g / (1 - T(kBeta2));
    return p * (1 - T(kLr) * T(kWeightDecay)) - T(kLr) * m / (std::sqrt(v) + T(kAdamEps));
}

void host_gemm(KernelJob& j) {
    const int n = j.rows;
    const float* a = j.a->data();
    const float* b = j.b->data();
    float* c = j.out.data();
    if (j.kind == KernelKind::GemmNaive) {
        parallel_for(n, [&](int r0, int r1) {
            for (int i = r0; i < r1; ++i)
                for (int k2 = 0; k2 < n; ++k2) {
                    float acc = 0.0f;
                    for (int k = 0; k < n; ++k) acc += a[i * n + k] * b[k * n + k2];
                    c[i * n + k2] = acc;
                }
        });
        return;
    }
    std::fill(j.out.begin(), j.out.end(), 0.0f);
    const int tile = j.kind == KernelKind::GemmTiled ? 64 : 128;
    parallel_for(n, [&](int r0, int r1) {
        for (int kk = 0; kk < n; kk += tile)
            for (int jj = 0; jj < n; jj += tile)
                for (int i = r0; i < r1; ++i) {
                    float* crow = c + i * n;
                    const int jend = std::min(n, jj + tile);
                    for (int k = kk; k < std::min(n, kk + tile); ++k) {
                        const float av = a[i * n + k];
                        const float* brow = b + k * n;
                        for (int col = jj; col < jend; ++col) crow[col] += av * brow[col];
                    }
                }
    });
}

void host_attention(KernelJob& j) {
    const int seq = j.rows;
    const int dim = j.cols;
    const float* q = j.a->data();
    const float* k = j.b->data();
    const float* v = j.c->data();
    float* o = j.out.data();
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    parallel_for(seq, [&](int r0, int r1) {
        std::vector<float> scores(static_cast<std::size_t>(seq), 0.0f);
        std::vector<float> acc(static_cast<std::size_t>(dim), 0.0f);
        for (int i = r0; i < r1; ++i) {
            if (j.kind == KernelKind::AttentionNaive) {
                float mx = -INFINITY;
                for (int t = 0; t <= i; ++t) {
                    float dot = 0.0f;
                    for (int d = 0; d < dim; ++d) dot += q[i * dim + d] * k[t * dim + d];
                    scores[static_cast<std::size_t>(t)] = dot * scale;
                    mx = std::max(mx, scores[static_cast<std::size_t>(t)]);
                }
                float sum = 0.0f;
                for (int t = 0; t <= i; ++t) {
                    scores[static_cast<std::size_t>(t)] = std::exp(scores[static_cast<std::size_t>(t)] - mx);
                    sum += scores[static_cast<std::size_t>(t)];
                }
                for (int d = 0; d < dim; ++d) {
                    float y = 0.0f;
                    for (int t = 0; t <= i; ++t) y += scores[static_cast<std::size_t>(t)] * v[t * dim + d];
                    o[i * dim + d] = y / sum;
                }
                continue;
            }
            std::fill(acc.begin(), acc.end(), 0.0f);
            float m_run = -INFINITY;
            float l_run = 0.0f;
            constexpr int tile = 32;
            for (int t0 = 0; t0 <= i; t0 += tile) {
                const int t1 = std::min(i + 1, t0 + tile);
                float tile_max = -INFINITY;
                for (int t = t0; t < t1; ++t) {
                    float dot = 0.0f;
                    for (int d = 0; d < dim; ++d) dot += q[i * dim + d] * k[t * dim + d];
                    scores[static_cast<std::size_t>(t)] = dot * scale;
                    tile_max = std::max(tile_max, scores[static_cast<std::size_t>(t)]);
                }
                const float m_new = std::max(m_run, tile_max);
                const float alpha = std::exp(m_run - m_new);
                float tile_sum = 0.0f;
                for (int d = 0; d < dim; ++d) acc[static_cast<std::size_t>(d)] *= alpha;
                for (int t = t0; t < t1; ++t) {
                    const float p = std::exp(scores[static_cast<std::size_t>(t)] - m_new);
                    tile_sum += p;
                    for (int d = 0; d < dim; ++d) acc[static_cast<std::size_t>(d)] += p * v[t * dim + d];
                }
                l_run = l_run * alpha + tile_sum;
                m_run = m_new;
            }
            for (int d = 0; d < dim; ++d) o[i * dim + d] = acc[static_cast<std::size_t>(d)] / l_run;
        }
    });
}

void host_run(KernelJob& j, float* m, float* v) {
    const float* a = j.a->data();
    const float* b = j.b->data();
    float* o = j.out.data();
    const int cols = j.cols;
    const bool small = j.out.size() < (1u << 16);
    auto rows_for = [small](int n, const std::function<void(int, int)>& fn) { parallel_for(n, fn, small); };
    switch (j.kind) {
    case KernelKind::VectorAdd:
        rows_for(j.rows, [&](int r0, int r1) {
            for (int i = r0 * cols; i < r1 * cols; ++i) o[i] = a[i] + b[i];
        });
        break;
    case KernelKind::AdamW:
        rows_for(j.rows, [&](int r0, int r1) {
            for (int i = r0 * cols; i < r1 * cols; ++i) {
                const float g = b[i];
                m[i] = kBeta1 * m[i] + (1 - kBeta1) * g;
                v[i] = kBeta2 * v[i] + (1 - kBeta2) * g * g;
                o[i] = a[i] * (1 - kLr * kWeightDecay) -
                       kLr * (m[i] / (1 - kBeta1)) / (std::sqrt(v[i] / (1 - kBeta2)) + kAdamEps);
            }
        });
        break;
    case KernelKind::RmsNorm:
        rows_for(j.rows, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const float* x = a + r * cols;
                float ss = 0.0f;
                for (int c = 0; c < cols; ++c) ss += x[c] * x[c];
                const float inv = 1.0f / std::sqrt(ss / cols + kRmsEps);
                for (int c = 0; c < cols; ++c) o[r * cols + c] = x[c] * inv * b[c];
            }
        });
        break;
    case KernelKind::Softmax:
        rows_for(j.rows, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const float* x = a + r * cols;
                float* y = o + r * cols;
                float mx = x[0];
                for (int c = 1; c < cols; ++c) mx = std::max(mx, x[c]);
                float sum = 0.0f;
                for (int c = 0; c < cols; ++c) sum += (y[c] = std::exp(x[c] - mx));
                for (int c = 0; c < cols; ++c) y[c] /= sum;
            }
        });
        break;
    case KernelKind::AttentionNaive:
    case KernelKind::AttentionFlash:
        host_attention(j);
        break;
    default:
        host_gemm(j);
    }
}

double run_host_job(KernelJob& j) {
    const bool adam = j.kind == KernelKind::AdamW;
    std::vector<float> m(adam ? j.out.size() : 0, 0.0f), v(m.size(), 0.0f);
    host_run(j, m.data(), v.data()); // warmup
    // Report the fastest iteration to filter out OS scheduling noise.
    const int iters = is_gemm(j.kind) ? std::min(j.iterations, 2) : j.iterations;
    double ms = INFINITY;
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        host_run(j, m.data(), v.data());
        ms = std::min(ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    if (adam) { // Recompute a single clean step for verification.
        std::fill(m.begin(), m.end(), 0.0f);
        std::fill(v.begin(), v.end(), 0.0f);
        host_run(j, m.data(), v.data());
    }
    return ms;
}

/// Checks a strided sample of rows against an FP64 reference.
double max_error(const KernelJob& j) {
    const auto& a = *j.a;
    const auto& b = *j.b;
    const int n = j.cols;
    double err = 0.0;
    auto check = [&](std::size_t idx, double ref) {
        const double e = std::abs(static_cast<double>(j.out[idx]) - ref);
        err = std::isnan(e) ? INFINITY : std::max(err, e);
    };
    const int samples = std::min(j.rows, (is_gemm(j.kind) || is_attention(j.kind)) ? 8 : 32);
    for (int s = 0; s < samples; ++s) {
        const int r = samples == 1 ? 0 : static_cast<int>(static_cast<long long>(s) * (j.rows - 1) / (samples - 1));
        const std::size_t base = static_cast<std::size_t>(r) * n;
        switch (j.kind) {
        case KernelKind::VectorAdd:
            for (int c = 0; c < n; ++c) check(base + c, double(a[base + c]) + b[base + c]);
            break;
        case KernelKind::AdamW:
            for (int c = 0; c < n; ++c) check(base + c, adamw_update<double>(a[base + c], b[base + c]));
            break;
        case KernelKind::RmsNorm: {
            double ss = 0.0;
            for (int c = 0; c < n; ++c) ss += double(a[base + c]) * a[base + c];
            const double inv = 1.0 / std::sqrt(ss / n + kRmsEps);
            for (int c = 0; c < n; ++c) check(base + c, a[base + c] * inv * b[c]);
            break;
        }
        case KernelKind::Softmax: {
            const double mx = *std::max_element(a.begin() + base, a.begin() + base + n);
            double sum = 0.0;
            for (int c = 0; c < n; ++c) sum += std::exp(a[base + c] - mx);
            for (int c = 0; c < n; ++c) check(base + c, std::exp(a[base + c] - mx) / sum);
            break;
        }
        case KernelKind::AttentionNaive:
        case KernelKind::AttentionFlash: {
            const auto& v = *j.c;
            const double scale = 1.0 / std::sqrt(static_cast<double>(n));
            std::vector<double> scores(static_cast<std::size_t>(r + 1));
            double mx = -INFINITY;
            for (int t = 0; t <= r; ++t) {
                double dot = 0.0;
                for (int d = 0; d < n; ++d) dot += double(a[base + d]) * b[static_cast<std::size_t>(t) * n + d];
                scores[static_cast<std::size_t>(t)] = dot * scale;
                mx = std::max(mx, scores[static_cast<std::size_t>(t)]);
            }
            double sum = 0.0;
            for (int t = 0; t <= r; ++t) {
                scores[static_cast<std::size_t>(t)] = std::exp(scores[static_cast<std::size_t>(t)] - mx);
                sum += scores[static_cast<std::size_t>(t)];
            }
            for (int d = 0; d < n; ++d) {
                double y = 0.0;
                for (int t = 0; t <= r; ++t) y += scores[static_cast<std::size_t>(t)] * v[static_cast<std::size_t>(t) * n + d];
                check(base + d, y / sum);
            }
            break;
        }
        default:
            for (int t = 0; t < 16; ++t) {
                const int c = t * (n - 1) / 15;
                double acc = 0.0;
                for (int k = 0; k < n; ++k) acc += double(a[base + k]) * b[static_cast<std::size_t>(k) * n + c];
                check(base + c, acc);
            }
        }
    }
    return err;
}

struct Cost {
    double flops;
    double bytes;
};

Cost cost_of(const KernelJob& j) {
    const double e = static_cast<double>(j.rows) * j.cols;
    const double f = sizeof(float);
    switch (j.kind) {
    case KernelKind::VectorAdd: return {e, 3 * e * f};
    case KernelKind::RmsNorm: return {4 * e, (2 * e + j.cols) * f};
    case KernelKind::Softmax: return {5 * e, 2 * e * f};
    case KernelKind::AdamW: return {15 * e, 7 * e * f}; // read p,g,m,v; write p,m,v
    case KernelKind::AttentionNaive: {
        const double seq = j.rows;
        const double dim = j.cols;
        return {2.0 * seq * (seq + 1.0) * dim, (4.0 * seq * dim + seq * seq) * f};
    }
    case KernelKind::AttentionFlash: {
        const double seq = j.rows;
        const double dim = j.cols;
        return {2.0 * seq * (seq + 1.0) * dim, 4.0 * seq * dim * f};
    }
    default: return {2 * e * j.cols, 3 * e * f};
    }
}

} // namespace

const std::vector<KernelSpec>& kernel_catalog() {
    static const std::vector<KernelSpec> catalog = {
        {KernelKind::VectorAdd, "vector_add", "Vector Add", "128-bit float4 loads, grid-stride loop"},
        {KernelKind::GemmNaive, "gemm_naive", "GEMM (naive)", "One output per thread, global memory only"},
        {KernelKind::GemmTiled, "gemm_tiled", "GEMM (tiled)", "32x32 shared-memory tiles"},
        {KernelKind::GemmRegisterBlocked, "gemm_blocked", "GEMM (register blocked)", "64x64 block tiles, 4x4 outputs per thread"},
        {KernelKind::RmsNorm, "rmsnorm", "Fused RMSNorm", "Warp-shuffle block reduction"},
        {KernelKind::Softmax, "softmax", "Fused Softmax", "Online max/sum with warp shuffles"},
        {KernelKind::AdamW, "adamw", "Fused AdamW", "Single pass over params, grads, and moments"},
        {KernelKind::AttentionNaive, "attn_naive", "Attention (naive)", "Materializes the causal score matrix"},
        {KernelKind::AttentionFlash, "attn_flash", "Attention (tiled online)", "Online softmax over 32-token tiles"},
    };
    return catalog;
}

KernelSuiteResult run_kernel_suite(const KernelSuiteConfig& cfg) {
    if (cfg.gemm_dim < 1 || cfg.rows < 1 || cfg.cols < 1 || cfg.iterations < 1) {
        throw std::invalid_argument("kernel suite dimensions must be positive");
    }
    KernelSuiteResult suite;
    suite.device_name = cfg.prefer_cuda ? cuda_device_name() : std::string();
    const bool on_gpu = !suite.device_name.empty();
    suite.device = on_gpu ? "cuda" : "cpu";
    if (!on_gpu) suite.device_name = "Host CPU (" + std::to_string(std::thread::hardware_concurrency()) + " threads)";

    // Cap host workloads so the suite stays interactive without a GPU.
    const int n = on_gpu ? cfg.gemm_dim : std::min(cfg.gemm_dim, 384);
    const int cols = cfg.cols;
    const int rows = on_gpu ? cfg.rows : std::max(1, std::min(cfg.rows, (1 << 21) / cols));
    const int iters = on_gpu ? cfg.iterations : std::min(cfg.iterations, 5);

    const auto ga = make_input(static_cast<std::size_t>(n) * n, 11);
    const auto gb = make_input(ga.size(), 12);
    const auto xa = make_input(static_cast<std::size_t>(rows) * cols, 21, -4.0f, 4.0f);
    const auto xb = make_input(xa.size(), 22);
    const auto gamma = make_input(static_cast<std::size_t>(cols), 23, 0.5f, 1.5f);
    const int seq = on_gpu ? std::min(cfg.rows, 512) : std::min(cfg.rows, 128);
    const int head_dim = std::min(cfg.cols, 64);
    const auto qa = make_input(static_cast<std::size_t>(seq) * head_dim, 31, -1.0f, 1.0f);
    const auto ka = make_input(qa.size(), 32, -1.0f, 1.0f);
    const auto va = make_input(qa.size(), 33, -1.0f, 1.0f);

    for (const auto& spec : kernel_catalog()) {
        KernelJob job;
        job.kind = spec.kind;
        job.iterations = iters;
        const bool gemm = is_gemm(spec.kind);
        const bool attn = is_attention(spec.kind);
        job.rows = attn ? seq : (gemm ? n : rows);
        job.cols = attn ? head_dim : (gemm ? n : cols);
        job.a = attn ? &qa : (gemm ? &ga : &xa);
        job.b = attn ? &ka : (gemm ? &gb : (spec.kind == KernelKind::RmsNorm ? &gamma : &xb));
        job.c = attn ? &va : nullptr;
        job.out.assign(job.a->size(), 0.0f);

        KernelResult r;
        r.id = spec.id;
        r.name = spec.name;
        r.technique = spec.technique;
        if (!on_gpu && gemm) {
            r.technique = spec.kind == KernelKind::GemmNaive ? "Naive i-j-k triple loop"
                : spec.kind == KernelKind::GemmTiled ? "64x64 cache blocking" : "128x128 cache blocking";
        } else if (!on_gpu) {
            r.technique = attn ? "Host causal attention" : "Multithreaded host loop";
        }
        r.device = suite.device;
        r.shape = std::to_string(job.rows) + "x" + std::to_string(job.cols);
        r.time_ms = std::max(1e-4, on_gpu ? run_cuda_job(job) : run_host_job(job));
        const Cost c = cost_of(job);
        r.gflops = c.flops / (r.time_ms * 1e6);
        r.bandwidth_gbps = c.bytes / (r.time_ms * 1e6);
        r.arithmetic_intensity = c.flops / c.bytes;
        r.max_abs_error = max_error(job);
        r.verified = r.max_abs_error < ((gemm || attn) ? 1e-2 : 1e-3);
        suite.results.push_back(std::move(r));
    }
    return suite;
}

} // namespace firefly::kernels
