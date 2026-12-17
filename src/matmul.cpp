// Matrix multiplication optimizer: C = A * B  (square N x N, float, row-major)
//
// Versions (each one fixes a specific hardware bottleneck):
//   1_naive      : i-j-k loops. B is read column-wise -> poor spatial locality.
//   2_reorder    : i-k-j loops. All three matrices are read row-wise -> cache friendly.
//   3_tiled      : blocking/tiling. A block of B stays in cache and is reused.
//   4_tiled_omp  : tiling + OpenMP threads over row blocks.
//   5_avx2_omp   : tiling + threads + hand-written AVX2/FMA inner loop (only if compiled with AVX2).
//   6_openblas   : OpenBLAS cblas_sgemm for comparison (only if built with `make blas`).
//
// Usage: ./matmul [-n 256,512,1024] [-b 64] [-r 3] [-t 0] [-s] [-g GHz] [-w 16,32,64,128]
//   -n sizes   comma separated matrix sizes
//   -b block   tile size (default 64)
//   -r reps    repetitions, best time is reported (default 3)
//   -t threads OpenMP threads (0 = default)
//   -s         skip the naive version (slow for big N)
//   -g GHz     your CPU clock; enables the pct_peak column (peak = GHz * 32 FLOP/cycle * threads)
//   -w list    block-size sweep: runs versions 3 and 5 for each block size in the list
// Output: CSV  version,N,block,threads,time_ms,gflops,max_rel_err,pct_peak

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef USE_OPENBLAS
#include <cblas.h>
#endif
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define HAVE_AVX2 1
#endif

using Mat = std::vector<float>;

// ---------- version 1: naive i-j-k ----------
void mm_naive(const float* A, const float* B, float* C, int N) {
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            float sum = 0.f;
            for (int k = 0; k < N; ++k) sum += A[i * N + k] * B[k * N + j];  // B stride = N (bad)
            C[i * N + j] = sum;
        }
}

// ---------- version 2: i-k-j ----------
void mm_reorder(const float* A, const float* B, float* C, int N) {
    std::fill(C, C + (size_t)N * N, 0.f);
    for (int i = 0; i < N; ++i)
        for (int k = 0; k < N; ++k) {
            float a = A[i * N + k];
            for (int j = 0; j < N; ++j) C[i * N + j] += a * B[k * N + j];  // stride 1 (good)
        }
}

// ---------- version 3: tiled ----------
void mm_tiled(const float* A, const float* B, float* C, int N, int BS) {
    std::fill(C, C + (size_t)N * N, 0.f);
    for (int ii = 0; ii < N; ii += BS)
        for (int kk = 0; kk < N; kk += BS)
            for (int jj = 0; jj < N; jj += BS) {
                int iMax = std::min(ii + BS, N), kMax = std::min(kk + BS, N), jMax = std::min(jj + BS, N);
                for (int i = ii; i < iMax; ++i)
                    for (int k = kk; k < kMax; ++k) {
                        float a = A[i * N + k];
                        for (int j = jj; j < jMax; ++j) C[i * N + j] += a * B[k * N + j];
                    }
            }
}

// ---------- version 4: tiled + OpenMP ----------
void mm_tiled_omp(const float* A, const float* B, float* C, int N, int BS) {
    std::fill(C, C + (size_t)N * N, 0.f);
#pragma omp parallel for schedule(static)
    for (int ii = 0; ii < N; ii += BS)  // each thread owns distinct rows of C -> no data races
        for (int kk = 0; kk < N; kk += BS)
            for (int jj = 0; jj < N; jj += BS) {
                int iMax = std::min(ii + BS, N), kMax = std::min(kk + BS, N), jMax = std::min(jj + BS, N);
                for (int i = ii; i < iMax; ++i)
                    for (int k = kk; k < kMax; ++k) {
                        float a = A[i * N + k];
                        for (int j = jj; j < jMax; ++j) C[i * N + j] += a * B[k * N + j];
                    }
            }
}

#ifdef HAVE_AVX2
// ---------- version 5: tiled + OpenMP + AVX2/FMA with register blocking ----------
// For a fixed row i and 32 consecutive columns j, the 4 accumulators stay in YMM
// registers for the whole k-loop, so C is loaded/stored once per tile instead of once per k.
void mm_avx2_omp(const float* A, const float* B, float* C, int N, int BS) {
    std::fill(C, C + (size_t)N * N, 0.f);
#pragma omp parallel for schedule(static)
    for (int ii = 0; ii < N; ii += BS)
        for (int kk = 0; kk < N; kk += BS)
            for (int jj = 0; jj < N; jj += BS) {
                int iMax = std::min(ii + BS, N), kMax = std::min(kk + BS, N), jMax = std::min(jj + BS, N);
                for (int i = ii; i < iMax; ++i) {
                    int j = jj;
                    for (; j + 32 <= jMax; j += 32) {
                        __m256 c0 = _mm256_loadu_ps(&C[i * N + j]);
                        __m256 c1 = _mm256_loadu_ps(&C[i * N + j + 8]);
                        __m256 c2 = _mm256_loadu_ps(&C[i * N + j + 16]);
                        __m256 c3 = _mm256_loadu_ps(&C[i * N + j + 24]);
                        for (int k = kk; k < kMax; ++k) {
                            __m256 a = _mm256_set1_ps(A[i * N + k]);
                            const float* b = &B[k * N + j];
                            c0 = _mm256_fmadd_ps(a, _mm256_loadu_ps(b), c0);
                            c1 = _mm256_fmadd_ps(a, _mm256_loadu_ps(b + 8), c1);
                            c2 = _mm256_fmadd_ps(a, _mm256_loadu_ps(b + 16), c2);
                            c3 = _mm256_fmadd_ps(a, _mm256_loadu_ps(b + 24), c3);
                        }
                        _mm256_storeu_ps(&C[i * N + j], c0);
                        _mm256_storeu_ps(&C[i * N + j + 8], c1);
                        _mm256_storeu_ps(&C[i * N + j + 16], c2);
                        _mm256_storeu_ps(&C[i * N + j + 24], c3);
                    }
                    for (; j < jMax; ++j) {  // leftover columns
                        float sum = C[i * N + j];
                        for (int k = kk; k < kMax; ++k) sum += A[i * N + k] * B[k * N + j];
                        C[i * N + j] = sum;
                    }
                }
            }
}
#endif

// ---------- harness ----------
static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static std::vector<int> parse_sizes(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) v.push_back(std::atoi(tok.c_str()));
    return v;
}

// max absolute error, normalised by the largest reference value
// (plain relative error blows up on entries that are close to zero)
static double max_rel_err(const Mat& ref, const Mat& got) {
    double m = 0, scale = 1e-12;
    for (size_t i = 0; i < ref.size(); ++i) {
        scale = std::max(scale, (double)std::fabs(ref[i]));
        m = std::max(m, (double)std::fabs((double)ref[i] - got[i]));
    }
    return m / scale;
}

int main(int argc, char** argv) {
    std::string sizes = "256,512,1024", sweep;
    int BS = 64, reps = 3, threads = 0;
    double ghz = 0;
    bool skipNaive = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc) sizes = argv[++i];
        else if (!strcmp(argv[i], "-b") && i + 1 < argc) BS = std::atoi(argv[++i]);
        else if (!strcmp(argv[i], "-r") && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (!strcmp(argv[i], "-g") && i + 1 < argc) ghz = std::atof(argv[++i]);
        else if (!strcmp(argv[i], "-w") && i + 1 < argc) sweep = argv[++i];
        else if (!strcmp(argv[i], "-s")) skipNaive = true;
        else {
            std::fprintf(stderr, "Usage: %s [-n sizes] [-b block] [-r reps] [-t threads] [-s] [-g GHz] [-w blocks]\n", argv[0]);
            return 1;
        }
    }
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
    int nthreads = omp_get_max_threads();
#else
    int nthreads = 1;
#endif
#ifdef USE_OPENBLAS
    openblas_set_num_threads(nthreads);  // same thread count as our OpenMP versions
#endif

    std::printf("version,N,block,threads,time_ms,gflops,max_rel_err,pct_peak\n");
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);

    for (int N : parse_sizes(sizes)) {
        Mat A((size_t)N * N), B((size_t)N * N), C((size_t)N * N), Ref((size_t)N * N);
        for (auto& x : A) x = dist(rng);
        for (auto& x : B) x = dist(rng);
        double flops = 2.0 * N * N * N;

        // Reference result (version 2 is fast enough and trustworthy)
#ifndef ONLY
        mm_reorder(A.data(), B.data(), Ref.data(), N);
#else
        Ref = C;  // profiling builds: skip reference so counters only see the chosen version
#endif

        // time one function (best of `reps`), check it against the reference, print one CSV line
        auto run = [&](const char* name, int thr, int block, const std::function<void()>& fn) {
            double best = 1e30;
            for (int r = 0; r < reps; ++r) {
                std::fill(C.begin(), C.end(), 0.f);
                double t0 = now_ms();
                fn();
                best = std::min(best, now_ms() - t0);
            }
            double err = max_rel_err(Ref, C), gflops = flops / (best * 1e6);
            char pct[16] = "-";
            if (ghz > 0) std::snprintf(pct, sizeof pct, "%.1f", 100.0 * gflops / (ghz * 32.0 * thr));
            std::printf("%s,%d,%d,%d,%.3f,%.3f,%.2e,%s\n", name, N, block, thr, best, gflops, err, pct);
            std::fflush(stdout);
            if (err > 1e-2) std::fprintf(stderr, "WARNING: %s result differs from reference (err=%.2e)\n", name, err);
        };

        if (!sweep.empty()) {  // block-size sweep mode
            for (int b : parse_sizes(sweep)) {
                run("3_tiled", 1, b, [&] { mm_tiled(A.data(), B.data(), C.data(), N, b); });
#ifdef HAVE_AVX2
                run("5_avx2_omp", nthreads, b, [&] { mm_avx2_omp(A.data(), B.data(), C.data(), N, b); });
#endif
            }
            continue;
        }

        struct Version { const char* name; int thr; std::function<void()> fn; bool skip; };
        std::vector<Version> vs = {
            {"1_naive", 1, [&] { mm_naive(A.data(), B.data(), C.data(), N); }, skipNaive},
            {"2_reorder", 1, [&] { mm_reorder(A.data(), B.data(), C.data(), N); }, false},
            {"3_tiled", 1, [&] { mm_tiled(A.data(), B.data(), C.data(), N, BS); }, false},
            {"4_tiled_omp", nthreads, [&] { mm_tiled_omp(A.data(), B.data(), C.data(), N, BS); }, false},
#ifdef HAVE_AVX2
            {"5_avx2_omp", nthreads, [&] { mm_avx2_omp(A.data(), B.data(), C.data(), N, BS); }, false},
#endif
#ifdef USE_OPENBLAS
            {"6_openblas", nthreads, [&] {
                 cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, N, N, 1.0f, A.data(), N, B.data(), N, 0.0f, C.data(), N);
             }, false},
#endif
        };
        for (auto& v : vs) {
            if (v.skip) continue;
#ifdef ONLY  // build with -DONLY=<1..5> to run a single version (used for perf profiling)
            if (v.name[0] - '0' != ONLY) continue;
#endif
            run(v.name, v.thr, BS, v.fn);
        }
    }
    return 0;
}
