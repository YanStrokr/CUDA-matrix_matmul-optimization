#include "gemm_kernels.cuh"
#include <cublas_v2.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifdef _MSC_VER
#pragma comment(lib, "cublas.lib")
#endif

struct Shape {
    int m, k, n;
};

enum class Version { Naive, Shared, Register, PadA, Colmap };

struct VersionOption {
    const char* name;
    Version version;
};

constexpr VersionOption versions[] = {
    {"naive", Version::Naive},
    {"shared", Version::Shared},
    {"reg_8x8", Version::Register},
    {"pad_a", Version::PadA},
    {"colmap", Version::Colmap},
};

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

void check_blas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "%s: cuBLAS status %d\n",
                     operation, static_cast<int>(status));
        std::exit(EXIT_FAILURE);
    }
}

void launch_custom(Version version, Shape s, cudaStream_t stream,
                   const float* a, const float* b, float* c) {
    if (version == Version::Naive || version == Version::Shared) {
        const dim3 block(TILE, TILE);
        const dim3 grid((s.n + TILE - 1) / TILE, (s.m + TILE - 1) / TILE);
        if (version == Version::Naive)
            matmul_naive<<<grid, block, 0, stream>>>(a, b, c, s.m, s.k, s.n);
        else
            matmul_shared<<<grid, block, 0, stream>>>(a, b, c, s.m, s.k, s.n);
    } else {
        const dim3 block(COL_THREADS, SM / TM);
        const dim3 grid((s.n + SN - 1) / SN, (s.m + SM - 1) / SM);
        if (version == Version::Register)
            matmul_register<false, false><<<grid, block, 0, stream>>>(a, b, c, s.m, s.k, s.n);
        else if (version == Version::PadA)
            matmul_register<true, false><<<grid, block, 0, stream>>>(a, b, c, s.m, s.k, s.n);
        else
            matmul_register<true, true><<<grid, block, 0, stream>>>(a, b, c, s.m, s.k, s.n);
    }
    check_cuda(cudaGetLastError(), "launch custom kernel");
}

void cublas_row_major(cublasHandle_t handle, Shape s, const float* a,
                      const float* b, float* c) {
    const float alpha = 1.0f, beta = 0.0f;
    // The buffers are row-major. From cuBLAS's column-major view:
    // C^T (n x m) = B^T (n x k) * A^T (k x m).
    check_blas(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                            s.n, s.m, s.k, &alpha,
                            b, CUDA_R_32F, s.n,
                            a, CUDA_R_32F, s.k,
                            &beta, c, CUDA_R_32F, s.n,
                            CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT),
               "cublasGemmEx");
}

float* allocate_floats(std::size_t count) {
    float* ptr = nullptr;
    check_cuda(cudaMalloc(&ptr, count * sizeof(float)), "cudaMalloc");
    return ptr;
}

void check_value(float actual, float expected, Shape s, std::size_t index,
                 const char* implementation) {
    if (actual != expected) {
        std::fprintf(stderr,
                     "%s FAIL M=%d K=%d N=%d at (%d,%d): got %g, expected %g\n",
                     implementation, s.m, s.k, s.n,
                     static_cast<int>(index / s.n), static_cast<int>(index % s.n),
                     actual, expected);
        std::exit(EXIT_FAILURE);
    }
}

template <typename Launch>
float measure_ms(Launch launch, cudaStream_t stream,
                 cudaEvent_t start, cudaEvent_t stop) {
    constexpr int iterations = 20;
    check_cuda(cudaEventRecord(start, stream), "record start");
    for (int i = 0; i < iterations; ++i)
        launch();
    check_cuda(cudaEventRecord(stop, stream), "record stop");
    check_cuda(cudaEventSynchronize(stop), "finish timer");
    float elapsed = 0.0f;
    check_cuda(cudaEventElapsedTime(&elapsed, start, stop), "read elapsed time");
    return elapsed / iterations;
}

void run_case(VersionOption option, Shape s, bool benchmark,
              cudaStream_t stream, cublasHandle_t handle) {
    std::vector<float> a(static_cast<std::size_t>(s.m) * s.k);
    std::vector<float> b(static_cast<std::size_t>(s.k) * s.n);
    const std::size_t count_c = static_cast<std::size_t>(s.m) * s.n;
    const std::size_t bytes_c = count_c * sizeof(float);

    // Small integer inputs keep products and sums exact in FP32 for these sizes.
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> values(-8, 8);
    for (float& value : a) value = static_cast<float>(values(rng));
    for (float& value : b) value = static_cast<float>(values(rng));

    float* d_a = allocate_floats(a.size());
    float* d_b = allocate_floats(b.size());
    float* d_custom = allocate_floats(count_c);
    float* d_blas = allocate_floats(count_c);
    check_cuda(cudaMemcpy(d_a, a.data(), a.size() * sizeof(float),
                          cudaMemcpyHostToDevice), "copy A");
    check_cuda(cudaMemcpy(d_b, b.data(), b.size() * sizeof(float),
                          cudaMemcpyHostToDevice), "copy B");

    const auto launch_selected = [&]() {
        launch_custom(option.version, s, stream, d_a, d_b, d_custom);
    };
    const auto launch_blas = [&]() {
        cublas_row_major(handle, s, d_a, d_b, d_blas);
    };

    // Fill C with NaNs so a missing write fails comparison.
    check_cuda(cudaMemsetAsync(d_custom, 0xff, bytes_c, stream), "initialize custom C");
    check_cuda(cudaMemsetAsync(d_blas, 0xff, bytes_c, stream), "initialize cuBLAS C");
    launch_selected();
    launch_blas();
    check_cuda(cudaStreamSynchronize(stream), "finish correctness check");

    std::vector<float> custom(count_c), blas(count_c);
    check_cuda(cudaMemcpy(custom.data(), d_custom, bytes_c, cudaMemcpyDeviceToHost),
               "read custom C");
    check_cuda(cudaMemcpy(blas.data(), d_blas, bytes_c, cudaMemcpyDeviceToHost),
               "read cuBLAS C");

    for (std::size_t idx = 0; idx < count_c; ++idx) {
        if (!benchmark) {
            const std::size_t row = idx / s.n;
            const std::size_t col = idx % s.n;
            float expected = 0.0f;
            for (int k = 0; k < s.k; ++k)
                expected += a[row * s.k + k] * b[static_cast<std::size_t>(k) * s.n + col];
            check_value(custom[idx], expected, s, idx, option.name);
            check_value(blas[idx], expected, s, idx, "cuBLAS vs CPU");
        } else {
            check_value(custom[idx], blas[idx], s, idx, option.name);
        }
    }
    std::printf("PASS M=%d K=%d N=%d (%s)\n", s.m, s.k, s.n,
                benchmark ? "custom vs cuBLAS" : "both vs CPU");

    if (benchmark) {
        cudaEvent_t start, stop;
        check_cuda(cudaEventCreate(&start), "create start event");
        check_cuda(cudaEventCreate(&stop), "create stop event");

        for (int i = 0; i < 10; ++i) {
            launch_selected();
            launch_blas();
        }
        check_cuda(cudaStreamSynchronize(stream), "finish warmup");

        // Balance which implementation runs first across the six trials.
        std::array<float, 6> custom_ms{}, blas_ms{};
        for (std::size_t i = 0; i < custom_ms.size(); ++i) {
            if (i % 2 == 0) {
                custom_ms[i] = measure_ms(launch_selected, stream, start, stop);
                blas_ms[i] = measure_ms(launch_blas, stream, start, stop);
            } else {
                blas_ms[i] = measure_ms(launch_blas, stream, start, stop);
                custom_ms[i] = measure_ms(launch_selected, stream, start, stop);
            }
        }

        std::sort(custom_ms.begin(), custom_ms.end());
        std::sort(blas_ms.begin(), blas_ms.end());
        const double custom_median = (custom_ms[2] + custom_ms[3]) / 2.0;
        const double blas_median = (blas_ms[2] + blas_ms[3]) / 2.0;
        const double flops = 2.0 * s.m * s.k * s.n;
        std::printf("  %-13s %.4f ms [%.4f, %.4f]  %.2f GFLOP/s\n",
                    option.name, custom_median, custom_ms.front(), custom_ms.back(),
                    flops / (custom_median * 1e6));
        std::printf("  cuBLAS FP32   %.4f ms [%.4f, %.4f]  %.2f GFLOP/s\n",
                    blas_median, blas_ms.front(), blas_ms.back(),
                    flops / (blas_median * 1e6));
        std::printf("  Custom throughput / cuBLAS throughput: %.1f%%\n\n",
                    100.0 * blas_median / custom_median);

        check_cuda(cudaEventDestroy(start), "destroy start event");
        check_cuda(cudaEventDestroy(stop), "destroy stop event");
    }

    check_cuda(cudaFree(d_a), "free A");
    check_cuda(cudaFree(d_b), "free B");
    check_cuda(cudaFree(d_custom), "free custom C");
    check_cuda(cudaFree(d_blas), "free cuBLAS C");
}

int main(int argc, char** argv) {
    VersionOption option = versions[4];
    if (argc > 1) {
        bool found = false;
        for (const auto& entry : versions) {
            if (std::strcmp(argv[1], entry.name) == 0) {
                option = entry;
                found = true;
                break;
            }
        }
        if (argc != 2 || !found) {
            std::fprintf(stderr, "Usage: %s [naive|shared|reg_8x8|pad_a|colmap]\n", argv[0]);
            return EXIT_FAILURE;
        }
    }
    std::printf("Selected kernel: %s\n", option.name);

    cudaStream_t stream;
    cublasHandle_t handle;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
    check_blas(cublasCreate(&handle), "create cuBLAS handle");
    check_blas(cublasSetStream(handle, stream), "set cuBLAS stream");

    run_case(option, {67, 19, 71}, false, stream, handle);
    run_case(option, {1024, 1024, 1024}, true, stream, handle);
    run_case(option, {2048, 2048, 2048}, true, stream, handle);
    run_case(option, {1024, 1024, 256}, true, stream, handle);

    check_blas(cublasDestroy(handle), "destroy cuBLAS handle");
    check_cuda(cudaStreamDestroy(stream), "destroy stream");
    return EXIT_SUCCESS;
}
