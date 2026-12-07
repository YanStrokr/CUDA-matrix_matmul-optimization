#include "gemm_kernels.cuh"
#include <cublas_v2.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifdef _MSC_VER
#pragma comment(lib, "cublas.lib")
#endif

struct Shape { int m, k, n; };

enum Version {
    Naive, Shared, Register, PadA, Colmap, Vec4, Async1, Async2, Wmma, Blas
};

enum RunMode { Check, Bench, Profile };

const char* const names[] = {
    "naive", "shared", "reg_8x8", "pad_a", "colmap", "vec4", "async1", "async2", "wmma"
};

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

void check_blas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "%s: cuBLAS status %d\n", operation, int(status));
        std::exit(EXIT_FAILURE);
    }
}

void launch_custom(Version version, Shape s, cudaStream_t stream,
    const float* a, const float* b, float* c) {
    using Kernel = void (*)(const float*, const float*, float*, int, int, int);

    Kernel kernel = matmul_register<true, true>;
    int tile_m = SM, tile_n = SN;
    dim3 block(COL_THREADS, SM / TM);

    const bool full = s.m % SM == 0 && s.k % SK == 0 && s.n % SN == 0;

    switch (version) {
    case Naive:
    case Shared:
        kernel = version == Naive ? matmul_naive : matmul_shared;
        tile_m = tile_n = TILE;
        block = dim3(TILE, TILE);
        break;
    case Register:
        kernel = matmul_register<false, false>;
        break;
    case PadA:
        kernel = matmul_register<true, false>;
        break;
    case Vec4:
        if (full) kernel = matmul_register<true, true, true>;
        break;
    case Async1:
        if (full) kernel = matmul_async<1>;
        break;
    case Async2:
        if (full) kernel = matmul_async<2>;
        break;
    default:
        break;
    }

    const dim3 grid((s.n + tile_n - 1) / tile_n,
        (s.m + tile_m - 1) / tile_m);

    void* args[] = { &a, &b, &c, &s.m, &s.k, &s.n };
    check_cuda(cudaLaunchKernel(reinterpret_cast<const void*>(kernel),
        grid, block, args, 0, stream), "launch FP32");
}

void launch_custom(Version, Shape s, cudaStream_t stream,
    const half* a, const half* b, float* c) {
    const bool full = s.m % WMMA_BLOCK_M == 0 &&
        s.k % WMMA_BLOCK_K == 0 &&
        s.n % WMMA_BLOCK_N == 0;

    const auto kernel = full
        ? wmma_double_buffer_gemm<true> : wmma_double_buffer_gemm<false>;

    const dim3 grid((s.n + WMMA_BLOCK_N - 1) / WMMA_BLOCK_N,
        (s.m + WMMA_BLOCK_M - 1) / WMMA_BLOCK_M);

    const size_t scratch = full ? 0 : WMMA_BLOCK_M * WMMA_BLOCK_N * sizeof(float);

    void* args[] = { &a, &b, &c, &s.m, &s.k, &s.n };
    check_cuda(cudaLaunchKernel(reinterpret_cast<const void*>(kernel),
        grid, dim3(WMMA_THREADS), args, scratch, stream),
        "launch WMMA");
}

float to_input(int x, float*) { return static_cast<float>(x); }
half to_input(int x, half*) { return __float2half_rn(static_cast<float>(x)); }
float to_float(float x) { return x; }
float to_float(half x) { return __half2float(x); }
cudaDataType_t input_type(const float*) { return CUDA_R_32F; }
cudaDataType_t input_type(const half*) { return CUDA_R_16F; }

template <class T>
T* allocate(size_t count) {
    T* ptr = nullptr;
    check_cuda(cudaMalloc(&ptr, count * sizeof(T)), "cudaMalloc");
    return ptr;
}

template <class Launch>
double measure(Launch launch, cudaStream_t stream, cudaEvent_t start, cudaEvent_t stop) {
    constexpr int repeats = 20;

    check_cuda(cudaEventRecord(start, stream), "record start");
    for (int i = 0; i < repeats; ++i)
        launch();
    check_cuda(cudaEventRecord(stop, stream), "record stop");
    check_cuda(cudaEventSynchronize(stop), "wait for stop");

    float ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&ms, start, stop), "read timer");
    return ms / repeats;
}

template <class Input>
void run_case(Version selected, Version reference, Shape s, RunMode mode,
    cudaStream_t stream, cublasHandle_t handle) {

    std::vector<Input> a(size_t(s.m) * s.k), b(size_t(s.k) * s.n);
    const auto count = size_t(s.m) * s.n;
    const auto bytes = count * sizeof(float);

    // Small integer inputs are exactly representable in both FP16 and FP32.
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> values(-8, 8);
    for (auto& x : a) x = to_input(values(rng), static_cast<Input*>(nullptr));
    for (auto& x : b) x = to_input(values(rng), static_cast<Input*>(nullptr));

    Input* da = allocate<Input>(a.size());
    Input* db = allocate<Input>(b.size());
    float* dc = allocate<float>(count);

    check_cuda(cudaMemcpy(da, a.data(), a.size() * sizeof(Input),
        cudaMemcpyHostToDevice), "copy A");
    check_cuda(cudaMemcpy(db, b.data(), b.size() * sizeof(Input),
        cudaMemcpyHostToDevice), "copy B");

    const auto launch = [&] {
        launch_custom(selected, s, stream, da, db, dc);
    };

    if (mode == Profile) {
        launch();
        check_cuda(cudaStreamSynchronize(stream), "finish profile");
    }
    else {
        float* dr = allocate<float>(count);

        const char* label = reference == Blas
            ? (selected == Wmma ? "cuBLAS FP16->FP32" : "cuBLAS FP32")
            : names[reference];

        const auto launch_reference = [&] {
            if (reference != Blas) {
                launch_custom(reference, s, stream, da, db, dr);
            }
            else {
                const float alpha = 1.0f, beta = 0.0f;
                const auto type = input_type(da);
                const auto compute = type == CUDA_R_16F
                    ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_PEDANTIC;

                // Row-major C = A * B becomes column-major C^T = B^T * A^T.
                check_blas(cublasGemmEx(
                    handle, CUBLAS_OP_N, CUBLAS_OP_N, s.n, s.m, s.k,
                    &alpha, db, type, s.n, da, type, s.k,
                    &beta, dr, CUDA_R_32F, s.n, compute, CUBLAS_GEMM_DEFAULT),
                    "cublasGemmEx");
            }
        };

        // Initialize C to NaNs to catch incomplete writes.
        check_cuda(cudaMemsetAsync(dc, 0xff, bytes, stream), "initialize custom C");
        check_cuda(cudaMemsetAsync(dr, 0xff, bytes, stream), "initialize reference C");

        launch();
        launch_reference();
        check_cuda(cudaStreamSynchronize(stream), "finish check");

        std::vector<float> actual(count), expected(count);
        check_cuda(cudaMemcpy(actual.data(), dc, bytes,
            cudaMemcpyDeviceToHost), "read custom C");
        check_cuda(cudaMemcpy(expected.data(), dr, bytes,
            cudaMemcpyDeviceToHost), "read reference C");

        for (size_t i = 0; i < count; ++i) {
            float ref = expected[i];

            if (mode == Check) {
                ref = 0.0f;
                for (int k = 0; k < s.k; ++k) {
                    ref += to_float(a[(i / s.n) * s.k + k])
                        * to_float(b[size_t(k) * s.n + i % s.n]);
                }
            }

            if (actual[i] != ref || expected[i] != ref) {
                std::fprintf(stderr,
                    "FAIL M=%d K=%d N=%d C[%zu,%zu]: got %g, ref %g, expected %g\n",
                    s.m, s.k, s.n, i / s.n, i % s.n, actual[i], expected[i], ref);
                std::exit(EXIT_FAILURE);
            }
        }

        std::printf("PASS M=%d K=%d N=%d (%s vs %s)\n",
            s.m, s.k, s.n, names[selected], mode == Check ? "CPU" : label);

        if (mode == Bench) {
            cudaEvent_t start, stop;
            check_cuda(cudaEventCreate(&start), "create start");
            check_cuda(cudaEventCreate(&stop), "create stop");

            for (int i = 0; i < 10; ++i) {
                launch();
                launch_reference();
            }
            check_cuda(cudaStreamSynchronize(stream), "finish warmup");

            std::array<double, 6> x{}, y{};

            for (size_t i = 0; i < x.size(); ++i) {
                if (i % 2 == 0) {
                    x[i] = measure(launch, stream, start, stop);
                    y[i] = measure(launch_reference, stream, start, stop);
                }
                else {
                    y[i] = measure(launch_reference, stream, start, stop);
                    x[i] = measure(launch, stream, start, stop);
                }
            }

            std::sort(x.begin(), x.end());
            std::sort(y.begin(), y.end());

            const double x_ms = (x[2] + x[3]) / 2.0;
            const double y_ms = (y[2] + y[3]) / 2.0;
            const double work = 2.0 * s.m * s.n * s.k / 1e6;

            std::printf("  %-16s %.4f ms [%.4f, %.4f] %.2f GFLOP/s\n",
                names[selected], x_ms, x.front(), x.back(), work / x_ms);
            std::printf("  %-16s %.4f ms [%.4f, %.4f] %.2f GFLOP/s\n",
                label, y_ms, y.front(), y.back(), work / y_ms);
            std::printf("  throughput ratio: %.3fx\n\n", y_ms / x_ms);

            check_cuda(cudaEventDestroy(start), "destroy start");
            check_cuda(cudaEventDestroy(stop), "destroy stop");
        }

        check_cuda(cudaFree(dr), "free reference C");
    }

    check_cuda(cudaFree(dc), "free C");
    check_cuda(cudaFree(db), "free B");
    check_cuda(cudaFree(da), "free A");
}

int main(int argc, char** argv) {
    Version selected = Colmap;
    Version reference = Blas;

    if (argc > 1) {
        selected = Blas;

        for (int i = Naive; i < Blas; ++i) {
            if (std::strcmp(argv[1], names[i]) == 0)
                selected = static_cast<Version>(i);
        }

        if (std::strcmp(argv[1], "compare_vec4") == 0) {
            selected = Vec4;
            reference = Colmap;
        }

        if (std::strcmp(argv[1], "compare_async") == 0) {
            selected = Async2;
            reference = Async1;
        }
    }

    const bool profile = argc == 3 && std::strcmp(argv[2], "--profile") == 0;

    if (selected == Blas || (argc > 2 && (!profile || reference != Blas))) {
        std::fprintf(stderr,
            "Usage: %s [naive|shared|reg_8x8|pad_a|colmap|vec4|async1|async2|wmma] [--profile]\n"
            "       %s compare_vec4|compare_async\n", argv[0], argv[0]);
        return EXIT_FAILURE;
    }

    cudaStream_t stream;
    cublasHandle_t handle = nullptr;

    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");

    if (!profile) {
        check_blas(cublasCreate(&handle), "create cuBLAS");
        check_blas(cublasSetStream(handle, stream), "set cuBLAS stream");
    }

    const auto run = [&](Shape shape, RunMode mode) {
        if (selected == Wmma)
            run_case<half>(selected, reference, shape, mode, stream, handle);
        else
            run_case<float>(selected, reference, shape, mode, stream, handle);
    };

    if (profile) {
        run({ 1024, 1024, 1024 }, Profile);
    }
    else {
        run({ 67, 19, 71 }, Check);

        if (selected >= Vec4 && selected <= Async2) {
            run({ 64, 16, 64 }, Check);
            run({ 64, 32, 64 }, Check);
            run({ 128, 48, 128 }, Check);
        }

        if (selected == Wmma) {
            run({ 64, 32, 64 }, Check);
            run({ 128, 96, 128 }, Check);
            run({ 65, 65, 73 }, Check);
        }

        run({ 1024, 1024, 1024 }, Bench);
        run({ 2048, 2048, 2048 }, Bench);
        run({ 1024, 1024, 256 }, Bench);

        check_blas(cublasDestroy(handle), "destroy cuBLAS");
    }

    check_cuda(cudaStreamDestroy(stream), "destroy stream");
    return EXIT_SUCCESS;
}