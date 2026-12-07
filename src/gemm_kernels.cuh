#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

constexpr int TILE = 16;
constexpr int SM = 64, SK = 16, SN = 64;
constexpr int TM = 8, TN = 8;
constexpr int COL_THREADS = SN / TN;

static_assert(SM% TM == 0 && SN % TN == 0, "Invalid register tile");

__global__ void matmul_naive(
    const float* a, const float* b, float* c, int M, int K, int N) {

    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k)
        sum += a[row * K + k] * b[k * N + col];

    c[row * N + col] = sum;
}

__global__ void matmul_shared(
    const float* a, const float* b, float* c, int M, int K, int N) {

    __shared__ float tile_a[TILE][TILE];
    __shared__ float tile_b[TILE][TILE];

    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const int row = blockIdx.y * TILE + y;
    const int col = blockIdx.x * TILE + x;
    float sum = 0.0f;

    for (int k = 0; k < K; k += TILE) {
        tile_a[y][x] = (row < M&& k + x < K)
            ? a[row * K + k + x] : 0.0f;
        tile_b[y][x] = (k + y < K&& col < N)
            ? b[(k + y) * N + col] : 0.0f;

        __syncthreads();

        for (int kk = 0; kk < TILE; ++kk)
            sum += tile_a[y][kk] * tile_b[kk][x];

        __syncthreads();
    }

    if (row < M && col < N)
        c[row * N + col] = sum;
}

template <bool InterleaveColumns>
__device__ __forceinline__ int thread_tile_col(int x, int j) {
    return InterleaveColumns ? x + j * COL_THREADS : x * TN + j;
}

// VectorLoads is selected only for complete, aligned tiles.
template <bool PadA, bool InterleaveColumns, bool VectorLoads = false>
__global__ void matmul_register(
    const float* a, const float* b, float* c, int M, int K, int N) {

    __shared__ float cacheA[SM][SK + (PadA ? 1 : 0)];
    __shared__ __align__(16) float cacheB[SK][SN];

    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const int row = blockIdx.y * SM;
    const int col = blockIdx.x * SN;
    const int thread_row = y * TM;
    float rC[TM][TN] = {};

    for (int k = 0; k < K; k += SK) {
        if (VectorLoads) {
            constexpr int a_vectors_per_row = SK / 4;
            constexpr int b_vectors_per_row = SN / 4;
            constexpr int threads = COL_THREADS * (SM / TM);
            const int tid = y * COL_THREADS + x;

            for (int vec = tid; vec < SM * a_vectors_per_row; vec += threads) {
                const int i = vec / a_vectors_per_row;
                const int j = (vec % a_vectors_per_row) * 4;
                const float* src = a + (row + i) * K + k + j;
                const float4 values = *reinterpret_cast<const float4*>(src);

                cacheA[i][j] = values.x;
                cacheA[i][j + 1] = values.y;
                cacheA[i][j + 2] = values.z;
                cacheA[i][j + 3] = values.w;
            }

            for (int vec = tid; vec < SK * b_vectors_per_row; vec += threads) {
                const int i = vec / b_vectors_per_row;
                const int j = (vec % b_vectors_per_row) * 4;
                const float* src = b + (k + i) * N + col + j;
                const float4 values = *reinterpret_cast<const float4*>(src);

                cacheB[i][j] = values.x;
                cacheB[i][j + 1] = values.y;
                cacheB[i][j + 2] = values.z;
                cacheB[i][j + 3] = values.w;
            }
        }
        else {
            for (int i = y; i < SM; i += blockDim.y) {
                for (int j = x; j < SK; j += blockDim.x) {
                    cacheA[i][j] = (row + i < M&& k + j < K)
                        ? a[(row + i) * K + k + j] : 0.0f;
                }
            }

            for (int i = y; i < SK; i += blockDim.y) {
                for (int j = x; j < SN; j += blockDim.x) {
                    cacheB[i][j] = (k + i < K&& col + j < N)
                        ? b[(k + i) * N + col + j] : 0.0f;
                }
            }
        }

        __syncthreads();

        for (int kk = 0; kk < SK; ++kk) {
            float rA[TM], rB[TN];

#pragma unroll
            for (int i = 0; i < TM; ++i)
                rA[i] = cacheA[thread_row + i][kk];

#pragma unroll
            for (int j = 0; j < TN; ++j)
                rB[j] = cacheB[kk][thread_tile_col<InterleaveColumns>(x, j)];

#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    rC[i][j] += rA[i] * rB[j];
            }
        }

        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = row + thread_row + i;

#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = col + thread_tile_col<InterleaveColumns>(x, j);
            if (r < M && n < N)
                c[r * N + n] = rC[i][j];
        }
    }
}

template <int Bytes>
__device__ __forceinline__ void copy_global_to_shared(void* dst, const void* src) {
    static_assert(Bytes == 4 || Bytes == 16, "Unexpected copy width");
    const unsigned shared_addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));

    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;"
        :: "r"(shared_addr), "l"(src), "n"(Bytes) : "memory");
}

__device__ __forceinline__ void wait_for_async_copies() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}

__device__ __forceinline__ void enqueue_gemm_tile(
    float(&tile_a)[SM][SK + 1], float(&tile_b)[SK][SN],
    const float* a, const float* b, int row, int col, int k, int K, int N) {

    constexpr int threads = COL_THREADS * (SM / TM);
    const int tid = threadIdx.y * COL_THREADS + threadIdx.x;

    // A has a padded row stride, so copy one float at a time.
    for (int t = tid; t < SM * SK; t += threads) {
        const int i = t / SK;
        const int j = t % SK;
        copy_global_to_shared<4>(&tile_a[i][j], a + (row + i) * K + k + j);
    }

    constexpr int vectors_per_row = SN / 4;
    for (int t = tid; t < SK * vectors_per_row; t += threads) {
        const int i = t / vectors_per_row;
        const int j = (t % vectors_per_row) * 4;
        copy_global_to_shared<16>(&tile_b[i][j], b + (k + i) * N + col + j);
    }

    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int Stages>
__global__ void matmul_async(
    const float* a, const float* b, float* c, int, int K, int N) {

    static_assert(Stages == 1 || Stages == 2, "Expected one or two buffers");

    __shared__ float cacheA[Stages][SM][SK + 1];
    __shared__ __align__(16) float cacheB[Stages][SK][SN];

    const int x = threadIdx.x;
    const int thread_row = threadIdx.y * TM;
    const int row = blockIdx.y * SM;
    const int col = blockIdx.x * SN;
    float rC[TM][TN] = {};
    int current = 0;

    if (Stages == 2) {
        enqueue_gemm_tile(cacheA[0], cacheB[0], a, b, row, col, 0, K, N);
        wait_for_async_copies();
        __syncthreads();
    }

    for (int k = 0; k < K; k += SK) {
        if (Stages == 1) {
            enqueue_gemm_tile(cacheA[0], cacheB[0], a, b, row, col, k, K, N);
            wait_for_async_copies();
            __syncthreads();
        }

        const int next = 1 - current;
        const bool has_next = k + SK < K;

        if (Stages == 2 && has_next) {
            enqueue_gemm_tile(cacheA[next], cacheB[next],
                a, b, row, col, k + SK, K, N);
        }

        for (int kk = 0; kk < SK; ++kk) {
            float rA[TM], rB[TN];

#pragma unroll
            for (int i = 0; i < TM; ++i)
                rA[i] = cacheA[current][thread_row + i][kk];

#pragma unroll
            for (int j = 0; j < TN; ++j)
                rB[j] = cacheB[current][kk][thread_tile_col<true>(x, j)];

#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    rC[i][j] += rA[i] * rB[j];
            }
        }

        if (Stages == 2 && has_next)
            wait_for_async_copies();

        __syncthreads();

        if (Stages == 2)
            current = next;
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = row + thread_row + i;

#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = col + thread_tile_col<true>(x, j);
            c[r * N + n] = rC[i][j];
        }
    }
}

namespace wmma = nvcuda::wmma;

constexpr int WMMA_TILE = 16;
constexpr int WMMA_BLOCK_M = 64, WMMA_BLOCK_N = 64, WMMA_BLOCK_K = 32;
constexpr int WMMA_WARP_M = 32, WMMA_WARP_N = 32;
constexpr int WMMA_WARPS_X = WMMA_BLOCK_N / WMMA_WARP_N;
constexpr int WMMA_THREADS = (WMMA_BLOCK_M / WMMA_WARP_M) * WMMA_WARPS_X * 32;

template <bool FullTiles>
__global__ void wmma_double_buffer_gemm(
    const half* A, const half* B, float* C, int M, int K, int N) {

    __shared__ __align__(32) half As[2][WMMA_BLOCK_M][WMMA_BLOCK_K];
    constexpr int B_STRIDE = WMMA_BLOCK_N + 8;
    __shared__ __align__(32) half Bs[2][WMMA_BLOCK_K][B_STRIDE];

    // The host allocates this scratch space only for the edge path.
    extern __shared__ __align__(32) float edge_output[];

    const int block_row = blockIdx.y * WMMA_BLOCK_M;
    const int block_col = blockIdx.x * WMMA_BLOCK_N;
    const int warp_id = threadIdx.x / 32;
    const int warp_row = (warp_id / WMMA_WARPS_X) * WMMA_WARP_M;
    const int warp_col = (warp_id % WMMA_WARPS_X) * WMMA_WARP_N;
    const int k_tiles = (K + WMMA_BLOCK_K - 1) / WMMA_BLOCK_K;

    // Four independent 16 x 16 accumulators per warp.
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> sums[2][2];

#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int n = 0; n < 2; ++n)
            wmma::fill_fragment(sums[m][n], 0.0f);
    }

    // First iteration: copy only. Last iteration: compute only.
    static_assert(WMMA_BLOCK_M == WMMA_BLOCK_N, "A and B tile sizes must match");

    for (int tile = 0; tile <= k_tiles; ++tile) {
        const int write_buffer = tile % 2;

        if (tile < k_tiles) {
            const int first_k = tile * WMMA_BLOCK_K;

            if (FullTiles) {
                constexpr int width = 8; // 8 half elements = 16 bytes.

                for (int i = threadIdx.x * width; i < WMMA_BLOCK_M * WMMA_BLOCK_K;
                    i += WMMA_THREADS * width) {
                    const int a_row = i / WMMA_BLOCK_K;
                    const int a_col = i % WMMA_BLOCK_K;
                    const int b_row = i / WMMA_BLOCK_N;
                    const int b_col = i % WMMA_BLOCK_N;

                    const half* source_a = A + (block_row + a_row) * K + first_k + a_col;
                    const half* source_b = B + (first_k + b_row) * N + block_col + b_col;

                    copy_global_to_shared<16>(&As[write_buffer][a_row][a_col], source_a);
                    copy_global_to_shared<16>(&Bs[write_buffer][b_row][b_col], source_b);
                }

                asm volatile("cp.async.commit_group;" ::: "memory");
            }
            else {
                const half zero = __float2half(0.0f);

                for (int i = threadIdx.x; i < WMMA_BLOCK_M * WMMA_BLOCK_K;
                    i += WMMA_THREADS) {
                    const int a_row = i / WMMA_BLOCK_K;
                    const int a_col = i % WMMA_BLOCK_K;
                    const int b_row = i / WMMA_BLOCK_N;
                    const int b_col = i % WMMA_BLOCK_N;

                    As[write_buffer][a_row][a_col] =
                        (block_row + a_row < M&& first_k + a_col < K)
                        ? A[(block_row + a_row) * K + first_k + a_col] : zero;

                    Bs[write_buffer][b_row][b_col] =
                        (first_k + b_row < K&& block_col + b_col < N)
                        ? B[(first_k + b_row) * N + block_col + b_col] : zero;
                }
            }
        }

        if (tile > 0) {
            const int read_buffer = 1 - write_buffer;

            for (int k = 0; k < WMMA_BLOCK_K; k += WMMA_TILE) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag[2];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag[2];

#pragma unroll
                for (int m = 0; m < 2; ++m)
                    wmma::load_matrix_sync(a_frag[m],
                        &As[read_buffer][warp_row + m * WMMA_TILE][k], WMMA_BLOCK_K);

#pragma unroll
                for (int n = 0; n < 2; ++n)
                    wmma::load_matrix_sync(
                        b_frag[n],
                        &Bs[read_buffer][k][warp_col + n * WMMA_TILE],
                        B_STRIDE);

#pragma unroll
                for (int m = 0; m < 2; ++m) {
#pragma unroll
                    for (int n = 0; n < 2; ++n)
                        wmma::mma_sync(sums[m][n], a_frag[m], b_frag[n], sums[m][n]);
                }
            }
        }

        if (tile < k_tiles) {
            if (FullTiles)
                wait_for_async_copies();

            __syncthreads();
        }
    }

#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int row = warp_row + m * WMMA_TILE;
            const int col = warp_col + n * WMMA_TILE;

            if (FullTiles) {
                wmma::store_matrix_sync(
                    C + (block_row + row) * N + block_col + col,
                    sums[m][n], N, wmma::mem_row_major);
            }
            else {
                wmma::store_matrix_sync(
                    edge_output + row * WMMA_BLOCK_N + col,
                    sums[m][n], WMMA_BLOCK_N, wmma::mem_row_major);
            }
        }
    }

    if (!FullTiles) {
        __syncthreads();

        for (int i = threadIdx.x; i < WMMA_BLOCK_M * WMMA_BLOCK_N;
            i += WMMA_THREADS) {
            const int row = block_row + i / WMMA_BLOCK_N;
            const int col = block_col + i % WMMA_BLOCK_N;
            if (row < M && col < N)
                C[row * N + col] = edge_output[i];
        }
    }
}