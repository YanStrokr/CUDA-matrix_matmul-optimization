#pragma once
#include <cuda_runtime.h>

constexpr int TILE = 16;
constexpr int SM = 64, SK = 16, SN = 64;
constexpr int TM = 8, TN = 8;
constexpr int COL_THREADS = SN / TN;
static_assert(SM % TM == 0 && SN % TN == 0, "Invalid register tile");

__global__ void matmul_naive(const float* a, const float* b, float* c,
                             int M, int K, int N) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k)
        sum += a[row * K + k] * b[k * N + col];
    c[row * N + col] = sum;
}

__global__ void matmul_shared(const float* a, const float* b, float* c,
                              int M, int K, int N) {
    __shared__ float tile_a[TILE][TILE];
    __shared__ float tile_b[TILE][TILE];
    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const int row = blockIdx.y * TILE + y;
    const int col = blockIdx.x * TILE + x;
    float sum = 0.0f;

    for (int k = 0; k < K; k += TILE) {
        tile_a[y][x] = (row < M && k + x < K) ? a[row * K + k + x] : 0.0f;
        tile_b[y][x] = (k + y < K && col < N) ? b[(k + y) * N + col] : 0.0f;
        __syncthreads();
        for (int kk = 0; kk < TILE; ++kk)
            sum += tile_a[y][kk] * tile_b[kk][x];
        __syncthreads();
    }

    if (row < M && col < N) c[row * N + col] = sum;
}

template <bool InterleaveColumns>
__device__ __forceinline__ int thread_tile_col(int x, int j) {
    return InterleaveColumns ? x + j * COL_THREADS : x * TN + j;
}

template <bool PadA, bool InterleaveColumns>
__global__ void matmul_register(const float* a, const float* b, float* c,
                                int M, int K, int N) {
    __shared__ float cacheA[SM][SK + (PadA ? 1 : 0)];
    __shared__ float cacheB[SK][SN];

    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const int row = blockIdx.y * SM;
    const int col = blockIdx.x * SN;
    const int thread_row = y * TM;
    float rC[TM][TN] = {};

    for (int k = 0; k < K; k += SK) {
        for (int i = y; i < SM; i += blockDim.y) {
            for (int j = x; j < SK; j += blockDim.x) {
                cacheA[i][j] = (row + i < M && k + j < K)
                    ? a[(row + i) * K + k + j] : 0.0f;
            }
        }
        for (int i = y; i < SK; i += blockDim.y) {
            for (int j = x; j < SN; j += blockDim.x) {
                cacheB[i][j] = (k + i < K && col + j < N)
                    ? b[(k + i) * N + col + j] : 0.0f;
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
