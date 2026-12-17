// SPDX-License-Identifier: MIT
// vvnative: native pieces of the VibeVoice-turbo decode step, loaded into the Python process (ctypes) and run on
// PyTorch's own CUDA context and memory. Every pointer is a device pointer owned by a torch tensor; nothing is copied
// or kept. Chunk N0: one function, to prove the toolchain and the calling convention.
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

static cublasHandle_t g_blas = nullptr;

__global__ void vvn_add_bias_bf16(__nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ bias, int total, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] = __float2bfloat16(__bfloat162float(y[i]) + __bfloat162float(bias[i % n]));
}

extern "C" {

// 0 on success; otherwise the cuBLAS status. Call once, after torch has made its CUDA context current on this thread.
int vvn_init() {
    if (g_blas) return 0;
    cublasStatus_t st = cublasCreate(&g_blas);
    if (st != CUBLAS_STATUS_SUCCESS) { g_blas = nullptr; return (int)st; }
    return 0;
}

// y[T, N] = x[T, K] @ W[N, K]^T (+ bias[N]); all bf16, row-major (torch layout), fp32 accumulation. bias may be null.
// Runs on the default stream, where torch queues its own work unless told otherwise. Returns 0, or a cuBLAS status,
// or -1 before vvn_init, or 1000 + a CUDA error from the bias kernel's launch.
int vvn_linear_bf16(const __nv_bfloat16* x, const __nv_bfloat16* W, const __nv_bfloat16* bias, __nv_bfloat16* y, int T, int N, int K) {
    if (!g_blas) return -1;
    const float alpha = 1.0f, beta = 0.0f;
    // column-major view of the same memory: Y[N, T] = W[K, N]^T @ X[K, T]
    cublasStatus_t st = cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha, W, CUDA_R_16BF, K, x, CUDA_R_16BF, K,
                                     &beta, y, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
    if (bias) {
        int total = T * N;
        vvn_add_bias_bf16<<<(total + 255) / 256, 256>>>(y, bias, total, N);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return 1000 + (int)e;
    }
    return 0;
}

}  // extern "C"
