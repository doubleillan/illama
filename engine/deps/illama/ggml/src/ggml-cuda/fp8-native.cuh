#pragma once
#include <cuda_fp8.h>
#include <cublasLt.h>
#include <map>
#include <memory>
#include <tuple>

// Original E4M3 weight bytes and external channel scales are preserved.
// Activations use per-token E4M3 high + two E4M3 residuals, all native FP8 GEMM
// columns. This avoids losing the residual when large dot products cancel.
static __global__ void illama_fp8_quantize_columns(const float * input, uint8_t * quant,
        float * scales, int k, int cols, size_t stride) {
    const int col = blockIdx.x;
    if (col >= cols && col < 3 * cols) return; // written by the corresponding high column
    if (col >= 3 * cols) {
        for (int i = threadIdx.x; i < k; i += blockDim.x) quant[(int64_t) col * k + i] = 0;
        if (threadIdx.x == 0) scales[col] = 1.0f;
        return;
    }
    __shared__ float maxima[256];
    float amax = 0.0f;
    const float * x = col < cols ? (const float *) ((const char *) input + col * stride) : nullptr;
    for (int i = threadIdx.x; i < k; i += blockDim.x) if (x) amax = fmaxf(amax, fabsf(x[i]));
    maxima[threadIdx.x] = amax;
    __syncthreads();
    for (int offset = 128; offset; offset >>= 1) {
        if (threadIdx.x < offset) maxima[threadIdx.x] = fmaxf(maxima[threadIdx.x], maxima[threadIdx.x + offset]);
        __syncthreads();
    }
    const float scale = maxima[0] > 0.0f ? maxima[0] / 448.0f : 1.0f;
    if (threadIdx.x == 0) scales[col] = scale;
    float residual_max = 0.0f;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        __nv_fp8_e4m3 q(x[i] / scale);
        quant[(int64_t) col * k + i] = q.__x;
        residual_max = fmaxf(residual_max, fabsf(x[i] - float(q) * scale));
    }
    __syncthreads();
    maxima[threadIdx.x] = residual_max;
    __syncthreads();
    for (int offset = 128; offset; offset >>= 1) {
        if (threadIdx.x < offset) maxima[threadIdx.x] = fmaxf(maxima[threadIdx.x], maxima[threadIdx.x + offset]);
        __syncthreads();
    }
    const float residual_scale = maxima[0] > 0.0f ? maxima[0] / 448.0f : 1.0f;
    if (threadIdx.x == 0) scales[col + cols] = residual_scale;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        __nv_fp8_e4m3 q; q.__x = quant[(int64_t) col * k + i];
        quant[(int64_t) (col + cols) * k + i] = __nv_cvt_float_to_fp8((x[i] - float(q) * scale) / residual_scale, __NV_SATFINITE, __NV_E4M3);
    }
    float tail_max = 0.0f;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        __nv_fp8_e4m3 high, low;
        high.__x = quant[(int64_t) col * k + i];
        low.__x = quant[(int64_t) (col + cols) * k + i];
        const float remaining = (x[i] - float(high) * scale) - float(low) * residual_scale;
        tail_max = fmaxf(tail_max, fabsf(remaining));
    }
    __syncthreads();
    maxima[threadIdx.x] = tail_max;
    __syncthreads();
    for (int offset = 128; offset; offset >>= 1) {
        if (threadIdx.x < offset) maxima[threadIdx.x] = fmaxf(maxima[threadIdx.x], maxima[threadIdx.x + offset]);
        __syncthreads();
    }
    const float tail_scale = maxima[0] > 0.0f ? maxima[0] / 448.0f : 1.0f;
    if (threadIdx.x == 0) scales[col + 2 * cols] = tail_scale;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        __nv_fp8_e4m3 high, low;
        high.__x = quant[(int64_t) col * k + i];
        low.__x = quant[(int64_t) (col + cols) * k + i];
        const float remaining = (x[i] - float(high) * scale) - float(low) * residual_scale;
        quant[(int64_t) (col + 2 * cols) * k + i] = __nv_cvt_float_to_fp8(remaining / tail_scale, __NV_SATFINITE, __NV_E4M3);
    }
}

static __global__ void illama_fp8_store(const float * product, const float * scales,
        float * output, int rows, int cols, size_t stride) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t) rows * cols) return;
    const int col = idx / rows, row = idx % rows;
    ((float *) ((char *) output + col * stride))[row] = product[idx] * scales[col]
        + product[idx + (int64_t) rows * cols] * scales[col + cols]
        + product[idx + (int64_t) rows * 2 * cols] * scales[col + 2 * cols];
}

struct illama_fp8_lt_plan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, d = nullptr;
    cublasLtMatmulAlgo_t algorithm;
    static constexpr size_t workspace_bytes = 8 << 20;
    illama_fp8_lt_plan(cublasLtHandle_t handle, int k, int rows, int cols, bool block32 = false, const void * pa = nullptr, const void * pb = nullptr) {
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        const cublasOperation_t trans = CUBLAS_OP_T;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
        if (block32) {
            const cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pa, sizeof(pa)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pb, sizeof(pb)));
        }
        const int8_t fast_accum = 0;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&a, CUDA_R_8F_E4M3, k, rows, k));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&b, CUDA_R_8F_E4M3, k, cols, k));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&d, CUDA_R_32F, rows, cols, rows));
        cublasLtMatmulPreference_t preference;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
        const size_t space = workspace_bytes;
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &space, sizeof(space)));
        cublasLtMatmulHeuristicResult_t result = {};
        int count = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle, op, a, b, d, d, preference, 1, &result, &count));
        CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(preference));
        GGML_ASSERT(count > 0 && "No native FP8 algorithm; no silent F32 fallback");
        algorithm = result.algo;
    }
    ~illama_fp8_lt_plan() {
        cublasLtMatrixLayoutDestroy(a); cublasLtMatrixLayoutDestroy(b);
        cublasLtMatrixLayoutDestroy(d); cublasLtMatmulDescDestroy(op);
    }
};

struct illama_fp8_lt_cache {
    cublasLtHandle_t handle;
    std::map<std::tuple<int, int, int, int, bool>, std::unique_ptr<illama_fp8_lt_plan>> plans;
    illama_fp8_lt_cache() { CUBLAS_CHECK(cublasLtCreate(&handle)); }
    ~illama_fp8_lt_cache() { plans.clear(); cublasLtDestroy(handle); }
};

static void illama_fp8_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * w,
        const ggml_tensor * x, ggml_tensor * y) {
    GGML_ASSERT(ggml_is_contiguous(w) && w->ne[2] == 1 && w->ne[3] == 1);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[2] == 1 && x->ne[3] == 1 && x->nb[0] == sizeof(float));
    const int k = w->ne[0], rows = w->ne[1], cols = x->ne[1];
    GGML_ASSERT(k % 16 == 0 && rows % 16 == 0 && "Native FP8 requires aligned weight dimensions");
    const int padded_cols = (3 * cols + 15) & ~15;
    thread_local illama_fp8_lt_cache cache;
    const auto key = std::make_tuple(ctx.device, k, rows, padded_cols, false);
    auto & plan = cache.plans[key];
    if (!plan) plan.reset(new illama_fp8_lt_plan(cache.handle, k, rows, padded_cols));
    ggml_cuda_pool_alloc<uint8_t> quant(ctx.pool(), (size_t) k * padded_cols);
    ggml_cuda_pool_alloc<float> scales(ctx.pool(), padded_cols);
    ggml_cuda_pool_alloc<float> product(ctx.pool(), (size_t) rows * padded_cols);
    ggml_cuda_pool_alloc<uint8_t> workspace(ctx.pool(), illama_fp8_lt_plan::workspace_bytes + 255);
    void * aligned_workspace = (void *) (((uintptr_t) workspace.get() + 255) & ~(uintptr_t) 255);
    const auto stream = ctx.stream();
    illama_fp8_quantize_columns<<<padded_cols, 256, 0, stream>>>((const float *) x->data, quant.get(), scales.get(), k, cols, x->nb[1]);
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(cache.handle, plan->op, &alpha, w->data, plan->a,
        quant.get(), plan->b, &beta, product.get(), plan->d, product.get(), plan->d,
        &plan->algorithm, aligned_workspace, illama_fp8_lt_plan::workspace_bytes, stream));
    illama_fp8_store<<<((int64_t) rows * cols + 255) / 256, 256, 0, stream>>>(product.get(), scales.get(), (float *) y->data, rows, cols, y->nb[1]);
    CUDA_CHECK(cudaGetLastError());
    static std::atomic_flag reported = ATOMIC_FLAG_INIT;
    if (!reported.test_and_set()) GGML_LOG_INFO("illama: native FP8 Tensor Core active; original E4M3 weights, per-token E4M3 high+two residual activations, F32 accumulation; no F32 GEMM fallback\n");
}
