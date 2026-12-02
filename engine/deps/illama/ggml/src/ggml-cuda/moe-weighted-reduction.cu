#include "moe-weighted-reduction.cuh"

static __global__ void moe_weighted_reduction_f32(const float * __restrict__ experts,
                                                  const float * __restrict__ expert_scale,
                                                  const float * __restrict__ weights,
                                                  float * __restrict__ dst,
                                                  const int64_t n_embd,
                                                  const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (experts[first_row * n_embd + col] * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (experts[row * n_embd + col] * scale) * weights[row];
    }
    dst[token * n_embd + col] = sum;
}

static __global__ void moe_weighted_reduction_f32_vec4(const float4 * __restrict__ experts,
                                                       const float  * __restrict__ expert_scale,
                                                       const float  * __restrict__ weights,
                                                       float4       * __restrict__ dst,
                                                       const int64_t n_embd4,
                                                       const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col4  = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col4 >= n_embd4) {
        return;
    }

    const uint64_t first_row = (uint64_t) token * n_expert_used;
    const float    w0        = (expert_scale != nullptr ? expert_scale[first_row] : 1.0f) * weights[first_row];
    const float4   v0        = experts[first_row * n_embd4 + col4];
    float4         sum       = make_float4(v0.x * w0, v0.y * w0, v0.z * w0, v0.w * w0);

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row = first_row + expert;
        const float    w   = (expert_scale != nullptr ? expert_scale[row] : 1.0f) * weights[row];
        const float4   v   = experts[row * n_embd4 + col4];
        sum.x += v.x * w;
        sum.y += v.y * w;
        sum.z += v.z * w;
        sum.w += v.w * w;
    }
    dst[token * n_embd4 + col4] = sum;
}

static void launch_moe_weighted_reduction(const float * experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          float *       dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    constexpr int threads = 256;
    const bool aligned4 = (n_embd % 4 == 0) &&
                          (((uintptr_t) experts & 15u) == 0u) &&
                          (((uintptr_t) dst     & 15u) == 0u);
    if (aligned4) {
        const int64_t n_embd4 = n_embd / 4;
        const dim3 blocks(n_tokens, (n_embd4 + threads - 1) / threads, 1);
        moe_weighted_reduction_f32_vec4
            <<<blocks, threads, 0, stream>>>((const float4 *) experts, expert_scale, weights, (float4 *) dst, n_embd4, n_expert_used);
        return;
    }
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction_f32
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    launch_moe_weighted_reduction((const float *) experts->data,
                                  expert_scale ? (const float *) expert_scale->data : nullptr,
                                  (const float *) weights->data,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void gated_add_f32_vec4(const float4 * __restrict__ base,
                                          const float4 * __restrict__ shexp,
                                          const float  * __restrict__ gate_raw,
                                          float4       * __restrict__ dst,
                                          const int64_t n_embd4) {
    const int64_t token = blockIdx.x;
    const int64_t col4  = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col4 >= n_embd4) {
        return;
    }
    const float  g = 1.0f / (1.0f + expf(-gate_raw[token]));
    const int64_t idx = token * n_embd4 + col4;
    const float4 b = base[idx];
    const float4 s = shexp[idx];
    dst[idx] = make_float4(b.x + s.x * g, b.y + s.y * g, b.z + s.z * g, b.w + s.w * g);
}

static __global__ void gated_add_f32(const float * __restrict__ base,
                                     const float * __restrict__ shexp,
                                     const float * __restrict__ gate_raw,
                                     float       * __restrict__ dst,
                                     const int64_t n_embd) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }
    const float   g   = 1.0f / (1.0f + expf(-gate_raw[token]));
    const int64_t idx = token * n_embd + col;
    dst[idx] = base[idx] + shexp[idx] * g;
}

void ggml_cuda_op_gated_add(ggml_backend_cuda_context & ctx,
                            const ggml_tensor *         base,
                            const ggml_tensor *         shexp,
                            const ggml_tensor *         gate_raw,
                            ggml_tensor *               dst) {
    GGML_ASSERT(base->type == GGML_TYPE_F32 && shexp->type == GGML_TYPE_F32 &&
                gate_raw->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    const int64_t n_embd   = dst->ne[0];
    const int64_t n_tokens = dst->ne[1];
    cudaStream_t  stream   = ctx.stream();
    constexpr int threads  = 256;
    const bool aligned4 = (n_embd % 4 == 0) &&
                          (((uintptr_t) base->data  & 15u) == 0u) &&
                          (((uintptr_t) shexp->data & 15u) == 0u) &&
                          (((uintptr_t) dst->data   & 15u) == 0u);
    if (aligned4) {
        const int64_t n_embd4 = n_embd / 4;
        const dim3 blocks(n_tokens, (n_embd4 + threads - 1) / threads, 1);
        gated_add_f32_vec4<<<blocks, threads, 0, stream>>>(
            (const float4 *) base->data, (const float4 *) shexp->data,
            (const float *) gate_raw->data, (float4 *) dst->data, n_embd4);
    } else {
        const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
        gated_add_f32<<<blocks, threads, 0, stream>>>(
            (const float *) base->data, (const float *) shexp->data,
            (const float *) gate_raw->data, (float *) dst->data, n_embd);
    }
    CUDA_CHECK(cudaGetLastError());
}
