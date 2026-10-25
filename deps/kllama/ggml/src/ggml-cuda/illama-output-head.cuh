#pragma once

// Full-vocabulary projection: keep every logit and leave sampling semantics unchanged.
template<class T, int TOKENS>
static __global__ void illama_output_head_kernel(const T * weights, const float * input, float * output,
                                                int width, int rows, int tokens) {
    constexpr int ROWS = 8;
    constexpr int CHUNK = 256;
    __shared__ float activation[TOKENS][CHUNK];
    const int lane = threadIdx.x;
    const int row = blockIdx.x * ROWS + threadIdx.y;
    const int tid = threadIdx.y * 32 + lane;
    float accum[TOKENS] = {};
    for (int base = 0; base < width; base += CHUNK) {
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            activation[t][tid] = t < tokens && base + tid < width ? input[t * width + base + tid] : 0.0f;
        }
        __syncthreads();
        if (row < rows) {
            for (int k = lane; k < CHUNK && base + k < width; k += 32) {
                const float weight = ggml_cuda_cast<float>(weights[(int64_t) row * width + base + k]);
#pragma unroll
                for (int t = 0; t < TOKENS; ++t) {
                    accum[t] = fmaf(weight, activation[t][k], accum[t]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
        for (int offset = 16; offset; offset /= 2) {
            accum[t] += __shfl_down_sync(0xffffffff, accum[t], offset);
        }
        if (lane == 0 && row < rows && t < tokens) output[(int64_t) t * rows + row] = accum[t];
    }
}

template<class T>
static void illama_launch_output_head(ggml_backend_cuda_context & ctx, const ggml_tensor * w,
                                      const ggml_tensor * x, ggml_tensor * dst) {
    const dim3 blocks((w->ne[1] + 7) / 8), threads(32, 8);
    const int tokens = x->ne[1];
    const T * weights = static_cast<const T *>(w->data);
    const float * input = static_cast<const float *>(x->data);
    float * output = static_cast<float *>(dst->data);
    if (tokens == 1) illama_output_head_kernel<T, 1><<<blocks, threads, 0, ctx.stream()>>>(weights, input, output, w->ne[0], w->ne[1], tokens);
    else if (tokens <= 4) illama_output_head_kernel<T, 4><<<blocks, threads, 0, ctx.stream()>>>(weights, input, output, w->ne[0], w->ne[1], tokens);
    else if (tokens <= 8) illama_output_head_kernel<T, 8><<<blocks, threads, 0, ctx.stream()>>>(weights, input, output, w->ne[0], w->ne[1], tokens);
    else illama_output_head_kernel<T, 16><<<blocks, threads, 0, ctx.stream()>>>(weights, input, output, w->ne[0], w->ne[1], tokens);
}

static bool illama_try_output_head(ggml_backend_cuda_context & ctx, ggml_tensor * node) {
    static const bool enabled = [] { const char * v = std::getenv("ILLAMA_OUTPUT_HEAD"); return v && std::strcmp(v, "1") == 0; }();
    if (!enabled || node->op != GGML_OP_MUL_MAT || std::strcmp(node->name, "result_output") != 0) return false;
    const ggml_tensor * w = node->src[0], * x = node->src[1];
    if (!ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(node) ||
        w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
        w->ne[0] < 256 || w->ne[1] < 1024 || x->ne[1] < 1 || x->ne[1] > 16 ||
        x->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32 || ggml_is_transposed(w)) return false;
    // Split weights and foreign-device buffers retain the backend's normal dispatcher.
    if (!ggml_backend_buffer_is_cuda(w->buffer) || !ggml_backend_buffer_is_cuda(x->buffer)) return false;
    switch (w->type) {
        case GGML_TYPE_F32: illama_launch_output_head<float>(ctx, w, x, node); break;
        case GGML_TYPE_F16: illama_launch_output_head<half>(ctx, w, x, node); break;
        case GGML_TYPE_BF16: illama_launch_output_head<nv_bfloat16>(ctx, w, x, node); break;
        default: return false;
    }
    CUDA_CHECK(cudaGetLastError());
    static std::atomic_flag reported = ATOMIC_FLAG_INIT;
    if (!reported.test_and_set()) GGML_LOG_INFO("illama: full-vocabulary output-head kernel active\n");
    return true;
}
