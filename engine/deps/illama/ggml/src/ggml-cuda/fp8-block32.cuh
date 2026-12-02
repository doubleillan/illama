#pragma once

static __host__ __device__ size_t illama_fp8_scale_offset(int row, int block, int blocks) {
    return ((size_t) (row / 128) * ((blocks + 3) / 4) + block / 4) * 512
        + (row % 32) * 16 + ((row % 128) / 32) * 4 + block % 4;
}

static __global__ void illama_fp8_pack_scales(const uint8_t * input, uint8_t * output, int rows, int blocks) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (int64_t) rows * blocks) {
        output[illama_fp8_scale_offset(i / blocks, i % blocks, blocks)] = input[i];
    }
}

static __global__ void illama_fp8_quantize_blocks(const float * input, uint8_t * quant,
        uint8_t * scales, int k, int cols, size_t stride) {
    const int block = blockIdx.x, col = blockIdx.y, lane = threadIdx.x;
    const int blocks = k / 32;
    const int i = block * 32 + lane;
    if (col >= cols && col < 3 * cols) return;
    if (col >= 3 * cols) {
        quant[(int64_t) col * k + i] = 0;
        return;
    }
    float residual = ((const float *) ((const char *) input + col * stride))[i];
    for (int part = 0; part < 3; ++part) {
        float amax = fabsf(residual);
        for (int delta = 16; delta; delta >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, delta));
        const int exponent = amax > 0.0f ? max(-127, min(127, (int) ceilf(log2f(amax / 448.0f)))) : 0;
        const float scale = exp2f((float) exponent);
        const int column = col + part * cols;
        __nv_fp8_e4m3 q(residual / scale);
        quant[(int64_t) column * k + i] = q.__x;
        if (lane == 0) scales[illama_fp8_scale_offset(column, block, blocks)] = (uint8_t) (exponent + 127);
        residual -= float(q) * scale;
    }
}

static __global__ void illama_fp8_store_blocks(const float * product, float * output, int rows, int cols, size_t stride) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (int64_t) rows * cols) {
        const int col = i / rows, row = i % rows;
        ((float *) ((char *) output + col * stride))[row] = product[i]
            + product[i + (int64_t) rows * cols] + product[i + (int64_t) rows * 2 * cols];
    }
}

static void illama_fp8_block32_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * w,
        const ggml_tensor * x, const ggml_tensor * scales, ggml_tensor * y) {
    GGML_ASSERT(ggml_is_contiguous(w) && ggml_is_matrix(w) && ggml_is_matrix(x));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float));
    GGML_ASSERT(scales->type == GGML_TYPE_I8 && ggml_is_contiguous(scales));
    GGML_ASSERT(w->ne[0] <= INT_MAX && w->ne[1] <= INT_MAX && x->ne[1] <= (INT_MAX - 15) / 3);
    const int k = w->ne[0], rows = w->ne[1], cols = x->ne[1], blocks = k / 32;
    GGML_ASSERT(k % 32 == 0 && rows % 16 == 0);
    GGML_ASSERT(scales->ne[0] == blocks && scales->ne[1] == rows);
    const int padded_cols = (3 * cols + 15) & ~15;
    const size_t scales_a_bytes = ((size_t) rows + 127) / 128 * ((blocks + 3) / 4) * 512;
    const size_t scales_b_bytes = ((size_t) padded_cols + 127) / 128 * ((blocks + 3) / 4) * 512;
    ggml_cuda_pool_alloc<uint8_t> scales_a(ctx.pool(), scales_a_bytes);
    ggml_cuda_pool_alloc<uint8_t> scales_b(ctx.pool(), scales_b_bytes);
    ggml_cuda_pool_alloc<uint8_t> quant(ctx.pool(), (size_t) k * padded_cols);
    ggml_cuda_pool_alloc<float> product(ctx.pool(), (size_t) rows * padded_cols);
    ggml_cuda_pool_alloc<uint8_t> workspace(ctx.pool(), illama_fp8_lt_plan::workspace_bytes + 255);
    void * aligned_workspace = (void *) (((uintptr_t) workspace.get() + 255) & ~(uintptr_t) 255);
    const auto stream = ctx.stream();
    CUDA_CHECK(cudaMemsetAsync(scales_a.get(), 127, scales_a_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(scales_b.get(), 127, scales_b_bytes, stream));
    illama_fp8_pack_scales<<<((int64_t) rows * blocks + 255) / 256, 256, 0, stream>>>(
        (const uint8_t *) scales->data, scales_a.get(), rows, blocks);
    illama_fp8_quantize_blocks<<<dim3(blocks, padded_cols), 32, 0, stream>>>(
        (const float *) x->data, quant.get(), scales_b.get(), k, cols, x->nb[1]);
    thread_local illama_fp8_lt_cache cache;
    const auto key = std::make_tuple(ctx.device, k, rows, padded_cols, true);
    auto & plan = cache.plans[key];
    const void * pa = scales_a.get(), * pb = scales_b.get();
    if (!plan) plan.reset(new illama_fp8_lt_plan(cache.handle, k, rows, padded_cols, true, pa, pb));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pa, sizeof(pa)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pb, sizeof(pb)));
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(cache.handle, plan->op, &alpha, w->data, plan->a, quant.get(), plan->b,
        &beta, product.get(), plan->d, product.get(), plan->d, &plan->algorithm,
        aligned_workspace, illama_fp8_lt_plan::workspace_bytes, stream));
    illama_fp8_store_blocks<<<((int64_t) rows * cols + 255) / 256, 256, 0, stream>>>(
        product.get(), (float *) y->data, rows, cols, y->nb[1]);
    CUDA_CHECK(cudaGetLastError());
    static std::atomic_flag reported = ATOMIC_FLAG_INIT;
    if (!reported.test_and_set()) GGML_LOG_INFO("illama: native block32 FP8 Tensor Core active; original E4M3 weights and E8M0 scales, FP8 activations, F32 accumulation\n");
}
