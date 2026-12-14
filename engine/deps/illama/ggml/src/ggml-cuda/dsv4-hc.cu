#include "common.cuh"
#include "dsv4-hc.cuh"
#include "quantize.cuh"
#include "unary.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

// Same 32-lane reduction, scaling and packing as quantize_q8_1.
static __device__ __forceinline__ void ggml_cuda_store_hc_q8_1(block_q8_1 * blocks, int i, float value) {
    const float amax = warp_reduce_max<QK8_1>(fabsf(value));
    const float sum = warp_reduce_sum<QK8_1>(value);
    const float d = amax / 127.0f;
    const int lane = i % QK8_1;
    block_q8_1 & block = blocks[i / QK8_1];
    block.qs[lane] = amax == 0.0f ? 0 : roundf(value / d);
    if (lane == 0) {
        block.ds = make_half2(d, sum);
    }
}

template <bool gated, bool emit_q8_1 = false>
static __global__ void dsv4_hc_pre_f32(
        const float * x,
        const float * weights,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        block_q8_1 * row_q8) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-weights[i0*sw0 + ih*sw1 + it*sw2]));
        } else {
            wv = weights[ih*sw0 + it*sw1];
        }
        sum += xv * wv;
    }

    const float value = scale * sum;
    dst[i0*sd0 + it*sd1] = value;
    if constexpr (emit_q8_1) {
        // Same lane order and operations as quantize_q8_1. The caller
        // guarantees one row, no padding, and whole 32-lane blocks.
        ggml_cuda_store_hc_q8_1(row_q8, (int) ir, value);
    }
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated>
static __global__ void dsv4_hc_post_f32(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = post[idst*sp0 + it*sp1];
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = x[i0*sx0 + it*sx1] * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += residual[i0*sr0 + isrc*sr1 + it*sr2] * comb[idst*sc0 + isrc*sc1 + it*sc2];
        }
    } else {
        sum += residual[i0*sr0 + idst*sr1 + it*sr2];
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

static void ggml_cuda_launch_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, block_q8_1 * q8) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = q8 ? dsv4_hc_pre_f32<true, true> :
        (gated ? dsv4_hc_pre_f32<true> : dsv4_hc_pre_f32<false>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
            nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float),
            scale, q8);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_launch_dsv4_hc_pre(ctx, dst, nullptr);
}

bool ggml_cuda_op_dsv4_hc_pre_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q8) {
    const auto * x = dst->src[0];
    if (!q8 || dst->op != GGML_OP_DSV4_HC_PRE || ggml_get_op_params_i32(dst, 1) != 1 ||
        dst->ne[0] != 2048 || ggml_nrows(dst) != 1 || !ggml_is_contiguous(dst) ||
        !x || x->ne[0] != 2048 || x->ne[1] != DSV4_HC || x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }
    static_assert(2048 % MATRIX_ROW_PADDING == 0 && 2048 % 256 == 0, "HC quant needs complete warps");
    ggml_cuda_launch_dsv4_hc_pre(ctx, dst, (block_q8_1 *) q8);
    return true;
}

static __global__ void dsv4_hc_silu_q8_1(const float * src, float * dst, block_q8_1 * q8) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    const int i = threadIdx.x;
    const float value = ggml_cuda_op_silu_single(src[i]);
    dst[i] = value;
    ggml_cuda_store_hc_q8_1(q8, i, value);
    if constexpr (MATRIX_ROW_PADDING > 256) {
        // The 256 real values end on a block boundary. Legacy quantization
        // pads the remainder through its zero-input branch.
        ggml_cuda_store_hc_q8_1(q8, i + 256, 0.0f);
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static __global__ void ggml_cuda_compare_hc_q8_bytes(const char * a, const char * b,
                                                       const char * qa, const char * qb,
                                                       size_t n_f32, size_t n_q8) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if ((i < n_f32 && a[i] != b[i]) || (i < n_q8 && qa[i] != qb[i])) {
        asm volatile("trap;");
    }
}
#endif

bool ggml_cuda_op_dsv4_hc_silu_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q8, bool verify) {
    const auto * x = dst->src[0];
    if (!q8 || dst->op != GGML_OP_UNARY || ggml_get_unary_op(dst) != GGML_UNARY_OP_SILU ||
        !x || x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        dst->ne[0] != 256 || ggml_nrows(dst) != 1 ||
        !ggml_are_same_shape(x, dst) || !ggml_is_contiguous(x) || !ggml_is_contiguous(dst)) {
        return false;
    }
    static_assert(MATRIX_ROW_PADDING == 256 || MATRIX_ROW_PADDING == 512, "HC SiLU expects half or whole rows");
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_cuda_pool_alloc<char> fp_ref;
    ggml_cuda_pool_alloc<char> q8_ref;
    constexpr int64_t width = 256;
    constexpr int64_t padded = GGML_PAD(width, MATRIX_ROW_PADDING);
    constexpr size_t q8_bytes = padded / QK8_1 * sizeof(block_q8_1);
    if (verify) {
        ggml_tensor ref = *dst;
        ref.data = fp_ref.alloc(ctx.pool(), ggml_nbytes(dst));
        q8_ref.alloc(ctx.pool(), q8_bytes);
        // The allocator may reuse the source as the destination. Compute
        // the reference before the fused producer overwrites an aliased row.
        ggml_cuda_op_silu(ctx, &ref);
        quantize_row_q8_1_cuda((const float *) ref.data, nullptr, q8_ref.get(), GGML_TYPE_Q8_0,
            width, width, width, width, padded, 1, 1, 1, ctx.stream());
    }
#else
    GGML_UNUSED(verify);
#endif
    const auto launch = ggml_cuda_kernel_launch_params(1, 256, 0, ctx.stream());
    ggml_cuda_kernel_launch(dsv4_hc_silu_q8_1, launch, (const float *) x->data,
                            (float *) dst->data, (block_q8_1 *) q8);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (verify) {
        const auto compare = ggml_cuda_kernel_launch_params(4, 256, 0, ctx.stream());
        ggml_cuda_kernel_launch(ggml_cuda_compare_hc_q8_bytes, compare,
            (const char *) dst->data, fp_ref.get(), (const char *) q8, q8_ref.get(), ggml_nbytes(dst), q8_bytes);
    }
#endif
    return true;
}

void ggml_cuda_verify_hc_pre_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const void * q8) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int64_t width = dst->ne[0];
    const int64_t padded = GGML_PAD(width, MATRIX_ROW_PADDING);
    const size_t q8_bytes = padded / QK8_1 * sizeof(block_q8_1);
    ggml_cuda_pool_alloc<char> fp_ref(ctx.pool(), ggml_nbytes(dst));
    ggml_cuda_pool_alloc<char> q8_ref(ctx.pool(), q8_bytes);
    ggml_tensor ref = *dst;
    ref.data = fp_ref.get();
    ggml_cuda_launch_dsv4_hc_pre(ctx, &ref, nullptr);
    quantize_row_q8_1_cuda((const float *) ref.data, nullptr, q8_ref.get(), GGML_TYPE_Q8_0,
                          width, width, width, width, padded, 1, 1, 1, ctx.stream());
    const dim3 threads(256);
    const dim3 grid((unsigned) ((ggml_nbytes(dst) + 255) / 256));
    const ggml_cuda_kernel_launch_params launch = ggml_cuda_kernel_launch_params(grid, threads, 0, ctx.stream());
    ggml_cuda_kernel_launch(ggml_cuda_compare_hc_q8_bytes, launch, (const char *) dst->data, fp_ref.get(),
                            (const char *) q8, q8_ref.get(), ggml_nbytes(dst), q8_bytes);
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_UNUSED(q8);
#endif
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the SCALE -> SIGMOID -> SCALE chain
    const bool          gated = gate_scale_in != nullptr;
    const ggml_tensor * post  = gated ? gate_scale_in->src[0] : dst->src[2];

    const float gate_in  = gated ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(comb == nullptr || comb->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post_f32<true,  true> : dsv4_hc_post_f32<true,  false>)
                       : (gated ? dsv4_hc_post_f32<false, true> : dsv4_hc_post_f32<false, false>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            gate_in, gate_out);
}


// ---- Strata-DS4: GGML_OP_DSV41_FAKE_QUANT - DeepSeek-V4.1's activation quantize-dequantize in one kernel.
// tools/v41/engine/ds41_ops.hpp builds it from ~45 stock ops per call (abs, pool max, clamp, div, scale, step, ...);
// this repeats that composite step for step under the same -use_fast_math flags, so the values are bit-identical:
// a stock binary op is one plain op (__fadd_rn / __fsub_rn / __fmul_rn: .rn.ftz, never contracted, = binbcast's
// a op b), division is '/' (div.approx.ftz, = binbcast's op_div), ggml_scale is scale_f32's `scale * x + bias` = one
// FMA (__fmaf_rn), abs = fabsf, step = x > 0, clamp = fminf(fmaxf), the pool's max = fmaxf over the block.

static __device__ __forceinline__ float dsv41_fq_scale(float x, float s, float b) { return __fmaf_rn(s, x, b); }
static __device__ __forceinline__ float dsv41_fq_step(float x) { return x > 0.0f ? 1.0f : 0.0f; }
static __device__ __forceinline__ float dsv41_fq_clamp(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }

static __device__ __forceinline__ float dsv41_fq_pow2_ceil(float a) {
    const float g  = dsv41_fq_scale(a, 8388609.0f, 0.0f);                 // a * (2^23 + 1)
    const float hi = __fadd_rn(g, __fsub_rn(a, g));                        // a rounded to 1 significant bit
    return __fmul_rn(hi, dsv41_fq_scale(dsv41_fq_step(__fsub_rn(a, hi)), 1.0f, 1.0f));
}

static __device__ __forceinline__ float dsv41_fq_pow2_floor(float a) {
    const float f = dsv41_fq_pow2_ceil(a);
    return __fmul_rn(f, dsv41_fq_scale(dsv41_fq_step(__fsub_rn(f, a)), -0.5f, 1.0f));
}

static __device__ __forceinline__ float dsv41_fq_round_fmt(float v, int mbits, float min_normal) {
    const float p = dsv41_fq_clamp(dsv41_fq_pow2_floor(fabsf(v)), min_normal, INFINITY);
    const float k = (float) (1 << mbits);
    const float C = 12582912.0f;                                           // 1.5 * 2^23: round half to even
    const float y = dsv41_fq_scale(v / p, k, 0.0f);
    const float r = dsv41_fq_scale(dsv41_fq_scale(y, 1.0f, C), 1.0f, -C);
    return __fmul_rn(dsv41_fq_scale(r, 1.0f / k, 0.0f), p);
}

// one thread per element; a block of BS elements = BS consecutive lanes (n % BS == 0, so a lane group is wholly in or
// wholly out of range and every lane takes part in the shuffles)
template <int BS>
static __global__ void dsv41_fake_quant_f32(const float * __restrict__ x, float * __restrict__ y, const int64_t n,
                                            const int mode, const float maxv, const float floor_) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const float xi = i < n ? x[i] : 0.0f;
    float a = i < n ? fabsf(xi) : -FLT_MAX;
#pragma unroll
    for (int o = BS / 2; o > 0; o >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o, BS));
    }
    if (i >= n) {
        return;
    }
    const float t = dsv41_fq_clamp(a, floor_, INFINITY) / maxv;
    const float s = mode == 1 ? dsv41_fq_round_fmt(t, 3, 0x1p-6f) : dsv41_fq_pow2_ceil(t);
    const float v = dsv41_fq_clamp(xi / s, -maxv, maxv);
    const float q = mode == 0 ? dsv41_fq_round_fmt(v, 3, 0x1p-6f) : dsv41_fq_round_fmt(v, 1, 1.0f);
    y[i] = __fmul_rn(q, s);
}

void ggml_cuda_op_dsv41_fake_quant(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(src0));
    const int mode = ggml_get_op_params_i32(dst, 0);
    const int64_t n = ggml_nelements(src0);
    const float maxv = mode == 0 ? 448.0f : 6.0f;
    const float floor_ = mode == 0 ? 1e-4f : mode == 1 ? 6.0f / 512.0f : 6.0f * 0x1p-126f;
    const int64_t blocks = (n + 255) / 256;
    cudaStream_t stream = ctx.stream();
    if (mode == 1) {
        GGML_ASSERT(n % 16 == 0);
        dsv41_fake_quant_f32<16><<<blocks, 256, 0, stream>>>((const float *) src0->data, (float *) dst->data, n, mode, maxv, floor_);
    } else {
        GGML_ASSERT(n % 32 == 0);
        dsv41_fake_quant_f32<32><<<blocks, 256, 0, stream>>>((const float *) src0->data, (float *) dst->data, n, mode, maxv, floor_);
    }
    CUDA_CHECK(cudaGetLastError());
}


// ---- Strata-DS4: GGML_OP_DSV41_HC_MIXES - the two HC mixes of one model.py Block.hc_mixes in one kernel.
// tools/v41/engine/ds41_dense.cpp hc_mixes builds them from mul + add + sigmoid + ggml_scale(_bias); this repeats that
// composite step for step under the same -use_fast_math flags, so the values are bit-identical:
// a stock binary op is one plain op (__fmul_rn / __fadd_rn: .rn.ftz, never contracted, = binbcast's a op b), ggml_scale
// is scale_f32's `scale * x + bias` = one FMA (__fmaf_rn), sigmoid is unary_op_kernel's op_sigmoid.
static __device__ __forceinline__ float dsv41_hc_mix_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// one thread per output element: dst [hc, 2*nt] = [ pre | post ]
static __global__ void dsv41_hc_mixes_f32(
        const float * __restrict__ mixes,
        const int64_t nrow,                                // mixes->ne[0] = 2*hc (+ hc*hc comb rows the op does not read)
        const float * __restrict__ scale,
        const float * __restrict__ base,
        float * __restrict__ dst,
        const int64_t hc,
        const int64_t nt,
        const float eps) {
    const int64_t n = 2*hc*nt;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int64_t h    = i % hc;
    const int64_t col  = i / hc;                       // 0..nt-1 = the pre mix, nt..2*nt-1 = the post mix
    const int64_t post = col >= nt;
    const int64_t t    = post ? col - nt : col;
    const int64_t r    = post ? hc + h : h;
    const float   v    = __fadd_rn(__fmul_rn(mixes[r + nrow*t], scale[post]), base[r]);
    const float   s    = dsv41_hc_mix_sigmoid(v);
    dst[i] = post ? __fmaf_rn(2.0f, s, 0.0f) : __fmaf_rn(1.0f, s, eps);
}

void ggml_cuda_op_dsv41_hc_mixes(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];
    GGML_ASSERT(mixes->type == GGML_TYPE_F32 && ggml_is_contiguous(mixes));
    GGML_ASSERT(scale->type == GGML_TYPE_F32 && ggml_nelements(scale) == 2);
    GGML_ASSERT(base->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->ne[1] % 2 == 0 && mixes->ne[0] >= dst->ne[0] * 2);
    const int64_t hc = base->ne[0] / 2;
    const int64_t nt = dst->ne[1] / 2;
    const float   eps = ggml_get_op_params_f32(dst, 0);
    const int64_t n = 2*hc*nt;
    const int64_t blocks = (n + 255) / 256;
    cudaStream_t stream = ctx.stream();
    dsv41_hc_mixes_f32<<<blocks, 256, 0, stream>>>((const float *) mixes->data, mixes->ne[0], (const float *) scale->data,
                                                   (const float *) base->data, (float *) dst->data, hc, nt, eps);
    CUDA_CHECK(cudaGetLastError());
}


// ---- QSA sparse attention mask builder (fuses ~25 ops/layer into 1 CUDA kernel, CUDA Graph compatible)
static constexpr uintptr_t QSA_BUILD_MASK_MAGIC = (uintptr_t) 0x5153414D534B3031ULL;

template <typename T>
static __device__ __forceinline__ T qsa_neginf_val();

template <>
__device__ __forceinline__ float qsa_neginf_val<float>() {
    return -INFINITY;
}

template <>
__device__ __forceinline__ half qsa_neginf_val<half>() {
    return __float2half(-INFINITY);
}

template <typename T>
static __device__ __forceinline__ uint4 qsa_neginf_vec4();

template <>
__device__ __forceinline__ uint4 qsa_neginf_vec4<float>() {
    return make_uint4(0xFF800000u, 0xFF800000u, 0xFF800000u, 0xFF800000u);
}

template <>
__device__ __forceinline__ uint4 qsa_neginf_vec4<half>() {
    return make_uint4(0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u);
}

template <typename T>
static __global__ void qsa_fill_neginf_vec_kernel(T * __restrict__ dst, int64_t total_elems) {
    constexpr int64_t VEC_N = sizeof(uint4) / sizeof(T);
    const int64_t n_vec = total_elems / VEC_N;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    const uint4 fill_v = qsa_neginf_vec4<T>();
    uint4 * __restrict__ dst_v = (uint4 *) dst;

    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n_vec; i += stride) {
        dst_v[i] = fill_v;
    }

    const int64_t tail_start = n_vec * VEC_N;
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (tail_start + tid < total_elems) {
        dst[tail_start + tid] = qsa_neginf_val<T>();
    }
}

template <typename T, bool do_fill>
static __global__ void qsa_build_mask_kernel(
        const float * __restrict__ score,
        const int32_t * __restrict__ top_k,
        const int32_t * __restrict__ pool_idxs,
        const int32_t * __restrict__ tail_idxs,
        const T * __restrict__ kq_mask,
        T * __restrict__ dst,
        int64_t n_kv,
        int64_t n_pool,
        int64_t n_top_pool,
        int64_t kpool,
        int64_t n_tail,
        int64_t n_tokens) {
    const int64_t t = (int64_t) blockIdx.x;
    if (t >= n_tokens) {
        return;
    }

    T * dst_row = dst + t * n_kv;
    const T * kq_row = kq_mask + t * n_kv;

    if constexpr (do_fill) {
        const T neginf = qsa_neginf_val<T>();
        for (int64_t c = threadIdx.x; c < n_kv; c += blockDim.x) {
            dst_row[c] = neginf;
        }
        __syncthreads();
    }

    const float * score_row = score + t * n_pool;
    const int32_t * topk_row = top_k + t * n_top_pool;
    const int64_t n_pool_cells = n_top_pool * kpool;

    for (int64_t idx = threadIdx.x; idx < n_pool_cells; idx += blockDim.x) {
        const int64_t p_slot = idx / kpool;
        const int64_t j      = idx - p_slot * kpool;
        const int32_t pool_id = topk_row[p_slot];
        if (pool_id >= 0 && pool_id < n_pool && score_row[pool_id] >= 0.0f) {
            const int32_t cell = pool_idxs[(int64_t) pool_id * kpool + j];
            if (cell >= 0 && cell < n_kv) {
                dst_row[cell] = kq_row[cell];
            }
        }
    }

    const int32_t * tail_row = tail_idxs + t * n_tail;
    for (int64_t j = threadIdx.x; j < n_tail; j += blockDim.x) {
        const int32_t cell = tail_row[j];
        if (cell >= 0 && cell < n_kv) {
            dst_row[cell] = kq_row[cell];
        }
    }
}

bool ggml_cuda_qsa_build_mask_supports(const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_CUSTOM) {
        return false;
    }
    struct ggml_custom_op_params params;
    memcpy(&params, op->op_params, sizeof(params));
    if ((uintptr_t) params.userdata != QSA_BUILD_MASK_MAGIC) {
        return false;
    }
    if (!op->src[0] || !op->src[1] || !op->src[2] || !op->src[3] || !op->src[4]) {
        return false;
    }
    if (op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_F32) {
        return false;
    }
    if (op->src[4]->type != op->type) {
        return false;
    }
    return ggml_is_contiguous(op->src[0]) &&
           ggml_is_contiguous(op->src[1]) &&
           ggml_is_contiguous(op->src[2]) &&
           ggml_is_contiguous(op->src[3]) &&
           ggml_is_contiguous(op->src[4]) &&
           ggml_is_contiguous(op);
}

bool ggml_cuda_qsa_build_mask_compute(ggml_tensor * dst, cudaStream_t stream) {
    if (!ggml_cuda_qsa_build_mask_supports(dst)) {
        return false;
    }
    const ggml_tensor * score     = dst->src[0];
    const ggml_tensor * top_k     = dst->src[1];
    const ggml_tensor * pool_idxs = dst->src[2];
    const ggml_tensor * tail_idxs = dst->src[3];
    const ggml_tensor * kq_mask   = dst->src[4];

    const int64_t n_kv       = dst->ne[0];
    const int64_t n_tokens   = dst->ne[1] * dst->ne[2] * dst->ne[3];
    const int64_t n_pool     = score->ne[0];
    const int64_t n_top_pool = top_k->ne[0];
    const int64_t kpool      = pool_idxs->ne[0];
    const int64_t n_tail     = tail_idxs->ne[0];

    if (n_tokens <= 0 || n_kv <= 0) {
        return true;
    }

    const dim3 grid_dims((unsigned int) n_tokens, 1, 1);
    const dim3 block_dims(256, 1, 1);
    const int64_t total_elems = n_kv * n_tokens;
    const bool use_vec_fill = (n_kv > 4096) && (((uintptr_t) dst->data & 15u) == 0);

    if (dst->type == GGML_TYPE_F16) {
        if (use_vec_fill) {
            const int64_t n_vec = (total_elems + 7) / 8;
            const int64_t fill_blocks = std::min<int64_t>((n_vec + 255) / 256, 512);
            qsa_fill_neginf_vec_kernel<half><<<(unsigned int) fill_blocks, 256, 0, stream>>>(
                (half *) dst->data, total_elems);
            qsa_build_mask_kernel<half, false><<<grid_dims, block_dims, 0, stream>>>(
                (const float *) score->data,
                (const int32_t *) top_k->data,
                (const int32_t *) pool_idxs->data,
                (const int32_t *) tail_idxs->data,
                (const half *) kq_mask->data,
                (half *) dst->data,
                n_kv, n_pool, n_top_pool, kpool, n_tail, n_tokens);
        } else {
            qsa_build_mask_kernel<half, true><<<grid_dims, block_dims, 0, stream>>>(
                (const float *) score->data,
                (const int32_t *) top_k->data,
                (const int32_t *) pool_idxs->data,
                (const int32_t *) tail_idxs->data,
                (const half *) kq_mask->data,
                (half *) dst->data,
                n_kv, n_pool, n_top_pool, kpool, n_tail, n_tokens);
        }
    } else {
        if (use_vec_fill) {
            const int64_t n_vec = (total_elems + 3) / 4;
            const int64_t fill_blocks = std::min<int64_t>((n_vec + 255) / 256, 512);
            qsa_fill_neginf_vec_kernel<float><<<(unsigned int) fill_blocks, 256, 0, stream>>>(
                (float *) dst->data, total_elems);
            qsa_build_mask_kernel<float, false><<<grid_dims, block_dims, 0, stream>>>(
                (const float *) score->data,
                (const int32_t *) top_k->data,
                (const int32_t *) pool_idxs->data,
                (const int32_t *) tail_idxs->data,
                (const float *) kq_mask->data,
                (float *) dst->data,
                n_kv, n_pool, n_top_pool, kpool, n_tail, n_tokens);
        } else {
            qsa_build_mask_kernel<float, true><<<grid_dims, block_dims, 0, stream>>>(
                (const float *) score->data,
                (const int32_t *) top_k->data,
                (const int32_t *) pool_idxs->data,
                (const int32_t *) tail_idxs->data,
                (const float *) kq_mask->data,
                (float *) dst->data,
                n_kv, n_pool, n_top_pool, kpool, n_tail, n_tokens);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}


// ---- GDN rms_norm_gated_sigmoid: fuses RMS_NORM + MUL(w) + SIGMOID(gate) + MUL into 1 CUDA kernel (CUDA Graph compatible)
static constexpr uintptr_t RMS_NORM_GATED_MAGIC = (uintptr_t) 0x524D534741544531ULL;

static __global__ void rms_norm_gated_sigmoid_f32_kernel(
        const float * __restrict__ x,
        const float * __restrict__ w,
        const float * __restrict__ gate,
        float * __restrict__ dst,
        int64_t ne0,
        int64_t ne1,
        int64_t ne2,
        int64_t w_ne1,
        int64_t g_s1,
        int64_t g_s2,
        int64_t g_s3,
        int64_t n_rows,
        float   eps) {
    const int64_t row = (int64_t) blockIdx.x;
    if (row >= n_rows) {
        return;
    }

    const int lane = threadIdx.x;
    const float * x_row = x + row * ne0;
    const int64_t i1 = row % ne1;
    const int64_t t23 = row / ne1;
    const int64_t i2 = t23 % ne2;
    const int64_t i3 = t23 / ne2;
    const float * g_row = gate + i1 * g_s1 + i2 * g_s2 + i3 * g_s3;
    float * d_row = dst + row * ne0;

    float sum_sq = 0.0f;
    for (int64_t i = lane; i < ne0; i += 32) {
        const float v = x_row[i];
        sum_sq += v * v;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, offset);
    }

    const float scale = rsqrtf(sum_sq / (float) ne0 + eps);
    const int64_t w_row_idx = (w_ne1 > 1) ? i1 : 0;
    const float * w_row = w + w_row_idx * ne0;

    for (int64_t i = lane; i < ne0; i += 32) {
        const float normed = x_row[i] * scale * w_row[i];
        const float sig    = 1.0f / (1.0f + expf(-g_row[i]));
        d_row[i] = normed * sig;
    }
}

bool ggml_cuda_rms_norm_gated_supports(const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_CUSTOM) {
        return false;
    }
    struct ggml_custom_op_params params;
    memcpy(&params, op->op_params, sizeof(params));
    if ((uintptr_t) params.userdata != RMS_NORM_GATED_MAGIC) {
        return false;
    }
    if (!op->src[0] || !op->src[1] || !op->src[2]) {
        return false;
    }
    if (op->type != GGML_TYPE_F32 ||
        op->src[0]->type != GGML_TYPE_F32 ||
        op->src[1]->type != GGML_TYPE_F32 ||
        op->src[2]->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(op->src[0], op->src[2]) || op->src[1]->ne[0] != op->src[0]->ne[0]) {
        return false;
    }
    return ggml_is_contiguous(op->src[0]) &&
           ggml_is_contiguous(op->src[1]) &&
           op->src[2]->nb[0] == sizeof(float) &&
           ggml_is_contiguous(op);
}

bool ggml_cuda_rms_norm_gated_compute(ggml_tensor * dst, cudaStream_t stream) {
    if (!ggml_cuda_rms_norm_gated_supports(dst)) {
        return false;
    }
    const ggml_tensor * x    = dst->src[0];
    const ggml_tensor * w    = dst->src[1];
    const ggml_tensor * gate = dst->src[2];

    const int64_t ne0    = x->ne[0];
    const int64_t ne1    = x->ne[1];
    const int64_t ne2    = x->ne[2];
    const int64_t w_ne1  = w->ne[1];
    const int64_t g_s1   = (int64_t) (gate->nb[1] / sizeof(float));
    const int64_t g_s2   = (int64_t) (gate->nb[2] / sizeof(float));
    const int64_t g_s3   = (int64_t) (gate->nb[3] / sizeof(float));
    const int64_t n_rows = ggml_nrows(x);
    const float   eps    = ggml_get_op_params_f32(dst, 15);

    if (n_rows <= 0 || ne0 <= 0) {
        return true;
    }

    const dim3 grid_dims((unsigned int) n_rows, 1, 1);
    const dim3 block_dims(32, 1, 1);
    rms_norm_gated_sigmoid_f32_kernel<<<grid_dims, block_dims, 0, stream>>>(
        (const float *) x->data,
        (const float *) w->data,
        (const float *) gate->data,
        (float *) dst->data,
        ne0, ne1, ne2, w_ne1, g_s1, g_s2, g_s3, n_rows, eps);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ---- GDN ba split + beta sigmoid / alpha softplus gate (eliminates 4 kernels per GDN layer)
static constexpr uintptr_t GDN_BETA_SIGMOID_MAGIC = (uintptr_t) 0x47444E4245544131ULL;
static constexpr uintptr_t GDN_ALPHA_GATE_MAGIC   = (uintptr_t) 0x47444E414C504831ULL;

static __global__ void gdn_beta_sigmoid_f32_kernel(
        const float * __restrict__ ba,
        float * __restrict__ dst,
        int64_t n_heads,
        int64_t ba_s1,
        int64_t total) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t h = i % n_heads;
    const int64_t t = i / n_heads;
    const float v = ba[t * ba_s1 + h];
    dst[i] = 1.0f / (1.0f + expf(-v));
}

static __global__ void gdn_alpha_gate_f32_kernel(
        const float * __restrict__ ba,
        const float * __restrict__ ssm_dt,
        const float * __restrict__ ssm_a,
        float * __restrict__ dst,
        int64_t n_heads,
        int64_t ba_s1,
        int64_t total) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t h = i % n_heads;
    const int64_t t = i / n_heads;
    const float x = ba[t * ba_s1 + n_heads + h] + ssm_dt[h];
    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
    dst[i] = sp * ssm_a[h];
}

bool ggml_cuda_gdn_ba_supports(const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_CUSTOM || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
        return false;
    }
    struct ggml_custom_op_params params;
    memcpy(&params, op->op_params, sizeof(params));
    const uintptr_t magic = (uintptr_t) params.userdata;
    if (magic == GDN_BETA_SIGMOID_MAGIC) {
        return op->src[0] && op->src[0]->type == GGML_TYPE_F32 && op->src[0]->nb[0] == sizeof(float);
    }
    if (magic == GDN_ALPHA_GATE_MAGIC) {
        return op->src[0] && op->src[1] && op->src[2] &&
               op->src[0]->type == GGML_TYPE_F32 && op->src[0]->nb[0] == sizeof(float) &&
               op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[1]) &&
               op->src[2]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[2]);
    }
    return false;
}

bool ggml_cuda_gdn_ba_compute(ggml_tensor * dst, cudaStream_t stream) {
    if (!ggml_cuda_gdn_ba_supports(dst)) {
        return false;
    }
    struct ggml_custom_op_params params;
    memcpy(&params, dst->op_params, sizeof(params));
    const uintptr_t magic = (uintptr_t) params.userdata;
    const ggml_tensor * ba = dst->src[0];
    const int64_t n_heads = dst->ne[1];
    const int64_t ba_s1   = (int64_t) (ba->nb[1] / sizeof(float));
    const int64_t total   = ggml_nelements(dst);
    if (total <= 0) return true;
    const int block = 128;
    const int grid  = (int) ((total + block - 1) / block);
    if (magic == GDN_BETA_SIGMOID_MAGIC) {
        gdn_beta_sigmoid_f32_kernel<<<grid, block, 0, stream>>>(
            (const float *) ba->data, (float *) dst->data, n_heads, ba_s1, total);
    } else {
        gdn_alpha_gate_f32_kernel<<<grid, block, 0, stream>>>(
            (const float *) ba->data, (const float *) dst->src[1]->data,
            (const float *) dst->src[2]->data, (float *) dst->data, n_heads, ba_s1, total);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
