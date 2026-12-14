#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_op_dsv4_hc_pre_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q8);
bool ggml_cuda_op_dsv4_hc_silu_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q8, bool verify);
void ggml_cuda_verify_hc_pre_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const void * q8);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused SCALE -> SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
void ggml_cuda_op_dsv41_fake_quant(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv41_hc_mixes(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_qsa_build_mask_supports(const ggml_tensor * op);
bool ggml_cuda_qsa_build_mask_compute(ggml_tensor * dst, cudaStream_t stream);

bool ggml_cuda_rms_norm_gated_supports(const ggml_tensor * op);
bool ggml_cuda_rms_norm_gated_compute(ggml_tensor * dst, cudaStream_t stream);

bool ggml_cuda_gdn_ba_supports(const ggml_tensor * op);
bool ggml_cuda_gdn_ba_compute(ggml_tensor * dst, cudaStream_t stream);
