#include "common.cuh"

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst);

void ggml_cuda_op_gated_add(ggml_backend_cuda_context & ctx,
                            const ggml_tensor *         base,
                            const ggml_tensor *         shexp,
                            const ggml_tensor *         gate_raw,
                            ggml_tensor *               dst);
