#pragma once

#include "ggml.h"

// ModelOpt TensorQuantizer.forward: inputs *= pre_quant_scale before quantization.
// This vector is distinct from the scalar NVFP4 input/global weight scales.
inline ggml_tensor * llama_awq_input(ggml_context * ctx, ggml_tensor * input, ggml_tensor * scale) {
    GGML_ASSERT(scale && scale->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_vector(scale) && scale->ne[0] == input->ne[0]);
    return ggml_mul(ctx, input, scale);
}
