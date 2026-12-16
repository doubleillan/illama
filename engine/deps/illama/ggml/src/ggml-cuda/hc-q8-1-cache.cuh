#pragma once

#include "common.cuh"

#include <unordered_map>

// Valid only while enqueuing/capturing one CUDA graph, never a cache of
// activation values between steps. Key by tensor identity, not recycled data.
struct ggml_cuda_hc_q8_1_plan {
    int device;
    std::unordered_map<const ggml_tensor *, char *> rows;
    std::unordered_map<const ggml_tensor *, char *> silu_rows;
    std::unordered_map<const ggml_tensor *, std::pair<const ggml_tensor *, char *>> norm_rows;
    const ggml_tensor * custom_input = nullptr;
};

extern thread_local ggml_cuda_hc_q8_1_plan * ggml_cuda_hc_q8_1_active;

inline const void * ggml_cuda_hc_q8_1_lookup(const ggml_tensor * src, const void * data, int device, int64_t width) {
    const auto * plan = ggml_cuda_hc_q8_1_active;
    if (!plan || !src || plan->device != device || src->data != data || width != src->ne[0]) {
        return nullptr;
    }
    const auto it = plan->rows.find(src);
    return it == plan->rows.end() ? nullptr : it->second;
}
