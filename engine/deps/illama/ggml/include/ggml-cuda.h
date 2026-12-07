#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#ifdef GGML_USE_HIP
#define GGML_CUDA_NAME "ROCm"
#define GGML_CUBLAS_NAME "hipBLAS"
#elif defined(GGML_USE_MUSA)
#define GGML_CUDA_NAME "MUSA"
#define GGML_CUBLAS_NAME "muBLAS"
#else
#define GGML_CUDA_NAME "CUDA"
#define GGML_CUBLAS_NAME "cuBLAS"
#endif
#define GGML_CUDA_MAX_DEVICES       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_cuda_init(int device);

GGML_BACKEND_API bool ggml_backend_is_cuda(ggml_backend_t backend);

// device buffer
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device);

// non-owning CUDA device buffer wrapping an externally allocated device pointer
GGML_BACKEND_API ggml_backend_buffer_t ggml_backend_cuda_buffer_from_ptr(int device, void * dev_ptr, size_t size);

// conduct allreduce operation between devices
GGML_BACKEND_API bool ggml_backend_cuda_allreduce_tensor(ggml_backend_t * backends, struct ggml_tensor ** tensors, size_t n_backends);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void);

GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);
GGML_BACKEND_API void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size);
GGML_BACKEND_API void ggml_backend_cuda_unregister_host_buffer(void * buffer);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cuda_reg(void);

typedef bool (*ggml_cuda_custom_op_supports_fn)(const struct ggml_tensor * op);
typedef bool (*ggml_cuda_custom_op_graph_ok_fn)(const struct ggml_tensor * op);
typedef bool (*ggml_cuda_custom_op_compute_fn)(struct ggml_tensor * dst, void * cuda_stream);
GGML_BACKEND_API void ggml_cuda_register_custom_op(
    ggml_cuda_custom_op_supports_fn supports_fn,
    ggml_cuda_custom_op_graph_ok_fn graph_ok_fn,
    ggml_cuda_custom_op_compute_fn  compute_fn);

// Indirect pointer-table MoE FFN (fused gate+up+SwiGLU + down) using mmvq.cu's native mul_mat_vec_q_moe.
// Supports all ggml-cuda quantized types and arbitrary VRAM / UVA Pinned-RAM per-expert device pointers.
GGML_BACKEND_API bool ggml_cuda_moe_ffn_ptrs_supported(enum ggml_type gu_type, enum ggml_type d_type);
GGML_BACKEND_API bool ggml_cuda_moe_ffn_ptrs(
    enum ggml_type gu_type, enum ggml_type d_type,
    const uint64_t * exp_ptrs,
    size_t up_off, size_t down_off, size_t tail_off,
    float swiglu_limit,
    int64_t n_embd, int64_t n_ff, int top_k, int nt,
    const float * dev_x, const int32_t * dev_ids,
    void * dev_xq, size_t xq_bytes,
    void * dev_scratch, size_t scratch_bytes,
    float * dev_parts,
    uint32_t * d_freq,
    void * cuda_stream);

// Zero-stall MoE routing frequency telemetry for pure-VRAM ggml-cuda models (CUDA Graph safe).
GGML_BACKEND_API void ggml_cuda_moe_freq_init(int32_t n_layers, int32_t n_experts);
GGML_BACKEND_API bool ggml_cuda_moe_freq_read(int32_t * out_n_layers, int32_t * out_n_experts, uint32_t * out_buf, size_t max_count);

#ifdef  __cplusplus
}
#endif
