# Preserved FP8 weights

`convert_hf_to_gguf.py --fp8-native` preserves E4M3FN weight codes and their output-channel scales. This currently supports 2D attention and dense FFN weights, including the mixed NVFP4/FP8 Unsloth Gemma4 12B and 31B checkpoints. It rejects other scale layouts instead of silently dequantizing or requantizing them.

The GGUF uses illama's private `F8_E4M3` type 43. It requires the corresponding illama engine. Each code remains one byte. Original BF16 channel scales are represented exactly as F32 scale vectors, applied after the matrix product. Existing NVFP4 tensors are unchanged. `--fp8-as-q8` and `--fp8-native` are mutually exclusive.

CUDA keeps the weights in FP8 in VRAM. Decode reads the codes directly and accumulates in F32. Prefill expands at most 8 MiB of codes at a time into a transient F32 tile and calls cuBLAS. It does not retain a full BF16/F32 copy of the matrix. This is preserved FP8 storage with mixed computation, not a native FP8 Tensor Core GEMM implementation. CPU fallback also decodes the original codes and accumulates in F32.

The initial validation includes all FP8 code bytes, all channel scales, and all unchanged tensor payloads. Synthetic CPU and CUDA matrix checks exercise batch sizes 1, 7, 512 and a partial final tile. Short actual generation and placement checks are separate from quality or speed benchmarks. A large context allocation still consumes KV and compute memory; preserved FP8 does not guarantee that every model and context fits entirely on one GPU.


## 2026-10-27: native FP8 Tensor Core CUDA update

The installed CUDA F8_E4M3 matmul now consumes original E4M3 weight bytes directly through cuBLASLt FP8 Tensor Core GEMM. Activations are represented by per-token E4M3 high and two E4M3 residual columns in the same GEMM, with F32 accumulation/output. Original checkpoint channel scales remain in the graph. There is no CUDA F32 GEMM fallback for this type. CPU execution remains the existing F32 dot-product implementation. Aligned K/M dimensions (multiples of 16) are required. NVFP4 and other tensor-type kernels are unchanged.

Evidence and bounded output-quality comparison: C:\Users\yy200\Documents\Codex\2026-10-05\https-github-com-kstevica-strata-utm\work\native-fp8-tensorcore-v2\REPORT.md. Prior engines/results are preserved separately. The old description above documents the prior implementation.
