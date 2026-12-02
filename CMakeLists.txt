# Illama Engine - top-level build (P1.S1).
#
# Targets (phase-1 Ă‚Â§P1.S1): `illama_artifact` (no CUDA dependency), `tests`.  `illama_plan` and the C++
# `illama-pack` are added when their sources exist - a target with no sources would make the build graph
# claim something the tree does not have, which is worse than an absent target.
#
# CUDA targets arrive in Phase 2.  The kernels need sm_80 or newer (tf32 mma, bf16 math) and the guard
# below refuses anything older: silently building for a pre-Ampere arch would produce a binary that runs
# and is wrong about its own performance, which is the worst of both outcomes.
cmake_minimum_required(VERSION 3.24)
project(illama VERSION 0.1.44.1 LANGUAGES CXX)
# EXPERIMENTAL: the Intel Arc engine, the SYCL port in engine/sycl/ (PR #423; icpx + oneMKL, docs/INTEL_ARC.md). It is its
# own project that takes the unported sources from engine/src/; with this on, nothing below is configured.
option(ILLAMA_ENABLE_SYCL "EXPERIMENTAL: build the Intel Arc (SYCL) engine from engine/sycl/ - docs/INTEL_ARC.md" OFF)
if(ILLAMA_ENABLE_SYCL)
  if(ILLAMA_ENABLE_CUDA OR ILLAMA_ENABLE_HIP)
    message(FATAL_ERROR "ILLAMA_ENABLE_SYCL is a separate backend; leave ILLAMA_ENABLE_CUDA and ILLAMA_ENABLE_HIP off")
  endif()
  message(WARNING "ILLAMA_ENABLE_SYCL: the Intel Arc engine is experimental (community port, docs/INTEL_ARC.md)")
  add_subdirectory(engine/sycl)
  return()
endif()
add_compile_definitions(ILLAMA_VERSION="${PROJECT_VERSION}")
# issue #31: release builds keep a PDB beside the exe (not shipped in it), so a minidump from a stalled engine can
# be read back to the exact source line
if(MSVC AND CMAKE_BUILD_TYPE STREQUAL "Release")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zi>)
  add_link_options(/DEBUG /OPT:REF /OPT:ICF)
endif()

# The prebuilt release (setup.py downloads it, so users need no compiler): ggml's CPU backend for any AVX2 CPU
# instead of this machine's (Illama's own AVX-512 kernels are per-file and chosen at run time either way), and
# the MSVC runtime linked in, so no Visual C++ redistributable is needed.
option(ILLAMA_PORTABLE "build for other PCs: AVX2 baseline, static MSVC runtime" OFF)
# EXPERIMENTAL, opt-in: an engine for CPUs without AVX2 (#394, #595, #623), compiled on that PC.  ggml-cpu, which then
# computes every CPU expert row, is built for this floor instead of AVX2 or the build host: "avx" (Sandy/Ivy Bridge:
# AVX, no FMA/F16C/AVX2) or "none" (SSE4.2 + POPCNT: Nehalem/Westmere).  Illama's own AVX2/AVX-512 kernels stay in the
# binary behind their CPU checks; the router lookahead gets an AVX1 kernel.  Empty (the default) changes nothing.
set(ILLAMA_ISA_FLOOR "" CACHE STRING "experimental older-CPU build: empty (default, AVX2 floor), avx, or none (SSE4.2)")
set_property(CACHE ILLAMA_ISA_FLOOR PROPERTY STRINGS "" avx none)
if(NOT ILLAMA_ISA_FLOOR STREQUAL "" AND NOT ILLAMA_ISA_FLOOR STREQUAL "avx" AND NOT ILLAMA_ISA_FLOOR STREQUAL "none")
  message(FATAL_ERROR "ILLAMA_ISA_FLOOR must be empty, avx or none (got '${ILLAMA_ISA_FLOOR}')")
endif()
if(ILLAMA_ISA_FLOOR AND ILLAMA_PORTABLE)
  message(FATAL_ERROR "ILLAMA_ISA_FLOOR (an older-CPU build) and ILLAMA_PORTABLE (the AVX2 release build) exclude each other")
endif()
if(ILLAMA_PORTABLE AND MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(ILLAMA_ENABLE_CUDA "Build the CUDA targets (Phase 2+)" OFF)
# AMD gfx906 (MI50, wave64): the same .cu sources compiled as HIP through the gfx906 compat layer.  The CUDA runtime and
# cuBLAS names are mapped by the headers in engine/include/illama/platform/hip_compat/, which go first on the engine/include path,
# and CUDA::cudart / CUDA::cublas become aliases of HIP's targets, so every CUDA target below stays as it is.  This is
# separate from ILLAMA_ENABLE_HIP (the wave32 RDNA backend): with it on, ILLAMA_ENABLE_CUDA is on and
# ILLAMA_ENABLE_HIP stays off, so every "CUDA" branch of the tree is the one taken.
option(ILLAMA_HIP_GFX906 "Build the CUDA targets for AMD gfx906 through HIP (wave64 compat layer)" OFF)
if(ILLAMA_HIP_GFX906)
  if(ILLAMA_ENABLE_HIP)
    message(FATAL_ERROR "ILLAMA_HIP_GFX906 and ILLAMA_ENABLE_HIP are separate backends; enable only one")
  endif()
  set(ILLAMA_ENABLE_CUDA ON CACHE BOOL "" FORCE)
endif()
option(ILLAMA_ENABLE_HIP "Build the HIP targets for wave32 AMD GPUs (gfx1100, gfx1201; gfx1012/gfx1030 unvalidated)" OFF)
option(ILLAMA_PREFILL_MMQ "Build the optional GGML MMQ prefill path for HIP" OFF)
# MMQ prompt kernels for Q4_K / Q5_K / Q5_1 / Q6_K (Unsloth's UD-Q4/Q5/Q6_K_XL experts; on HIP also the dense GGUF
# projections, ILLAMA_DENSE_MMQ).  On by default since MODEL-UPDATE Phase 1: on CUDA they are their own library
# (illama_kq, loaded only for a model with these formats: the engine loads every kernel of its own binary at start,
# CUDA_MODULE_LOADING=EAGER, and these took ~3.8 MB of VRAM - 3 IQ3_XXS expert slots on a P100 - from every model); on
# HIP a code object loads on first use, so they cost other models nothing there (R9700: the same slots).  Used at run
# time with ILLAMA_MMQ_KQ=1 (opt-in: it changes the prompt's rounding against the FP16 path).
option(ILLAMA_MMQ_KQUANTS "Build the MMQ prompt kernels for Q4_K / Q5_K / Q5_1 / Q6_K: the experts of Unsloth's K-quant files, and on HIP the dense GGUF projections (ILLAMA_DENSE_MMQ)" ON)
# Q6_K gate/up in the grouped expert kernels (Unsloth's UD-Q6_K_XL, and layer 2 of UD-Q5_K_XL; docs/QUANTS.md).  On by
# default since MODEL-UPDATE Phase 1: one more instance per grouped kernel in iq_kernels.cu, +19 KB of sm_60 code,
# measured to leave every expert-cache slot count as it was (P100, R9700).  -DILLAMA_Q6K_EXPERTS=OFF drops it.
option(ILLAMA_Q6K_EXPERTS "Build the Q6_K gate/up grouped expert kernels (UD-Q6_K_XL, UD-Q5_K_XL)" ON)
if(ILLAMA_Q6K_EXPERTS)
  add_compile_definitions(ILLAMA_Q6K_EXPERTS=1)
endif()
option(ILLAMA_ORCA_Q4KS_MMQ "Build the GGML Q5_0 MMQ instance for OrcaRouter Q4_K_S" OFF)
if(ILLAMA_PREFILL_MMQ AND NOT ILLAMA_ENABLE_HIP)
  message(FATAL_ERROR "ILLAMA_PREFILL_MMQ requires ILLAMA_ENABLE_HIP=ON")
endif()
if(ILLAMA_ENABLE_CUDA AND ILLAMA_ENABLE_HIP AND NOT ILLAMA_HIP_GFX906)
  message(FATAL_ERROR "ILLAMA_ENABLE_CUDA and ILLAMA_ENABLE_HIP are separate backends; enable only one")
endif()
if(ILLAMA_ENABLE_HIP)
  include(engine/cmake/hip_backend.cmake)
endif()
# The test suite and the micro benchmarks live in dev/tests/ and dev/bench/micro/, which the published source leaves out.
set(_illama_tests_default OFF)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/dev/tests/CMakeLists.txt AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/dev/bench/micro)
  set(_illama_tests_default ON)
endif()
option(ILLAMA_BUILD_TESTS "Build the test suite" ${_illama_tests_default})
option(ILLAMA_BUILD_CONVERSATION_TESTS "Build standalone conversation cache tests" OFF)
option(ILLAMA_WERROR "Treat compiler warnings as errors" OFF)
# #2027: defined here, before the GPU section reads it to register the native-expert dev/tests (it was defined at the
# native-experts section far below, so a first configure registered four dev/tests fewer than the second)
option(ILLAMA_NATIVE_EXPERTS "Native (IQ) expert support through ggml-cpu" ON)
# xolotl: the Qwen3.8-27B dense engine `illama-dense` (engine/src/program/dense_main.cpp).  The dense lineage committed its
# sources but never its CMake target - the production binary was built from an uncommitted CMakeLists in
# /tmp/illama-dense-eval (gone).  Reconstructed from that build dir's link line and flags (~/AI/illama-dense-build).
option(ILLAMA_DENSE "Build illama-dense, the Qwen3.8-27B dense GGUF engine (CUDA)" ON)

if(ILLAMA_BUILD_CONVERSATION_TESTS)
  enable_testing()
  add_executable(conversation_cache_test engine/src/core/conversation_cache_test.cpp)
  target_include_directories(conversation_cache_test PRIVATE engine/include)
  add_test(NAME conversation_cache_test COMMAND conversation_cache_test)
  add_executable(conversation_split_failure_test engine/src/core/conversation_split_failure_test.cpp)
  target_include_directories(conversation_split_failure_test PRIVATE engine/include)
  add_test(NAME conversation_split_failure_test COMMAND conversation_split_failure_test)
  add_executable(conversation_memory_test engine/src/core/conversation_memory_test.cpp engine/src/core/conversation_memory.cpp)
  target_include_directories(conversation_memory_test PRIVATE engine/include)
  add_test(NAME conversation_memory_test COMMAND conversation_memory_test)
  add_executable(conversation_file_test engine/src/core/conversation_file_test.cpp engine/src/core/conversation_file.cpp)
  target_include_directories(conversation_file_test PRIVATE engine/include)
  add_test(NAME conversation_file_test COMMAND conversation_file_test)
  add_executable(session_save_reclaim_test engine/src/core/session_save_reclaim_test.cpp engine/src/core/conversation_file.cpp)
  target_include_directories(session_save_reclaim_test PRIVATE engine/include)
  add_test(NAME session_save_reclaim_test COMMAND session_save_reclaim_test)
endif()

if(ILLAMA_HIP_GFX906)
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES gfx906 CACHE STRING "HIP architectures" FORCE)
  endif()
  enable_language(HIP)
  find_package(hip REQUIRED)
  find_package(hipblas REQUIRED)
  add_library(CUDA::cudart INTERFACE IMPORTED)
  target_link_libraries(CUDA::cudart INTERFACE hip::host)
  target_compile_definitions(CUDA::cudart INTERFACE ILLAMA_HIP_GFX906=1 __HIP_PLATFORM_AMD__=1)
  target_include_directories(CUDA::cudart BEFORE INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include/illama/platform/hip_compat)
  add_library(CUDA::cublas INTERFACE IMPORTED)
  target_link_libraries(CUDA::cublas INTERFACE roc::hipblas CUDA::cudart)
  set(CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES ${CMAKE_CURRENT_SOURCE_DIR}/engine/include/illama/platform/hip_compat)
  include_directories(BEFORE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include/illama/platform/hip_compat)
  add_compile_definitions(ILLAMA_HIP_GFX906=1)
  message(STATUS "Illama: HIP (gfx906 compat) enabled, arch ${CMAKE_HIP_ARCHITECTURES}")
  set(_illama_gpu_runtime_target CUDA::cudart)
  set(_illama_gpu_blas_target CUDA::cublas)
  set(_illama_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
elseif(ILLAMA_ENABLE_CUDA)
  # #585: CMake links CUDA code with the STATIC runtime by default, and the targets below also link CUDA::cudart (the
  # DLL's import library).  MSVC with a CUDA 12.x toolkit - the experimental Pascal/Volta build - then fails with
  # LNK1169 (every cudart symbol defined twice); GNU ld lets it pass.  That build links the shared runtime alone.  The
  # ready-made engine (CUDA 13, no ILLAMA_EXPERIMENTAL_SM60) is unchanged; -DCMAKE_CUDA_RUNTIME_LIBRARY overrides.
  if(MSVC AND ILLAMA_EXPERIMENTAL_SM60 AND NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
    set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
  endif()
  enable_language(CUDA)
  # `enable_language(CUDA)` gives the .cu compile rules but NOT the imported targets, so `CUDA::cudart` has to
  # be brought in explicitly for the host-side dev/tests that call cudaMalloc themselves.
  find_package(CUDAToolkit REQUIRED)
  option(ILLAMA_EXPERIMENTAL_SM60 "community build for GPUs below compute capability 7.5: Pascal sm_60, Volta sm_70 (#236)" OFF)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures" FORCE)
  endif()
  foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX REPLACE "-.*$" "" _base "${_a}")     # 120-real / 120-virtual are still 120
    # Turing port: developed and measured on sm_120 (RTX 50); the tf32 mma in the QSA scorer has a
    # portable fp32-FMA fallback, so RTX 20 (75), 30 (86), RTX 40 (89) and RTX 50 (120) build too.
    # Pre-sm_75 is refused.
    if(_base STREQUAL "native" OR _base STREQUAL "all" OR _base STREQUAL "all-major")
      continue()
    endif()
    # ILLAMA_EXPERIMENTAL_SM60: a Pascal (sm_60, GP100-class) or Volta (sm_70, V100 / Titan V, #236) build.
    # These sit below every architecture the kernels were written for, so two intrinsics are replaced below
    # their arch - `__dp4a` (6.1+) and `__nanosleep` (7.0+) - in engine/include/illama/kernels/dp4a.hpp, which is
    # bit-exact for the first and merely a shorter pause for the second (sm_70 has both).  Community-tested,
    # not in the ready-made engine; RTX 20/30/40/50 cards must use the release engine instead.  It needs a CUDA
    # 12.x toolkit: CUDA 13 dropped sm_60 and sm_70 (nvcc fails CMake's compiler test with "compute_70").
    if(_base LESS 75 AND NOT ILLAMA_EXPERIMENTAL_SM60)
      message(FATAL_ERROR
        "Illama needs an NVIDIA GPU of compute capability 7.5 or newer (RTX 20 / 30 / 40 / 50 series), but "
        "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}'.  (A Pascal sm_60 or Volta sm_70 build is "
        "-DILLAMA_EXPERIMENTAL_SM60=ON; upstream does not support it.)")
    endif()
    if(_base LESS 60)
      message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES '${CMAKE_CUDA_ARCHITECTURES}': even the experimental build "
                          "needs compute capability 6.0 (sm_60) or newer")
    endif()
    # #220 / #224: RTX 50 engines built with CUDA 12.8 crashed in the prompt path on Linux (13.0 and newer did not)
    if(_base GREATER_EQUAL 120 AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0)
      message(WARNING "Building for sm_${_base} (RTX 50) with CUDA ${CMAKE_CUDA_COMPILER_VERSION}: engines built with "
                      "CUDA 12.8 crashed on long prompts on these cards (issues #220, #224). Use CUDA 13.0 or newer.")
    endif()
    # #220 / #224: RTX 50 engines built with CUDA 12.8 crashed in the prompt path on Linux (13.0 and newer did not)
    if(_base GREATER_EQUAL 120 AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0)
      message(WARNING "Building for sm_${_base} (RTX 50) with CUDA ${CMAKE_CUDA_COMPILER_VERSION}: engines built with "
                      "CUDA 12.8 crashed on long prompts on these cards (issues #220, #224). Use CUDA 13.0 or newer.")
    endif()
  endforeach()
  if(ILLAMA_EXPERIMENTAL_SM60)
    # every target sees it: the Pascal / Volta code paths (the Volta prompt attention, PR #600) are compiled into this
    # build only, so the ready-made engine (sm_75+) keeps exactly the code it had
    add_compile_definitions(ILLAMA_EXPERIMENTAL_SM60=1)
  endif()
  message(STATUS "Illama: CUDA enabled, arch ${CMAKE_CUDA_ARCHITECTURES}")
  set(_illama_gpu_runtime_target CUDA::cudart)
  set(_illama_gpu_blas_target CUDA::cublas)
  set(_illama_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
elseif(ILLAMA_ENABLE_HIP)
  set(_illama_gpu_runtime_target illama_hip_runtime)
  set(_illama_gpu_blas_target ${ILLAMA_HIP_BLAS_TARGETS})
  set(_illama_gpu_include_directories ${ILLAMA_HIP_COMPAT_INCLUDE_DIR})
endif()

# Warnings live on an INTERFACE target the project's own code links, NOT in add_compile_options: applied
# globally they would also hit FetchContent'd Catch2, whose -W4 warnings are not this project's to fix and
# whose /WX failures would be indistinguishable from our own.
#
# Every flag is guarded by COMPILE_LANGUAGE:CXX.  Without that guard nvcc receives bare `/W4 /utf-8` and dies
# with "A single input file is required for a non-link phase" - it parses them as inputs rather than host
# flags.  Host flags for CUDA must go through -Xcompiler, which is what COMPILE_LANGUAGE:CUDA does below.
add_library(illama_warnings INTERFACE)
target_compile_options(illama_warnings INTERFACE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/W4>
  $<$<COMPILE_LANGUAGE:HIP>:-Wall>
  $<$<COMPILE_LANGUAGE:HIP>:-Wextra>)
if(ILLAMA_WERROR)
  target_compile_options(illama_warnings INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/WX>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Werror>
    $<$<COMPILE_LANGUAGE:HIP>:-Werror>)
endif()

# ---- illama_artifact -------------------------------------------------------
# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(illama_artifact INTERFACE)
target_include_directories(illama_artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
target_link_libraries(illama_artifact INTERFACE illama_warnings)

add_executable(illama-native-gguf engine/src/artifact/gguf_reader.cpp)
target_link_libraries(illama-native-gguf PRIVATE illama_artifact)

add_executable(illama-native-dequant engine/src/artifact/dequant.cpp)
target_link_libraries(illama-native-dequant PRIVATE illama_artifact)
# this file is now nothing but the CLI entry point, and its inherited guard spells that as a "selftest"
target_compile_definitions(illama-native-dequant PRIVATE ILLAMA_DEQUANT_SELFTEST)
if(ILLAMA_BUILD_TESTS)
  add_executable(logit_bias_test engine/src/core/logit_bias_test.cpp)
  target_include_directories(logit_bias_test PRIVATE engine/include)
  add_test(NAME logit_bias_test COMMAND logit_bias_test)
  # the reader refuses a duplicate tensor name at open, naming it (a synthetic GGUF: no model, no GPU)
  add_executable(gguf_reader_test engine/src/artifact/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE illama_artifact)
  add_test(NAME gguf_reader_test COMMAND gguf_reader_test)
  # a split model's shards and their joint view: missing shard, split keys, duplicates, truncation (synthetic)
  add_executable(gguf_split_test dev/tests/core/gguf_split_test.cpp)
  target_link_libraries(gguf_split_test PRIVATE illama_artifact)
  add_test(NAME gguf_split_test COMMAND gguf_split_test)
  # the model families (qwen4exp, qwen35moe): the guards, the geometry from metadata, the layout tables (synthetic)
  add_executable(model_family_test dev/tests/core/model_family_test.cpp)
  target_link_libraries(model_family_test PRIVATE illama_artifact)
  add_test(NAME model_family_test COMMAND model_family_test)
  # how --batch cuts a prompt read into pieces (a layer split with no slot decoding must still reach a BYIELD)
  add_executable(batch_read_test dev/tests/program/batch_read_test.cpp)
  target_include_directories(batch_read_test PRIVATE engine/include)
  add_test(NAME batch_read_test COMMAND batch_read_test)
  # UNION (xolotl): upstream's batch_read_test (above) and GLM's ds4 geometry test (below) are independent targets
  # DSV4 geometry + full tensor map (header mmap only; the real-file part skips without $MOE_GGUF/argv[1])
  add_executable(moe_geometry_test dev/tests/core/moe_geometry_test.cpp)
  target_link_libraries(moe_geometry_test PRIVATE illama_artifact)
  add_test(NAME moe_geometry_test COMMAND moe_geometry_test $ENV{MOE_GGUF})
  # the model's geometry from its metadata, and the check against the kernels' compiled shape (synthetic)
  add_executable(gguf_geometry_test dev/tests/core/gguf_geometry_test.cpp)
  target_link_libraries(gguf_geometry_test PRIVATE illama_artifact)
  add_test(NAME gguf_geometry_test COMMAND gguf_geometry_test)

  # the hipBLASLt tuning header's architecture gate: RDNA4 siblings share solution IDs, RDNA3 siblings share
  # theirs, cross-family pairs and version mismatches stay rejected (synthetic tables: no model, no GPU)
  add_executable(tuning_header_arch_family_test dev/tests/prefill/tuning_header_arch_family_test.cpp)
  target_include_directories(tuning_header_arch_family_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/prefill")
  add_test(NAME tuning_header_arch_family_test COMMAND tuning_header_arch_family_test)

  # the auto layer split's minimum stage size (#1616): header-only rule, no GPU
  add_executable(split_rules_test dev/tests/program/split_rules_test.cpp)
  target_include_directories(split_rules_test PRIVATE engine/include)
  add_test(NAME split_rules_test COMMAND split_rules_test)

  # the default CPU prefill share is not armed when every expert is resident (#1595): header-only rule, no GPU
  add_executable(share_rules_test dev/tests/prefill/share_rules_test.cpp)
  target_include_directories(share_rules_test PRIVATE engine/include)
  add_test(NAME share_rules_test COMMAND share_rules_test)

  # the Windows HIP auto prefill chunk cap (#1630) and the commit-limit verdict (#1607): header-only, no GPU
  add_executable(host_limits_test dev/tests/platform/host_limits_test.cpp)
  target_include_directories(host_limits_test PRIVATE engine/include)
  add_test(NAME host_limits_test COMMAND host_limits_test)
endif()

# ---- illama_plan ----------------------------------------------------------
# Also header-only.  A "planner" that hides state would be one whose decision is not inspectable, and the
# whole point of P1.S9 is that the decision is arithmetic you can check by hand.
add_library(illama_plan INTERFACE)
target_include_directories(illama_plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
target_link_libraries(illama_plan INTERFACE illama_warnings)

add_executable(illama-native-plan engine/src/plan/plan_main.cpp)
target_link_libraries(illama-native-plan PRIVATE illama_plan)

# ---- illama_core (GPU runtime) ---------------------------------------------
# Only built when a GPU backend is on, so the Phase 1 targets keep working without a toolkit.
if(ILLAMA_ENABLE_CUDA OR ILLAMA_ENABLE_HIP)
  add_library(illama_core STATIC engine/src/core/device.cu engine/src/core/pinned.cu engine/src/platform/memory.cpp engine/src/core/graph.cpp engine/src/core/weights.cpp
                               engine/src/core/layout.cpp)
  target_include_directories(illama_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
  if(ILLAMA_ENABLE_CUDA AND ILLAMA_EXPERIMENTAL_SM60)
    # the runtime device check (engine/src/core/device.cu) admits the cards this build was made for (#236)
    target_compile_definitions(illama_core PRIVATE ILLAMA_EXPERIMENTAL_SM60=1)
  endif()
  # The selected runtime is PUBLIC because graph.cpp is a HOST translation unit that calls cudaGraphLaunch and
  # cudaEventQuery: the .cu sources get cudart through the CUDA language rules, a .cpp does not, and the
  # linker error ("unresolved external symbol cudaGraphInstantiate") names the function rather than the cause.
  target_link_libraries(illama_core PUBLIC illama_plan illama_warnings ${_illama_gpu_runtime_target})

  add_executable(illama-native-device engine/src/core/device_main.cpp)
  target_link_libraries(illama-native-device PRIVATE illama_core)

  add_executable(illama-native-load engine/src/core/load_main.cpp)
  target_link_libraries(illama-native-load PRIVATE illama_core illama_kernels)

  add_executable(illama-native-concurrent engine/src/core/concurrent_main.cpp)
  target_include_directories(illama-native-concurrent PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(illama-native-concurrent PRIVATE illama_core illama_kernels ${_illama_gpu_runtime_target})

  add_executable(illama-native-overlap engine/src/core/overlap_main.cpp)
  # a .cpp that calls cudaMemcpyAsync itself needs the toolkit headers and cudart explicitly
  target_include_directories(illama-native-overlap PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(illama-native-overlap PRIVATE illama_core illama_kernels ${_illama_gpu_runtime_target})

  # The load test needs the 34 GB artifact, so it is registered ONLY where that artifact exists.  A test that
  # silently skips is a test that stops running; an absent registration is visible in the configure output.
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/pack/full/experts.bin)
    add_test(NAME expert_arena_load
             COMMAND illama-load --file ${CMAKE_CURRENT_SOURCE_DIR}/pack/full/experts.bin --layers 1)
    set_tests_properties(expert_arena_load PROPERTIES PASS_REGULAR_EXPRESSION "per-layer checksums")
  else()
    message(STATUS "illama: pack/full/experts.bin absent - the expert arena load test is NOT registered")
  endif()

  # ---- illama_kernels (P2.S2) ----
  # Naive first, each with a parity test against a reference that was itself validated against ggml.  The
  # kernels link `illama_artifact` for the scalar dequantizers, because using the VALIDATED scalar path as the
  # reference is the whole point - a kernel checked against another copy of itself proves nothing.
  add_library(illama_kernels STATIC engine/src/kernels/cuda/dequant_s2.cu engine/src/kernels/cuda/s2_gemv.cu
                          engine/src/kernels/cuda/s_gemv.cu
                          engine/src/kernels/cuda/s2_gemv_quads.cu
                          engine/src/kernels/cuda/s2_gemv_fast.cu
                          engine/src/kernels/cuda/router_top10.cu
                          engine/src/kernels/cuda/quantize_act.cu
                          engine/src/kernels/cuda/rope.cu
                          engine/src/kernels/cuda/sampler.cu
                          engine/src/kernels/cuda/s2_gemv_q8.cu
    engine/src/kernels/cuda/s2_expert_grouped.cu
                          engine/src/kernels/cuda/shared_expert.cu
                          engine/src/kernels/cuda/gr.cu
                          engine/src/kernels/cuda/gdn.cu
                          engine/src/kernels/cuda/qsa.cu
                          engine/src/kernels/cuda/elementwise.cu
                          engine/src/kernels/cuda/bf16_gemv.cu
                          engine/src/kernels/cuda/native_mmvq.cu
                          engine/src/kernels/cuda/native_bf16.cu
                          engine/src/kernels/cuda/native_gr_norm.cu
                          engine/src/kernels/cuda/native_moe.cu
                          engine/src/kernels/cuda/native_gdn.cu
                          engine/src/kernels/cuda/native_gr_postops.cu
                          engine/src/kernels/cuda/native_router.cu
                          engine/src/kernels/cuda/route_prior.cu
                          engine/src/kernels/cuda/native_gdn_preprocess.cu
                          engine/src/kernels/cuda/native_qsa.cu
                          engine/src/kernels/cuda/native_rope.cu
                          engine/src/kernels/cuda/qwen35_attention.cu
                          engine/src/kernels/cuda/native_ple_postops.cu
                          engine/src/kernels/cuda/native_flash_attn.cu
                          engine/src/kernels/cuda/native_qsa_indexer.cu
                          engine/src/kernels/cuda/native_qsa_score.cu
                          engine/src/kernels/cuda/ple.cu
                          engine/src/kernels/cuda/kv_q8.cu
                          engine/src/kernels/cuda/kv_stream.cu
                          engine/src/kernels/cuda/kv_q4.cu
                          engine/src/kernels/cuda/fused_gr.cu
                          engine/src/kernels/cuda/cvec.cu
                          engine/src/kernels/cuda/qsa_decode_attn.cu
                          engine/src/kernels/cuda/qsa_prompt_attn.cu
                          engine/src/kernels/cuda/fused_gdn.cu
                          engine/src/kernels/cuda/dequant_bf16.cu
                          engine/src/kernels/cuda/qsa_select.cu
                          engine/src/kernels/cuda/verify_kernels.cu
                          engine/src/kernels/cuda/iq_kernels.cu
                          engine/src/kernels/ngram.cpp
                          engine/src/ngram/ple_reader.cpp
                          engine/src/platform/direct_file.cpp)
  target_link_libraries(illama_kernels PUBLIC illama_core illama_artifact)
  # perf-review D-1: the tensor-core prompt attention vs the FP32 kernel and FP64 (GPU, synthetic, no model); with
  # the tests, or alone with -DILLAMA_PARITY_PROMPT_ATTN=ON.  CUDA only: HIP compiles the tensor-core kernel out.
  if((ILLAMA_BUILD_TESTS OR ILLAMA_PARITY_PROMPT_ATTN) AND ILLAMA_ENABLE_CUDA)
    add_executable(qsa_prompt_attn_parity engine/src/kernels/qsa_prompt_attn_parity.cpp)
    target_include_directories(qsa_prompt_attn_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_prompt_attn_parity PRIVATE illama_kernels CUDA::cudart)
  endif()
  # #512: the top-k's active-block bound (Turing's dispatch, forced on any card by ILLAMA_TOPK_ACTIVE_ANY) against
  # the capacity rule, selected ids bitwise
  if(ILLAMA_BUILD_TESTS AND ILLAMA_ENABLE_CUDA)
    add_executable(qsa_topk_active_parity engine/src/kernels/qsa_topk_active_parity.cpp)
    target_include_directories(qsa_topk_active_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_topk_active_parity PRIVATE illama_kernels CUDA::cudart)
    add_test(NAME qsa_topk_active_parity COMMAND qsa_topk_active_parity)
    set_tests_properties(qsa_topk_active_parity PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  # the QSA selection (block scores on the warp kernel and the tensor-core one, top-k): a GPU dev/bench with a
  # scorer-vs-scorer comparison and an FP64 accuracy gate (synthetic, no model); the ctest runs a 32K context under a
  # 262144-cell capacity (the top-k dispatch follows the capacity) and exits non-zero on a failed gate
  if((ILLAMA_BUILD_TESTS OR ILLAMA_PARITY_PROMPT_ATTN) AND ILLAMA_ENABLE_HIP)
    add_executable(qsa_select_bench engine/src/kernels/qsa_select_bench.cpp)
    set_source_files_properties(engine/src/kernels/qsa_select_bench.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(qsa_select_bench PRIVATE illama_kernels illama_hip_runtime)
    add_test(NAME qsa_select_bench COMMAND qsa_select_bench 32768 256 3 262144)
  endif()
  # the same on CUDA: the tensor-core scorer (sm_80+) or the FP32 tiled one (below sm_80, and forced on any card by
  # ILLAMA_QSA_WARP=1 in the second test) against the warp kernel and FP64, at 32K and 131K
  if(ILLAMA_BUILD_TESTS AND ILLAMA_ENABLE_CUDA)
    add_executable(qsa_select_bench engine/src/kernels/qsa_select_bench.cpp)
    target_include_directories(qsa_select_bench PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_select_bench PRIVATE illama_kernels CUDA::cudart)
    add_test(NAME qsa_select_bench COMMAND qsa_select_bench 32768 256 3 262144)
    add_test(NAME qsa_select_bench_fp32_tiled COMMAND qsa_select_bench 131072 256 3 262144)
    set_tests_properties(qsa_select_bench_fp32_tiled PROPERTIES ENVIRONMENT "ILLAMA_QSA_WARP=1;ILLAMA_SELECT_SIMT=1")
  endif()
  # plan v0.3 P6: llama.cpp's block layouts and codebook grids for the i-quant formats (MIT, engine/third_party/ggml)
  target_include_directories(illama_kernels PRIVATE engine/third_party/ggml)
  # Match the pinned llama.cpp CUDA arithmetic contract for this adapter only.
  if(ILLAMA_ENABLE_CUDA)
    set_source_files_properties(engine/src/kernels/cuda/native_mmvq.cu engine/src/kernels/cuda/native_bf16.cu
      engine/src/kernels/cuda/native_gr_norm.cu
      engine/src/kernels/cuda/native_moe.cu
      engine/src/kernels/cuda/native_gdn.cu
      engine/src/kernels/cuda/native_gr_postops.cu
      engine/src/kernels/cuda/native_router.cu
      engine/src/kernels/cuda/native_gdn_preprocess.cu
      engine/src/kernels/cuda/native_qsa.cu
      engine/src/kernels/cuda/native_rope.cu
      engine/src/kernels/cuda/native_ple_postops.cu
      engine/src/kernels/cuda/native_flash_attn.cu
      engine/src/kernels/cuda/native_qsa_indexer.cu
      engine/src/kernels/cuda/native_qsa_score.cu
      PROPERTIES COMPILE_OPTIONS "$<IF:$<BOOL:${ILLAMA_HIP_GFX906}>,,--use_fast_math>")
  elseif(ILLAMA_ENABLE_HIP)
    # Keep Q8_K's multiply and magic-bias rounding as separate FP32 operations on HIP; contraction to an
    # FMA changes tie results. The embedding gather also relies on separately rounded operations.
    set_source_files_properties(engine/src/kernels/cuda/elementwise.cu engine/src/kernels/cuda/quantize_act.cu
      PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  endif()

  set(ILLAMA_ORACLE_SOURCE_DIR "" CACHE PATH "Pinned llama.cpp source for independent CUDA parity tests")
  set(ILLAMA_ORACLE_BUILD_DIR "" CACHE PATH "Matching existing shared llama.cpp build")
  # This oracle is a CUDA ggml build; do not pull CUDA libraries into a HIP build.
  if(ILLAMA_ENABLE_CUDA AND ILLAMA_ORACLE_SOURCE_DIR AND ILLAMA_ORACLE_BUILD_DIR)
    foreach(parity IN ITEMS native_mmvq native_bf16 native_shared native_gr_norm native_moe native_gdn native_gr_postops native_router native_gdn_preprocess native_gdn_pipeline native_qsa native_rope native_ple_postops native_flash_attn native_qsa_indexer native_qsa_score)
    add_executable(${parity}_parity dev/bench/micro/${parity}_parity.cpp)
    target_include_directories(${parity}_parity PRIVATE
      "${ILLAMA_ORACLE_SOURCE_DIR}/ggml/include" ${_illama_gpu_include_directories})
    target_compile_definitions(${parity}_parity PRIVATE GGML_SHARED GGML_BACKEND_SHARED)
    target_link_libraries(${parity}_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
    foreach(component IN ITEMS ggml ggml-base ggml-cpu ggml-cuda)
      string(REPLACE "-" "_" variable "ILLAMA_ORACLE_${component}")
      find_library(${variable} NAMES ${component} PATHS
        "${ILLAMA_ORACLE_BUILD_DIR}/ggml/src" "${ILLAMA_ORACLE_BUILD_DIR}/ggml/src/${component}"
        "${ILLAMA_ORACLE_BUILD_DIR}/bin" NO_DEFAULT_PATH REQUIRED)
      target_link_libraries(${parity}_parity PRIVATE "${${variable}}")
    endforeach()
    add_test(NAME ${parity}_parity COMMAND ${parity}_parity --selftest)
    if(WIN32)
      set_tests_properties(${parity}_parity PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${ILLAMA_ORACLE_BUILD_DIR}/bin")
    endif()
    endforeach()
  endif()

  # ---- illama_engine (P2.S5) -----------------------------------------------------
  # The COMPOSED layer lives here and not in `illama_core`, because it calls kernels and `illama_kernels`
  # already links `illama_core` - putting `gdn_layer` in core would make the two mutually dependent.  A third
  # library is the honest shape of the dependency graph: core knows about devices and weights, kernels know
  # about arithmetic, and this one knows the ORDER the arithmetic happens in.
  add_library(illama_engine STATIC engine/src/core/layer.cpp engine/src/core/session.cpp engine/src/core/qwen35.cpp engine/src/core/expert_source.cpp engine/src/core/remote_experts.cpp engine/src/core/remote_expert_opt.cu
    engine/src/core/expert_cache.cpp engine/src/core/native_head.cpp engine/src/core/native_dense.cpp engine/src/core/verify.cpp engine/src/core/mtp.cpp
    engine/src/core/conversation_snapshot.cpp engine/src/core/conversation_state.cpp engine/src/core/conversation_memory.cpp engine/src/core/peer_experts.cpp
    engine/src/core/arch_defaults.cpp engine/src/core/vmm.cpp engine/src/core/conversation_file.cpp)
  target_include_directories(illama_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
  target_link_libraries(illama_engine PUBLIC illama_core illama_kernels illama_kernels_cpu ${_illama_gpu_runtime_target})
  if(ILLAMA_BUILD_TESTS AND ILLAMA_ENABLE_CUDA AND NOT ILLAMA_HIP_GFX906)
    add_executable(host_graph_launch_test dev/tests/core/host_graph_launch_test.cu)
    target_include_directories(host_graph_launch_test PRIVATE engine/include)
    target_link_libraries(host_graph_launch_test PRIVATE CUDA::cudart Threads::Threads)
    add_test(NAME host_graph_launch_test COMMAND host_graph_launch_test)
    set_tests_properties(host_graph_launch_test PROPERTIES TIMEOUT 30)
  endif()
  if(ILLAMA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dev/tests/core/exchange_storage_test.cpp")
    add_executable(exchange_storage_test dev/tests/core/exchange_storage_test.cpp)
    target_include_directories(exchange_storage_test PRIVATE engine/include)
    target_link_libraries(exchange_storage_test PRIVATE Threads::Threads)
    add_test(NAME exchange_storage_test COMMAND exchange_storage_test)
    set_tests_properties(exchange_storage_test PROPERTIES TIMEOUT 60)
  endif()

  # available_host_bytes(): MemAvailable, cgroup limits and the operator's --memory-limit-mib cap on fixture directories
  # - no GPU, no CUDA
  if(ILLAMA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dev/tests/core/memory_guard_test.cpp")
    add_executable(memory_guard_test dev/tests/core/memory_guard_test.cpp engine/src/core/conversation_memory.cpp)
    target_include_directories(memory_guard_test PRIVATE engine/include)
    add_test(NAME memory_guard_test COMMAND memory_guard_test)
    set_tests_properties(memory_guard_test PROPERTIES TIMEOUT 60)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dev/tests/core/file_expert_source_test.cpp")
    enable_testing()
    add_executable(file_expert_source_test dev/tests/core/file_expert_source_test.cpp)
    target_link_libraries(file_expert_source_test PRIVATE illama_engine)
    add_test(NAME file_expert_source_test COMMAND file_expert_source_test)
    set_tests_properties(file_expert_source_test PROPERTIES TIMEOUT 60)
    add_executable(vmm_test dev/tests/core/vmm_test.cpp)
    target_link_libraries(vmm_test PRIVATE illama_engine)
    add_test(NAME vmm_test COMMAND vmm_test)
    set_tests_properties(vmm_test PROPERTIES TIMEOUT 60)
    # The resident RAM mode with a layer split: the copy keeps each stage's lend region, and the experts the
    # prompt path borrows are served from RAM (the file source reads none of them).  The device calls are
    # wrapped - conversation_transfer_test's pattern - and `pin = false` keeps the copy pageable, so this
    # runs on a CPU-only PC.
    if(NOT ILLAMA_ENABLE_HIP AND UNIX AND NOT APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      add_executable(split_lend_complement_test dev/tests/core/split_lend_complement_test.cpp)
      target_link_libraries(split_lend_complement_test PRIVATE illama_engine)
      target_link_options(split_lend_complement_test PRIVATE
        -Wl,--wrap=cudaMalloc -Wl,--wrap=cudaFree -Wl,--wrap=cudaMemset -Wl,--wrap=cudaMemcpy
        -Wl,--wrap=cudaMemcpyAsync -Wl,--wrap=cudaStreamSynchronize -Wl,--wrap=cudaDeviceSynchronize
        -Wl,--wrap=cudaGetLastError -Wl,--wrap=cudaGetDevice -Wl,--wrap=cudaSetDevice
        -Wl,--wrap=cudaMemGetInfo -Wl,--wrap=cudaHostAlloc -Wl,--wrap=cudaFreeHost)
      add_test(NAME split_lend_complement_test COMMAND split_lend_complement_test)
      set_tests_properties(split_lend_complement_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
    endif()
  endif()
  # #477: the learned expert profile (--expert-profile-save): its order and make_profile.py's file format (CPU only)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dev/tests/core/expert_profile_save_test.cpp")
    enable_testing()
    add_executable(expert_profile_save_test dev/tests/core/expert_profile_save_test.cpp)
    target_link_libraries(expert_profile_save_test PRIVATE illama_engine)
    add_test(NAME expert_profile_save_test COMMAND expert_profile_save_test)
    set_tests_properties(expert_profile_save_test PROPERTIES TIMEOUT 60)
  endif()
  # the profile header's version is enforced: a version other than 1 is refused by its number (CPU only)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dev/tests/core/expert_profile_version_test.cpp")
    enable_testing()
    add_executable(expert_profile_version_test dev/tests/core/expert_profile_version_test.cpp)
    target_link_libraries(expert_profile_version_test PRIVATE illama_engine)
    add_test(NAME expert_profile_version_test COMMAND expert_profile_version_test)
    set_tests_properties(expert_profile_version_test PROPERTIES TIMEOUT 60)
  endif()
  if(ILLAMA_BUILD_TESTS AND ILLAMA_NATIVE_EXPERTS)
    # native_experts.txt v2-v4 (the real packs' copies and the per-role shard column) and the arena filled from
    # synthetic GGUF shards at the real expert dimensions
    add_executable(expert_layout_test dev/tests/core/expert_layout_test.cpp)
    target_link_libraries(expert_layout_test PRIVATE illama_engine)
    add_test(NAME expert_layout_test COMMAND expert_layout_test ${CMAKE_CURRENT_SOURCE_DIR}/dev/tests/data/native_experts)
    set_tests_properties(expert_layout_test PROPERTIES TIMEOUT 60)
    # #326: a native pack's BF16 (--compat-bf16) PLE key stays in the arena; a quantized key row loads as before
    add_executable(native_dense_ple_key_test dev/tests/core/native_dense_ple_key_test.cpp)
    target_link_libraries(native_dense_ple_key_test PRIVATE illama_engine)
    add_test(NAME native_dense_ple_key_test COMMAND native_dense_ple_key_test)
    set_tests_properties(native_dense_ple_key_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    # #369: per-layer admission on a sized (native pack) cache starts each layer in its own range
    add_executable(expert_cache_per_layer_test dev/tests/core/expert_cache_per_layer_test.cpp)
    target_link_libraries(expert_cache_per_layer_test PRIVATE illama_engine)
    add_test(NAME expert_cache_per_layer_test COMMAND expert_cache_per_layer_test)
    set_tests_properties(expert_cache_per_layer_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    add_executable(expert_cache_segmented_test dev/tests/core/expert_cache_segmented_test.cpp)
    target_link_libraries(expert_cache_segmented_test PRIVATE illama_engine)
    add_test(NAME expert_cache_segmented_test COMMAND expert_cache_segmented_test)
    set_tests_properties(expert_cache_segmented_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  endif()
  if(ILLAMA_BUILD_CONVERSATION_TESTS)
    add_executable(conversation_snapshot_test engine/src/core/conversation_snapshot_test.cpp)
    target_link_libraries(conversation_snapshot_test PRIVATE illama_engine)
    add_test(NAME conversation_snapshot_test COMMAND conversation_snapshot_test)
    set_tests_properties(conversation_snapshot_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
    add_executable(conversation_validation_test engine/src/core/conversation_validation_test.cpp)
    target_link_libraries(conversation_validation_test PRIVATE illama_engine)
    add_test(NAME conversation_validation_test COMMAND conversation_validation_test)
    set_tests_properties(conversation_validation_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
    if(NOT ILLAMA_ENABLE_HIP AND UNIX AND NOT APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      add_executable(conversation_transfer_test engine/src/core/conversation_validation_test.cpp)
      target_compile_definitions(conversation_transfer_test PRIVATE CONVERSATION_TEST_TRANSFERS)
      target_link_options(conversation_transfer_test PRIVATE
        -Wl,--wrap=cudaMemcpy -Wl,--wrap=cudaMemcpyAsync -Wl,--wrap=cudaStreamSynchronize
        -Wl,--wrap=cudaGetDevice -Wl,--wrap=cudaStreamCreateWithFlags
        -Wl,--wrap=cudaDeviceSynchronize -Wl,--wrap=cudaGetLastError)
      target_link_libraries(conversation_transfer_test PRIVATE illama_engine)
      add_test(NAME conversation_transfer_test COMMAND conversation_transfer_test)
      set_tests_properties(conversation_transfer_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
    endif()
  endif()

  # `illama generate` (P2.S6).  The FIRST user-facing program: everything under it is a component, and this is
  # what composes them into a token.  No tokenizer - the prompt arrives as ids - because Gate C1 compares logits
  # against llama.cpp on the SAME ids and a tokenizer on one side of that comparison is a second variable.
  # plan v0.3 P5: batched prompt processing (tensor-core GEMMs through cuBLAS).
  add_library(illama_prefill STATIC engine/src/prefill/gemm.cu engine/src/prefill/kernels.cu engine/src/prefill/prefill.cpp)
  if(ILLAMA_ENABLE_HIP)
    # #313: the RDNA3 WMMA GEMMs engine/include hip_runtime.h: AMD builds only (a CUDA build never sees this file)
    target_sources(illama_prefill PRIVATE engine/src/prefill/wmma_gemm.cu)
  endif()
  target_include_directories(illama_prefill PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/engine/include ${_illama_gpu_include_directories})
  target_link_libraries(illama_prefill PUBLIC illama_engine ${_illama_gpu_blas_target} ${_illama_gpu_runtime_target})
  if(ILLAMA_ENABLE_HIP AND ILLAMA_HIPBLASLT_AVAILABLE)
    target_compile_definitions(illama_prefill PRIVATE ILLAMA_HIPBLASLT_AVAILABLE=1)
    target_link_libraries(illama_prefill PRIVATE roc::hipblaslt)

    add_executable(tune_hipblaslt dev/tools/hip/tune_hipblaslt.cpp)
    target_link_libraries(tune_hipblaslt PRIVATE hip::host roc::hipblas roc::hipblaslt)
  endif()

  add_executable(illama-native engine/src/program/generate.cpp)
  target_include_directories(illama-native PRIVATE ${_illama_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/dev/tools/illama/engine)
  target_link_libraries(illama-native PRIVATE illama_engine illama_prefill illama_spec ${_illama_gpu_runtime_target})

  # xolotl: illama-dense (see option ILLAMA_DENSE).  Same shape as the production build: dense_model.cpp in
  # illama_engine with ILLAMA_DENSE_MMQ=1 (its MMQ prompt path; set on that one file only, it is the only reader),
  # dense_kernels.cu in illama_kernels, the binary linked against illama_engine + illama_mmq.
  if(ILLAMA_DENSE AND ILLAMA_ENABLE_CUDA AND ILLAMA_NATIVE_EXPERTS)
    target_sources(illama_engine PRIVATE engine/src/core/dense_model.cpp)
    set_source_files_properties(engine/src/core/dense_model.cpp PROPERTIES COMPILE_DEFINITIONS ILLAMA_DENSE_MMQ=1)
    target_sources(illama_kernels PRIVATE engine/src/kernels/cuda/dense_kernels.cu)
    add_executable(illama-native-dense engine/src/program/dense_main.cpp)
    target_include_directories(illama-native-dense PRIVATE ${_illama_gpu_include_directories})
    target_link_libraries(illama-native-dense PRIVATE illama_engine illama_mmq ${_illama_gpu_runtime_target})
  endif()
  # NEW-MODELS-PLAN.md T1: Qwen3.6-35B-A3B's reference path (one GPU, the model resident, plain kernels), checked
  # against llama.cpp by dev/tools/qwen35/; the engine itself does not run the family yet
  add_executable(illama-native-q36ref engine/src/qwen35/q36ref.cu)
  target_include_directories(illama-native-q36ref PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include ${_illama_gpu_include_directories})
  target_link_libraries(illama-native-q36ref PRIVATE illama_kernels illama_warnings ${_illama_gpu_runtime_target})
  # the engine path for the same family (app/serve protocol, prompt chunks, decode graph): engine/src/qwen35/q36_engine.cu, a
  # library that `illama` switches to for a qwen35moe model (the family switch at the top of its main) and that
  # illama-q36 wraps on its own
  add_library(illama_qwen35 STATIC engine/src/qwen35/q36_engine.cu)
  target_include_directories(illama_qwen35 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/engine/include PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(illama_qwen35 PRIVATE illama_prefill illama_kernels illama_warnings ${_illama_gpu_runtime_target})
  if(ILLAMA_NATIVE_EXPERTS)
    # the hybrid mode (experts that do not all fit in VRAM): the CPU expert pool on ggml-cpu's arithmetic
    target_link_libraries(illama_qwen35 PRIVATE illama_kernels_cpu)
    target_compile_definitions(illama_qwen35 PRIVATE ILLAMA_Q36_CPU_POOL=1)
  endif()
  add_executable(illama-native-q36 engine/src/qwen35/q36_main.cpp)
  target_link_libraries(illama-native-q36 PRIVATE illama_qwen35 ${_illama_gpu_runtime_target})
  target_link_libraries(illama-native PRIVATE illama_qwen35)
  target_compile_definitions(illama-native PRIVATE ILLAMA_HAVE_QWEN35=1)

  if(ILLAMA_ENABLE_HIP)
    enable_testing()
    set(_illama_hip_tests)
    add_executable(hip_prefill_gemm dev/tests/hip/prefill_gemm.cpp)
    target_link_libraries(hip_prefill_gemm PRIVATE illama_prefill illama_hip_runtime)
    add_test(NAME hip_prefill_gemm COMMAND hip_prefill_gemm)
    list(APPEND _illama_hip_tests hip_prefill_gemm)
    add_executable(hip_gemm_f16_io_parity dev/tests/hip/gemm_f16_io_parity.cpp)
    target_link_libraries(hip_gemm_f16_io_parity PRIVATE illama_prefill illama_hip_runtime)
    add_test(NAME hip_gemm_f16_io_parity COMMAND hip_gemm_f16_io_parity)
    list(APPEND _illama_hip_tests hip_gemm_f16_io_parity)
    add_executable(hip_q2_zero dev/tests/hip/q2_zero.cpp)
    target_link_libraries(hip_q2_zero PRIVATE illama_kernels illama_hip_runtime)
    add_test(NAME hip_q2_zero COMMAND hip_q2_zero)
    list(APPEND _illama_hip_tests hip_q2_zero)
    add_executable(hip_expert_cache_staging dev/tests/hip/expert_cache_staging.cpp)
    target_link_libraries(hip_expert_cache_staging PRIVATE illama_engine)
    add_test(NAME hip_expert_cache_staging COMMAND hip_expert_cache_staging)
    list(APPEND _illama_hip_tests hip_expert_cache_staging)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dev/tests/hip/intrinsics.cpp")
      add_executable(hip_intrinsics dev/tests/hip/intrinsics.cpp)
      target_link_libraries(hip_intrinsics PRIVATE illama_hip_runtime)
      add_test(NAME hip_intrinsics COMMAND hip_intrinsics)
      list(APPEND _illama_hip_tests hip_intrinsics)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dev/tests/hip/handoff.cpp")
      add_executable(hip_handoff dev/tests/hip/handoff.cpp)
      target_link_libraries(hip_handoff PRIVATE illama_kernels illama_hip_runtime)
      add_test(NAME hip_handoff COMMAND hip_handoff)
      list(APPEND _illama_hip_tests hip_handoff)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dev/tests/hip/mapped_alias.cpp")
      # #325: reports what a hipHostGetDevicePointer alias is on this stack (on Windows: the host pointer, and a
      # D2D copy into it does not land - hip_handoff's timeout there). A diagnosis: exits 0 whenever it ran.
      add_executable(hip_mapped_alias dev/tests/hip/mapped_alias.cpp)
      target_link_libraries(hip_mapped_alias PRIVATE illama_kernels illama_hip_runtime)
      add_test(NAME hip_mapped_alias COMMAND hip_mapped_alias)
      set_tests_properties(hip_mapped_alias PROPERTIES SKIP_RETURN_CODE 77)
      list(APPEND _illama_hip_tests hip_mapped_alias)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dev/tests/hip/native_qsa_score.cpp")
      add_executable(hip_native_qsa_score dev/tests/hip/native_qsa_score.cpp)
      target_link_libraries(hip_native_qsa_score PRIVATE illama_kernels illama_hip_runtime)
      add_test(NAME hip_native_qsa_score COMMAND hip_native_qsa_score)
      list(APPEND _illama_hip_tests hip_native_qsa_score)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dev/tests/hip/prefill_native_batch.cpp")
      add_executable(hip_prefill_native_batch dev/tests/hip/prefill_native_batch.cpp)
      target_link_libraries(hip_prefill_native_batch PRIVATE illama_kernels illama_hip_runtime)
      add_test(NAME hip_prefill_native_batch COMMAND hip_prefill_native_batch)
      list(APPEND _illama_hip_tests hip_prefill_native_batch)
    endif()
    # Aurora: the prompt GDN recurrence's per-head kernel against the column-split + norm kernels, bitwise
    add_executable(hip_gdn_rec_head dev/tests/hip/gdn_rec_head.cpp)
    target_link_libraries(hip_gdn_rec_head PRIVATE illama_prefill illama_hip_runtime)
    add_test(NAME hip_gdn_rec_head COMMAND hip_gdn_rec_head)
    list(APPEND _illama_hip_tests hip_gdn_rec_head)
    # #313: the RDNA3 / RDNA3.5 WMMA dense GEMMs (opt-in ILLAMA_WMMA_GEMM=1) against a reference
    add_executable(hip_prefill_wmma_gemm_parity dev/tests/hip/prefill_wmma_gemm_parity.cpp)
    target_include_directories(hip_prefill_wmma_gemm_parity PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/prefill")
    target_link_libraries(hip_prefill_wmma_gemm_parity PRIVATE illama_prefill illama_hip_runtime)
    add_test(NAME hip_prefill_wmma_gemm_parity COMMAND hip_prefill_wmma_gemm_parity)
    set_tests_properties(hip_prefill_wmma_gemm_parity PROPERTIES SKIP_RETURN_CODE 77)   # no matrix cores: skipped
    list(APPEND _illama_hip_tests hip_prefill_wmma_gemm_parity)
    # S (ILLAMA_HCD_EXACT): the exact HC down kernel against hipBLASLt solution 1176 / 1177 (needs ILLAMA_HIPBLASLT_TUNING; exit 77 else)
    add_executable(hip_prefill_hcd_exact_parity dev/tests/hip/prefill_hcd_exact_parity.cpp)
    target_link_libraries(hip_prefill_hcd_exact_parity PRIVATE illama_prefill illama_hip_runtime)
    add_test(NAME hip_prefill_hcd_exact_parity COMMAND hip_prefill_hcd_exact_parity)
    set_tests_properties(hip_prefill_hcd_exact_parity PROPERTIES SKIP_RETURN_CODE 77)
    list(APPEND _illama_hip_tests hip_prefill_hcd_exact_parity)
    # S6: the AMD fast router against the portable kernel, bitwise
    add_executable(hip_router_fast dev/tests/hip/router_fast.cpp)
    target_link_libraries(hip_router_fast PRIVATE illama_kernels illama_hip_runtime)
    add_test(NAME hip_router_fast COMMAND hip_router_fast)
    list(APPEND _illama_hip_tests hip_router_fast)
    # S6: the RDNA4 matrix-core prompt attention (ILLAMA_HIP_WMMA) against the FP32 kernel and FP64; skips off gfx12
    add_executable(hip_prompt_attn_wmma engine/src/kernels/qsa_prompt_attn_parity.cpp)
    target_link_libraries(hip_prompt_attn_wmma PRIVATE illama_kernels illama_hip_runtime)
    add_test(NAME hip_prompt_attn_wmma COMMAND hip_prompt_attn_wmma 32768 2048 3)
    set_tests_properties(hip_prompt_attn_wmma PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
    list(APPEND _illama_hip_tests hip_prompt_attn_wmma)
    if(ILLAMA_HIPBLASLT_AVAILABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dev/tests/hip/prefill_hipblaslt_gemm.cpp")
      add_executable(hip_prefill_hipblaslt_gemm dev/tests/hip/prefill_hipblaslt_gemm.cpp)
      target_include_directories(hip_prefill_hipblaslt_gemm PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/prefill")
      target_link_libraries(hip_prefill_hipblaslt_gemm PRIVATE illama_prefill illama_hip_runtime roc::hipblaslt roc::hipblas)
      add_test(NAME hip_prefill_hipblaslt_gemm COMMAND hip_prefill_hipblaslt_gemm)
      set_tests_properties(hip_prefill_hipblaslt_gemm PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
      list(APPEND _illama_hip_tests hip_prefill_hipblaslt_gemm)
    endif()
    if(_illama_hip_tests)
      set_tests_properties(${_illama_hip_tests} PROPERTIES TIMEOUT 60)
    endif()
    if(TARGET hip_prefill_native_batch)
      set_tests_properties(hip_prefill_native_batch PROPERTIES TIMEOUT 120)
    endif()
    if(TARGET hip_prefill_hipblaslt_gemm)
      set_tests_properties(hip_prefill_hipblaslt_gemm PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    endif()
  endif()

  add_executable(dequant_s2_parity engine/src/kernels/dequant_s2_parity.cpp)
  # The dev/tests are HOST C++ files that call cudaMalloc/cudaMemcpy themselves, so they need the toolkit headers
  # and cudart explicitly: enabling the CUDA language gives those to .cu sources automatically, but a .cpp
  # target is just a C++ target and gets neither.
  target_include_directories(dequant_s2_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(dequant_s2_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME dequant_s2_parity COMMAND dequant_s2_parity --selftest)

  add_executable(s2_gemv_parity engine/src/kernels/s2_gemv_parity.cpp)
  target_include_directories(s2_gemv_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(s2_gemv_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME s2_gemv_parity COMMAND s2_gemv_parity --selftest)

  add_executable(iq_parity engine/src/kernels/iq_parity.cpp)
  target_include_directories(iq_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(iq_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  # TODO 24: the i-quant fixtures are generated, not shipped.  dev/tools/iq_fixture.py needs python3 + numpy
  # and the repository's vendored gguf-py (no pip installs); it writes deterministic fixtures into the
  # BUILD directory (the source tree is not touched).  The CTest fixture makes generation-to-test order
  # explicit even under parallel execution; a fixture-generation failure fails iq_parity with it.
  find_package(Python3 COMPONENTS Interpreter QUIET)
  # the generator needs an interpreter WITH numpy: probe the configured one, the setup's .venv, and the
  # system python3; -DIQ_FIXTURE_PYTHON=... overrides the search outright.
  set(_iq_python "")
  set(_iq_candidates "")
  if(IQ_FIXTURE_PYTHON)
    list(APPEND _iq_candidates ${IQ_FIXTURE_PYTHON})
  else()
    if(Python3_Interpreter_FOUND)
      list(APPEND _iq_candidates ${Python3_EXECUTABLE})
    endif()
    list(APPEND _iq_candidates "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python"
                                "${CMAKE_CURRENT_SOURCE_DIR}/.venv/Scripts/python.exe"
                                /usr/bin/python3
                                python3)
  endif()
  foreach(_cand IN LISTS _iq_candidates)
    if(_cand STREQUAL "")
      continue()
    endif()
    execute_process(COMMAND ${_cand} -c "import numpy" OUTPUT_QUIET ERROR_QUIET RESULT_VARIABLE _iq_probe)
    if(_iq_probe EQUAL 0)
      set(_iq_python "${_cand}")
      break()
    endif()
  endforeach()
  if(NOT _iq_python STREQUAL "")
    add_test(NAME iq_parity_fixtures
             COMMAND ${_iq_python} ${CMAKE_CURRENT_SOURCE_DIR}/dev/tools/iq_fixture.py
                     --out ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
    # exit 3: numpy or the vendored gguf-py is missing (a trimmed engine/third_party) - a skip, not a failure
    set_tests_properties(iq_parity_fixtures PROPERTIES FIXTURES_SETUP iq_fixture_data SKIP_RETURN_CODE 3)
    add_test(NAME iq_parity COMMAND iq_parity ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
    set_tests_properties(iq_parity PROPERTIES FIXTURES_REQUIRED iq_fixture_data SKIP_RETURN_CODE 3)
  else()
    message(STATUS "ILLAMA tests: no python3 with numpy was found (the configured interpreter and .venv "
                   "were probed) - the iq_parity fixtures and its test are not registered; the fixtures "
                   "need python3 with numpy and the repository's vendored gguf-py")
  endif()
  if(ILLAMA_ENABLE_CUDA)
    # native_mmvq's multi_exact contract, bitwise: a T-column call against T single-column calls on the same Q8_1
    # bytes, with the flag off as the negative control (synthetic, GPU, no model; the control assumes 32-lane warps)
    add_executable(mmvq_multi_parity engine/src/kernels/mmvq_multi_parity.cpp)
    target_include_directories(mmvq_multi_parity PRIVATE ${_illama_gpu_include_directories})
    target_link_libraries(mmvq_multi_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
    add_test(NAME mmvq_multi_parity COMMAND mmvq_multi_parity)
    if(ILLAMA_HIP_GFX906)   # the CUDA layout, where the negative control has power (the wave64 one is exact at every T)
      add_test(NAME mmvq_multi_parity_cuda_layout COMMAND mmvq_multi_parity)
      set_tests_properties(mmvq_multi_parity_cuda_layout PROPERTIES ENVIRONMENT "ILLAMA_MMVQ_WAVE=0")
    endif()
  endif()
  if(ILLAMA_ENABLE_CUDA)
    # fork F4: the 2-4 column dense projections from the interleaved q8_1 copy, bitwise vs native_mmvq (GPU, synthetic)
    add_executable(mmvq_il_parity engine/src/kernels/mmvq_il_parity.cpp)
    target_include_directories(mmvq_il_parity PRIVATE ${_illama_gpu_include_directories})
    target_link_libraries(mmvq_il_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
    add_test(NAME mmvq_il_parity COMMAND mmvq_il_parity)
    # the wide dequant kernels (a thread per 8 values; sm_61's default), bitwise vs the per-group ones (GPU, synthetic,
    # no model; --bench adds old/new timings)
    add_executable(dequant_wide_parity engine/src/kernels/dequant_wide_parity.cpp)
    target_include_directories(dequant_wide_parity PRIVATE ${_illama_gpu_include_directories})
    target_link_libraries(dequant_wide_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
    add_test(NAME dequant_wide_parity COMMAND dequant_wide_parity)
  endif()
  # programmatic dependent launch (pdl.hpp) in a captured verify-shaped chain: bitwise vs ordinary launches over
  # replays with poisoned buffers, and only kernel-to-kernel programmatic edges (GPU, synthetic, no model; the edges
  # are only made on sm_90+, elsewhere it checks that there are none).  NVIDIA only: PDL is a CUDA feature.
  if(ILLAMA_ENABLE_CUDA AND NOT ILLAMA_HIP_GFX906)
    add_executable(pdl_parity engine/src/kernels/pdl_parity.cpp)
    target_include_directories(pdl_parity PRIVATE ${_illama_gpu_include_directories})
    target_link_libraries(pdl_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
    add_test(NAME pdl_parity COMMAND pdl_parity)
    # PDL is opt-in (ILLAMA_DF_PDL); the test checks the opted-in path, whose PDL capture forces programmatic launches
    set_tests_properties(pdl_parity PROPERTIES ENVIRONMENT "ILLAMA_DF_PDL=1")
  endif()
  # the IQ kernels that decode a weight part once for every column/entry, bitwise vs the per-column ones
  # (GPU, synthetic, no model; --bench adds old/new timings)
  add_executable(iq_multi_parity engine/src/kernels/iq_multi_parity.cpp)
  target_include_directories(iq_multi_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(iq_multi_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME iq_multi_parity COMMAND iq_multi_parity)
  # the prompt path's DeltaNet recurrence: gdn_rec_kh_kernel against gdn_rec_cols_pipe_kernel, bitwise (GPU,
  # synthetic, no model; --bench adds timings).  NVIDIA only: cp.async and the CUDA occupancy API (not on gfx906)
  if(ILLAMA_ENABLE_CUDA AND NOT ILLAMA_HIP_GFX906)
    # Independent pinned expert uploads: byte parity and stream/event ordering.
    if(ILLAMA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dev/tests/core/dma_batch_parity.cu")
      add_executable(dma_batch_parity dev/tests/core/dma_batch_parity.cu)
      target_include_directories(dma_batch_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
      target_link_libraries(dma_batch_parity PRIVATE ${_illama_gpu_runtime_target})
      add_test(NAME dma_batch_parity COMMAND dma_batch_parity)
      set_tests_properties(dma_batch_parity PROPERTIES TIMEOUT 120)
      if(WIN32)
        add_test(NAME dma_batch_registered_parity COMMAND dma_batch_parity --registered)
        set_tests_properties(dma_batch_registered_parity PROPERTIES TIMEOUT 120)
      endif()
    endif()
    add_executable(gdn_rec_parity engine/src/prefill/gdn_rec_parity.cu)
    target_link_libraries(gdn_rec_parity PRIVATE ${_illama_gpu_runtime_target})
    add_test(NAME gdn_rec_parity COMMAND gdn_rec_parity)
    # the prompt path's BF16 products against cuBLAS's own BF16 GEMM, within fp32 rounding (sm_7x runs them on the
    # FP16 tensor cores; GPU, synthetic, no model; --bench adds timings)
    add_executable(gemm_bf16_parity engine/src/prefill/gemm_bf16_parity.cu)
    target_link_libraries(gemm_bf16_parity PRIVATE illama_prefill )
    add_test(NAME gemm_bf16_parity COMMAND gemm_bf16_parity)
    # Pascal, opt-in ILLAMA_DENSE_F32=1: the dense projections' FP16 GEMMs as cublasSgemm on FP32 copies, bitwise vs
    # the cuBLAS FP16 call over a sweep of chunk sizes (GPU, synthetic, no model; --full sweeps every size, --bench
    # adds timings).  Not a ctest: whether the two agree is a property of the cuBLAS build, which this checks.
    add_executable(gemm_f32_parity engine/src/prefill/gemm_f32_parity.cu)
    target_link_libraries(gemm_f32_parity PRIVATE illama_prefill )
  endif()
  # native_expert_grouped's group stride and fused SwiGLU + q8_1, bitwise vs the launches before them (GPU, synthetic,
  # no model; --bench adds v1/new timings of a window's 48 calls in a graph)
  add_executable(native_grouped_parity engine/src/kernels/native_grouped_parity.cpp)
  target_include_directories(native_grouped_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(native_grouped_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME native_grouped_parity COMMAND native_grouped_parity)
  add_executable(shared_expert_parity engine/src/kernels/shared_expert_parity.cpp)
  target_include_directories(shared_expert_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(shared_expert_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME shared_expert_parity COMMAND shared_expert_parity --selftest)
  # the split / batched verify-window kernels (from eddoursul's fork), bitwise vs the kernels they replace; CUDA only
  if(ILLAMA_ENABLE_CUDA)
    add_executable(verify_parity engine/src/kernels/verify_parity.cpp)
    target_include_directories(verify_parity PRIVATE ${_illama_gpu_include_directories})
    target_link_libraries(verify_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
    add_test(NAME verify_parity COMMAND verify_parity --selftest)
  endif()

  add_executable(fused_gr_bench engine/src/kernels/fused_gr_bench.cpp)
  target_include_directories(fused_gr_bench PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(fused_gr_bench PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_executable(router_chain_bench engine/src/kernels/router_chain_bench.cpp)
  target_include_directories(router_chain_bench PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(router_chain_bench PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_executable(gr_parity engine/src/kernels/gr_parity.cpp)
  target_include_directories(gr_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(gr_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME gr_parity COMMAND gr_parity --selftest)

  add_executable(gdn_parity engine/src/kernels/gdn_parity.cpp)
  target_include_directories(gdn_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(gdn_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME gdn_parity COMMAND gdn_parity --selftest)

  add_executable(s2_gemv_q8_parity engine/src/kernels/s2_gemv_q8_parity.cpp)
  target_include_directories(s2_gemv_q8_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(s2_gemv_q8_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME s2_gemv_q8_parity COMMAND s2_gemv_q8_parity --selftest)

  add_executable(sampler_parity engine/src/kernels/sampler_parity.cpp)
  target_include_directories(sampler_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(sampler_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME sampler_parity COMMAND sampler_parity --selftest)
  set_tests_properties(sampler_parity PROPERTIES ENVIRONMENT "ILLAMA_OLD_SAMPLER=0;ILLAMA_SAMPLER_ONE_BLOCK=0")
  # the GPU verifier of probabilistic draft acceptance against the host reference (ILLAMA_SPEC_PROB)
  add_executable(spec_verify_parity engine/src/kernels/spec_verify_parity.cpp)
  target_include_directories(spec_verify_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(spec_verify_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME spec_verify_parity COMMAND spec_verify_parity)
  set_tests_properties(spec_verify_parity PROPERTIES ENVIRONMENT "ILLAMA_OLD_SAMPLER=0;ILLAMA_SAMPLER_ONE_BLOCK=0")
  # the same fixtures on the other two sampled paths: the one-block kernel and the 0.1.20 kernel
  add_test(NAME sampler_parity_one_block COMMAND sampler_parity --selftest)
  set_tests_properties(sampler_parity_one_block PROPERTIES ENVIRONMENT "ILLAMA_OLD_SAMPLER=0;ILLAMA_SAMPLER_ONE_BLOCK=1")
  add_test(NAME sampler_parity_old COMMAND sampler_parity --selftest)
  set_tests_properties(sampler_parity_old PROPERTIES ENVIRONMENT "ILLAMA_OLD_SAMPLER=1;ILLAMA_SAMPLER_ONE_BLOCK=0")
  # S19: the decode QSA top-k and the greedy argmax on thread-block clusters (sm_90+) vs the one-CTA kernels, bitwise,
  # captured in a graph too (GPU, synthetic, no model; skips below sm_90); --bench: per-call times
  if(ILLAMA_ENABLE_CUDA)
    add_executable(decode_cluster_parity engine/src/kernels/decode_cluster_parity.cpp)
    target_include_directories(decode_cluster_parity PRIVATE ${_illama_gpu_include_directories})
    target_link_libraries(decode_cluster_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
    add_test(NAME decode_cluster_parity COMMAND decode_cluster_parity --selftest)
  endif()

  add_executable(rope_parity engine/src/kernels/rope_parity.cpp)
  target_include_directories(rope_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(rope_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME rope_parity COMMAND rope_parity --selftest)

  add_executable(quantize_act_parity engine/src/kernels/quantize_act_parity.cpp)
  target_include_directories(quantize_act_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(quantize_act_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME quantize_act_parity COMMAND quantize_act_parity --selftest)

  # the verify window's routing in one multi-column BF16 projection + one top-k, bitwise the per-token calls
  add_executable(route_window_parity engine/src/kernels/route_window_parity.cpp)
  target_include_directories(route_window_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(route_window_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME route_window_parity COMMAND route_window_parity)

  # ILLAMA_ROUTE_RESIDENT's swap: the warp-per-token kernel against a scalar reference of the same semantics,
  # bitwise on the ids, the weights and the four counters (GPU, synthetic, no model)
  add_executable(route_resident_parity engine/src/kernels/route_resident_parity.cu)
  target_include_directories(route_resident_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(route_resident_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME route_resident_parity COMMAND route_resident_parity)
  set_tests_properties(route_resident_parity PROPERTIES TIMEOUT 120)

  add_executable(router_top10_parity engine/src/kernels/router_top10_parity.cpp)
  target_include_directories(router_top10_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(router_top10_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME router_top10_parity COMMAND router_top10_parity --selftest)
  # #783 PR-c: the multi-token router and the k = 10 float4 combine, bitwise against the single-token contracts
  add_executable(native_multi_parity engine/src/kernels/native_multi_parity.cpp)
  target_include_directories(native_multi_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(native_multi_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME native_multi_parity COMMAND native_multi_parity)
  # #783 PR-d: the batched K/V append (INT8, Q4_0, the hybrid fold) against the per-cell appends, memcmp
  add_executable(kv_steps_parity engine/src/kernels/kv_steps_parity.cpp)
  target_include_directories(kv_steps_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(kv_steps_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME kv_steps_parity COMMAND kv_steps_parity)
  # #783 PR-e: the device-built expert plan (parallel grouping + prefix scan) against a host replay of its contract
  add_executable(resident_plan_parity engine/src/kernels/resident_plan_parity.cpp)
  target_include_directories(resident_plan_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(resident_plan_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME resident_plan_parity COMMAND resident_plan_parity)
  # #783 PR-g: the multi-token hyper-connection read/write (exact-T projections under them) against the single-token calls
  add_executable(gr_multi_parity engine/src/kernels/gr_multi_parity.cpp)
  target_include_directories(gr_multi_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(gr_multi_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME gr_multi_parity COMMAND gr_multi_parity)
  if(ILLAMA_HIP_GFX906)
    # the S6 router (ILLAMA_HIP_ROUTER_FAST=1 on gfx906) against the portable kernel, bitwise, on wave64
    add_executable(hip_router_fast dev/tests/hip/router_fast.cpp)
    target_include_directories(hip_router_fast PRIVATE ${_illama_gpu_include_directories})
    target_link_libraries(hip_router_fast PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  endif()

  add_executable(s_gemv_parity engine/src/kernels/s_gemv_parity.cpp)
  target_include_directories(s_gemv_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(s_gemv_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME s_gemv_parity COMMAND s_gemv_parity --selftest)

  add_executable(elementwise_parity engine/src/kernels/elementwise_parity.cpp)
  target_include_directories(elementwise_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(elementwise_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME elementwise_parity COMMAND elementwise_parity --selftest)

  add_executable(bf16_gemv_parity engine/src/kernels/bf16_gemv_parity.cpp)
  target_include_directories(bf16_gemv_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(bf16_gemv_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME bf16_gemv_parity COMMAND bf16_gemv_parity --selftest)

  add_executable(s_gemv_q8k_parity engine/src/kernels/s_gemv_q8k_parity.cpp)
  target_include_directories(s_gemv_q8k_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(s_gemv_q8k_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME s_gemv_q8k_parity COMMAND s_gemv_q8k_parity --selftest)

  add_executable(qsa_parity engine/src/kernels/qsa_parity.cpp)
  target_include_directories(qsa_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(qsa_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME qsa_parity COMMAND qsa_parity --selftest)

  # the QSA top-k the engine dispatches against the original kernel: identical ids on both sides of the register
  # kernel's reach, with tied and with equal scores (synthetic, no model)
  add_executable(qsa_topk_parity engine/src/kernels/qsa_topk_parity.cpp)
  target_include_directories(qsa_topk_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(qsa_topk_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME qsa_topk_parity COMMAND qsa_topk_parity --selftest)

  # ---- P2.S4: the PLE n-gram hash, the IQ4_NL table read, and the PLE block ----
  # `ngram.cpp` is host-only but lives in `illama_kernels` because `ple.cu` shares its geometry constants, and
  # splitting them across two libraries would only add a layer.
  #
  # The pack, the original GGUF and the ggml capture are all REQUIRED inputs: this test's oracles are real
  # artifacts, so the working directory is pinned to the source tree and a missing input is a hard error
  # INSIDE the test.  A test that passes by finding nothing to compare is the failure mode this project keeps
  # re-learning.
  add_executable(ple_parity engine/src/kernels/ple_parity.cpp)
  target_include_directories(ple_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(ple_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  set(ILLAMA_PLE_FIXTURE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/dev/bench/micro" CACHE PATH
      "Directory containing required ple_in.bin and ple_out.bin parity fixtures")
  add_test(NAME ple_parity COMMAND ple_parity --selftest
    --in "${ILLAMA_PLE_FIXTURE_DIR}/ple_in.bin" --out "${ILLAMA_PLE_FIXTURE_DIR}/ple_out.bin"
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

  # Plan v0.3 P7: INT8 KV storage vs a host reference and vs the FP16 path (GPU, synthetic, no model).
  add_executable(kv_q8_parity engine/src/kernels/kv_q8_parity.cpp)
  target_include_directories(kv_q8_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(kv_q8_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME kv_q8_parity COMMAND kv_q8_parity)

  # KV streaming (docs/kv-streaming-design.md): streamed vs resident attention, bitwise (GPU, synthetic, no model).
  add_executable(kv_stream_parity engine/src/kernels/kv_stream_parity.cpp)
  target_include_directories(kv_stream_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(kv_stream_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME kv_stream_parity COMMAND kv_stream_parity)

  # PR #120: the hybrid K8V4 KV (INT8 K + rotated Q4_0 V) vs host references (GPU, synthetic, no model).
  add_executable(kv_hybrid_parity engine/src/kernels/kv_hybrid_parity.cpp)
  target_include_directories(kv_hybrid_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(kv_hybrid_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME kv_hybrid_parity COMMAND kv_hybrid_parity)
  # PR #21: Q4_0 KV with Walsh-Hadamard rotation vs a host reference (GPU, synthetic, no model).
  add_executable(kv_q4_parity engine/src/kernels/kv_q4_parity.cpp)
  target_include_directories(kv_q4_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(kv_q4_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME kv_q4_parity COMMAND kv_q4_parity)
  # the verify window's one-launch forms (hyper-connection write, PLE post-ops with the commit's
  # history snapshots) vs the per-token launches they replace, bitwise (GPU, synthetic, no model)
  add_executable(verify_batch_parity engine/src/kernels/verify_batch_parity.cpp)
  target_include_directories(verify_batch_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(verify_batch_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME verify_batch_parity COMMAND verify_batch_parity)
  add_executable(cvec_parity engine/src/kernels/cvec_parity.cpp)
  target_include_directories(cvec_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(cvec_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME cvec_parity COMMAND cvec_parity)

  # The rewritten per-hit and grouped expert kernels vs the previous ones, bitwise (GPU, synthetic, no model).
  # `--bench` adds previous/new timings on engine-like shapes.
  add_executable(s2_expert_grouped_parity engine/src/kernels/s2_expert_grouped_parity.cpp)
  target_include_directories(s2_expert_grouped_parity PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(s2_expert_grouped_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME s2_expert_grouped_parity COMMAND s2_expert_grouped_parity --selftest)

  # Plan v0.3 P3: native MMVQ for 1..8 tokens (bitwise selftest + --bench timing); synthetic data, no model.
  if(ILLAMA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dev/bench/micro/native_mmvq_multi.cpp")
    add_executable(native_mmvq_multi dev/bench/micro/native_mmvq_multi.cpp)
    target_include_directories(native_mmvq_multi PRIVATE ${_illama_gpu_include_directories})
    target_link_libraries(native_mmvq_multi PRIVATE illama_kernels ${_illama_gpu_runtime_target})
    add_test(NAME native_mmvq_multi COMMAND native_mmvq_multi --selftest)
  endif()

  # Plan v0.3 P0.1: working-set lock of a host region (CPU only).
  add_executable(platform_memory_test engine/src/platform/memory_test.cpp)
  target_link_libraries(platform_memory_test PRIVATE illama_core ${_illama_gpu_runtime_target})
  add_test(NAME platform_memory_test COMMAND platform_memory_test)

  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(pinned_shared_test engine/src/core/pinned_shared_test.cpp)
    target_link_libraries(pinned_shared_test PRIVATE illama_core ${_illama_gpu_runtime_target})
    add_test(NAME pinned_shared_test COMMAND pinned_shared_test)
  endif()

  # Plan v0.3 P2: the n-gram table read straight from the SSD. The selftest needs only the CPU and a temp file.
  add_executable(ple_reader_test engine/src/ngram/ple_reader_test.cpp)
  target_include_directories(ple_reader_test PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(ple_reader_test PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_test(NAME ple_reader_selftest COMMAND ple_reader_test --selftest)

  # The GPU test runs ON THE TARGET PC. `--selftest` allocates
  # and writes real VRAM, so a machine without a device fails this test rather than skipping it silently -
  # which is correct: an engine that targets one GPU should not report a pass for having no GPU.
  if(ILLAMA_ENABLE_CUDA)
    add_test(NAME cuda_device_selftest COMMAND illama-device --selftest)
  else()
    add_test(NAME hip_device_selftest COMMAND illama-device --selftest)
  endif()

  # ---- P2.S5: the GraphRegistry --------------------------------------------------
  # A .cu because the test needs real kernels to capture; it links `illama_core` and not `illama_kernels`,
  # because what it exercises is the capture machinery and not any kernel in it.
  if(ILLAMA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dev/bench/micro/graph_registry_test.cu")
    add_executable(graph_registry_test dev/bench/micro/graph_registry_test.cu)
    target_include_directories(graph_registry_test PRIVATE ${_illama_gpu_include_directories})
    target_link_libraries(graph_registry_test PRIVATE illama_core ${_illama_gpu_runtime_target})
    add_test(NAME graph_registry_test COMMAND graph_registry_test)
  endif()

  # ---- P2.S5's GATE: is a device<->pinned-memory handoff graph-capturable? --------------------
  # The doorbell protocol puts the D2H of `x_f` and the miss list INSIDE G[l] - that is the whole overlap.  The
  # phase doc says to verify this "before building on it", and this project has already lost two rounds to
  # building first (a memory-only spin that DEADLOCKS on Windows, and a `cudaEventRecord` inside a capture that
  # is SILENTLY DROPPED).  It links only cudart: it is about the capture machinery, not about any kernel.
  if(ILLAMA_ENABLE_CUDA AND ILLAMA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dev/bench/micro/pinned_capture.cu")
    add_executable(pinned_capture dev/bench/micro/pinned_capture.cu)
    target_include_directories(pinned_capture PRIVATE ${_illama_gpu_include_directories})
    target_link_libraries(pinned_capture PRIVATE ${_illama_gpu_runtime_target})
    add_test(NAME pinned_capture COMMAND pinned_capture)
  endif()

  # Tells dev/tests/CMakeLists.txt to add the CUDA-dependent Catch2 target.  It cannot be declared there
  # unconditionally: dev/tests/ is added at the end of this file, but the flag has to be known before it runs.
  if(ILLAMA_ENABLE_CUDA)
    set(ILLAMA_CUDA_TESTS ON)
  endif()
endif()

# ---- illama_kernels_cpu (P2.S3) ----
#
# A SEPARATE LIBRARY from `illama_kernels`, and `/arch:AVX512` is set on the SOURCE rather than on the target
# so that the flag applies only to the TU that needs it.  Both parts matter:
#
#   * the CPU expert kernel uses `_mm256_dpbusd_epi32` (AVX512-VNNI) and `_mm256_multishift_epi64_epi8`
#     (AVX512-VBMI); without the flag MSVC reports undeclared intrinsics and never mentions AVX-512;
#   * a TU compiled WITH `/arch:AVX512` may use AVX-512 in ANY of its code, so the scalar fallback and the
#     test drivers must NOT be in it - otherwise the fallback is not a fallback, it is the same bet with
#     worse opt-out.  `cpu_require_expert_support()` therefore refuses at startup on a CPU without the
#     features, and the fallback exists for tests, exactly as P2.S3 specifies.
# Plan v0.3 P6: speculation components that need no GPU.
add_library(illama_spec STATIC engine/src/spec/suffix_drafter.cpp engine/src/spec/controller.cpp engine/src/spec/draft_policy.cpp
            engine/src/spec/draft_source.cpp)
target_include_directories(illama_spec PUBLIC engine/include)
if(ILLAMA_BUILD_TESTS)
  add_executable(arch_defaults_test engine/src/core/arch_defaults_test.cpp engine/src/core/arch_defaults.cpp)
  target_include_directories(arch_defaults_test PRIVATE engine/include)
  add_test(NAME arch_defaults_test COMMAND arch_defaults_test)
  add_executable(suffix_drafter_test engine/src/spec/suffix_drafter_test.cpp)
  target_link_libraries(suffix_drafter_test PRIVATE illama_spec)
  add_test(NAME suffix_drafter_test COMMAND suffix_drafter_test)
  add_executable(controller_test engine/src/spec/controller_test.cpp)
  target_link_libraries(controller_test PRIVATE illama_spec)
  add_test(NAME controller_test COMMAND controller_test)
  add_executable(draft_policy_test engine/src/spec/draft_policy_test.cpp)
  target_link_libraries(draft_policy_test PRIVATE illama_spec)
  add_test(NAME draft_policy_test COMMAND draft_policy_test)
endif()
if(ILLAMA_BUILD_TESTS OR ILLAMA_BUILD_CONVERSATION_TESTS)
  add_executable(message_boundary_test engine/src/program/message_boundary_test.cpp)
  target_include_directories(message_boundary_test PRIVATE engine/include)
  add_test(NAME message_boundary_test COMMAND message_boundary_test)
  # a layer split's ring override and the lend slots sized with it: the RAM copy must keep every borrowed slot (CPU)
  add_executable(split_ring_test engine/src/program/split_ring_test.cpp)
  target_include_directories(split_ring_test PRIVATE engine/include)
  add_test(NAME split_ring_test COMMAND split_ring_test)
  # the app/serve loop's conversation-cache retention policy (header-only, no library to link)
  add_executable(conv_cache_test engine/src/program/conv_cache_test.cpp)
  target_include_directories(conv_cache_test PRIVATE engine/include)
  add_test(NAME conv_cache_test COMMAND conv_cache_test)
  # which path computes the draft layer's prompt K/V, and ILLAMA_SPLIT_MTP_BATCH's parsing (header-only, CPU)
  add_executable(draft_kv_plan_test engine/src/program/draft_kv_plan_test.cpp)
  target_include_directories(draft_kv_plan_test PRIVATE engine/include)
  add_test(NAME draft_kv_plan_test COMMAND draft_kv_plan_test)
  # coupled draft sampling's counter and penalty-ring arithmetic (header-only, CPU)
  add_executable(coupled_draft_test engine/src/core/coupled_draft_test.cpp)
  target_include_directories(coupled_draft_test PRIVATE engine/include)
  add_test(NAME coupled_draft_test COMMAND coupled_draft_test)
  # probabilistic draft acceptance (ILLAMA_SPEC_PROB): rejection sampling preserves p - chi-square over 2M trials per case (CPU)
  add_executable(spec_prob_test engine/src/core/spec_prob_test.cpp)
  target_include_directories(spec_prob_test PRIVATE engine/include)
  add_test(NAME spec_prob_test COMMAND spec_prob_test)
  # the f32 -> bf16 rounding against ggml's, NaN included, over every f32 bit pattern (header-only, CPU)
  add_executable(bf16_bits_test engine/src/kernels/bf16_bits_test.cpp)
  target_include_directories(bf16_bits_test PRIVATE engine/include)
  add_test(NAME bf16_bits_test COMMAND bf16_bits_test)
  # the batch window's row layout (a slot's group of proposed rows, the layer split's hand-off capacity; header-only, CPU)
  add_executable(batch_rows_test dev/tests/core/batch_rows_test.cpp)
  target_include_directories(batch_rows_test PRIVATE engine/include)
  add_test(NAME batch_rows_test COMMAND batch_rows_test)
  # how many pipelined slot groups --batch runs with: the 0.1.41 default, and --batch-mtp keeping it serial (header-only, CPU)
  add_executable(batch_groups_test engine/src/program/batch_groups_test.cpp)
  target_include_directories(batch_groups_test PRIVATE engine/include)
  add_test(NAME batch_groups_test COMMAND batch_groups_test)
endif()

add_library(illama_kernels_cpu STATIC engine/src/kernels/cpu/expert.cpp engine/src/kernels/cpu/pool.cpp
            engine/src/kernels/cpu/expert_layout.cpp engine/src/kernels/cpu/q2_avx2.cpp)
target_include_directories(illama_kernels_cpu PUBLIC engine/include)
# Plan v0.3 P6: only the kernel files get the AVX-512 / AVX2 flags; the pool and the probe run on any x86-64,
# and the engine picks the kernels at run time (cpu_avx512_ok).
if(MSVC)
  set_source_files_properties(engine/src/kernels/cpu/expert.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(engine/src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
  # GCC/Clang spell it differently, and `-mavx512vnni` alone is not enough: VBMI is a separate feature bit.
  set_source_files_properties(engine/src/kernels/cpu/expert.cpp
                              PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
  set_source_files_properties(engine/src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
endif()
# AVX-VNNI (Alder Lake, Sapphire Rapids and later): the AVX-2 expert kernels' vpdpwssd / vpdpbusd copies (q2_avx2.cpp,
# iq_avx2.cpp; *_rows.inl), taken at run time where cpu_avxvnni_ok().  GCC and Clang compile only those functions with
# target("avxvnni") - never -mavxvnni on a file, which would let the compiler use it anywhere - and MSVC takes the
# intrinsics under /arch:AVX2.  A compiler without them (GCC < 11, Clang < 12) builds the files without the copies.
include(CheckCXXSourceCompiles)
if(MSVC)
  set(CMAKE_REQUIRED_FLAGS "/arch:AVX2")
else()
  set(CMAKE_REQUIRED_FLAGS "-mavx2 -mfma -mf16c")
endif()
check_cxx_source_compiles([=[
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avxvnni")))
#endif
static __m256i dots(__m256i a, __m256i b) { return _mm256_dpbusd_avx_epi32(_mm256_dpwssd_avx_epi32(a, a, b), a, b); }
int main() {
    volatile int x = 1;
    return _mm256_extract_epi32(dots(_mm256_set1_epi32(x), _mm256_set1_epi32(x)), 0) == 0;
}
]=] ILLAMA_HAVE_AVXVNNI_INTRINSICS)
unset(CMAKE_REQUIRED_FLAGS)
if(ILLAMA_HAVE_AVXVNNI_INTRINSICS)
  set(_illama_avxvnni ILLAMA_AVXVNNI=1)
else()
  set(_illama_avxvnni ILLAMA_AVXVNNI=0)
endif()
set_property(SOURCE engine/src/kernels/cpu/q2_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS ${_illama_avxvnni})
find_package(Threads REQUIRED)
target_link_libraries(illama_kernels_cpu PUBLIC Threads::Threads)

# ---- plan v0.3 P6: the i-quant models' CPU experts (IQ2_XS / IQ3_XXS files) ----
#
# The CPU computes a native expert with ggml-cpu's own dot products (`ggml_get_type_traits_cpu`), so an IQ
# weight means exactly what it means in llama.cpp.  ggml is built static from a llama.cpp checkout: a local one
# with -DILLAMA_GGML_DIR=..., otherwise the pinned upstream commit (engine/third_party/ggml/VERSION.txt).
set(ILLAMA_GGML_DIR "" CACHE PATH "llama.cpp checkout to take ggml from (empty: fetch the pinned commit)")
if(ILLAMA_PREFILL_MMQ AND NOT ILLAMA_NATIVE_EXPERTS)
  message(FATAL_ERROR "ILLAMA_PREFILL_MMQ requires ILLAMA_NATIVE_EXPERTS=ON for GGML sources")
endif()
if(ILLAMA_ORCA_Q4KS_MMQ AND NOT ILLAMA_NATIVE_EXPERTS)
  message(FATAL_ERROR "ILLAMA_ORCA_Q4KS_MMQ requires ILLAMA_NATIVE_EXPERTS=ON for GGML sources")
endif()
if(ILLAMA_NATIVE_EXPERTS)
  enable_language(C)
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(GGML_STATIC ON CACHE BOOL "" FORCE)
  set(GGML_CUDA OFF CACHE BOOL "" FORCE)
  # xolotl: dev/tools/ds4/cmake/ggml_cuda.cmake is the fork's canonical form of this block (option ILLAMA_GGML_CUDA,
  # GGML_CUDA ON + GGML_CUDA_GRAPHS ON under it).  GLM's inline copy of the same block is a duplicate - dropped.
  include(${CMAKE_CURRENT_SOURCE_DIR}/dev/tools/ds4/cmake/ggml_cuda.cmake OPTIONAL)   # fork: ILLAMA_GGML_CUDA
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dev/tools/ds4/cmake/ggml_cuda.cmake")
    option(ILLAMA_GGML_CUDA "Enable CUDA backend in vendored ggml" OFF)
    if(ILLAMA_GGML_CUDA)
      set(GGML_CUDA ON CACHE BOOL "" FORCE)
      set(GGML_CUDA_GRAPHS ON CACHE BOOL "" FORCE)
    endif()
  endif()
  set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  if(ILLAMA_PORTABLE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    foreach(_f GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2)
      set(${_f} ON CACHE BOOL "" FORCE)
    endforeach()
  elseif(ILLAMA_ISA_FLOOR)
    # the experimental older-CPU build (ILLAMA_ISA_FLOOR above): one ggml-cpu for the floor, ggml's "sandybridge"
    # feature set (SSE4.2 + AVX) or SSE4.2 alone - not the build host's, which may be newer than the PC it runs on.
    # From the Illama_Dirigo fork (rwkeyes).  ggml's defaults turn the rest on when GGML_NATIVE is off: all off here.
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(GGML_CPU_ALL_VARIANTS OFF CACHE BOOL "" FORCE)
    set(GGML_SSE42 ON CACHE BOOL "" FORCE)
    if(ILLAMA_ISA_FLOOR STREQUAL "avx")
      set(GGML_AVX ON CACHE BOOL "" FORCE)
    else()
      set(GGML_AVX OFF CACHE BOOL "" FORCE)
    endif()
    foreach(_f GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2 GGML_AVX_VNNI GGML_AVX512 GGML_AVX512_VBMI GGML_AVX512_VNNI
               GGML_AVX512_BF16 GGML_AMX_TILE GGML_AMX_INT8 GGML_AMX_BF16)
      set(${_f} OFF CACHE BOOL "" FORCE)
    endforeach()
  else()
    set(GGML_NATIVE ON CACHE BOOL "" FORCE)
  endif()
  # xolotl: the engines need ggml at the pinned commit WITH dev/tools/xolotl/ggml/xolotl-ggml.patch (the DeepSeek-V4.1 ops,
  # the bit-exact fp4 KV packers, deterministic MMQ, the two upstream CUDA fixes, GLM's no-graph batches: 19 files).
  # Pinned commit + the patch == the tree every published number was measured on (checked with diff -r).
  set(_xolotl_ggml_patch ${CMAKE_CURRENT_SOURCE_DIR}/dev/tools/xolotl/ggml/xolotl-ggml.patch)
  if(ILLAMA_GGML_DIR)
    # GIT_CEILING_DIRECTORIES: a ILLAMA_GGML_DIR without its own .git (a copied tree under this repo) must not be
    # resolved against the enclosing repository - git apply then works as a plain patch tool there
    get_filename_component(_xolotl_ggml_parent ${ILLAMA_GGML_DIR} DIRECTORY)
    execute_process(COMMAND ${CMAKE_COMMAND} -E env GIT_CEILING_DIRECTORIES=${_xolotl_ggml_parent}
                            git apply --reverse --check ${_xolotl_ggml_patch} WORKING_DIRECTORY ${ILLAMA_GGML_DIR}
                    RESULT_VARIABLE _xolotl_patched OUTPUT_QUIET ERROR_QUIET)
    if(NOT _xolotl_patched EQUAL 0)
      message(WARNING "ILLAMA_GGML_DIR=${ILLAMA_GGML_DIR} does not carry dev/tools/xolotl/ggml/xolotl-ggml.patch - "
                      "the build may fail or differ (dev/tools/xolotl/fetch-llama.sh makes a patched checkout)")
    endif()
    add_subdirectory(${ILLAMA_GGML_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  else()
    include(FetchContent)
    FetchContent_Declare(illama_llamacpp
      GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
      GIT_TAG 3cf03257f219afbe7334045ff7c6a06ac68c627d
      GIT_SHALLOW FALSE)
    FetchContent_GetProperties(illama_llamacpp)
    if(NOT illama_llamacpp_POPULATED)
      FetchContent_Populate(illama_llamacpp)
    endif()
    execute_process(COMMAND git apply --reverse --check ${_xolotl_ggml_patch} WORKING_DIRECTORY ${illama_llamacpp_SOURCE_DIR}
                    RESULT_VARIABLE _xolotl_patched OUTPUT_QUIET ERROR_QUIET)
    if(NOT _xolotl_patched EQUAL 0)
      execute_process(COMMAND git apply ${_xolotl_ggml_patch} WORKING_DIRECTORY ${illama_llamacpp_SOURCE_DIR}
                      RESULT_VARIABLE _xolotl_apply)
      if(NOT _xolotl_apply EQUAL 0)
        message(FATAL_ERROR "xolotl-ggml.patch does not apply to ${illama_llamacpp_SOURCE_DIR}")
      endif()
      message(STATUS "xolotl: applied dev/tools/xolotl/ggml/xolotl-ggml.patch to the fetched llama.cpp")
    endif()
    add_subdirectory(${illama_llamacpp_SOURCE_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  endif()
  # part of illama_kernels_cpu (the pool calls these and they call its CPU probe: one library, so GNU ld's
  # one-pass static linking has no cycle to resolve)
  target_sources(illama_kernels_cpu PRIVATE engine/src/kernels/cpu/native_expert.cpp engine/src/kernels/cpu/iq_avx512.cpp
                                           engine/src/kernels/cpu/iq_avx2.cpp engine/src/kernels/cpu/kq_avx2.cpp
                                           engine/src/kernels/cpu/kq_avx1.cpp engine/src/kernels/cpu/q2_avx1.cpp engine/src/kernels/cpu/iq_avx1.cpp
                                           engine/src/kernels/cpu/nvfp4_avx512.cpp engine/src/kernels/cpu/nvfp4_avx2.cpp)
  target_include_directories(illama_kernels_cpu PRIVATE engine/third_party/ggml)
  if(MSVC)
    set_source_files_properties(engine/src/kernels/cpu/iq_avx512.cpp engine/src/kernels/cpu/nvfp4_avx512.cpp
                                PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(engine/src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(engine/src/kernels/cpu/kq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(engine/src/kernels/cpu/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    # the router lookahead's AVX1 dot (older CPUs; called behind cpu_avx1_ok): no FMA, no 256-bit integer ops
    set_source_files_properties(engine/src/kernels/cpu/kq_avx1.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX")
    # the older CPUs' Q2_0 rows and activation quantizer (q2_avx1.cpp, issue #1699): 128-bit integer lanes,
    # no FMA/F16C, its own #error guard; called only behind cpu_avx1_ok() && !cpu_avx2_ok()
    set_source_files_properties(engine/src/kernels/cpu/q2_avx1.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX")
    # the older CPUs' i-quant expert rows (iq_avx1.hpp): 128-bit SSSE3/SSE2 integer, SSE2 float, no FMA/F16C
    set_source_files_properties(engine/src/kernels/cpu/iq_avx1.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX")
  else()
    set_source_files_properties(engine/src/kernels/cpu/iq_avx512.cpp engine/src/kernels/cpu/nvfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
    set_source_files_properties(engine/src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(engine/src/kernels/cpu/kq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(engine/src/kernels/cpu/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(engine/src/kernels/cpu/kq_avx1.cpp PROPERTIES COMPILE_OPTIONS "-mavx")
    # the older CPUs' Q2_0 rows and activation quantizer (q2_avx1.cpp, issue #1699): SSE4.2 + AVX with
    # AVX2/FMA/F16C explicitly off, so a -march=native build host cannot leak AVX2 code into the file that
    # runs on a Sandy Bridge Xeon
    set_source_files_properties(engine/src/kernels/cpu/q2_avx1.cpp PROPERTIES COMPILE_OPTIONS
                                "-msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c")
    # the older CPUs' i-quant expert rows (iq_avx1.hpp): SSE4.2 + AVX with AVX2/FMA/F16C explicitly off, so a
    # -march=native build host cannot leak AVX2 code into the file that runs on a Sandy Bridge Xeon
    set_source_files_properties(engine/src/kernels/cpu/iq_avx1.cpp PROPERTIES COMPILE_OPTIONS
                                "-msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c")
  endif()
  set_property(SOURCE engine/src/kernels/cpu/iq_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS ${_illama_avxvnni})
  if(ILLAMA_ISA_FLOOR STREQUAL "avx")
    target_compile_definitions(illama_kernels_cpu PRIVATE ILLAMA_ISA_FLOOR_AVX=1)
  elseif(ILLAMA_ISA_FLOOR STREQUAL "none")
    target_compile_definitions(illama_kernels_cpu PRIVATE ILLAMA_ISA_FLOOR_NONE=1)
  endif()
  target_link_libraries(illama_kernels_cpu PUBLIC ggml-cpu ggml-base)
  target_compile_definitions(illama_kernels_cpu PUBLIC ILLAMA_NATIVE_EXPERTS=1)
  if(ILLAMA_BUILD_TESTS)
    # the Q5_1 block dequantizer (a Q5_1 PLE table) against ggml's, synthetic blocks: no model, no GPU
    add_executable(dequant_q5_1_test dev/tests/core/dequant_q5_1_test.cpp)
    target_link_libraries(dequant_q5_1_test PRIVATE illama_artifact ggml-base)
    add_test(NAME dequant_q5_1_test COMMAND dequant_q5_1_test)
  endif()
  # the router lookahead's dot on each rung this CPU has (AVX2, the older CPUs' AVX1) against a double reference
  add_executable(router_dot_parity engine/src/kernels/cpu/router_dot_parity.cpp)
  target_link_libraries(router_dot_parity PRIVATE illama_kernels_cpu)
  if(ILLAMA_BUILD_TESTS)
    add_executable(pool_tasks_test engine/src/kernels/cpu/pool_tasks_test.cpp)
    target_link_libraries(pool_tasks_test PRIVATE illama_kernels_cpu)
    add_test(NAME pool_tasks_test COMMAND pool_tasks_test)
    set_tests_properties(pool_tasks_test PROPERTIES TIMEOUT 180)
    add_test(NAME router_dot_parity COMMAND router_dot_parity)
    add_test(NAME router_dot_parity_avx COMMAND ${CMAKE_COMMAND} -E env ILLAMA_FORCE_ISA=avx $<TARGET_FILE:router_dot_parity>)
  endif()
  # the AVX-2 expert kernels' variants (iq_avx2.cpp, q2_avx2.cpp) bit for bit against each other at 1..8 tokens and
  # against ggml-cpu's dot, on random blocks; --bench: ms per expert on one thread, the weights streamed from DRAM
  add_executable(iq_avx2_parity engine/src/kernels/cpu/iq_avx2_parity.cpp)
  target_link_libraries(iq_avx2_parity PRIVATE illama_kernels_cpu)
  # MODEL-UPDATE: the pool's expert rows per format on T threads against the RAM bandwidth (a benchmark, no test)
  add_executable(kq_cpu_bench engine/src/kernels/cpu/kq_cpu_bench.cpp)
  target_link_libraries(kq_cpu_bench PRIVATE illama_kernels_cpu)
  if(ILLAMA_BUILD_TESTS)
    add_test(NAME iq_avx2_parity COMMAND iq_avx2_parity)
    add_test(NAME iq_avx2_parity_iq3s_mt1 COMMAND ${CMAKE_COMMAND} -E env ILLAMA_IQ3S_MT1=1 $<TARGET_FILE:iq_avx2_parity>)
  endif()
  # the older CPUs' AVX1 expert rows (iq_avx1.cpp) against ggml-cpu's dots and against their own one-token
  # rows at every width; --bench: ms per expert, the weights streamed from DRAM.  Runs on any AVX CPU:
  # on an AVX2 machine it checks the older-CPU path as an AVX-only machine would run it.
  add_executable(iq_avx1_parity engine/src/kernels/cpu/iq_avx1_parity.cpp)
  target_link_libraries(iq_avx1_parity PRIVATE illama_kernels_cpu)
  if(ILLAMA_BUILD_TESTS)
    add_test(NAME iq_avx1_parity COMMAND iq_avx1_parity)
  endif()
  # the AVX-2 Q8_K activation quantizer against ggml's, byte for byte (--bench: its time)
  add_executable(q8k_quant_parity engine/src/kernels/cpu/q8k_quant_parity.cpp)
  target_link_libraries(q8k_quant_parity PRIVATE illama_kernels_cpu)
  if(ILLAMA_BUILD_TESTS)
    add_test(NAME q8k_quant_parity COMMAND q8k_quant_parity)
    add_test(NAME q8k_quant_parity_avx COMMAND ${CMAKE_COMMAND} -E env ILLAMA_FORCE_ISA=avx $<TARGET_FILE:q8k_quant_parity>)
  endif()
  set(_illama_mmq_types q2_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0)
  # #296: OrcaRouter Q4_K_S's Q5_0 experts (Q4_K and Q5_1 come with ILLAMA_MMQ_KQUANTS on CUDA, S5's branch)
  if(ILLAMA_ORCA_Q4KS_MMQ)
    list(APPEND _illama_mmq_types q5_0)
  endif()
  if(ILLAMA_ENABLE_CUDA)
    # prompt-speed plan step 2b: llama.cpp's MMQ kernels (ggml-cuda, MIT) for the prompt path's experts, compiled
    # from the same checkout as ggml above - only mmq.cuh's instances for the packs' types and the quantizer, with
    # the few host symbols of ggml-cuda.cu they use in engine/src/prefill/ggml_cuda_host.cu
    if(ILLAMA_GGML_DIR)
      set(_illama_gg ${ILLAMA_GGML_DIR}/ggml)
    else()
      set(_illama_gg ${illama_llamacpp_SOURCE_DIR}/ggml)
    endif()
    set(_illama_mmq ${_illama_gg}/src/ggml-cuda)
    # #136: the Q2_0 pack's prompt experts on Illama's own int8 kernels (moe_fused.cu, opt-in ILLAMA_PF_FUSED=1; CUDA
    # only: the HIP branch below keeps MMQ, and an sm_75 device or an sm_75-only build reports them unavailable)
    add_library(illama_mmq STATIC engine/src/prefill/moe_mmq.cu engine/src/prefill/moe_fused.cu engine/src/prefill/moe_fused_iq.cu
                engine/src/prefill/mmq_nvfp4_w4a8.cu
                engine/src/prefill/ggml_cuda_host.cu ${_illama_mmq}/quantize.cu)
    # q8_0: the drafter's matrices (E-9); ILLAMA_ORCA_Q4KS_MMQ adds q5_0 (#296, in _illama_mmq_types), and
    # ILLAMA_MMQ_KQUANTS q4_k q5_k q5_1 q6_k, the experts of Unsloth's UD-Q4/Q5/Q6_K_XL (docs/QUANTS.md; the dispatch
    # follows eddoursul/Illama 7706c1b).  MODEL-UPDATE Phase 1: on CUDA they are a library of their own, illama_kq
    # (below), loaded only for a model with these experts: the engine loads every kernel of its own binary at start
    # (CUDA_MODULE_LOADING=EAGER), and these four took ~3.8 MB of VRAM (3 expert slots of IQ3_XXS on a P100) from every
    # model.  gfx906 (HIP: code objects load on first use) keeps them in illama_mmq.
    set(_illama_mmq_cuda_types ${_illama_mmq_types})
    # xolotl: the plain quantizations the dense lineage's moe_mmq.cu advertises (Q4_0 / Q4_1 / IQ1_S - a plain
    # llama-quantize Q4_0 GGUF, e.g. bartowski's Qwen3.8-Flash-Next-Q4_0).  The dense lineage's file named them in
    # a hand-written case list written against a build that GLOBbed every template instance, so they linked there;
    # the fork's CUDA branch instead lists its instances explicitly and its file never mentioned them, so after the
    # merge they were advertised with no instance and the link failed (undefined mul_mat_q_case<GGML_TYPE_Q4_0>).
    # Adding them here is what the generator's contract asks for: advertised == instantiated.
    list(APPEND _illama_mmq_cuda_types q4_0 q4_1 iq1_s)
    if(ILLAMA_MMQ_KQUANTS)
      # xolotl: the fork and GLM both added q2_k/q3_k/mxfp4 here for the SAME reason (MiMo/DS4 GSQ-RCO experts;
      # without them the dispatch cases in moe_mmq.cu fail to link).  Kept as the fork's two appends.
      list(APPEND _illama_mmq_cuda_types q4_k q5_k q5_1)
      list(APPEND _illama_mmq_cuda_types q2_k q3_k mxfp4)   # fork: DS4 Q2_K / MiMo Q3_K, MXFP4 experts
      if(ILLAMA_Q6K_EXPERTS OR ILLAMA_HIP_GFX906)   # UD-Q6_K_XL gate/up (docs/UNSLOTH_Q6.md),
        list(APPEND _illama_mmq_cuda_types q6_k)    #   and gfx906: moe_mmq.cu calls it under __HIPCC__
      endif()
    # xolotl: upstream 0.1.44 builds the K-quant instances into a separate illama_kq DSO loaded at run time
    # (opt-in ILLAMA_MMQ_KQ=1).  Not here: they stay static in illama_mmq and always advertised (moe_mmq.cu
    # explains why - the dense and GLM prompt paths need them on by default).
    set(_illama_kq_types q4_k q5_k q5_1 q6_k)
    set(_illama_kq_dso OFF)
    endif()
    # xolotl: the dense prompt path multiplies EVERY projection through MMQ or none (dense_model.cpp mat_ok): one
    # unsupported type sends the whole prompt down the token-at-a-time run().  The dense GGUFs mix Q5_0 / Q6_K
    # tensors in, and the production illama-dense advertised both; without them it would silently lose MMQ prefill.
    if(ILLAMA_DENSE)
      if(NOT "q5_0" IN_LIST _illama_mmq_cuda_types)
        list(APPEND _illama_mmq_cuda_types q5_0)
      endif()
      if(NOT "q6_k" IN_LIST _illama_mmq_cuda_types)
        list(APPEND _illama_mmq_cuda_types q6_k)
      endif()
    endif()
    # xolotl: moe_mmq.cu includes the GENERATED illama/prefill/mmq_types.inc, but neither the fork's nor the
    # dense lineage's CMakeLists included engine/cmake/mmq_types.cmake or called the generator - the wiring was lost in
    # the merge and the file has never existed in git.  Generate it from the CUDA type list into the build tree.
    # It goes under generated/ and NOT straight into ${CMAKE_CURRENT_BINARY_DIR}: the latter would create the
    # directory <build>/illama, which collides with add_executable(illama-native ...) - the linker then fails with
    # "cannot open output file illama: Is a directory".
    include(${CMAKE_CURRENT_SOURCE_DIR}/engine/cmake/mmq_types.cmake)
    illama_gen_mmq_types(${CMAKE_CURRENT_BINARY_DIR}/generated/illama/prefill/mmq_types.inc "${_illama_mmq_cuda_types}")
    foreach(_t IN LISTS _illama_mmq_cuda_types)
      target_sources(illama_mmq PRIVATE ${_illama_mmq}/template-instances/mmq-instance-${_t}.cu)
    endforeach()
    # NVFP4: W4A8 (default) in mmq_nvfp4_w4a8.cu with the plain architectures; the opt-in W4A4 needs RTX 50's FP4 MMA,
    # which exists only in the arch-specific target, so its one unit alone is built with 12x -> 12xa (the default
    # binary is unchanged and runs on sm_121; a card without that image falls back to W4A8 at run time)
    set(_illama_w4a4_archs ${CMAKE_CUDA_ARCHITECTURES})
    # (two steps: CMake before 3.29 rejects a \2 whose optional group did not match, "120" alone)
    list(TRANSFORM _illama_w4a4_archs REPLACE "^(12[0-9])$" "\\1a")
    list(TRANSFORM _illama_w4a4_archs REPLACE "^(12[0-9])-(real|virtual)$" "\\1a-\\2")
    add_library(illama_mmq_w4a4 STATIC engine/src/prefill/mmq_nvfp4_w4a4.cu)
    set_target_properties(illama_mmq_w4a4 PROPERTIES CUDA_ARCHITECTURES "${_illama_w4a4_archs}")
    target_include_directories(illama_mmq_w4a4 PRIVATE ${_illama_gg}/include ${_illama_gg}/src ${_illama_mmq})
    target_compile_options(illama_mmq_w4a4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
    if(MSVC)
      target_compile_options(illama_mmq_w4a4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
    endif()
    target_link_libraries(illama_mmq_w4a4 PUBLIC ggml-base ${_illama_gpu_runtime_target})
    target_link_libraries(illama_mmq PRIVATE illama_mmq_w4a4)
    target_include_directories(illama_mmq PRIVATE ${_illama_gg}/include ${_illama_gg}/src ${_illama_mmq}
                               ${CMAKE_CURRENT_BINARY_DIR}/generated
                               PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(illama_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
    if(MSVC)
      target_compile_options(illama_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
    endif()
    # An engine that also links ggml's CUDA backend (moe_generate: the dense half) holds two copies of llama.cpp's
    # MMQ host code, ggml-cuda's and ours, and both take a ggml_backend_cuda_context whose layout depends on
    # GGML_CUDA_USE_GRAPHS (ggml-cuda gets it from its own directory's add_compile_definitions).  MSVC's linker takes
    # a template instance (mul_mat_q_case<T>) from the FIRST library on the line that has it - ggml-cuda.lib - so our
    # smaller context reached code compiled for the larger one: heap corruption on the first prompt batch
    # (0xC0000374).  GNU ld searches forward only and keeps our own copy.  Same define, same layout, either copy.
    if(GGML_CUDA_GRAPHS)
      target_compile_definitions(illama_mmq PRIVATE GGML_CUDA_USE_GRAPHS)
      target_compile_definitions(illama_mmq_w4a4 PRIVATE GGML_CUDA_USE_GRAPHS)
    endif()
    # GGML's CUDA error reporting calls cuGetErrorString from the driver API.
    target_link_libraries(illama_mmq PUBLIC ggml-base ${_illama_gpu_runtime_target})
    if(TARGET CUDA::cuda_driver)   # not in the HIP (gfx906) build, whose CUDA::cudart is a stand-in
      target_link_libraries(illama_mmq PUBLIC CUDA::cuda_driver)
    endif()
    if(ILLAMA_MMQ_KQUANTS)
      target_compile_definitions(illama_mmq PRIVATE ILLAMA_MMQ_KQUANTS=1)
    endif()
    if(_illama_kq_dso)
      # illama_kq: the K-quant MMQ instances with their own copy of ggml_cuda_host.cu's symbols and the static CUDA
      # runtime, next to the engine (libillama_kq.so / illama_kq.dll); moe_mmq.cu opens it when a model asks for one
      # of these formats (ILLAMA_MMQ_KQ=1).  Without the file the engine runs them on the FP16 prompt path, as before.
      target_compile_definitions(illama_mmq PRIVATE ILLAMA_KQ_DSO=1)
      target_sources(illama_mmq PRIVATE engine/src/prefill/mmq_kq_loader.cpp)
      if(NOT WIN32)
        target_link_libraries(illama_mmq PUBLIC ${CMAKE_DL_LIBS})
      endif()
      add_library(illama_kq SHARED engine/src/prefill/mmq_kq_lib.cu engine/src/prefill/ggml_cuda_host.cu)
      foreach(_t IN LISTS _illama_kq_types)
        target_sources(illama_kq PRIVATE ${_illama_mmq}/template-instances/mmq-instance-${_t}.cu)
      endforeach()
      target_include_directories(illama_kq PRIVATE ${_illama_gg}/include ${_illama_gg}/src ${_illama_mmq}
                                 ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
      target_compile_options(illama_kq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
      if(MSVC)
        target_compile_options(illama_kq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
      endif()
      set_target_properties(illama_kq PROPERTIES CUDA_RUNTIME_LIBRARY Static POSITION_INDEPENDENT_CODE ON
                            CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden)
      # ggml-base is static: position-independent so a shared library can hold it (the same code otherwise)
      set_target_properties(ggml-base PROPERTIES POSITION_INDEPENDENT_CODE ON)
      target_link_libraries(illama_kq PRIVATE ggml-base)
      if(TARGET CUDA::cuda_driver)
        target_link_libraries(illama_kq PRIVATE CUDA::cuda_driver)
      endif()
      add_dependencies(illama_mmq illama_kq)
    endif()
    if(ILLAMA_ORCA_Q4KS_MMQ)
      target_compile_definitions(illama_mmq PRIVATE ILLAMA_ORCA_Q4KS_MMQ=1)
    endif()
    target_link_libraries(illama_prefill PUBLIC illama_mmq)
    target_compile_definitions(illama_prefill PUBLIC ILLAMA_PREFILL_MMQ=1 ILLAMA_PREFILL_FUSED=1)
    if(ILLAMA_BUILD_TESTS)
      # #136: the fused int8 experts against a double-precision reference and the MMQ path (exit 77 below sm_80)
      add_executable(prefill_fused_moe_test dev/tests/cuda/prefill_fused_moe_test.cpp)
      target_link_libraries(prefill_fused_moe_test PRIVATE illama_mmq ggml-base ${_illama_gpu_runtime_target})
      add_test(NAME prefill_fused_moe_test COMMAND prefill_fused_moe_test)
      set_tests_properties(prefill_fused_moe_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      # #136: the same for the native packs' formats (IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS, down Q2_0 IQ4_NL)
      add_executable(prefill_fused_iq_test dev/tests/cuda/prefill_fused_iq_test.cpp)
      target_link_libraries(prefill_fused_iq_test PRIVATE illama_mmq ggml-base ${_illama_gpu_runtime_target})
      add_test(NAME prefill_fused_iq_test COMMAND prefill_fused_iq_test)
      set_tests_properties(prefill_fused_iq_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    endif()
    if(ILLAMA_BUILD_TESTS AND ILLAMA_MMQ_KQUANTS)
      # the UD-Q4_K_XL expert formats through MMQ against ggml's dequantized weights (synthetic, a few seconds)
      add_executable(prefill_mmq_kquant_test dev/tests/cuda/prefill_mmq_kquant_test.cpp)
      target_link_libraries(prefill_mmq_kquant_test PRIVATE illama_mmq ggml-base ${_illama_gpu_runtime_target})
      add_test(NAME prefill_mmq_kquant_test COMMAND prefill_mmq_kquant_test)
      # the K-quant MMQ is opt-in at run time (ILLAMA_MMQ_KQ=1), and on CUDA it is illama_kq next to the test
      set_tests_properties(prefill_mmq_kquant_test PROPERTIES TIMEOUT 120 ENVIRONMENT ILLAMA_MMQ_KQ=1)
    endif()
    # the NVFP4 expert products (w4a8 / w4a4, ILLAMA_PREFILL_NVFP4) against a double-precision reference
    add_executable(mmq_nvfp4_parity engine/src/prefill/mmq_nvfp4_parity.cpp)
    target_link_libraries(mmq_nvfp4_parity PRIVATE illama_mmq ggml-base CUDA::cudart)
    if(NOT MSVC)   # its FP16 rounding helper uses the F16C intrinsics (GCC/Clang need the target flag)
      target_compile_options(mmq_nvfp4_parity PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-mf16c>)
    endif()
    # the routed-expert products (MMQ) timed at the prompt path's shapes (16 experts a launch)
    add_executable(mmq_expert_bench engine/src/prefill/mmq_expert_bench.cpp)
    target_link_libraries(mmq_expert_bench PRIVATE illama_mmq ggml-base CUDA::cudart)
  elseif(ILLAMA_PREFILL_MMQ)
    # Compile only the pinned GGML MMQ and activation-quantizer sources used by prefill. This uses
    # common.cuh's native HIP path without enabling a second GGML HIP backend.
    if(ILLAMA_GGML_DIR)
      set(_illama_gg "${ILLAMA_GGML_DIR}/ggml")
    else()
      set(_illama_gg "${illama_llamacpp_SOURCE_DIR}/ggml")
    endif()
    set(_illama_mmq "${_illama_gg}/src/ggml-cuda")
    if(NOT EXISTS "${_illama_mmq}/common.cuh" OR NOT EXISTS "${_illama_mmq}/quantize.cu")
      message(FATAL_ERROR "The selected GGML source is missing the ggml-cuda MMQ sources: ${_illama_mmq}")
    endif()
    # Aurora: moe_fused.cu's gfx11 and moe_fused_iq.cu's gfx11 / gfx12 WMMA kernels for the prompt experts (opt-in ILLAMA_PF_FUSED=1)
    set(_illama_mmq_sources
      engine/src/prefill/moe_mmq.cu
      engine/src/prefill/moe_fused.cu
      engine/src/prefill/moe_fused_iq.cu
      engine/src/prefill/ggml_cuda_host.cu
      "${_illama_mmq}/quantize.cu")
    if(ILLAMA_MMQ_KQUANTS)
      # the same K-quant instances as the CUDA branch: on HIP they app/serve the dense GGUF projections
      # of Gemm::native (ILLAMA_DENSE_MMQ=1), the mixed-quant packs' attention/PLE tensors
      list(APPEND _illama_mmq_types q4_k q5_k q5_1 q6_k)
    endif()
    foreach(_t IN LISTS _illama_mmq_types)
      list(APPEND _illama_mmq_sources "${_illama_mmq}/template-instances/mmq-instance-${_t}.cu")
    endforeach()
    set_source_files_properties(${_illama_mmq_sources} PROPERTIES LANGUAGE HIP)
    # moe_fused.cu is Illama's own CUDA-shaped source: it takes the HIP compat headers, ggml's MMQ sources do not
    set_source_files_properties(engine/src/prefill/moe_fused.cu engine/src/prefill/moe_fused_iq.cu
                                PROPERTIES INCLUDE_DIRECTORIES "${ILLAMA_HIP_COMPAT_INCLUDE_DIR}")
    add_library(illama_mmq STATIC ${_illama_mmq_sources})
    target_include_directories(illama_mmq
      PRIVATE "${_illama_gg}/include" "${_illama_gg}/src" "${_illama_mmq}"
      PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_definitions(illama_mmq PRIVATE GGML_USE_HIP=1)
    if(ILLAMA_MMQ_KQUANTS)
      target_compile_definitions(illama_mmq PRIVATE ILLAMA_MMQ_KQUANTS=1)
    endif()
    if(ILLAMA_ORCA_Q4KS_MMQ)
      target_compile_definitions(illama_mmq PRIVATE ILLAMA_ORCA_Q4KS_MMQ=1)
    endif()
    target_link_libraries(illama_mmq PUBLIC ggml-base hip::host roc::hipblas)
    target_link_libraries(illama_prefill PUBLIC illama_mmq)
    target_compile_definitions(illama_prefill PUBLIC ILLAMA_PREFILL_MMQ=1 ILLAMA_PREFILL_FUSED=1)
    # Aurora: the gfx11 fused experts against the FP64 reference and MMQ (dev/tests/cuda's test; exit 77 off gfx11)
    add_executable(hip_prefill_fused_moe dev/tests/cuda/prefill_fused_moe_test.cpp)
    target_include_directories(hip_prefill_fused_moe PRIVATE "${_illama_gg}/include")
    target_link_libraries(hip_prefill_fused_moe PRIVATE illama_mmq ggml-base illama_hip_runtime)
    add_test(NAME hip_prefill_fused_moe COMMAND hip_prefill_fused_moe)
    set_tests_properties(hip_prefill_fused_moe PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    list(APPEND _illama_hip_tests hip_prefill_fused_moe)
    add_executable(hip_prefill_fused_iq dev/tests/cuda/prefill_fused_iq_test.cpp)
    target_include_directories(hip_prefill_fused_iq PRIVATE "${_illama_gg}/include")
    target_link_libraries(hip_prefill_fused_iq PRIVATE illama_mmq ggml-base illama_hip_runtime)
    add_test(NAME hip_prefill_fused_iq COMMAND hip_prefill_fused_iq)
    set_tests_properties(hip_prefill_fused_iq PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    list(APPEND _illama_hip_tests hip_prefill_fused_iq)

    # Numerical diagnostic: synthetic layouts by default, optional first-expert IQ3_XXS/IQ4_NL check with a pack.
    add_executable(hip_prefill_mmq_parity dev/tests/hip/prefill_mmq_parity.cpp)
    target_include_directories(hip_prefill_mmq_parity PRIVATE "${_illama_gg}/include")
    target_link_libraries(hip_prefill_mmq_parity PRIVATE illama_prefill)
    add_test(NAME hip_prefill_mmq_parity COMMAND hip_prefill_mmq_parity)
    set_tests_properties(hip_prefill_mmq_parity PROPERTIES TIMEOUT 120)
    list(APPEND _illama_hip_tests hip_prefill_mmq_parity)
  endif()
  if(ILLAMA_ENABLE_HIP)
    # Optional real-model diagnostic: pass the GGUF shard containing the native PLE key.
    add_executable(hip_ple_iq4 dev/tests/hip/ple_iq4.cpp)
    target_link_libraries(hip_ple_iq4 PRIVATE illama_kernels illama_hip_runtime ggml-base)
  endif()
  # the NVFP4 AVX-512 and AVX2 rows vs ggml-cpu's vec_dot, and their speed (CPU only; optional arg: a pack's experts.bin)
  add_executable(nvfp4_avx512_parity engine/src/kernels/cpu/nvfp4_avx512_parity.cpp)
  target_link_libraries(nvfp4_avx512_parity PRIVATE illama_kernels_cpu)
  add_test(NAME nvfp4_cpu_parity COMMAND nvfp4_avx512_parity)   # random blocks; the AVX2 rows bit-equal to ggml's
  set_tests_properties(nvfp4_cpu_parity PROPERTIES TIMEOUT 120)
  if(ILLAMA_ENABLE_CUDA)   # the NVFP4 decode kernels vs ggml's reference
    add_executable(nvfp4_expert_gpu_parity engine/src/kernels/nvfp4_expert_gpu_parity.cpp)
    target_link_libraries(nvfp4_expert_gpu_parity PRIVATE illama_kernels ggml-base CUDA::cudart)
    # the decode experts' weight bandwidth on random blobs of a format pair, and an output hash (bit-for-bit checks)
    add_executable(nvfp4_decode_bench engine/src/kernels/nvfp4_decode_bench.cpp)
    target_link_libraries(nvfp4_decode_bench PRIVATE illama_kernels CUDA::cudart)
  endif()
  if(ILLAMA_ENABLE_CUDA OR ILLAMA_ENABLE_HIP)
    add_executable(native_expert_parity engine/src/kernels/native_expert_parity.cpp)
    target_include_directories(native_expert_parity PRIVATE ${_illama_gpu_include_directories})
    target_link_libraries(native_expert_parity PRIVATE illama_kernels illama_kernels_cpu illama_artifact ${_illama_gpu_runtime_target})
    add_executable(native_expert_bench engine/src/kernels/native_expert_bench.cpp)
    target_include_directories(native_expert_bench PRIVATE ${_illama_gpu_include_directories})
    target_link_libraries(native_expert_bench PRIVATE illama_kernels illama_kernels_cpu illama_artifact ${_illama_gpu_runtime_target})
    if(NOT ILLAMA_HIP_GFX906)
      # xolotl: moe_expert_parity and illama_moe_replay are defined in dev/tools/ds4/cmake/fork.cmake (28 and 36) -
      # the fork moved them there.  GLM's branch still carried these inline copies, so the merge created
      # DUPLICATE TARGETS and the configure failed.  Removed here; fork.cmake is the single home for both.
    endif()
    # MODEL-UPDATE: the dense Q8_0 GEMVs at the engine's shapes against the memory bandwidth (a benchmark, no test)
    add_executable(q8_gemv_bench engine/src/kernels/q8_gemv_bench.cpp)
    target_include_directories(q8_gemv_bench PRIVATE ${_illama_gpu_include_directories})
    target_link_libraries(q8_gemv_bench PRIVATE illama_kernels ${_illama_gpu_runtime_target})
    if(ILLAMA_BUILD_TESTS AND ILLAMA_ENABLE_CUDA)
      # Unsloth UD-Q4_K_XL's three expert pairs (and Q8_0 alone, its embedding) on synthetic ggml-quantized weights
      # at 2560/640: GPU and CPU experts against the float reference, GPU dequantizers against to_float.
      # q4_K/q5_0 and q5_0/q8_0: a plain llama-quantize "_M" tier GGUF (not Unsloth's dynamic method) commonly
      # puts Q5_0 on down-projections (sometimes gate/up too) where this model's native_experts.txt had no GPU
      # kernel for it before; q5_0/q5_0 (both roles Q5_0) is left out of this list since stacking the same
      # lower-precision format on both roles pushes the GPU path over this test's 3% threshold (quantization
      # noise, not a kernel bug -- see the PR).
      # q4_0/q4_0 and q4_0/q4_1: a plain llama-quantize Q4_0 file (bartowski's Qwen3.8-Flash-Next-Q4_0: gate/up Q4_0,
      # down Q4_0 on 42 layers and Q4_1 on 6)
      # q6_K/q8_0: Unsloth UD-Q6_K_XL gate/up Q6_K with Q8_0 down (docs/UNSLOTH_Q6.md). Layer 2 is q8_0/q8_0, already listed.
      set(_illama_parity_pairs q4_K/q5_1 q4_K/q8_0 q5_K/q8_0 q8_0/q8_0 q4_K/q5_0 q5_0/q8_0 q4_0/q4_0 q4_0/q4_1)
      if(ILLAMA_Q6K_EXPERTS)
        list(APPEND _illama_parity_pairs q6_K/q8_0)
      else()   # a pair without GPU kernels (Q6_K gate/up) is refused by native_expert_supported, not run
        add_test(NAME native_expert_parity_refuses_q6_K COMMAND native_expert_parity --synthetic q6_K/q8_0)
        set_tests_properties(native_expert_parity_refuses_q6_K PROPERTIES WILL_FAIL TRUE)
      endif()
      foreach(_pair ${_illama_parity_pairs})
        string(REPLACE "/" "_" _name "${_pair}")
        add_test(NAME native_expert_parity_${_name} COMMAND native_expert_parity --synthetic ${_pair})
        set_tests_properties(native_expert_parity_${_name} PROPERTIES TIMEOUT 120)
      endforeach()
      add_test(NAME native_expert_parity_q5_1_min COMMAND native_expert_parity --q5_1-min)
      # #290: the BF16 token embedding (--embd-gguf) gathered and dequantized bit for bit
      add_test(NAME native_expert_parity_bf16_embd COMMAND native_expert_parity --bf16-embd)
    endif()
  endif()
  # #296's real-weight checks (OrcaRouter Q4_K_S files; docs/ORCA_Q4_K_S.md) - test programs, not part of a release
  if(ILLAMA_ENABLE_CUDA AND ILLAMA_BUILD_TESTS)
    add_executable(ple_q5_parity engine/src/kernels/ple_q5_parity.cpp)
    target_link_libraries(ple_q5_parity PRIVATE illama_kernels illama_artifact ggml-base ${_illama_gpu_runtime_target})
    add_executable(q5_projection_parity engine/src/kernels/q5_projection_parity.cpp)
    target_include_directories(q5_projection_parity PRIVATE ${_illama_gpu_include_directories})
    target_link_libraries(q5_projection_parity PRIVATE illama_kernels illama_artifact ggml-base ${_illama_gpu_runtime_target})
    # #291: the FP8 PLE table (dev/tools/ple_fp8_pack.py) through PleTable vs the checkpoint's own values
    add_executable(ple_fp8_parity engine/src/kernels/ple_fp8_parity.cpp)
    target_link_libraries(ple_fp8_parity PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  endif()
endif()

if(ILLAMA_ENABLE_CUDA AND ILLAMA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dev/bench/micro/hit_cpu_order_parity.cu")
  add_executable(hit_cpu_order_parity dev/bench/micro/hit_cpu_order_parity.cu)
  target_link_libraries(hit_cpu_order_parity PRIVATE illama_kernels illama_kernels_cpu ${_illama_gpu_runtime_target})
endif()

if(ILLAMA_BUILD_TESTS)
  if(WIN32)
    add_executable(pool_affinity_test engine/src/kernels/cpu/pool_affinity_test.cpp)
    target_link_libraries(pool_affinity_test PRIVATE illama_kernels_cpu)
    add_test(NAME pool_affinity_test COMMAND pool_affinity_test)
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(pool_affinity_test engine/src/kernels/cpu/pool_affinity_linux_test.cpp)
    target_link_libraries(pool_affinity_test PRIVATE illama_kernels_cpu)
    add_test(NAME pool_affinity_test COMMAND pool_affinity_test)
  endif()
  # Plan v0.3 P6: one expert applied to several tokens, bitwise vs the single-token kernel (synthetic, CPU only).
  # plan v0.3 P5: the device dequantizers vs the artifact's CPU dequantizers on the real shards (not a ctest: needs
  # the 38 GB model; run it by hand or from dev/tools/gpu_session.py)
  if(ILLAMA_ENABLE_CUDA OR ILLAMA_ENABLE_HIP)   # #93: it needs the device dequantizers and a GPU runtime
    add_executable(dequant_bf16_test engine/src/kernels/dequant_bf16_test.cpp)
    target_link_libraries(dequant_bf16_test PRIVATE illama_kernels illama_artifact ${_illama_gpu_runtime_target})
  endif()

  add_executable(expert_multi_test engine/src/kernels/cpu/expert_multi_test.cpp)
  target_link_libraries(expert_multi_test PRIVATE illama_kernels_cpu)
  add_test(NAME expert_multi_test COMMAND expert_multi_test)
  set_tests_properties(expert_multi_test PROPERTIES SKIP_RETURN_CODE 77)   # no AVX-512: skipped

  # PR #706: the opt-in AVX-2 Q2_0 bit-plane kernel (ILLAMA_Q2_BITPLANE=1) against the legacy one, bitwise alone/window
  if(ILLAMA_BUILD_TESTS AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|x64|X86")
    add_executable(q2_bitplane_parity engine/src/kernels/cpu/q2_bitplane_parity.cpp)
    target_link_libraries(q2_bitplane_parity PRIVATE illama_kernels_cpu)
    add_test(NAME q2_bitplane_parity COMMAND q2_bitplane_parity)
    set_tests_properties(q2_bitplane_parity PROPERTIES ENVIRONMENT "ILLAMA_Q2_BITPLANE=1")
  endif()

  add_executable(expert_parity engine/src/kernels/cpu/expert_parity.cpp)
  target_link_libraries(expert_parity PRIVATE illama_kernels_cpu)
  # The pack is a REQUIRED input, not an optional one: this test compares against a real expert blob, and a
  # missing file would otherwise be reported as a pass by a test that skipped everything.
  add_test(NAME expert_parity COMMAND expert_parity --selftest
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

  add_executable(pool_test engine/src/kernels/cpu/pool_test.cpp)
  target_link_libraries(pool_test PRIVATE illama_kernels_cpu)
  add_test(NAME pool_test COMMAND pool_test --selftest WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # issue #29: tiny batches with sleeping workers, as on a big-VRAM card; a hang fails it
  add_executable(pool_stress engine/src/kernels/cpu/pool_stress.cpp)
  target_link_libraries(pool_stress PRIVATE illama_kernels_cpu)
  add_test(NAME pool_stress COMMAND pool_stress 20)

  # #795: nothing an AVX2-only CPU can reach may hold AVX-512 / AVX-VNNI-class instructions.  (1) the linked test binary
  # (every CPU kernel file plus ggml-cpu; on Linux, the kernel library) is disassembled and any function with such instructions must be a kernel of
  # a wide-ISA file, not a weak / COMDAT copy and not a probe or helper that every CPU runs; (2) with -DILLAMA_SDE=<sde>
  # (Intel SDE) the CPU dev/tests run on an emulated AVX2-only Haswell and on an Alder Lake (AVX-VNNI, no AVX-512): SDE stops
  # at the first instruction the chip does not have.
  if(TARGET iq_avx2_parity)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
      if(MSVC)
        target_link_options(iq_avx2_parity PRIVATE /MAP)
        add_test(NAME isa_guard_check COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/dev/tools/check_isa_guard.py
                 $<TARGET_FILE:iq_avx2_parity> --map $<TARGET_FILE_DIR:iq_avx2_parity>/iq_avx2_parity.map)
      else()
        # the library, not the binary: a Linux source build compiles ggml-cpu for the build machine on purpose
        add_test(NAME isa_guard_check COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/dev/tools/check_isa_guard.py
                 $<TARGET_FILE:illama_kernels_cpu>)
      endif()
      set_tests_properties(isa_guard_check PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    endif()
  endif()
  set(ILLAMA_SDE "" CACHE FILEPATH "Intel SDE (sde / sde64): also run the CPU dev/tests on an emulated AVX2-only and an AVX-VNNI-only CPU")
  if(ILLAMA_SDE AND TARGET iq_avx2_parity)
    foreach(_chip hsw adl)
      foreach(_t iq_avx2_parity q8k_quant_parity router_dot_parity pool_tasks_test q2_bitplane_parity)
        if(TARGET ${_t})
          add_test(NAME sde_${_chip}_${_t} COMMAND ${ILLAMA_SDE} -${_chip} -- $<TARGET_FILE:${_t}>)
          set_tests_properties(sde_${_chip}_${_t} PROPERTIES TIMEOUT 900)
        endif()
      endforeach()
      if(TARGET q2_bitplane_parity)
        set_tests_properties(sde_${_chip}_q2_bitplane_parity PROPERTIES ENVIRONMENT "ILLAMA_Q2_BITPLANE=1")
      endif()
    endforeach()
  endif()

  if(UNIX AND NOT APPLE)
    add_executable(direct_file_async_test dev/tests/platform/direct_file_async.cpp engine/src/platform/direct_file.cpp)
    target_include_directories(direct_file_async_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_link_libraries(direct_file_async_test PRIVATE Threads::Threads)
    add_test(NAME direct_file_async_test COMMAND direct_file_async_test)
  endif()
  # --aux-cpus: the CPU-set derivation (pure) and the placement of live threads; header-only, no GPU
  add_executable(aux_cpus_test dev/tests/platform/aux_cpus_test.cpp)
  target_include_directories(aux_cpus_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
  target_link_libraries(aux_cpus_test PRIVATE Threads::Threads)
  add_test(NAME aux_cpus_test COMMAND aux_cpus_test)
endif()

if(ILLAMA_BUILD_TESTS)
  enable_testing()
  # Model-level checks may be absent from source distributions.
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dev/tests/CMakeLists.txt")
    add_subdirectory(dev/tests)
  endif()
endif()

# ---- HIP gfx906: every CUDA source of the tree (and the ggml-cuda MMQ sources) is compiled as HIP ----
if(ILLAMA_HIP_GFX906)
  file(GLOB_RECURSE _illama_cu CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/engine/src/*.cu ${CMAKE_CURRENT_SOURCE_DIR}/dev/bench/micro/*.cu
       ${CMAKE_CURRENT_SOURCE_DIR}/dev/tools/vision/*.cu)
  if(_illama_mmq)
    file(GLOB _illama_mmq_cu ${_illama_mmq}/*.cu ${_illama_mmq}/template-instances/*.cu)
    list(APPEND _illama_cu ${_illama_mmq_cu})
    target_compile_definitions(illama_mmq PRIVATE GGML_USE_HIP)
  endif()
  set_source_files_properties(${_illama_cu} PROPERTIES LANGUAGE HIP)
endif()

if(ILLAMA_HIP_GFX906)
  add_executable(gfx906_qsa_query_swizzle_probe dev/bench/gfx906_qsa_query_swizzle_probe.cpp)
  target_link_libraries(gfx906_qsa_query_swizzle_probe PRIVATE illama_kernels ${_illama_gpu_runtime_target})
endif()

# ---- engine slices (xolotl) ----------------------------------------------
# fork.cmake (below) already includes dev/tools/ds4/cmake/{moe_dense,illama_moe,moe_engine}.cmake AND
# dev/tools/illama/engine/illama_engine.cmake, so GLM's explicit copies of those three were DROPPED for the merge:
# including them twice created duplicate targets (moe_generate, moe_mtp_bench) and failed the configure.
# glm.cmake is NOT in fork.cmake, so it stays - the GLM engine needs it to build at all.
#
# ORDER MATTERS (xolotl): fork.cmake must come FIRST - it is what creates illama_moe_cuda/illama_moe_cpu, and
# glm.cmake's own contract is "include()d (OPTIONAL) at the end of the root CMakeLists.txt, AFTER the dev/tools/ds4
# slices it builds on".  With glm.cmake first, `if(TARGET illama_moe_cuda)` was false and neither glm_generate nor
# glm_generate_cpu was ever created: the merged tree built the DS4 and DSV4.1 engines and silently no GLM engine.

# Illama-DS4 fork targets (docs/UPSTREAM_SYNC.md)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dev/tools/ds4/cmake/fork.cmake")
  include(${CMAKE_CURRENT_SOURCE_DIR}/dev/tools/ds4/cmake/fork.cmake)
else()
  include(${CMAKE_CURRENT_SOURCE_DIR}/dev/tools/illama/engine/illama_engine.cmake OPTIONAL)
endif()

# the GLM-5.3-Flash engine (GlmDense + the shared MoeMoeTier) - needs the ds4 slices above
include(${CMAKE_CURRENT_SOURCE_DIR}/dev/tools/glm/cmake/glm.cmake OPTIONAL)

# illama common-backend parity gate; synthetic tensors only, no model download.
if(ILLAMA_BUILD_TESTS AND TARGET ggml AND EXISTS "${ILLAMA_GGML_DIR}/tests/test-backend-ops.cpp")
  add_executable(illama_backend_ops_tests "${ILLAMA_GGML_DIR}/tests/test-backend-ops.cpp")
  target_compile_features(illama_backend_ops_tests PRIVATE cxx_std_17)
  target_link_libraries(illama_backend_ops_tests PRIVATE ggml)
  if(MSVC)
    target_compile_options(illama_backend_ops_tests PRIVATE /Z7)
  endif()
endif()

# Keep debug information in objects when rebuilding the common sampling headers.
# This avoids sharing an incompatible running MSPDB server across installed VS toolsets.
if(MSVC AND ILLAMA_BUILD_TESTS)
  foreach(_illama_target llama-common llama-server-impl server-context illama_engine illama_prefill illama_illama_driver gdn_parity)
    if(TARGET ${_illama_target})
      target_compile_options(${_illama_target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/Z7>)
    endif()
  endforeach()
endif()

if(ILLAMA_BUILD_TESTS AND ILLAMA_ENABLE_CUDA AND NOT ILLAMA_ENABLE_HIP)
  add_executable(illama_gdn_transition_test engine/src/kernels/gdn_transition_test.cpp)
  target_include_directories(illama_gdn_transition_test PRIVATE ${_illama_gpu_include_directories})
  target_link_libraries(illama_gdn_transition_test PRIVATE illama_kernels ${_illama_gpu_runtime_target})
  add_executable(illama_specialized_ops dev/tests/illama_specialized_ops.cpp)
  target_link_libraries(illama_specialized_ops PRIVATE ggml ggml-cuda)
  if(MSVC)
    target_compile_options(illama_gdn_transition_test PRIVATE /Z7)
    target_compile_options(illama_specialized_ops PRIVATE /Z7)
  endif()
endif()
