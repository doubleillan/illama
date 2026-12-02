cmake_minimum_required(VERSION 3.24)
project(illama_inkling LANGUAGES C CXX)

# This GGUF uses Unsloth's original loop tensor layout. The release source asset
# contains the merged loader and DSpark implementation (the tag tarball does not).
include(FetchContent)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_CUDA ON CACHE BOOL "" FORCE)
set(GGML_CUDA_GRAPHS ON CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_UI OFF CACHE BOOL "" FORCE)
set(LLAMA_USE_PREBUILT_UI OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
FetchContent_Declare(inkling_upstream
    URL https://github.com/unslothai/llama.cpp/releases/download/b12649-mix-c7059d6/llama.cpp-source-b12649-mix-c7059d6.tar.gz
    URL_HASH SHA256=26ff4fc470df2aa935a8e66b0584c0d32a843c0f6f6fad6860bc9cc6ca9ca857
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(inkling_upstream)

# Apply illama's precomputed image protocol to this private source tree.
find_package(Git REQUIRED)
get_filename_component(upstream_parent "${inkling_upstream_SOURCE_DIR}" DIRECTORY)
set(apply_patch "${CMAKE_COMMAND}" -E env "GIT_CEILING_DIRECTORIES=${upstream_parent}" "${GIT_EXECUTABLE}" apply --no-index)
foreach(patch_file IN ITEMS vision.patch media-markers.patch)
    set(patch_path "${CMAKE_CURRENT_SOURCE_DIR}/${patch_file}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${patch_path}")
    execute_process(COMMAND ${apply_patch} --reverse --check "${patch_path}"
        WORKING_DIRECTORY "${inkling_upstream_SOURCE_DIR}" RESULT_VARIABLE patched ERROR_QUIET)
    if(NOT patched EQUAL 0)
        execute_process(COMMAND ${apply_patch} "${patch_path}" WORKING_DIRECTORY "${inkling_upstream_SOURCE_DIR}" COMMAND_ERROR_IS_FATAL ANY)
    endif()
endforeach()
target_include_directories(server-context PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/.." "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../engine/deps/illama/tools/server")

add_library(illama-inkling MODULE entry.cpp ../../../vision/illama_vision.cpp)
target_compile_features(illama-inkling PRIVATE cxx_std_17)
target_compile_definitions(illama-inkling PRIVATE ILLAMA_WITH_LLAMA=1)
target_link_libraries(illama-inkling PRIVATE llama-server-impl mtmd ggml-cpu)
set_target_properties(illama-inkling PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}" PREFIX "")
