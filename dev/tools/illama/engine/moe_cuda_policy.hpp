#pragma once

#include <string>

namespace illama::moe {

/// Lowest compute capability among visible CUDA devices (10 * major + minor).  No devices: returns 100.
bool moe_min_visible_cuda_cc(int& min_cc_encoded, std::string& err);

/// Apply Volta/Pascal prompt policy: turn off chunk-MMQ unless ILLAMA_FORCE_CHUNK_MMQ=1.
void moe_apply_mmq_cc_policy(bool backend_is_cuda, bool& chunk_mmq);

}  // namespace illama::moe
