#pragma once
#include "illama/artifact/gguf_reader.hpp"

namespace illama::program {
// Source role follows the actual tensor directory. Original standalone PLEs
// may have no architecture tag; converted PLEs may use "illama-ple".
// Both are tables, never an extra projection shard. Mixed body/PLE shards
// continue through the normal architecture and split validation.
inline bool native_ple_table_only(const illama::GgufFile& file) {
    const auto& tensors=file.tensors();
    return tensors.size()==1 && tensors.front().name=="per_layer_token_embd.weight";
}
} // namespace illama::program
