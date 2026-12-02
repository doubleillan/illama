#pragma once

#include "moe_pipeline.hpp"

#include <string>

namespace illama::moe {

inline int moe_stage_for_layer(const MoePipeline & pipe, int global_layer) {
    for (int s = 0; s < pipe.n_stages(); ++s)
        if (global_layer >= (int) pipe.layer_lo(s) && global_layer < (int) pipe.layer_hi(s)) return s;
    return std::max(0, pipe.n_stages() - 1);
}

inline int moe_split_at(const MoePipeline & pipe, int n_layer) {
    return pipe.enabled() ? pipe.split_layer : n_layer;
}

inline MoeDense & moe_dense_for(MoePipeline & pipe, int global_layer) {
    if (!pipe.enabled()) return pipe.dense(0);
    return pipe.dense(moe_stage_for_layer(pipe, global_layer));
}

inline IllamaMoeTier & moe_tier_for(MoePipeline & pipe, int global_layer) {
    if (!pipe.enabled()) return pipe.tier(0);
    return pipe.tier(moe_stage_for_layer(pipe, global_layer));
}

inline MoeDense & moe_head_dense(MoePipeline & pipe) {
    if (pipe.head_offload()) return *pipe.head->dense;
    return pipe.enabled() ? pipe.dense(pipe.n_stages() - 1) : pipe.dense(0);
}

inline bool moe_head_logits(MoePipeline & pipe, int row0, int nrows, float * out, std::string & err) {
    return pipe.head_logits(row0, nrows, out, err);
}

inline bool moe_sync_stages(MoePipeline & pipe, int from_stage, int to_stage, int col0, int n, std::string & err) {
    if (to_stage <= from_stage) return true;
    for (int s = from_stage; s < to_stage; ++s)
        if (!pipe.sync_handoff_between(s, s + 1, col0, n, err)) return false;
    return true;
}

inline bool moe_begin_stage_continued(MoePipeline & pipe, int stage, const int * tids, int n, int pos0, bool layer_major_batch,
                                       std::string & err) {
    if (!pipe.enabled()) return true;
    MoeDense & d = pipe.dense(stage);
    const bool ok = layer_major_batch ? d.begin_batch_continued(tids, n, pos0) : d.begin_continued(tids, n, pos0);
    if (!ok) { err = d.last_error(); return false; }
    return true;
}

inline bool moe_handoff_between_stages(MoePipeline & pipe, int col0, int n, std::string & err) {
    return moe_sync_stages(pipe, 0, 1, col0, n, err);
}

inline bool moe_begin_stage1_continued(MoePipeline & pipe, const int * tids, int n, int pos0, bool layer_major_batch,
                                        std::string & err) {
    return moe_begin_stage_continued(pipe, 1, tids, n, pos0, layer_major_batch, err);
}

}  // namespace illama::moe
