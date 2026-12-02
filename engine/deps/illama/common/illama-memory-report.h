#pragma once

// Read allocator metadata once after a successful load. No synchronization,
// tensor reads, GPU copies, or changes to inference/placement are performed.
#include "../src/llama-ext.h"
#include "../src/llama-context.h"
#include "../src/llama-memory.h"
#include "../src/llama-model.h"
#include "ggml-backend.h"
#include "nlohmann/json.hpp"

#include <cstdio>
#include <chrono>
#include <cstdint>
#include <string>

inline void illama_report_memory(const llama_context * ctx, const char * role,
                                 const std::string & path, int lo = -1, int hi = -1) noexcept {
    if (!ctx) return;
    try {
        using json = nlohmann::ordered_json;
        auto * memory = llama_get_memory(ctx);
        const auto kv = memory ? memory->memory_breakdown() : std::map<ggml_backend_buffer_type_t, size_t>{};
        const auto total = llama_get_memory_breakdown(ctx);
        json rows = json::array();
        for (const auto & entry : total) {
            const auto buft = entry.first;
            const auto & sizes = entry.second;
            const auto found = kv.find(buft);
            const size_t kv_bytes = found == kv.end() ? 0 : found->second;
            const char * device = ggml_backend_buft_name(buft);
            auto append = [&](const char * kind, size_t bytes) {
                rows.push_back({{"kind",kind}, {"device",device ? device : "unknown"},
                    {"host",ggml_backend_buft_is_host(buft)}, {"bytes",bytes}});
            };
            append("weights", sizes.model);
            append("kv", kv_bytes);
            // Context accounting includes both the sequence memory and the
            // MoE cache. Removing the exact sequence allocator bytes separates
            // the expert allocation from KV/recurrent state without using a budget.
            if (sizes.context >= kv_bytes) append("expert_cache", sizes.context - kv_bytes);
            append("compute", sizes.compute);
        }
        const auto pointer = [](const void * p) { return std::to_string(reinterpret_cast<uintptr_t>(p)); };
        json tensors = json::array();
        const auto * model = llama_get_model(ctx);
        const int trunk = static_cast<int>(model->hparams.n_layer());
        for (const auto & entry : model->tensors_by_name) {
            const auto * tensor = entry.second;
            auto * buffer = tensor->buffer ? tensor->buffer : (tensor->view_src ? tensor->view_src->buffer : nullptr);
            if (!buffer || !tensor->data) continue;
            const auto & name = entry.first;
            const bool engram = name.find("per_layer_token_embd") != std::string::npos ||
                                name.find("token_embd_per_layer") != std::string::npos ||
                                name.find("engram") != std::string::npos;
            int layer = -1;
            if (name.rfind("blk.",0) == 0) std::sscanf(name.c_str(),"blk.%d.",&layer);
            const char * kind = engram ? "engram" : std::string(role) == "draft" || layer >= trunk ? "mtp" : "layers";
            tensors.push_back({{"name",name}, {"layer",layer}, {"expert",name.find("_exps.") != std::string::npos}, {"kind",kind}, {"device",ggml_backend_buffer_name(buffer)},
                {"host",ggml_backend_buffer_is_host(buffer)}, {"bytes",ggml_nbytes(tensor)},
                {"buffer_id",pointer(buffer)}, {"data_id",pointer(tensor->data)}});
        }
        json cache_placement=json::array();
        for(const auto & c:ctx->expert_placement_snapshot())
            cache_placement.push_back({{"layer",c.layer},{"n_expert",c.n_expert},{"bytes_each",c.bytes_each},{"device",c.device},{"experts",c.experts},{"ram_experts",c.ram_experts},{"recent_freq",c.recent_freq}});
        const auto sampled_ms=std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        json value = {{"sampled_ms",sampled_ms},{"cache_placement",cache_placement},{"schema","illama.memory.v1"}, {"context_id",pointer(ctx)},
            {"model_id",pointer(llama_get_model(ctx))}, {"n_expert",static_cast<int>(model->hparams.n_expert)}, {"role",role}, {"path",path},
            {"start",lo}, {"end",hi}, {"context",llama_n_ctx(ctx)}, {"allocations",rows}, {"tensors",tensors}};
        const std::string line = "ILLAMA_RESIDENCY " + value.dump() + "\n";
        std::fwrite(line.data(), 1, line.size(), stderr);
        std::fflush(stderr);
    } catch (const std::exception & e) {
        // Telemetry must never fail an otherwise valid model load.
        std::fprintf(stderr, "illama memory report unavailable: %s\n", e.what());
    } catch (...) {}
}
