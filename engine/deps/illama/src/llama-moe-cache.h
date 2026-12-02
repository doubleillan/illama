#pragma once

#include "ggml-backend.h"

#include <map>
#include <memory>
#include <vector>
#include <string>

struct llama_model;

// keeps the most recently used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    llama_moe_cache(const llama_model & model, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, const std::string & rank_file = {});
    ~llama_moe_cache();

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const;

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const;

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    // upload host expert bytes into a device tensor via the cache's pinned staging ring (when available)
    void upload_async(ggml_backend_t backend, ggml_tensor * dst, const ggml_tensor * src, size_t offset, size_t bytes);

    // notify the cache that all pending async transfers on backend have completed
    void on_backend_sync(ggml_backend_t backend);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;
    struct placement {
        int32_t layer;
        int32_t n_expert;
        size_t bytes_each;
        std::string device;
        std::vector<int32_t> experts;
        std::vector<int32_t> ram_experts;
        std::vector<uint32_t> recent_freq;
    };
    std::vector<placement> placement_snapshot() const;
    // target_tier: 0 = VRAM (gpu), 1 = RAM, 2 = SSD/file
    bool move_experts(int32_t il, const std::vector<int32_t> & experts, int target_tier, std::string & err);
    void set_lru_policy(int win, int min_miss);
    std::pair<int, int> lru_policy() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
