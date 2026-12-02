#pragma once
#include "illama_memory_image.hpp"
#include "illama/core/conversation_cache.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace illama::cache {

struct NativeImage {
    illama::core::SavedConversation image;
    std::unique_ptr<DeviceImage> device;
    size_t ram_bytes = 0;
    size_t vram_bytes = 0;
    uint64_t used = 0;

    size_t bytes() const { return ram_bytes + vram_bytes; }

    static std::vector<illama::core::ConversationBuffer *> kv_buffers(illama::core::SavedConversation & s) {
        std::vector<illama::core::ConversationBuffer *> out;
        out.reserve(s.kv.size() * 5);
        for (auto & k : s.kv) {
            out.push_back(&k.k);
            out.push_back(&k.v);
            out.push_back(&k.k_scale);
            out.push_back(&k.v_scale);
            out.push_back(&k.pooled);
        }
        return out;
    }

    bool park(ggml_backend_dev_t gpu, uint64_t floor) {
        if (!gpu) return false;
        auto bufs = kv_buffers(image);
        std::vector<size_t> sizes;
        sizes.reserve(bufs.size());
        for (auto * b : bufs) sizes.push_back(b->size());
        auto next = std::make_unique<DeviceImage>();
        if (!next->allocate(sizes, gpu)) return false;
        next->upload([&](size_t i, size_t at, void * dst, size_t n) {
            size_t copied = 0;
            const bool ok = bufs[i]->visit(at, n, [&](const uint8_t * p, size_t cnt, size_t) {
                std::memcpy((uint8_t *) dst + copied, p, cnt);
                copied += cnt;
                return true;
            });
            return ok && copied == n;
        }, floor);
        for (auto * b : bufs) {
            illama::core::ConversationBuffer empty;
            *b = std::move(empty);
        }
        vram_bytes = (size_t) next->bytes;
        ram_bytes = image.bytes();
        device = std::move(next);
        return true;
    }

    illama::core::SavedConversation materialize(uint64_t floor) const {
        illama::core::SavedConversation out = image;
        if (!device) return out;
        auto bufs = kv_buffers(out);
        if (bufs.size() != device->lengths.size()) {
            throw std::runtime_error("VRAM cache layout mismatch");
        }
        admit_ram(device->bytes, floor);
        for (size_t i = 0; i < bufs.size(); ++i) bufs[i]->resize(device->lengths[i]);
        device->download([&](size_t i, size_t at, const void * src, size_t n) {
            size_t copied = 0;
            const bool ok = bufs[i]->visit(at, n, [&](uint8_t * p, size_t cnt, size_t) {
                std::memcpy(p, (const uint8_t *) src + copied, cnt);
                copied += cnt;
                return true;
            });
            return ok && copied == n;
        }, floor);
        return out;
    }
};

} // namespace illama::cache
