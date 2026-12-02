#pragma once
#include "illama_net.hpp"
#include "llama.h"
#include <cstring>
#include <map>
#include <set>

namespace illama::stage {

struct KvSchema {
    int32_t layer, part;
    ggml_type type;
    uint32_t width, rotation;
};
class KvSchemas {
    std::map<uint32_t, KvSchema> entries_;
public:
    const KvSchema * find(uint32_t id) const {
        const auto it = entries_.find(id);
        return it == entries_.end() ? nullptr : &it->second;
    }
    bool remember(const KvSchema & format) {
        const uint32_t id = (uint32_t) format.layer * 2 + (uint32_t) format.part;
        auto [it, added] = entries_.emplace(id, format);
        if (!added && (it->second.type != format.type || it->second.width != format.width || it->second.rotation != format.rotation))
            throw std::runtime_error("KV schema changed during a session");
        return added;
    }
};

inline void append_packed_kv(net::Bytes & out, int32_t layer, int32_t part, ggml_type type,
        uint32_t width, uint32_t rotation, const void * data, size_t bytes, KvSchemas * schemas = nullptr) {
    if (schemas && !schemas->remember({ layer, part, type, width, rotation })) {
        net::put(out, (1ull << 63) | ((uint64_t) layer * 2 + (uint64_t) part)); net::put(out, bytes);
        out.insert(out.end(), (const uint8_t *) data, (const uint8_t *) data + bytes);
        return;
    }
    net::put(out, (uint64_t) layer); net::put(out, (uint64_t) part); net::put(out, 3); net::put(out, bytes + 24);
    net::put(out, (uint64_t) type); net::put(out, width); net::put(out, rotation);
    out.insert(out.end(), (const uint8_t *) data, (const uint8_t *) data + bytes);
}

inline size_t import_kv_rows(const net::Bytes & data, size_t at, int32_t tokens, std::vector<float> & scratch, KvSchemas * schemas = nullptr, int32_t pos0 = -1) {
    auto require = [](bool ok, const char * message) { if (!ok) throw std::runtime_error(message); };
    require(tokens > 0, "KV rows need a positive token count");
    auto put = [&](int32_t layer, int32_t part, ggml_type type, uint32_t width, uint32_t rotation, const void * values, size_t bytes) {
        return pos0 < 0 ? llama_stage_put_kv_packed(layer, part, type, width, rotation, values, bytes) :
                llama_stage_put_kv_retained(pos0, tokens, layer, part, type, width, rotation, values, bytes);
    };
    std::set<std::pair<int32_t, int32_t>> entries;
    while (at < data.size()) {
        const auto layer = net::get(data, at);
        if (layer & (1ull << 63)) {
            const auto id = layer & ~(1ull << 63);
            require(schemas && id <= UINT32_MAX, "bad KV schema reference");
            const auto * format = schemas->find((uint32_t) id);
            require(format != nullptr, "unknown KV schema reference");
            const auto bytes = net::get(data, at);
            require(bytes <= data.size() - at && ggml_row_size(format->type, format->width) * (size_t) tokens == bytes,
                    "packed KV row size mismatch");
            require(entries.emplace(format->layer, format->part).second, "duplicate KV part");
            require(put(format->layer, format->part, format->type, format->width, format->rotation,
                    data.data() + at, (size_t) bytes), "packed KV copy refused");
            at += (size_t) bytes;
            continue;
        }
        const auto part = net::get(data, at), wire = net::get(data, at), bytes = net::get(data, at);
        require(wire <= 3 && bytes <= data.size() - at && layer <= INT32_MAX && part <= 1, "bad KV rows");
        require(entries.emplace((int32_t) layer, (int32_t) part).second, "duplicate KV part");
        if (wire == 3) {
            require(bytes > 24, "empty packed KV rows");
            const auto type = net::get(data, at), width = net::get(data, at), rotation = net::get(data, at);
            require(type < GGML_TYPE_COUNT && width > 0 && width <= UINT32_MAX && rotation <= UINT32_MAX, "bad packed KV format");
            const auto t = (ggml_type) type;
            require(ggml_type_name(t) && ggml_blck_size(t) > 0 && width % ggml_blck_size(t) == 0 &&
                    ggml_row_size(t, width) * (size_t) tokens == bytes - 24, "packed KV row size mismatch");
            if (schemas) schemas->remember({ (int32_t) layer, (int32_t) part, t, (uint32_t) width, (uint32_t) rotation });
            require(put((int32_t) layer, (int32_t) part, t, (uint32_t) width, (uint32_t) rotation,
                    data.data() + at, (size_t) bytes - 24), "packed KV copy refused");
            at += (size_t) bytes - 24;
        } else {
            require(pos0 < 0, "retained KV requires native blocks");
            const size_t element = wire == 0 ? 4 : 2;
            const size_t count = (size_t) bytes / element;
            require(count && count % (size_t) tokens == 0 && count * element == bytes, "KV rows of whole columns");
            scratch.resize(count);
            if (wire == 1) ggml_fp16_to_fp32_row((const ggml_fp16_t *) (data.data() + at), scratch.data(), (int64_t) count);
            else if (wire == 2) ggml_bf16_to_fp32_row((const ggml_bf16_t *) (data.data() + at), scratch.data(), (int64_t) count);
            else std::memcpy(scratch.data(), data.data() + at, (size_t) bytes);
            at += (size_t) bytes;
            require(llama_stage_put_kv((int32_t) layer, (int32_t) part, scratch.data(), count * sizeof(float)), "KV copy refused");
        }
    }
    return entries.size();
}
} // namespace illama::stage
