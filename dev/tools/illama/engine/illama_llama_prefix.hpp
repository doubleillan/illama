#pragma once
#include "illama_stage.hpp"
#include "illama_memory_image.hpp"
#include "moe_checksum.hpp"
#include "llama.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace illama::stage {
class LlamaPrefix {
    static void check(bool ok, const char * message) { if (!ok) throw net::RequestError(message); }
    static std::filesystem::path path(const std::string & root, const std::string & name, const std::string & role) {
        check(!root.empty(), "set --prefix-dir before checkpoint operations");
        check(!name.empty() && name.size() <= 80 &&
              name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") == std::string::npos,
              "invalid checkpoint name");
        std::string upper = name;
        for (char & c : upper) if (c >= 'a' && c <= 'z') c -= 32;
        check(upper != "CON" && upper != "PRN" && upper != "AUX" && upper != "NUL" &&
              !(upper.size() == 4 && (upper.substr(0, 3) == "COM" || upper.substr(0, 3) == "LPT") && upper[3] >= '1' && upper[3] <= '9'),
              "reserved checkpoint name");
        return std::filesystem::u8path(root) / (name + "." + role + ".llp");
    }
    struct MemoryImage {
        std::string signature;
        PrefixMeta meta;
        net::Bytes state;
        std::unique_ptr<illama::cache::DeviceImage> device;
        uint64_t used = 0, ram = 0, vram = 0;
    };
    inline static std::map<std::string, std::shared_ptr<MemoryImage>> memory;
    inline static uint64_t memory_clock = 0;
public:
    static const PrefixMeta & memory_meta(const std::string & role, const std::string & name) {
        return memory.at(role + ":" + name)->meta;
    }

    static MemoryCachePart memory_action(llama_context * ctx, const std::string & signature, const std::string & role,
                                         const MemoryCacheRequest & q, const PrefixMeta & current,
                                         ggml_backend_dev_t dev) {
        MemoryCachePart part;
        part.context = q.context;
        const std::string key = role + ":" + q.name;
        if (q.action == "drop") {
            memory.erase(key);
            return part;
        }
        if (q.action == "status" || q.action == "check") {
            auto it = memory.find(key);
            if (it == memory.end()) return part;
            part.exists = true;
            part.tokens = (int) it->second->meta.history.size();
            part.context = it->second->meta.limit;
            part.ram = it->second->ram;
            part.vram = it->second->vram;
            return part;
        }
        if (q.action == "save") {
            const size_t sz = llama_state_get_size(ctx);
            check(sz > 0 && sz <= (uint64_t(4) << 30), "checkpoint state exceeds 4GiB bound");
            uint64_t held = 0;
            for (const auto & [k, img] : memory) held += img->ram;
            const bool use_vram = q.storage == "vram" && dev != nullptr;
            if (!use_vram) {
                check(held <= q.limit && sz <= q.limit - held, "RAM budget exceeded; previous image retained");
                illama::cache::admit_ram(sz, q.floor);
            }
            net::Bytes state(sz);
            check(llama_state_get_data(ctx, state.data(), state.size()) == sz, "checkpoint serialization failed");
            auto img = std::make_shared<MemoryImage>();
            img->signature = signature;
            img->meta = current;
            if (use_vram) {
                for (;;) {
                    auto d = std::make_unique<illama::cache::DeviceImage>();
                    if (d->allocate({sz}, dev)) {
                        d->upload([&](size_t, size_t at, void * dst, size_t n) {
                            std::memcpy(dst, state.data() + at, n);
                            return true;
                        }, q.floor);
                        img->vram = d->bytes;
                        img->device = std::move(d);
                        img->ram = current.history.size() * sizeof(int);
                        break;
                    }
                    auto oldest = memory.end();
                    for (auto it = memory.begin(); it != memory.end(); ++it) {
                        if (it->second->device && it->first != key &&
                            (oldest == memory.end() || it->second->used < oldest->second->used)) {
                            oldest = it;
                        }
                    }
                    check(oldest != memory.end(), "Not enough VRAM; previous image retained");
                    memory.erase(oldest);
                }
            } else {
                img->state = std::move(state);
                img->ram = sz;
            }
            illama::cache::admit_ram(0, q.floor);
            img->used = ++memory_clock;
            part.exists = true;
            part.tokens = (int) img->meta.history.size();
            part.context = img->meta.limit;
            part.ram = img->ram;
            part.vram = img->vram;
            memory.insert_or_assign(key, std::move(img));
            return part;
        }
        if (q.action == "restore") {
            auto it = memory.find(key);
            check(it != memory.end(), "RAM state not found");
            auto & img = it->second;
            check(img->signature == signature, "RAM model/configuration mismatch");
            if (img->device) {
                net::Bytes tmp((size_t) img->device->bytes);
                img->device->download([&](size_t, size_t at, const void * src, size_t n) {
                    std::memcpy(tmp.data() + at, src, n);
                    return true;
                }, q.floor);
                check(llama_state_set_data(ctx, tmp.data(), tmp.size()) == tmp.size(), "VRAM state restore failed");
            } else {
                check(llama_state_set_data(ctx, img->state.data(), img->state.size()) == img->state.size(), "RAM state restore failed");
            }
            img->used = ++memory_clock;
            part.exists = true;
            part.tokens = (int) img->meta.history.size();
            part.context = img->meta.limit;
            part.ram = img->ram;
            part.vram = img->vram;
            return part;
        }
        throw net::RequestError("Unsupported memory cache action");
    }

    struct Checked {
        std::filesystem::path path;
        PrefixMeta meta;
        uint64_t offset = 0, bytes = 0;
        std::array<uint8_t, 32> digest;
    };
    static void save(llama_context * ctx, const std::string & signature, const std::string & root, const std::string & name, const std::string & role, const PrefixMeta & meta) {
        const auto dest = path(root, name, role), tmp = std::filesystem::path(dest.wstring() + L".partial");
        check(!std::filesystem::exists(dest) && !std::filesystem::exists(tmp), "checkpoint already exists; choose another name");
        check(meta.stamp.size() == 32 && !meta.history.empty(), "invalid checkpoint generation/history");
        const size_t bytes = llama_state_get_size(ctx);
        check(bytes > 0 && bytes <= uint64_t(4) << 30, "checkpoint state exceeds 4GiB bound");
        net::Bytes state(bytes);
        check(llama_state_get_data(ctx, state.data(), state.size()) == bytes, "checkpoint serialization failed");
        net::Bytes header;
        net::put_string(header, signature);
        net::put_string(header, meta.stamp);
        net::put(header, meta.limit);
        net::put(header, meta.predicted);
        net::put(header, meta.history.size());
        for (int token : meta.history) net::put(header, (uint64_t) token);
        net::put(header, bytes);
        check(header.size() <= (16u << 20), "checkpoint header too large");
        std::filesystem::create_directories(dest.parent_path());
        std::ofstream file(tmp, std::ios::binary);
        check((bool) file, "cannot create checkpoint");
        illama::moe::ClusterSHA256 hash;
        auto write = [&](const void * data, size_t n) { file.write((const char *) data, (std::streamsize) n); check((bool) file, "checkpoint write failed"); hash.update(data, n); };
        write("LLMAPFX1", 8);
        net::Bytes size;
        net::put(size, header.size());
        write(size.data(), size.size());
        write(header.data(), header.size());
        write(state.data(), state.size());
        const auto digest = hash.finish();
        file.write((const char *) digest.data(), digest.size());
        file.flush();
        check((bool) file, "checkpoint checksum write failed");
        file.close();
        check(!std::filesystem::exists(dest), "checkpoint appeared while saving");
        std::filesystem::rename(tmp, dest);
    }
    static Checked validate(const std::string & signature, const std::string & root, const std::string & name, const std::string & role, const std::string & stamp, int capacity, int vocab) {
        Checked out;
        out.path = path(root, name, role);
        std::ifstream file(out.path, std::ios::binary);
        check((bool) file, "checkpoint not found");
        illama::moe::ClusterSHA256 hash;
        auto read = [&](void * data, size_t n) { file.read((char *) data, (std::streamsize) n); check((bool) file, "truncated checkpoint"); hash.update(data, n); };
        char magic[8];
        read(magic, 8);
        check(std::memcmp(magic, "LLMAPFX1", 8) == 0, "checkpoint format differs");
        net::Bytes size(8);
        read(size.data(), 8);
        size_t at = 0;
        const auto n = net::get(size, at);
        check(n <= (16u << 20), "checkpoint header bound exceeded");
        net::Bytes header((size_t) n);
        read(header.data(), header.size());
        at = 0;
        check(net::get_string(header, at) == signature, "checkpoint model/placement/cache format differs");
        out.meta.stamp = net::get_string(header, at);
        check(out.meta.stamp.size() == 32 && (stamp.empty() || out.meta.stamp == stamp), "checkpoint generations differ across stages");
        const auto limit = net::get(header, at), predicted = net::get(header, at), count = net::get(header, at);
        check(count > 0 && count <= (uint64_t) capacity && limit >= count && limit <= (uint64_t) capacity && predicted < (uint64_t) vocab, "checkpoint positions/token invalid");
        out.meta.limit = (int) limit;
        out.meta.predicted = (int) predicted;
        out.meta.history.reserve((size_t) count);
        for (uint64_t i = 0; i < count; ++i) {
            const auto token = net::get(header, at);
            check(token < (uint64_t) vocab, "checkpoint history token invalid");
            out.meta.history.push_back((int) token);
        }
        out.bytes = net::get(header, at);
        net::end(header, at);
        out.offset = 16 + n;
        check(out.bytes > 0 && out.bytes <= (uint64_t(4) << 30) && std::filesystem::file_size(out.path) == out.offset + out.bytes + 32, "checkpoint state size invalid");
        net::Bytes buffer(4u << 20);
        for (uint64_t left = out.bytes; left;) {
            const size_t take = (size_t) std::min<uint64_t>(left, buffer.size());
            read(buffer.data(), take);
            left -= take;
        }
        file.read((char *) out.digest.data(), out.digest.size());
        check((bool) file && hash.finish() == out.digest, "checkpoint SHA256 mismatch");
        check(file.peek() == std::char_traits<char>::eof(), "trailing checkpoint data");
        return out;
    }
    static void restore(llama_context * ctx, const Checked & checked) {
        std::ifstream file(checked.path, std::ios::binary);
        check((bool) file, "checkpoint disappeared before restore");
        illama::moe::ClusterSHA256 hash;
        net::Bytes prefix((size_t) checked.offset), state((size_t) checked.bytes);
        file.read((char *) prefix.data(), prefix.size());
        check((bool) file, "checkpoint header changed before restore");
        hash.update(prefix.data(), prefix.size());
        file.read((char *) state.data(), state.size());
        check((bool) file, "checkpoint state changed before restore");
        hash.update(state.data(), state.size());
        std::array<uint8_t, 32> digest;
        file.read((char *) digest.data(), digest.size());
        check((bool) file && digest == checked.digest && hash.finish() == checked.digest && file.peek() == std::char_traits<char>::eof(), "checkpoint changed after validation");
        if (llama_state_set_data(ctx, state.data(), state.size()) != state.size())
            throw std::runtime_error("checkpoint state restore failed; discard the chain");
    }
};
} // namespace illama::stage
