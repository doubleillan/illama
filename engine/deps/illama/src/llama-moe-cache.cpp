#include "llama-moe-cache.h"
#include "../../../include/illama/core/table_changes.hpp"

#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

static size_t host_page_size() {
#ifdef _WIN32
    SYSTEM_INFO si = {};
    GetSystemInfo(&si);
    return si.dwPageSize ? (size_t) si.dwPageSize : 4096u;
#else
    long ps = sysconf(_SC_PAGESIZE);
    return ps > 0 ? (size_t) ps : 4096u;
#endif
}

// Safely hint OS to release clean file-backed mmap pages from RAM working set.
// NEVER calls DiscardVirtualMemory on MEM_PRIVATE or writable RAM buffers (which would zero weight data).
static void discard_host_pages(void * ptr, size_t bytes) {
    if (!ptr || bytes == 0) return;
    const size_t ps = host_page_size();
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t start = (addr + ps - 1u) & ~(uintptr_t)(ps - 1u);
    const uintptr_t end   = (addr + bytes) & ~(uintptr_t)(ps - 1u);
    if (end <= start) return;
    void * aligned = reinterpret_cast<void *>(start);
    const size_t len = (size_t)(end - start);
#ifdef _WIN32
    MEMORY_BASIC_INFORMATION mbi = {};
    if (VirtualQuery(aligned, &mbi, sizeof(mbi)) == 0) return;
    // Only touch read-only file-backed mappings (MEM_MAPPED); never discard private/writable RAM buffers.
    const DWORD prot = mbi.Protect & 0xFFu;
    if (mbi.Type != MEM_MAPPED || (prot != PAGE_READONLY && prot != PAGE_EXECUTE_READ)) return;
    VirtualUnlock(aligned, len);
#else
    // Only advise DONTNEED on clean file-backed mappings; preserve anonymous/private RAM allocations.
    (void) aligned;
    (void) len;
#endif
}

// Prefault host mmap-backed expert slice into RAM (SSD -> RAM promotion).
static void prefault_host_pages(const void * ptr, size_t bytes) {
    if (!ptr || bytes == 0) return;
    const size_t ps = host_page_size();
    const volatile uint8_t * p = static_cast<const volatile uint8_t *>(ptr);
    uint8_t acc = 0;
    for (size_t off = 0; off < bytes; off += ps) {
        acc ^= p[off];
    }
    (void) acc;
}

static std::vector<std::pair<int32_t, int32_t>> load_expert_rank_pairs(const std::string & path) {
    std::vector<std::pair<int32_t, int32_t>> pairs;
    if (path.empty()) return pairs;
    std::error_code ec;
    const std::filesystem::path fpath = std::filesystem::u8path(path);
    const auto fsize = std::filesystem::file_size(fpath, ec);
    if (ec || fsize < 8 || fsize > 32u * 1024u * 1024u) {
        LLAMA_LOG_WARN("llama_moe_cache: ignoring rank file '%s' (missing or invalid size)\n", path.c_str());
        return pairs;
    }
    std::ifstream in(fpath, std::ios::binary);
    if (!in) {
        LLAMA_LOG_WARN("llama_moe_cache: failed to open rank file '%s'\n", path.c_str());
        return pairs;
    }
    std::vector<uint8_t> raw((size_t) fsize);
    if (!in.read(reinterpret_cast<char *>(raw.data()), (std::streamsize) raw.size())) {
        LLAMA_LOG_WARN("llama_moe_cache: failed to read rank file '%s'\n", path.c_str());
        return pairs;
    }
    if (raw.size() >= 24 && std::memcmp(raw.data(), "STRP", 4) == 0) {
        uint32_t hdr[5] = {};
        std::memcpy(hdr, raw.data() + 4, sizeof(hdr));
        const uint32_t version = hdr[0], nl = hdr[1], ne = hdr[2], n_ranked = hdr[4];
        if (version != 1 || n_ranked == 0 || raw.size() < 24u + (size_t) n_ranked * 4u) {
            LLAMA_LOG_WARN("llama_moe_cache: invalid STRP rank file '%s'\n", path.c_str());
            return pairs;
        }
        pairs.reserve(n_ranked);
        for (uint32_t i = 0; i < n_ranked; ++i) {
            uint16_t l = 0, e = 0;
            std::memcpy(&l, raw.data() + 24u + (size_t) i * 4u, 2);
            std::memcpy(&e, raw.data() + 24u + (size_t) i * 4u + 2u, 2);
            if (l < nl && e < ne) pairs.emplace_back((int32_t) l, (int32_t) e);
        }
    } else if (raw.size() % 8 == 0) {
        const size_t count = raw.size() / 8;
        pairs.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            int32_t l = 0, e = 0;
            std::memcpy(&l, raw.data() + i * 8, 4);
            std::memcpy(&e, raw.data() + i * 8 + 4, 4);
            if (l >= 0 && e >= 0) pairs.emplace_back(l, e);
        }
    } else {
        LLAMA_LOG_WARN("llama_moe_cache: unsupported rank format '%s'\n", path.c_str());
    }
    return pairs;
}

// LRU of the experts of a group of layers, the slot of each expert is kept in the slot map of its layer
struct moe_cache_lru {
    int32_t n_expert = 0;
    int32_t n_slots  = 0;

    std::vector<int32_t *> slot_map; // [n_layer] data of the slot maps, -1 if the expert is not cached
    std::vector<int32_t>   key_of;   // [n_slots] il*n_expert + expert, -1 if empty

    // doubly linked list of the slots, head is the least recently used
    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    int32_t head = -1;
    int32_t tail = -1;

    std::vector<uint32_t> seen; // [n_expert]
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;
    std::vector<int64_t> layer_calls; // [n_layer]
    std::vector<std::array<int64_t, 16>> miss_hist; // [n_layer * n_expert]
    std::vector<uint8_t> miss_pos; // [n_layer * n_expert]

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        head = 0;
        tail = n_slots - 1;
        seen.assign(n_expert, 0);
        layer_calls.assign(n_layer, 0);
        std::array<int64_t, 16> empty_h;
        empty_h.fill(-1);
        miss_hist.assign((size_t) n_layer * (size_t) n_expert, empty_h);
        miss_pos.assign((size_t) n_layer * (size_t) n_expert, 0);
    }

    // move slot s to the tail (most recently used)
    void touch(int32_t s) {
        if (s == tail) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head = next[s];
        }
        prev[next[s]] = prev[s];

        prev[s] = tail;
        next[s] = -1;
        next[tail] = s;
        tail = s;
    }

    // move slot s to the head (least recently used / free)
    void move_to_head(int32_t s) {
        if (s == head) {
            return;
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail = prev[s];
        }
        next[prev[s]] = next[s];

        prev[s] = -1;
        next[s] = head;
        prev[head] = s;
        head = s;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids in layer il, the misses evict the least recently used experts
    // returns false if the ids select more distinct experts than there are slots
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int lru_win, int lru_min_miss,
              std::vector<fill> & fills, std::vector<std::pair<int32_t, int32_t>> & evicted, size_t & n_hit) {
        fills.clear();
        evicted.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        const int64_t lc = ++layer_calls[(size_t) il];
        const int64_t win = std::max<int64_t>(1, (int64_t) lru_win);
        const int min_miss = std::max<int>(1, std::min<int>(16, lru_min_miss));
        int32_t * slots = slot_map[il];

        // hits go to the tail first, so the head can be evicted below
        for (int32_t e : uniq) {
            if (slots[e] >= 0) {
                touch(slots[e]);
                n_hit++;
            }
        }
        // sorted misses usually get consecutive slots, so the uploads can be merged
        std::sort(uniq.begin(), uniq.end());
        std::vector<int32_t> demote_after;
        for (int32_t e : uniq) {
            if (slots[e] >= 0) {
                continue;
            }
            const size_t key_idx = (size_t) il * (size_t) n_expert + (size_t) e;
            bool promote = (min_miss <= 1);
            if (!promote) {
                int cnt = 1; // include current miss
                for (int64_t t : miss_hist[key_idx]) {
                    if (t >= 0 && lc - t <= win && ++cnt >= min_miss) {
                        promote = true;
                        break;
                    }
                }
            }
            const uint8_t pos = miss_pos[key_idx] & 15u;
            miss_hist[key_idx][pos] = lc;
            miss_pos[key_idx] = (uint8_t) ((pos + 1u) & 15u);

            const int32_t s = head;
            if (key_of[s] >= 0) {
                const int32_t old_il = key_of[s] / n_expert;
                const int32_t old_e  = key_of[s] % n_expert;
                slot_map[(size_t) old_il][old_e] = -1;
                evicted.emplace_back(old_il, old_e);
            }
            key_of[s] = il*n_expert + e;
            slots[e] = s;
            touch(s);
            if (!promote) {
                // Keep one-off misses evictable first after this call so hot experts remain protected.
                demote_after.push_back(s);
            }
            fills.push_back({ e, s });
        }
        for (int32_t s : demote_after) {
            move_to_head(s);
        }
        return true;
    }
};

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

static bool llama_moe_cache_is_pinned_buffer(ggml_backend_buffer_t buf) {
    if (buf == nullptr) {
        return false;
    }
    const char * name = ggml_backend_buffer_name(buf);
    return name != nullptr && std::strstr(name, "_Host") != nullptr;
}

static size_t llama_moe_cache_stage_bytes() {
    size_t mb = 64;
    if (const char * env = std::getenv("ILLAMA_MOE_STAGE_MB"); env && env[0]) {
        const long v = std::strtol(env, nullptr, 10);
        if (v <= 0) {
            return 0;
        }
        mb = (size_t) std::clamp<long>(v, 4, 256);
    }
    return mb * 1024u * 1024u;
}

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        ggml_backend_buffer_type_t host_buft = nullptr;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        // reusable CUDA-pinned H2D staging ring & D2H router-id readback buffer
        ggml_backend_buffer_ptr stage_buf;
        uint8_t * stage_ptr = nullptr;
        size_t stage_cap = 0;
        size_t stage_off = 0;

        ggml_backend_buffer_ptr ids_buf;
        int32_t * ids_ptr = nullptr;
        size_t ids_cap = 0; // in int32_t elements
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        std::vector<uint8_t> prefill_seen;
        int32_t prefill_admitted = 0;
        ggml_tensor * device_slot_map = nullptr;
        std::vector<unsigned char> uploaded_slots;
        bool uploaded_valid = false;
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<uint8_t>  tier;         // 0=VRAM, 1=RAM, 2=SSD/file
        std::vector<uint32_t> recent_freq;  // recent routing call count per expert
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;
    bool verify_upload = false;
    bool delta_tables  = true;
    int  lru_win       = 4;
    int  lru_min_miss  = 2;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, int32_t> layer_of; // slot map -> layer

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<uint8_t> debug_readback;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, const std::string & rank_file = {}) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()) {
        if (const char * v = std::getenv("ILLAMA_MOE_VERIFY_UPLOAD"); v && v[0] && v[0] != '0') {
            verify_upload = true;
        }
        if (const char * d = std::getenv("ILLAMA_DELTA_TABLES"); d && d[0] == '0') {
            delta_tables = false;
        }
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev = ggml_backend_get_device(backends[i]);
            const auto dev_type = ggml_backend_dev_type(dev);
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend   = backends[i];
                d.buft      = bufts[i];
                d.host_buft = ggml_backend_dev_host_buffer_type(dev);
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto experts = llama_moe_cache_layer_experts(model.layers[il]);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts); });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
            }
            it->layers.push_back(il);
            for (const ggml_tensor * t : experts) {
                it->host_bytes         += ggml_nbytes(t);
                devices[id].host_bytes += ggml_nbytes(t);
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // one extra slot at the end, CUDA MMQ can read past the last expert
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (const ggml_tensor * t : g.ref) {
                res += GGML_PAD(t->nb[2]*(n_slots + 1), alignment);
            }
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            n_tensors[g.id] += g.ref.size()*(1 + g.layers.size()) + g.layers.size();
            n_tensors_host  += g.layers.size();
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        if (!model.hparams.no_alloc) {
            for (const device & d : devices) {
                if (d.host_buft != nullptr) {
                    buft_host = d.host_buft;
                    break;
                }
            }
        }
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (const ggml_tensor * t : g.ref) {
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                l.experts = llama_moe_cache_layer_experts(model.layers[il]);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached };
                }
                l.device_slot_map = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.device_slot_map, "moe_cache.device_slot_map-%d", il);
                devices[g.id].buf_size += GGML_PAD(ggml_nbytes(l.device_slot_map), ggml_backend_buft_get_alignment(devices[g.id].buft));
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = il;
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        if (model.hparams.no_alloc) {
            // only used to measure the memory use, see llama_context::memory_breakdown
            for (device & d : devices) {
                if (!d.ctx) {
                    continue;
                }
                d.buf.reset(ggml_backend_buft_alloc_buffer(d.buft, 0));
                for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
                    t->buffer = d.buf.get();
                }
            }
            buf_host.reset(ggml_backend_buft_alloc_buffer(buft_host, 0));
            for (ggml_tensor * t = ggml_get_first_tensor(ctx_host.get()); t != nullptr; t = ggml_get_next_tensor(ctx_host.get(), t)) {
                t->buffer = buf_host.get();
            }
        } else {
            const size_t wanted_stage = llama_moe_cache_stage_bytes();
            for (device & d : devices) {
                if (!d.ctx) {
                    continue;
                }
                d.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(d.ctx.get(), d.buft));
                if (!d.buf) {
                    throw std::runtime_error("failed to allocate the MoE cache buffers");
                }
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());

                if (d.host_buft != nullptr && wanted_stage > 0) {
                    const size_t stage_sz = std::max<size_t>(4u * 1024u * 1024u, std::min(wanted_stage, d.host_bytes));
                    ggml_backend_buffer_ptr sb(ggml_backend_buft_alloc_buffer(d.host_buft, stage_sz));
                    if (sb && llama_moe_cache_is_pinned_buffer(sb.get())) {
                        d.stage_ptr = static_cast<uint8_t *>(ggml_backend_buffer_get_base(sb.get()));
                        d.stage_cap = ggml_backend_buffer_get_size(sb.get());
                        d.stage_off = 0;
                        d.stage_buf = std::move(sb);
                    }
                    const size_t ids_elems = 65536;
                    ggml_backend_buffer_ptr ib(ggml_backend_buft_alloc_buffer(d.host_buft, ids_elems * sizeof(int32_t)));
                    if (ib && llama_moe_cache_is_pinned_buffer(ib.get())) {
                        d.ids_ptr = static_cast<int32_t *>(ggml_backend_buffer_get_base(ib.get()));
                        d.ids_cap = ids_elems;
                        d.ids_buf = std::move(ib);
                    }
                }
            }
            buf_host.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_host.get(), buft_host));
            if (!buf_host) {
                throw std::runtime_error("failed to allocate the MoE cache buffers");
            }
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // all slots are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());
            LLAMA_LOG_INFO("%s: slot_map host buffer = %s, pinned staging = %.1f MiB\n",
                __func__, ggml_backend_buffer_name(buf_host.get()),
                devices.empty() ? 0.0 : devices[0].stage_cap / (1024.0 * 1024.0));

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        g.lru.slot_map[il] = (int32_t *) layers[il].slot_map->data;
                    }
                }
            }

            std::string effective_rank = rank_file;
            if (effective_rank.empty()) {
                if (const char * env_rank = std::getenv("ILLAMA_EXPERT_RANK"); env_rank && env_rank[0]) {
                    effective_rank = env_rank;
                }
            }
            if (!effective_rank.empty()) {
                const auto ranked = load_expert_rank_pairs(effective_rank);
                if (!ranked.empty()) {
                    for (size_t ig = 0; ig < groups.size(); ++ig) {
                        group & g = groups[ig];
                        if (g.n_slots <= 0) continue;
                        const int32_t n_expert = g.lru.n_expert;
                        std::vector<std::pair<int32_t, int32_t>> chosen;
                        chosen.reserve((size_t) g.n_slots);
                        std::vector<uint8_t> seen(layers.size() * (size_t) n_expert, 0);
                        for (const auto & [il, e] : ranked) {
                            if ((int32_t) chosen.size() >= g.n_slots) break;
                            if (il < 0 || il >= (int32_t) layers.size()) continue;
                            if (layers[il].ig != (int32_t) ig) continue;
                            if (e < 0 || e >= n_expert) continue;
                            const size_t key = (size_t) il * (size_t) n_expert + (size_t) e;
                            if (seen[key]) continue;
                            seen[key] = 1;
                            chosen.emplace_back(il, e);
                        }
                        if (chosen.empty()) continue;
                        ggml_backend_t backend = devices[g.id].backend;
                        // Insert in reverse rank order so rank #0 lands at LRU tail (last to be evicted).
                        for (size_t k = chosen.size(); k-- > 0;) {
                            const int32_t il = chosen[k].first;
                            const int32_t e  = chosen[k].second;
                            const int32_t slot = g.lru.head;
                            layer & l = layers[il];
                            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                                const ggml_tensor * w = l.experts[ip];
                                const size_t expert_size = w->nb[2];
                                upload_device_async(devices[g.id], g.banks[ip], (const uint8_t *) w->data + (size_t) e * expert_size, (size_t) slot * expert_size, expert_size, llama_moe_cache_is_pinned_buffer(w->buffer));
                            }
                            g.lru.key_of[slot] = il * n_expert + e;
                            g.lru.slot_map[il][e] = slot;
                            g.lru.touch(slot);
                        }
                        ggml_backend_synchronize(backend);
                        devices[g.id].stage_off = 0;
                        LLAMA_LOG_INFO("%s: preloaded %zu/%d ranked experts for group %zu from %s\n",
                            __func__, chosen.size(), g.n_slots, ig, effective_rank.c_str());
                    }
                }
            }
        }

        if (!model.hparams.no_alloc && model.arch == LLM_ARCH_QWEN4EXP) {
            for (layer & l : layers) {
                if (l.ig >= 0 && l.slot_map && std::any_of(l.experts.begin(), l.experts.end(),
                        [](const ggml_tensor * tensor) { return tensor->type == GGML_TYPE_NVFP4; })) {
                    l.prefill_seen.resize(l.slot_map->ne[1]);
                }
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]));
                }
            }
        }
    }

    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    ~impl() {
        log_stats();
    }

    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        return l.slot_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    device * find_device(ggml_backend_t backend) {
        for (device & d : devices) {
            if (d.backend == backend) {
                return &d;
            }
        }
        return nullptr;
    }

    void on_backend_sync(ggml_backend_t backend) {
        if (device * d = find_device(backend)) {
            d->stage_off = 0;
        }
    }

    void upload_device_async(device & d, ggml_tensor * dst, const void * host_src, size_t dst_offset, size_t bytes, bool src_is_pinned) {
        if (bytes == 0) {
            return;
        }
        if (src_is_pinned || d.stage_ptr == nullptr || d.stage_cap == 0) {
            ggml_backend_tensor_set_async(d.backend, dst, host_src, dst_offset, bytes);
            return;
        }
        const auto * src_bytes = static_cast<const uint8_t *>(host_src);
        size_t done = 0;
        while (done < bytes) {
            const size_t remain = bytes - done;
            const size_t chunk  = std::min(remain, d.stage_cap);
            const size_t aligned = (chunk + 255u) & ~size_t(255u);
            if (d.stage_off + chunk > d.stage_cap) {
                ggml_backend_synchronize(d.backend);
                d.stage_off = 0;
            }
            uint8_t * dst_stage = d.stage_ptr + d.stage_off;
            std::memcpy(dst_stage, src_bytes + done, chunk);
            ggml_backend_tensor_set_async(d.backend, dst, dst_stage, dst_offset + done, chunk);
            d.stage_off += std::min(aligned, d.stage_cap - d.stage_off);
            done += chunk;
        }
    }

    void upload_async(ggml_backend_t backend, ggml_tensor * dst, const ggml_tensor * src, size_t offset, size_t bytes) {
        if (bytes == 0) {
            return;
        }
        device * d = find_device(backend);
        const void * host_src = static_cast<const uint8_t *>(src->data) + offset;
        if (d == nullptr) {
            ggml_backend_tensor_set_async(backend, dst, host_src, offset, bytes);
            return;
        }
        upload_device_async(*d, dst, host_src, offset, bytes, llama_moe_cache_is_pinned_buffer(src->buffer));
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        layer & l = layers[b.il];
        group & g = groups[l.ig];
        device & dev = devices[g.id];
        if (backend != dev.backend) {
            return 0;
        }

        // Large batches normally only read the cache. With cold NVFP4 banks,
        // retain experts selected in two prefill batches, using empty slots only.
        // Count once per expert, on one projection; publish all its projections together.
        int32_t * slots = g.lru.slot_map[b.il];
        if (slots && slots[e] < 0 && b.ip == 0 && !l.prefill_seen.empty() &&
                l.prefill_admitted < std::max<int32_t>(1, g.n_slots / (int32_t) g.layers.size()) &&
                g.lru.head >= 0 && g.lru.key_of[g.lru.head] < 0) {
            if (l.prefill_seen[e]) {
                const int32_t slot = g.lru.head;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * source = l.experts[ip];
                    const size_t bytes = source->nb[2];
                    upload_device_async(dev, g.banks[ip], (const uint8_t *) source->data + e*bytes, slot*bytes, bytes, llama_moe_cache_is_pinned_buffer(source->buffer));
                }
                g.lru.key_of[slot] = b.il*g.lru.n_expert + (int32_t) e;
                slots[e] = slot;
                g.lru.touch(slot);
                ++l.prefill_admitted;
            } else {
                l.prefill_seen[e] = 1;
            }
        }
        if (slots == nullptr || slots[e] < 0) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il = it->second;
        layer & l = layers[il];
        group & g = groups[l.ig];
        device & dev = devices[g.id];

        GGML_ASSERT(backend == dev.backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, but only if the split already has inputs
        const ggml_tensor * sel = lookup->src[1];
#ifndef NDEBUG
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
#endif
        GGML_ASSERT(ggml_is_contiguous(sel));

        const size_t n_ids = (size_t) ggml_nelements(sel);
        int32_t * ids_data = nullptr;
        if (dev.ids_ptr != nullptr && n_ids <= dev.ids_cap) {
            ids_data = dev.ids_ptr;
        } else {
            ids.resize(n_ids);
            ids_data = ids.data();
        }
        ggml_backend_tensor_get_async(backend, sel, ids_data, 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);
        // All earlier H2D staging copies on this backend's FIFO stream have now completed.
        dev.stage_off = 0;

        size_t n_hit = 0;
        if (l.recent_freq.size() != (size_t) g.lru.n_expert) {
            l.recent_freq.assign((size_t) g.lru.n_expert, 0);
        }
        if (l.tier.size() != (size_t) g.lru.n_expert) {
            l.tier.assign((size_t) g.lru.n_expert, 1);
            const int32_t * cur_sm = (const int32_t *) l.slot_map->data;
            for (int32_t e = 0; e < g.lru.n_expert; ++e) if (cur_sm[e] >= 0) l.tier[(size_t) e] = 0;
        }
        for (size_t i = 0; i < n_ids; ++i) {
            const int32_t e = ids_data[i];
            if (e >= 0 && (size_t) e < l.recent_freq.size()) {
                l.recent_freq[(size_t) e]++;
            }
        }
        std::vector<std::pair<int32_t, int32_t>> evicted;
        if (!g.lru.plan(il, ids_data, n_ids, lru_win, lru_min_miss, fills, evicted, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        // O(misses) tier update: only update promoted fills and evicted victims.
        for (const auto & f : fills) {
            if (f.expert >= 0 && (size_t) f.expert < l.tier.size()) {
                l.tier[(size_t) f.expert] = 0;
            }
        }
        for (const auto & ev : evicted) {
            auto & elayer = layers[(size_t) ev.first];
            if ((size_t) ev.second < elayer.tier.size() && elayer.tier[(size_t) ev.second] == 0) {
                elayer.tier[(size_t) ev.second] = 1;
            }
            elayer.uploaded_valid = false;
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            const bool src_pinned    = llama_moe_cache_is_pinned_buffer(w->buffer);
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                upload_device_async(dev, bank, (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size, src_pinned);
                bytes += n*expert_size;
                i += n;
            }
        }

        if (verify_upload && !fills.empty()) {
            ggml_backend_synchronize(backend);
            dev.stage_off = 0;
            for (size_t ip=0; ip<l.experts.size(); ++ip) {
                const ggml_tensor * w=l.experts[ip];
                const size_t size=w->nb[2];
                debug_readback.resize(size);
                ggml_backend_tensor_get(g.banks[ip],debug_readback.data(),fills[0].slot*size,size);
                if (std::memcmp(debug_readback.data(),(const uint8_t *)w->data+fills[0].expert*size,size))
                    GGML_ABORT("MoE cache uploaded bytes differ: layer %d tensor %s",il,w->name);
            }
        }
        stats & st = n_ids <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size();
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        if (delta_tables) {
            const size_t sm_bytes = ggml_nbytes(src);
            if (l.uploaded_slots.size() != sm_bytes) { l.uploaded_slots.resize(sm_bytes); l.uploaded_valid = false; }
            const auto * now = static_cast<const unsigned char *>(src->data);
            const auto span = illama::core::changed_bytes(l.uploaded_slots.data(), now, sm_bytes, l.uploaded_valid);
            if (span.first < span.end) {
                ggml_backend_tensor_set_async(backend, l.device_slot_map, now + span.first, span.first, span.end - span.first);
                std::memcpy(l.uploaded_slots.data() + span.first, now + span.first, span.end - span.first);
                l.uploaded_valid = true;
            }
            // Scheduler destinations may be scratch. Keep the canonical table in
            // persistent device storage, then copy it on the consuming backend.
            ggml_backend_tensor_copy_async(backend, backend, l.device_slot_map, dst);
        } else {
            l.uploaded_valid = false;
            ggml_backend_tensor_set_async(backend, dst, src->data, 0, ggml_nbytes(src));
        }

        return true;
    }

    bool move_experts(int32_t il, const std::vector<int32_t> & req_experts, int target_tier, std::string & err) {
        if (il < 0 || (size_t) il >= layers.size()) {
            err = "레이어 번호가 범위를 벗어났습니다.";
            return false;
        }
        if (target_tier < 0 || target_tier > 3) {
            err = "이동 대상 티어가 올바르지 않습니다 (0=VRAM, 1=RAM, 2=SSD, 3=slot-limits).";
            return false;
        }
        layer & l = layers[(size_t) il];
        if (l.ig < 0 || !l.slot_map || !l.slot_map->data) {
            err = "해당 레이어에 활성 전문가 GPU 캐시가 없습니다.";
            return false;
        }
        group  & g   = groups[(size_t) l.ig];
        device & dev = devices[(size_t) g.id];
        if (g.lru.n_slots <= 0 || g.lru.n_expert <= 0) {
            err = "전문가 GPU 캐시 슬롯이 없습니다.";
            return false;
        }
        if (l.tier.size() != (size_t) g.lru.n_expert) {
            l.tier.assign((size_t) g.lru.n_expert, 1);
            const int32_t * cur_sm = (const int32_t *) l.slot_map->data;
            for (int32_t e = 0; e < g.lru.n_expert; ++e) if (cur_sm[e] >= 0) l.tier[(size_t) e] = 0;
        }
        if (target_tier == 3) {
            if (req_experts.size() < 3) {
                err = "슬롯 상한은 VRAM/RAM/SSD 3개 값이 필요합니다.";
                return false;
            }
            const int32_t gpu_cap = req_experts[0];
            const int32_t ram_cap = req_experts[1];
            const int32_t file_cap = req_experts[2];
            int64_t total_cap = (gpu_cap < 0 ? g.lru.n_expert : gpu_cap)
                              + (ram_cap < 0 ? g.lru.n_expert : ram_cap)
                              + (file_cap < 0 ? g.lru.n_expert : file_cap);
            if (total_cap < g.lru.n_expert) {
                err = "VRAM·RAM·SSD 상한의 합이 레이어의 전문가 수보다 작습니다.";
                return false;
            }
            ggml_backend_synchronize(dev.backend);
            int32_t * slots = g.lru.slot_map[(size_t) il];
            std::vector<int32_t> gpu_res, ram_res;
            for (int32_t e = 0; e < g.lru.n_expert; ++e) {
                if (slots[e] >= 0) gpu_res.push_back(e);
                else if (l.tier[(size_t) e] == 1) ram_res.push_back(e);
            }
            if (gpu_cap >= 0 && (int32_t) gpu_res.size() > gpu_cap) {
                int32_t drop = (int32_t) gpu_res.size() - gpu_cap;
                for (int32_t i = 0; i < drop; ++i) {
                    const int32_t e = gpu_res[(size_t) i];
                    const int32_t s = slots[e];
                    if (s >= 0) {
                        slots[e] = -1;
                        g.lru.key_of[s] = -1;
                        g.lru.move_to_head(s);
                    }
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        const ggml_tensor * w = l.experts[ip];
                        discard_host_pages((uint8_t *) w->data + e * w->nb[2], w->nb[2]);
                    }
                    l.tier[(size_t) e] = 2;
                }
            }
            if (ram_cap >= 0 && (int32_t) ram_res.size() > ram_cap) {
                int32_t drop = (int32_t) ram_res.size() - ram_cap;
                for (int32_t i = 0; i < drop; ++i) {
                    const int32_t e = ram_res[(size_t) i];
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        const ggml_tensor * w = l.experts[ip];
                        discard_host_pages((uint8_t *) w->data + e * w->nb[2], w->nb[2]);
                    }
                    l.tier[(size_t) e] = 2;
                }
            }
            l.uploaded_valid = false;
            return true;
        }
        std::vector<int32_t> clean;
        clean.reserve(req_experts.size());
        for (int32_t e : req_experts) {
            if (e < 0 || e >= g.lru.n_expert) {
                err = "전문가 번호가 범위를 벗어났습니다.";
                return false;
            }
            if (std::find(clean.begin(), clean.end(), e) == clean.end()) {
                clean.push_back(e);
            }
        }
        if (clean.empty()) {
            return true;
        }
        if (target_tier == 0 && (int32_t) clean.size() > g.lru.n_slots) {
            err = "요청한 전문가 수가 GPU 캐시 전체 슬롯 수보다 많습니다.";
            return false;
        }

        ggml_backend_synchronize(dev.backend);
        dev.stage_off = 0;

        int32_t * slots = g.lru.slot_map[(size_t) il];
        std::vector<moe_cache_lru::fill> manual_fills;
        if (target_tier == 0) {
            for (int32_t e : clean) {
                if (slots[e] >= 0) {
                    g.lru.touch(slots[e]);
                } else {
                    const int32_t s = g.lru.head;
                    if (g.lru.key_of[s] >= 0) {
                        const int32_t old_il = g.lru.key_of[s] / g.lru.n_expert;
                        const int32_t old_e  = g.lru.key_of[s] % g.lru.n_expert;
                        g.lru.slot_map[(size_t) old_il][old_e] = -1;
                        layers[(size_t) old_il].uploaded_valid = false;
                        if ((size_t) old_e < layers[(size_t) old_il].tier.size()) {
                            layers[(size_t) old_il].tier[(size_t) old_e] = 1;
                        }
                    }
                    g.lru.key_of[s] = il * g.lru.n_expert + e;
                    slots[e] = s;
                    g.lru.touch(s);
                    manual_fills.push_back({ e, s });
                }
                l.tier[(size_t) e] = 0;
            }
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w    = l.experts[ip];
                ggml_tensor       * bank = g.banks[ip];
                const size_t expert_size = w->nb[2];
                const bool src_pinned    = llama_moe_cache_is_pinned_buffer(w->buffer);
                for (const auto & f : manual_fills) {
                    upload_device_async(dev, bank, (const uint8_t *) w->data + f.expert * expert_size, f.slot * expert_size, expert_size, src_pinned);
                }
            }
            ggml_backend_synchronize(dev.backend);
            dev.stage_off = 0;
            // Exclusive VRAM tier: release host RAM backing pages once uploaded to VRAM.
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                const size_t expert_size = w->nb[2];
                for (const auto & f : manual_fills) {
                    discard_host_pages((uint8_t *) w->data + f.expert * expert_size, expert_size);
                }
            }
        } else if (target_tier == 1) {
            for (int32_t e : clean) {
                const int32_t s = slots[e];
                if (s >= 0) {
                    slots[e] = -1;
                    g.lru.key_of[s] = -1;
                    g.lru.move_to_head(s);
                }
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    const size_t expert_size = w->nb[2];
                    prefault_host_pages((const uint8_t *) w->data + e * expert_size, expert_size);
                }
                l.tier[(size_t) e] = 1;
            }
        } else {
            // target_tier == 2 (SSD / file): evict from VRAM if present and discard host RAM pages.
            for (int32_t e : clean) {
                const int32_t s = slots[e];
                if (s >= 0) {
                    slots[e] = -1;
                    g.lru.key_of[s] = -1;
                    g.lru.move_to_head(s);
                }
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    const size_t expert_size = w->nb[2];
                    discard_host_pages((uint8_t *) w->data + e * expert_size, expert_size);
                }
                l.tier[(size_t) e] = 2;
            }
        }
        l.uploaded_valid = false;
        return true;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu, hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, const std::string & rank_file) :
    pimpl(new impl(model, backends, bufts, size, rank_file)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_backend_t llama_moe_cache::backend(int32_t il) const {
    return pimpl->backend(il);
}

ggml_tensor * llama_moe_cache::get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const {
    return pimpl->get_slot_map(il, n_tokens, n_expert_used);
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

void llama_moe_cache::upload_async(ggml_backend_t backend, ggml_tensor * dst, const ggml_tensor * src, size_t offset, size_t bytes) {
    pimpl->upload_async(backend, dst, src, offset, bytes);
}

void llama_moe_cache::on_backend_sync(ggml_backend_t backend) {
    pimpl->on_backend_sync(backend);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}

std::vector<llama_moe_cache::placement> llama_moe_cache::placement_snapshot() const {
    std::vector<placement> out;
    for(size_t il=0;il<pimpl->layers.size();++il) {
        const auto & l=pimpl->layers[il];if(l.ig<0 || !l.slot_map || !l.slot_map->data)continue;
        placement row;row.layer=(int32_t)il;row.n_expert=(int32_t)l.slot_map->ne[1];row.bytes_each=0;
        for(const auto * w:l.experts)row.bytes_each+=ggml_nbytes(w)/(size_t)w->ne[2];
        auto backend=pimpl->devices[pimpl->groups[(size_t)l.ig].id].backend;
        row.device=ggml_backend_name(backend);
        const auto * slots=(const int32_t *)l.slot_map->data;
        const bool has_tier = l.tier.size() == (size_t) l.slot_map->ne[1];
        for(int32_t e=0;e<l.slot_map->ne[1];++e) {
            if(slots[e]>=0) row.experts.push_back(e);
            else if(!has_tier || l.tier[(size_t)e]==1) row.ram_experts.push_back(e);
        }
        row.recent_freq = l.recent_freq;
        out.push_back(std::move(row));
    }
    return out;
}

bool llama_moe_cache::move_experts(int32_t il, const std::vector<int32_t> & experts, int target_tier, std::string & err) {
    return pimpl->move_experts(il, experts, target_tier, err);
}

void llama_moe_cache::set_lru_policy(int win, int min_miss) {
    pimpl->lru_win = std::clamp(win, 1, 4096);
    pimpl->lru_min_miss = std::clamp(min_miss, 1, 16);
}

std::pair<int, int> llama_moe_cache::lru_policy() const {
    return { pimpl->lru_win, pimpl->lru_min_miss };
}
