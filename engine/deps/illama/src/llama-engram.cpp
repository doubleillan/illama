#include "llama-engram.h"
#include "llama-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

static const float * fp8_e4m3_lut() {
    static float lut[256];
    static const bool init = []() {
        for (int b = 0; b < 256; ++b) {
            const int s = b >> 7;
            const int e = (b >> 3) & 15;
            const int m = b & 7;
            float v = 0.0f;
            if (e == 0) {
                v = std::ldexp((float) m, -9);
            } else if (e == 15 && m == 7) {
                v = NAN;
            } else {
                v = std::ldexp(1.0f + m / 8.0f, e - 7);
            }
            lut[b] = s ? -v : v;
        }
        return true;
    }();
    (void) init;
    return lut;
}

static void * open_ro(const std::string & path) {
#ifdef _WIN32
    const std::wstring wp = std::filesystem::u8path(path).wstring();
    HANDLE h = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    return h == INVALID_HANDLE_VALUE ? nullptr : (void *) h;
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    return fd < 0 ? nullptr : (void *) (intptr_t) (fd + 1);
#endif
}

static void close_ro(void * h) {
    if (!h) return;
#ifdef _WIN32
    CloseHandle((HANDLE) h);
#else
    ::close((int) ((intptr_t) h - 1));
#endif
}

static bool pread_exact(void * h, void * dst, size_t n, uint64_t off) {
    if (!h) return false;
    auto * out = static_cast<uint8_t *>(dst);
    size_t done = 0;
    while (done < n) {
#ifdef _WIN32
        OVERLAPPED ov{};
        const uint64_t cur = off + done;
        ov.Offset     = (DWORD) (cur & 0xFFFFFFFFu);
        ov.OffsetHigh = (DWORD) (cur >> 32);
        DWORD got = 0;
        const DWORD want = (DWORD) std::min<size_t>(n - done, 1u << 26);
        if (!ReadFile((HANDLE) h, out + done, want, &got, &ov) || got == 0) {
            return false;
        }
        done += got;
#else
        const int fd = (int) ((intptr_t) h - 1);
        const ssize_t got = ::pread(fd, out + done, n - done, (off_t) (off + done));
        if (got <= 0) return false;
        done += (size_t) got;
#endif
    }
    return true;
}

static std::string slurp_file(const std::filesystem::path & p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static std::string json_string_val(const std::string & js, const std::string & key) {
    const std::string pat = "\"" + key + "\"";
    size_t p = js.find(pat);
    if (p == std::string::npos) return {};
    p = js.find(':', p + pat.size());
    if (p == std::string::npos) return {};
    p = js.find('"', p + 1);
    if (p == std::string::npos) return {};
    const size_t q = js.find('"', p + 1);
    return q == std::string::npos ? std::string() : js.substr(p + 1, q - p - 1);
}

static bool safetensors_find(const std::string & path, const std::string & name,
                             uint64_t & off, uint64_t & bytes, std::string & dtype) {
    void * h = open_ro(path);
    if (!h) return false;
    uint64_t hl = 0;
    bool ok = pread_exact(h, &hl, 8, 0) && hl > 0 && hl < (1ull << 30);
    std::string hdr;
    if (ok) {
        hdr.resize((size_t) hl);
        ok = pread_exact(h, hdr.data(), (size_t) hl, 8);
    }
    close_ro(h);
    if (!ok) return false;

    const size_t p = hdr.find("\"" + name + "\"");
    if (p == std::string::npos) return false;
    const size_t e = hdr.find('}', p);
    if (e == std::string::npos) return false;
    const std::string ent = hdr.substr(p, e - p);
    dtype = json_string_val(ent, "dtype");
    const size_t d = ent.find("\"data_offsets\"");
    if (d == std::string::npos) return false;
    const size_t b = ent.find('[', d);
    if (b == std::string::npos) return false;
    char * end = nullptr;
    const uint64_t a0 = std::strtoull(ent.c_str() + b + 1, &end, 10);
    const char * comma = end ? std::strchr(end, ',') : nullptr;
    if (!comma) return false;
    const uint64_t a1 = std::strtoull(comma + 1, nullptr, 10);
    off   = 8u + hl + a0;
    bytes = a1 - a0;
    return true;
}

} // namespace

llama_engram::~llama_engram() {
    for (auto & t : tables_) {
        close_ro(t.handle_w);
        close_ro(t.handle_s);
    }
}

std::vector<std::string> llama_engram::split_dirs(const char * spec) {
    std::vector<std::string> out;
    if (!spec || !spec[0]) return out;
    std::string cur;
    for (const char * p = spec; ; ++p) {
        const char c = *p;
        if (c == '\0' || c == ';' || c == '\n' || c == '\r') {
            while (!cur.empty() && (cur.back() == ' ' || cur.back() == '\t')) cur.pop_back();
            size_t start = 0;
            while (start < cur.size() && (cur[start] == ' ' || cur[start] == '\t')) ++start;
            if (start < cur.size()) out.push_back(cur.substr(start));
            cur.clear();
            if (c == '\0') break;
        } else {
            cur.push_back(c);
        }
    }
    return out;
}

bool llama_engram::open(const llama_engram_config & cfg, const std::vector<std::string> & dirs, std::string & err) {
    if (cfg.layers.empty() || cfg.dim <= 0 || cfg.dim % 32 != 0 || cfg.ngram < 2 || cfg.n_heads <= 0) {
        err = "engram: invalid configuration";
        return false;
    }
    cfg_ = cfg;
    cols_ = (cfg_.ngram - 1) * cfg_.n_heads;
    const size_t nel = cfg_.layers.size();
    offsets_.assign(nel * (size_t) cols_, 0);
    for (size_t e = 0; e < nel; ++e) {
        int64_t acc = 0;
        for (int64_t c = 0; c < cols_; ++c) {
            offsets_[e * (size_t) cols_ + (size_t) c] = acc;
            acc += (int64_t) cfg_.primes[e * (size_t) cols_ + (size_t) c];
        }
    }

    std::string index;
    for (const auto & d : dirs) {
        index = slurp_file(std::filesystem::u8path(d) / "model.safetensors.index.json");
        if (!index.empty()) break;
    }
    if (index.empty()) {
        err = "engram: model.safetensors.index.json not found in given directories";
        return false;
    }

    for (size_t e = 0; e < nel; ++e) {
        const std::string base = "layers." + std::to_string(cfg_.layers[e]) + ".engram.embed.";
        table_file tf;
        tf.rows = cfg_.rows[e];
        for (int k = 0; k < 2; ++k) {
            const std::string name = base + (k ? "scale" : "weight");
            const std::string file = json_string_val(index, name);
            if (file.empty()) {
                err = "engram: " + name + " missing from index json";
                return false;
            }
            std::string found;
            for (const auto & d : dirs) {
                const auto cand = std::filesystem::u8path(d) / std::filesystem::u8path(file);
                std::error_code ec;
                if (std::filesystem::is_regular_file(cand, ec)) {
                    found = cand.u8string();
                    break;
                }
            }
            if (found.empty()) {
                err = "engram: shard " + file + " not found in given directories";
                return false;
            }
            uint64_t off = 0, bytes = 0;
            std::string dt;
            if (!safetensors_find(found, name, off, bytes, dt)) {
                err = "engram: failed to parse safetensors header for " + name;
                return false;
            }
            const uint64_t expected_bytes = (uint64_t) tf.rows * (uint64_t) (k ? (cfg_.dim / 32) : cfg_.dim);
            const char * expected_dt = k ? "F8_E8M0" : "F8_E4M3";
            if (bytes != expected_bytes || dt != expected_dt) {
                err = "engram: unexpected dtype/size for " + name;
                return false;
            }
            void * h = open_ro(found);
            if (!h) {
                err = "engram: failed to open " + found;
                return false;
            }
            if (k == 0) { tf.handle_w = h; tf.off_w = off; }
            else        { tf.handle_s = h; tf.off_s = off; }
        }
        tables_.push_back(tf);
    }

    cache_cap_ = 512u * 1024u;
    if (const char * env = std::getenv("ILLAMA_ENGRAM_CACHE_ROWS"); env && env[0]) {
        const long long v = std::atoll(env);
        cache_cap_ = v > 0 ? (size_t) v : 0;
    }
    const size_t raw_row_bytes = (size_t) (cfg_.dim + cfg_.dim / 32);
    if (cache_cap_ > 0) {
        cache_pool_.resize(cache_cap_ * raw_row_bytes);
        cache_idx_.reserve(std::min<size_t>(cache_cap_, 65536u));
    }
    LLAMA_LOG_INFO("llama_engram: opened %zu Engram table(s) (cols=%lld, dim=%lld, cache=%zu rows)\n",
        tables_.size(), (long long) cols_, (long long) cfg_.dim, cache_cap_);
    return true;
}

void llama_engram::set_token(llama_seq_id seq_id, int64_t pos, int32_t tid) {
    if (pos < 0 || tid < 0 || (size_t) tid >= cfg_.token_map.size()) return;
    std::lock_guard<std::mutex> lk(hist_mu_);
    auto & h = histories_[seq_id];
    if ((size_t) pos >= h.size()) h.resize((size_t) pos + 1024u, 0);
    h[(size_t) pos] = (int64_t) cfg_.token_map[(size_t) tid];
}

void llama_engram::set_dead(llama_seq_id seq_id, int64_t pos) {
    if (pos < 0) return;
    std::lock_guard<std::mutex> lk(hist_mu_);
    auto & h = histories_[seq_id];
    if ((size_t) pos >= h.size()) h.resize((size_t) pos + 1024u, 0);
    h[(size_t) pos] = kDeadToken;
}

void llama_engram::hash_pos(const std::vector<int64_t> & hist, int64_t pos, int32_t slot, int64_t * out) const {
    const int64_t N = cfg_.ngram;
    const int64_t H = cfg_.n_heads;
    int64_t tok[16];
    bool blocked = false;
    for (int64_t k = 0; k < N; ++k) {
        int64_t v = cfg_.pad_id;
        if (pos - k < 0) {
            blocked = true;
        } else {
            const int64_t hv = (pos - k < (int64_t) hist.size()) ? hist[(size_t) (pos - k)] : 0;
            if (hv == kDeadToken) blocked = true;
            else if (!blocked) v = hv;
        }
        tok[k] = v;
    }
    const int64_t * mult = &cfg_.multipliers[(size_t) slot * (size_t) N];
    int64_t rolling = tok[0] * mult[0];
    for (int64_t i = 1; i < N; ++i) {
        rolling ^= tok[i] * mult[i];
        for (int64_t h = 0; h < H; ++h) {
            const int64_t c = (i - 1) * H + h;
            const int64_t p = (int64_t) cfg_.primes[(size_t) slot * (size_t) cols_ + (size_t) c];
            out[c] = rolling % p + offsets_[(size_t) slot * (size_t) cols_ + (size_t) c];
        }
    }
}

bool llama_engram::read_row_raw(int32_t slot, uint32_t row, uint8_t * dst_w, uint8_t * dst_s) const {
    const table_file & tf = tables_[(size_t) slot];
    if ((int64_t) row >= tf.rows) return false;
    const size_t dim  = (size_t) cfg_.dim;
    const size_t srsz = dim / 32u;
    const size_t rsz  = dim + srsz;
    const uint64_t key = ((uint64_t) (uint32_t) slot << 32) | (uint64_t) row;

    if (cache_cap_ > 0) {
        std::lock_guard<std::mutex> lk(cache_mu_);
        auto it = cache_idx_.find(key);
        if (it != cache_idx_.end()) {
            const uint8_t * base = &cache_pool_[(size_t) it->second * rsz];
            std::memcpy(dst_w, base, dim);
            std::memcpy(dst_s, base + dim, srsz);
            return true;
        }
    }

    if (!pread_exact(tf.handle_w, dst_w, dim,  tf.off_w + (uint64_t) row * dim) ||
        !pread_exact(tf.handle_s, dst_s, srsz, tf.off_s + (uint64_t) row * srsz)) {
        return false;
    }

    if (cache_cap_ > 0) {
        std::lock_guard<std::mutex> lk(cache_mu_);
        if (cache_used_ < cache_cap_ && cache_idx_.find(key) == cache_idx_.end()) {
            const uint32_t idx = (uint32_t) cache_used_++;
            uint8_t * base = &cache_pool_[(size_t) idx * rsz];
            std::memcpy(base, dst_w, dim);
            std::memcpy(base + dim, dst_s, srsz);
            cache_idx_.emplace(key, idx);
        }
    }
    return true;
}

bool llama_engram::fetch_slot(int32_t slot, const llama_seq_id * seq_ids, const llama_pos * pos, int32_t n, float * dst) const {
    if (slot < 0 || (size_t) slot >= tables_.size() || n <= 0) return false;
    const size_t dim  = (size_t) cfg_.dim;
    const size_t srsz = dim / 32u;
    const float * lut = fp8_e4m3_lut();

    // 1. Compute all hash row ids under history lock
    std::vector<int64_t> ids((size_t) n * (size_t) cols_, 0);
    {
        std::lock_guard<std::mutex> lk(hist_mu_);
        static const std::vector<int64_t> empty_hist;
        for (int32_t t = 0; t < n; ++t) {
            auto it = histories_.find(seq_ids[t]);
            const auto & hist = it != histories_.end() ? it->second : empty_hist;
            hash_pos(hist, (int64_t) pos[t], slot, &ids[(size_t) t * (size_t) cols_]);
        }
    }

    // 2. Sort & deduplicate row ids so disk reads are strictly ascending
    struct item { uint32_t row; uint32_t out_idx; };
    std::vector<item> order;
    order.reserve(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        order.push_back({ (uint32_t) ids[i], (uint32_t) i });
    }
    std::sort(order.begin(), order.end(), [](const item & a, const item & b) { return a.row < b.row; });

    std::vector<uint8_t> w(dim), s(srsz);
    std::vector<float> deq(dim);
    size_t i = 0;
    while (i < order.size()) {
        const uint32_t row = order[i].row;
        if (!read_row_raw(slot, row, w.data(), s.data())) {
            std::fill(deq.begin(), deq.end(), 0.0f);
        } else {
            for (size_t q = 0; q < srsz; ++q) {
                const float sc = std::ldexp(1.0f, (int) s[q] - 127);
                for (size_t k = 0; k < 32u; ++k) {
                    deq[q * 32u + k] = lut[w[q * 32u + k]] * sc;
                }
            }
        }
        while (i < order.size() && order[i].row == row) {
            std::memcpy(dst + (size_t) order[i].out_idx * dim, deq.data(), dim * sizeof(float));
            ++i;
        }
    }
    return true;
}
