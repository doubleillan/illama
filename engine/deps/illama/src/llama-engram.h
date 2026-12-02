#pragma once

#include "llama.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// Self-contained multi-directory HF safetensors Engram reader for DeepSeek-V4.1 inside kllama.
// Reads F8_E4M3 weights [rows, dim] + F8_E8M0 scales [rows, dim/32] directly from HF shard files,
// with NgramHashState (DEAD image-position stop), per-sequence histories, and bounded raw-row RAM cache.
struct llama_engram_config {
    std::vector<int32_t>  layers;       // e.g. [1, 14]
    std::vector<int64_t>  rows;         // table rows per engram layer
    int64_t               n_heads = 0;  // heads per n-gram
    int64_t               dim     = 0;  // embedding dim per head (256)
    int64_t               ngram   = 0;  // max n-gram size
    int64_t               pad_id  = 0;
    std::vector<uint32_t> token_map;    // [vocab] -> compressed id
    std::vector<uint64_t> primes;       // [n_layers * (ngram - 1) * n_heads]
    std::vector<int64_t>  multipliers;  // [n_layers * ngram]
};

class llama_engram {
public:
    static constexpr int64_t kDeadToken = -1;

    llama_engram() = default;
    ~llama_engram();

    llama_engram(const llama_engram &) = delete;
    llama_engram & operator=(const llama_engram &) = delete;

    // dirs: list of directories containing model.safetensors.index.json and the shard files.
    bool open(const llama_engram_config & cfg, const std::vector<std::string> & dirs, std::string & err);

    bool enabled() const { return !tables_.empty(); }
    int64_t n_slots() const { return (int64_t) tables_.size(); }
    int64_t n_cols()  const { return cols_; }
    int64_t row_dim() const { return cfg_.dim; }

    int32_t slot_of_layer(int32_t il) const {
        for (size_t i = 0; i < cfg_.layers.size(); ++i) {
            if (cfg_.layers[i] == il) return (int32_t) i;
        }
        return -1;
    }

    // Record token or DEAD (image) at position pos of sequence seq_id.
    void set_token(llama_seq_id seq_id, int64_t pos, int32_t tid);
    void set_dead (llama_seq_id seq_id, int64_t pos);

    // Compute Engram rows for `n` tokens: seq_ids[t] at pos[t] for Engram slot `slot`.
    // Writes n * cols * dim floats (token-major) into `dst`.
    bool fetch_slot(int32_t slot, const llama_seq_id * seq_ids, const llama_pos * pos, int32_t n, float * dst) const;

    // Parse ';'- or '\n'-separated directory paths into a vector.
    static std::vector<std::string> split_dirs(const char * spec);

private:
    struct table_file {
        void *   handle_w = nullptr; // HANDLE on Windows, int fd cast on POSIX
        void *   handle_s = nullptr;
        uint64_t off_w    = 0;
        uint64_t off_s    = 0;
        int64_t  rows     = 0;
    };

    void hash_pos(const std::vector<int64_t> & hist, int64_t pos, int32_t slot, int64_t * out) const;
    bool read_row_raw(int32_t slot, uint32_t row, uint8_t * dst_w, uint8_t * dst_s) const;

    llama_engram_config cfg_;
    std::vector<table_file> tables_;
    std::vector<int64_t> offsets_; // [slot * cols + col]
    int64_t cols_ = 0;

    mutable std::mutex hist_mu_;
    std::unordered_map<llama_seq_id, std::vector<int64_t>> histories_;

    mutable std::mutex cache_mu_;
    mutable std::unordered_map<uint64_t, uint32_t> cache_idx_;
    mutable std::vector<uint8_t> cache_pool_;
    size_t cache_cap_ = 0;
    mutable size_t cache_used_ = 0;
};

using llama_engram_ptr = std::shared_ptr<llama_engram>;
