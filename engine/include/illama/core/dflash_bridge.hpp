#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace illama::core {

class NativeEmbed;
class NativeHead;

/// Bridge between the native MoE streaming engine and llama.cpp's DFlash / DFlash2 draft runner.
/// Shares the target model's GPU token_embd and lm_head without duplicating VRAM.
class NativeDFlash {
public:
    NativeDFlash();
    ~NativeDFlash();
    NativeDFlash(const NativeDFlash&) = delete;
    NativeDFlash& operator=(const NativeDFlash&) = delete;

    bool init(const std::string& gguf_path,
              const NativeEmbed* embd,
              const NativeHead* head,
              int cuda_dev,
              int64_t n_embd,
              int64_t n_vocab,
              int n_target_layers,
              int max_ctx,
              std::string& err);

    bool loaded() const;
    const std::vector<int>& target_layers() const;
    int block_size() const;
    bool is_dflash2() const;
    int n_embd_inp() const;

    /// Clear DFlash KV cache for a new sequence / prefix reset.
    void reset();

    /// Inject `n_tokens` rows of concatenated target-layer hidden states (`[n_tokens, K * n_embd]`)
    /// at sequential positions starting from current `pos_` (or reset to `pos0`).
    bool inject(const float* hidden_kn, int n_tokens, std::string& err);

    /// Run one DFlash / DFlash2 denoising block anchored at `anchor_tok`, writing up to `max_drafts`
    /// predicted tokens into `out_drafts` (and optional confidence probs into `out_probs`).
    /// Returns the number of drafted tokens (<= max_drafts), or -1 on error.
    int draft(int32_t anchor_tok, int max_drafts, int32_t* out_drafts, float* out_probs, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace illama::core
