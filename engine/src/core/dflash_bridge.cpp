#include "illama/core/dflash_bridge.hpp"
#include "illama/core/native_head.hpp"

#include "llama.h"

void    llama_set_embeddings_nextn(struct llama_context * ctx, bool value, bool masked);
float * llama_get_embeddings_nextn(struct llama_context * ctx);
int32_t llama_model_dflash_selector_top_k(const struct llama_model * model);

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace illama::core {

struct NativeDFlash::Impl {
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    std::vector<int> target_layers;
    int block_size = 8;
    int selector_top_k = 0;
    bool is_dflash2 = false;
    int32_t mask_token_id = 0;
    int64_t n_embd = 0;
    int64_t n_embd_inp = 0;
    int64_t n_vocab = 0;
    int32_t pos = 0;
    int32_t n_ctx = 2560;
    int32_t n_batch = 512;

    ~Impl() {
        if (ctx) {
            llama_free(ctx);
            ctx = nullptr;
        }
        if (model) {
            llama_model_free(model);
            model = nullptr;
        }
    }
};

NativeDFlash::NativeDFlash() : impl_(std::make_unique<Impl>()) {}
NativeDFlash::~NativeDFlash() = default;

bool NativeDFlash::loaded() const { return impl_ && impl_->ctx != nullptr; }
const std::vector<int>& NativeDFlash::target_layers() const { return impl_->target_layers; }
int NativeDFlash::block_size() const { return impl_->block_size; }
bool NativeDFlash::is_dflash2() const { return impl_->is_dflash2; }
int NativeDFlash::n_embd_inp() const { return (int) impl_->n_embd_inp; }

bool NativeDFlash::init(const std::string& gguf_path,
                        const NativeEmbed* embd,
                        const NativeHead* head,
                        int cuda_dev,
                        int64_t n_embd,
                        int64_t n_vocab,
                        int n_target_layers,
                        int max_ctx,
                        std::string& err) {
    impl_ = std::make_unique<Impl>();
    impl_->n_embd = n_embd;
    impl_->n_vocab = n_vocab;

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    mparams.engram_file = nullptr;

    impl_->model = llama_model_load_from_file(gguf_path.c_str(), mparams);
    if (!impl_->model) {
        err = "dflash: failed to load draft model from " + gguf_path;
        return false;
    }

    const int32_t dft_embd = llama_model_n_embd(impl_->model);
    if (dft_embd != (int32_t) n_embd) {
        err = "dflash: embedding_length mismatch (draft=" + std::to_string(dft_embd) +
              ", target=" + std::to_string(n_embd) + ") — select the matching DFlash GGUF for this model";
        return false;
    }

    const int32_t n_layers = llama_model_dflash_target_layers(impl_->model, nullptr, 0);
    if (n_layers <= 0) {
        err = "dflash: model has no dflash.target_layers metadata";
        return false;
    }
    std::vector<int32_t> tl((size_t) n_layers);
    llama_model_dflash_target_layers(impl_->model, tl.data(), n_layers);
    for (int32_t l : tl) {
        if (l < 0 || l >= n_target_layers) {
            err = "dflash: target_layer " + std::to_string(l) + " out of range for model with " +
                  std::to_string(n_target_layers) + " layers";
            return false;
        }
    }
    impl_->target_layers.assign(tl.begin(), tl.end());

    impl_->block_size = std::max(2, (int) llama_model_dflash_block_size(impl_->model));
    impl_->selector_top_k = (int) llama_model_dflash_selector_top_k(impl_->model);
    impl_->is_dflash2 = impl_->selector_top_k > 0;
    impl_->n_embd_inp = (int64_t) n_layers * n_embd;

    const llama_vocab* vocab = llama_model_get_vocab(impl_->model);
    impl_->mask_token_id = vocab ? llama_vocab_mask(vocab) : 0;

    // Bind native engine's existing GPU token_embd and output head (zero-copy, zero extra VRAM)
    if (embd && head && head->loaded()) {
        if (!llama_model_set_external_tok_embd_output(
                impl_->model,
                cuda_dev,
                embd->dev_ptr(), embd->type(), (size_t) embd->bytes(),
                head->weights(), head->type(), (size_t) head->weight_bytes())) {
            err = "dflash: failed to bind native token_embd/output weights";
            return false;
        }
    }

    llama_context_params cparams = llama_context_default_params();
    const int swa = llama_model_n_swa(impl_->model);
    const int want_ctx = swa > 0 ? std::max(swa + impl_->block_size + 128, 2560) : std::min(std::max(max_ctx, 2048), 8192);
    impl_->n_ctx = want_ctx;
    cparams.n_ctx = (uint32_t) want_ctx;
    cparams.n_batch = (uint32_t) impl_->n_batch;
    cparams.n_ubatch = (uint32_t) impl_->n_batch;
    cparams.n_seq_max = 1;
    cparams.embeddings = true;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    impl_->ctx = llama_init_from_model(impl_->model, cparams);
    if (!impl_->ctx) {
        err = "dflash: failed to create llama_context for draft model";
        return false;
    }

    llama_set_embeddings_nextn(impl_->ctx, true, !impl_->is_dflash2);
    llama_set_causal_attn(impl_->ctx, false);

    std::fprintf(stderr, "illama dflash: loaded %s (%s, block=%d, layers=%d, top_k=%d, n_ctx=%u)\n",
                 gguf_path.c_str(), impl_->is_dflash2 ? "DFlash2" : "DFlash",
                 impl_->block_size, (int) impl_->target_layers.size(), impl_->selector_top_k, cparams.n_ctx);
    return true;
}

void NativeDFlash::reset() {
    if (!loaded()) return;
    llama_memory_t mem = llama_get_memory(impl_->ctx);
    if (mem) llama_memory_clear(mem, true);
    impl_->pos = 0;
}

bool NativeDFlash::inject(const float* hidden_kn, int n_tokens, std::string& err) {
    if (!loaded() || n_tokens <= 0) return true;
    llama_memory_t mem = llama_get_memory(impl_->ctx);
    const int safe_cap = std::max(64, impl_->n_ctx - impl_->block_size - 32);
    if (impl_->pos + n_tokens > safe_cap) {
        if (mem) llama_memory_clear(mem, true);
        impl_->pos = 0;
        if (n_tokens > safe_cap) {
            hidden_kn += (size_t) (n_tokens - safe_cap) * (size_t) impl_->n_embd_inp;
            n_tokens = safe_cap;
        }
    } else if (mem) {
        llama_memory_seq_rm(mem, 0, impl_->pos, -1);
    }

    const int chunk_max = impl_->n_batch;
    int done = 0;
    while (done < n_tokens) {
        const int n = std::min(chunk_max, n_tokens - done);
        llama_batch batch = llama_batch_init(n, (int32_t) impl_->n_embd_inp, 1);
        batch.n_tokens = n;
        std::memcpy(batch.embd, hidden_kn + (size_t) done * (size_t) impl_->n_embd_inp,
                    (size_t) n * (size_t) impl_->n_embd_inp * sizeof(float));
        for (int i = 0; i < n; ++i) {
            batch.pos[i] = impl_->pos + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 0;
        }
        const int rc = llama_decode(impl_->ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            err = "dflash: inject llama_decode failed (" + std::to_string(rc) + ")";
            return false;
        }
        impl_->pos += n;
        done += n;
    }
    return true;
}

int NativeDFlash::draft(int32_t anchor_tok, int max_drafts, int32_t* out_drafts, float* out_probs, std::string& err) {
    if (!loaded() || max_drafts <= 0) return 0;
    llama_memory_t mem = llama_get_memory(impl_->ctx);
    if (mem) llama_memory_seq_rm(mem, 0, impl_->pos, -1);

    const int B = std::min(impl_->block_size, max_drafts + 1);
    llama_batch batch = llama_batch_init(B, 0, 1);
    batch.n_tokens = B;
    for (int i = 0; i < B; ++i) {
        batch.token[i] = (i == 0) ? anchor_tok : impl_->mask_token_id;
        batch.pos[i] = impl_->pos + i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (!impl_->is_dflash2 && i > 0) ? 1 : 0;
    }
    const int rc = llama_decode(impl_->ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        err = "dflash: draft llama_decode failed (" + std::to_string(rc) + ")";
        return -1;
    }

    int drafted = 0;
    if (impl_->is_dflash2) {
        const float* lattice = llama_get_embeddings_nextn(impl_->ctx);
        if (!lattice) {
            err = "dflash2: selector produced no lattice";
            return -1;
        }
        const int top_k = impl_->selector_top_k;
        const size_t stride = (size_t) impl_->n_embd;
        int32_t pred = 0;
        for (int i = 0; i < B - 1; ++i) {
            const float* row = lattice + (size_t) (i + 1) * stride;
            const float* scores = row + top_k + (size_t) pred * (size_t) top_k;
            pred = (int32_t) std::distance(scores, std::max_element(scores, scores + top_k));
            if (scores[pred] == -INFINITY) break;
            if (out_probs) {
                float sum = 0.0f;
                for (int k = 0; k < top_k; ++k) sum += std::exp(scores[k] - scores[pred]);
                out_probs[drafted] = 1.0f / sum;
            }
            out_drafts[drafted++] = (int32_t) row[pred];
        }
    } else {
        for (int i = 1; i < B; ++i) {
            const float* logits = llama_get_logits_ith(impl_->ctx, i);
            if (!logits) break;
            int32_t best = 0;
            float best_v = logits[0];
            for (int64_t v = 1; v < impl_->n_vocab; ++v) {
                if (logits[v] > best_v) {
                    best_v = logits[v];
                    best = (int32_t) v;
                }
            }
            out_drafts[drafted] = best;
            if (out_probs) out_probs[drafted] = 1.0f;
            ++drafted;
        }
    }

    // Remove the transient draft block from KV cache so the next inject starts cleanly at impl_->pos
    if (mem) llama_memory_seq_rm(mem, 0, impl_->pos, -1);
    return drafted;
}

}  // namespace illama::core
