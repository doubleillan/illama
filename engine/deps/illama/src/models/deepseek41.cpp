#include "llama-engram.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-kv-cache-dsv4.h"
#include "models.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

static bool dsv41_json_num(const std::string & js, const std::string & key, double & out) {
    const std::string pat = "\"" + key + "\":";
    const size_t p = js.find(pat);
    if (p == std::string::npos) {
        return false;
    }
    out = std::strtod(js.c_str() + p + pat.size(), nullptr);
    return true;
}

static bool dsv41_read_num(const llama_model_loader & ml, const std::string & key, double & out) {
    const int64_t kid = gguf_find_key(ml.metadata, key.c_str());
    if (kid < 0) {
        return false;
    }
    switch (gguf_get_kv_type(ml.metadata, kid)) {
        case GGUF_TYPE_UINT32:  out = (double) gguf_get_val_u32(ml.metadata, kid); return true;
        case GGUF_TYPE_INT32:   out = (double) gguf_get_val_i32(ml.metadata, kid); return true;
        case GGUF_TYPE_UINT64:  out = (double) gguf_get_val_u64(ml.metadata, kid); return true;
        case GGUF_TYPE_INT64:   out = (double) gguf_get_val_i64(ml.metadata, kid); return true;
        case GGUF_TYPE_FLOAT32: out = (double) gguf_get_val_f32(ml.metadata, kid); return true;
        case GGUF_TYPE_FLOAT64: out = (double) gguf_get_val_f64(ml.metadata, kid); return true;
        default: return false;
    }
}

template <typename T>
static bool dsv41_get_key_pair(llama_model_loader & ml, enum llm_kv kid, const char * hf_key, T & out, bool required = true) {
    if (ml.get_key(kid, out, false)) {
        return true;
    }
    if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T, bool>) {
        double v = 0.0;
        if (dsv41_read_num(ml, std::string("deepseek41.") + hf_key, v)) {
            out = static_cast<T>(v);
            return true;
        }
    }
    return ml.get_key(std::string("deepseek41.") + hf_key, out, required);
}

static bool dsv41_read_int_vec(const llama_model_loader & ml, const std::string & key, std::vector<int64_t> & out) {
    out.clear();
    const int64_t kid = gguf_find_key(ml.metadata, key.c_str());
    if (kid < 0 || gguf_get_kv_type(ml.metadata, kid) != GGUF_TYPE_ARRAY) {
        return false;
    }
    const size_t n = gguf_get_arr_n(ml.metadata, kid);
    const void * data = gguf_get_arr_data(ml.metadata, kid);
    out.resize(n);
    switch (gguf_get_arr_type(ml.metadata, kid)) {
        case GGUF_TYPE_INT32:  { const auto * p = (const int32_t  *) data; for (size_t i = 0; i < n; ++i) out[i] = p[i]; return true; }
        case GGUF_TYPE_UINT32: { const auto * p = (const uint32_t *) data; for (size_t i = 0; i < n; ++i) out[i] = (int64_t) p[i]; return true; }
        case GGUF_TYPE_INT64:  { const auto * p = (const int64_t  *) data; for (size_t i = 0; i < n; ++i) out[i] = p[i]; return true; }
        case GGUF_TYPE_UINT64: { const auto * p = (const uint64_t *) data; for (size_t i = 0; i < n; ++i) out[i] = (int64_t) p[i]; return true; }
        default: out.clear(); return false;
    }
}

static void dsv41_read_i32_vec(llama_model_loader & ml, const std::string & key, std::vector<int32_t> & out, bool required = false) {
    std::vector<int64_t> tmp;
    if (dsv41_read_int_vec(ml, key, tmp)) {
        out.resize(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) {
            out[i] = (int32_t) tmp[i];
        }
        return;
    }
    if (required) {
        throw std::runtime_error("deepseek41: missing required array key " + key);
    }
    out.clear();
}

// Graph input for DeepSeek-V4.1 multi-directory HF safetensors Engram tables.
class llm_graph_input_dsv41_engram : public llm_graph_input_i {
public:
    explicit llm_graph_input_dsv41_engram(const llama_model & model) : model(model) {}
    ~llm_graph_input_dsv41_engram() override = default;

    void set_input(const llama_ubatch * ubatch) override {
        if (!model.engram || !model.engram->enabled() || !ubatch || ubatch->n_tokens == 0) {
            return;
        }
        const int32_t n = (int32_t) ubatch->n_tokens;
        seq_ids.resize((size_t) n);
        positions.resize((size_t) n);
        for (int32_t t = 0; t < n; ++t) {
            const llama_seq_id sid = ubatch->seq_id ? ubatch->seq_id[t][0] : 0;
            const llama_pos    pos = ubatch->pos ? ubatch->pos[t] : t;
            seq_ids[(size_t) t]   = sid;
            positions[(size_t) t] = pos;
            const bool is_media = (ubatch->token == nullptr) || (ubatch->is_mixed() && ubatch->type[t]);
            if (is_media) {
                model.engram->set_dead(sid, (int64_t) pos);
            } else {
                model.engram->set_token(sid, (int64_t) pos, ubatch->token[t]);
            }
        }
        const size_t row_floats = (size_t) (model.engram->n_cols() * model.engram->row_dim());
        scratch.resize((size_t) n * row_floats);
        for (size_t s = 0; s < slot_tensors.size(); ++s) {
            if (!slot_tensors[s]) continue;
            model.engram->fetch_slot((int32_t) s, seq_ids.data(), positions.data(), n, scratch.data());
            ggml_backend_tensor_set(slot_tensors[s], scratch.data(), 0, scratch.size() * sizeof(float));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        if (slot_tensors.empty() || !slot_tensors[0]) return true;
        return slot_tensors[0]->ne[1] == params.ubatch.n_tokens;
    }

    const llama_model & model;
    std::vector<ggml_tensor *> slot_tensors; // [n_engram_slots] F32 [cols * dim, n_tokens]
    std::vector<llama_seq_id> seq_ids;
    std::vector<llama_pos>    positions;
    std::vector<float>        scratch;
};

// Graph input for DeepSeek-V4.1 2-stage candidate block pinning at candidate_source_layer_id.
class llm_graph_input_dsv41_cand : public llm_graph_input_i {
public:
    llm_graph_input_dsv41_cand(int64_t ratio, int64_t bsize) : ratio(ratio), bsize(bsize) {}
    ~llm_graph_input_dsv41_cand() override = default;

    void set_input(const llama_ubatch * ubatch) override {
        if (!ubatch || ubatch->n_tokens == 0) {
            return;
        }
        if (blk_ramp && blk_ramp->buffer) {
            const int64_t nblk = blk_ramp->ne[0];
            ramp_buf.resize((size_t) nblk);
            for (int64_t i = 0; i < nblk; ++i) {
                ramp_buf[(size_t) i] = (float) i;
            }
            ggml_backend_tensor_set(blk_ramp, ramp_buf.data(), 0, ramp_buf.size() * sizeof(float));
        }
        if (last_blk && last_blk->buffer) {
            const int64_t nt = (int64_t) ubatch->n_tokens;
            last_buf.resize((size_t) nt);
            for (int64_t t = 0; t < nt; ++t) {
                const int64_t p = ubatch->pos ? (int64_t) ubatch->pos[t] : t;
                const int64_t nvis = p >= 0 ? (p + 1) / ratio : 0;
                last_buf[(size_t) t] = (nvis - 1 >= 0) ? (float) ((nvis - 1) / bsize) : -1.0f;
            }
            ggml_backend_tensor_set(last_blk, last_buf.data(), 0, last_buf.size() * sizeof(float));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        const auto * mctx = static_cast<const llama_kv_cache_dsv4_context *>(params.mctx);
        const auto & plan = ratio == 1 ? mctx->get_csa_plan(params.ubatch) : mctx->get_hca_plan(params.ubatch);
        const int64_t nblk = (plan.n_kv + bsize - 1) / bsize;
        return blk_ramp != nullptr && last_blk != nullptr &&
               blk_ramp->ne[0] == nblk && last_blk->ne[1] == (int64_t) params.ubatch.n_tokens;
    }

    int64_t ratio = 1;
    int64_t bsize = 8;
    ggml_tensor * blk_ramp = nullptr; // F32 [nblk, 1]
    ggml_tensor * last_blk = nullptr; // F32 [1, n_tokens]
    std::vector<float> ramp_buf;
    std::vector<float> last_buf;
};

static bool dsv41_act_quant_enabled() {
    static const bool on = []() {
        const char * e = std::getenv("ILLAMA_ACT_QUANT");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return on;
}

// Per-token image position mask (1.0 for image embeddings, 0.0 for text tokens).
// Enables mixed image+text ubatches for Engram zero-gating and MoE VL bias selection.
class llm_graph_input_dsv41_vision : public llm_graph_input_i {
public:
    llm_graph_input_dsv41_vision() = default;
    ~llm_graph_input_dsv41_vision() override = default;

    void set_input(const llama_ubatch * ubatch) override {
        if (!img_mask || !img_mask->buffer || !ubatch || ubatch->n_tokens == 0) {
            return;
        }
        const int64_t nt = (int64_t) ubatch->n_tokens;
        buf.resize((size_t) nt);
        for (int64_t t = 0; t < nt; ++t) {
            const bool is_media = (ubatch->token == nullptr) || (ubatch->is_mixed() && ubatch->type[t] != 0);
            buf[(size_t) t] = is_media ? 1.0f : 0.0f;
        }
        ggml_backend_tensor_set(img_mask, buf.data(), 0, buf.size() * sizeof(float));
    }

    bool can_reuse(const llm_graph_params & params) override {
        return img_mask != nullptr && img_mask->ne[0] == (int64_t) params.ubatch.n_tokens;
    }

    ggml_tensor * img_mask = nullptr; // F32 [n_tokens]
    std::vector<float> buf;
};

// ggml_custom_op_t adapter invoking the model's external 3-tier MoE backend (e.g. Ds41MoeTier).
static void dsv41_moe_ext_custom_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    const auto * lctx = static_cast<const llama_model::moe_ext_layer_ctx *>(userdata);
    const ggml_tensor * t_x   = dst->src[0];
    const ggml_tensor * t_ids = dst->src[1];
    const ggml_tensor * t_wts = dst->src[2];
    const int32_t nt = (int32_t) dst->ne[1];
    if (!lctx || !lctx->model || !lctx->model->moe_ext_fn) {
        std::memset(dst->data, 0, ggml_nbytes(dst));
        return;
    }
    lctx->model->moe_ext_fn(
            lctx->il,
            nt,
            (const float   *) t_x->data,
            (const int32_t *) t_ids->data,
            (const float   *) t_wts->data,
            (float         *) dst->data,
            false,
            lctx->model->moe_ext_user_data);
}

} // namespace

void llama_model_deepseek41::load_arch_hparams(llama_model_loader & ml) {
    dsv41_get_key_pair(ml, LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, "rms_norm_eps", hparams.f_norm_rms_eps);
    dsv41_get_key_pair(ml, LLM_KV_ATTENTION_Q_LORA_RANK, "q_lora_rank", hparams.n_lora_q);
    dsv41_get_key_pair(ml, LLM_KV_ATTENTION_SLIDING_WINDOW, "sliding_window", hparams.n_swa);

    // Head dimensions & RoPE (V4.1 GGUFs store some numeric fields as u32 vs f32; read via dsv41_read_num)
    double num = 0.0;
    if (dsv41_read_num(ml, "deepseek41.head_dim", num) && num > 0.0) {
        const uint32_t d_head = (uint32_t) num;
        hparams.n_embd_head_k_full = d_head;
        hparams.n_embd_head_v_full = d_head;
        hparams.n_embd_head_k_swa  = d_head;
        hparams.n_embd_head_v_swa  = d_head;
    }
    if (dsv41_read_num(ml, "deepseek41.qk_rope_head_dim", num) && num > 0.0) {
        const uint32_t d_rope = (uint32_t) num;
        hparams.n_rot_full = d_rope;
        hparams.n_rot_swa  = d_rope;
    }
    if (dsv41_read_num(ml, "deepseek41.rope_theta", num) && num > 0.0) {
        hparams.rope_freq_base_train = (float) num;
    }
    if (dsv41_read_num(ml, "deepseek41.rope_scaling.factor", num) && num > 0.0) {
        hparams.rope_freq_scale_train = (float) (1.0 / num);
        if (num > 1.0) {
            hparams.rope_scaling_type_train = LLAMA_ROPE_SCALING_TYPE_YARN;
        }
    }
    if (dsv41_read_num(ml, "deepseek41.rope_scaling.beta_fast", num)) {
        hparams.yarn_beta_fast = (float) num;
    }
    if (dsv41_read_num(ml, "deepseek41.rope_scaling.beta_slow", num)) {
        hparams.yarn_beta_slow = (float) num;
    }
    if (dsv41_read_num(ml, "deepseek41.rope_scaling.original_max_position_embeddings", num) && num > 0.0) {
        hparams.n_ctx_orig_yarn = (uint32_t) num;
    }

    if (!ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false)) {
        ml.get_key_or_arr("deepseek41.moe_intermediate_size", hparams.n_ff_exp_arr, hparams.n_layer_all, true);
    }
    dsv41_get_key_pair(ml, LLM_KV_EXPERT_SHARED_COUNT, "n_shared_experts", hparams.n_expert_shared);
    dsv41_get_key_pair(ml, LLM_KV_EXPERT_WEIGHTS_SCALE, "routed_scaling_factor", hparams.expert_weights_scale);
    dsv41_get_key_pair(ml, LLM_KV_EXPERT_WEIGHTS_NORM, "norm_topk_prob", hparams.expert_weights_norm);

    if (!ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP, hparams.swiglu_clamp_exp, hparams.n_layer_all, false)) {
        float swiglu_limit = 0.0f;
        ml.get_key("deepseek41.swiglu_limit", swiglu_limit, false);
        std::fill(hparams.swiglu_clamp_exp.begin(), hparams.swiglu_clamp_exp.begin() + hparams.n_layer_all, swiglu_limit);
    }
    if (!ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_SHEXP, hparams.swiglu_clamp_shexp, hparams.n_layer_all, false)) {
        hparams.swiglu_clamp_shexp = hparams.swiglu_clamp_exp;
    }

    dsv41_get_key_pair(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, "index_n_heads", hparams.indexer_n_head);
    dsv41_get_key_pair(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, "index_head_dim", hparams.indexer_head_size);
    dsv41_get_key_pair(ml, LLM_KV_ATTENTION_INDEXER_TOP_K, "index_topk", hparams.indexer_top_k);

    dsv41_get_key_pair(ml, LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT, "o_groups", hparams.dsv4_o_group_count);
    dsv41_get_key_pair(ml, LLM_KV_ATTENTION_OUTPUT_LORA_RANK, "o_lora_rank", hparams.dsv4_o_lora_rank);
    dsv41_get_key_pair(ml, LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE, "compress_rope_theta", hparams.dsv4_compress_rope_base);
    dsv41_get_key_pair(ml, LLM_KV_HYPER_CONNECTION_COUNT, "hc_mult", hparams.dsv4_hc_mult);
    dsv41_get_key_pair(ml, LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, "hc_sinkhorn_iters", hparams.dsv4_hc_sinkhorn_iters);
    dsv41_get_key_pair(ml, LLM_KV_HYPER_CONNECTION_EPSILON, "hc_eps", hparams.dsv4_hc_eps);
    hparams.dsv4_hash_layer_count = 0;
    hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    if (!ml.get_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, false)) {
        std::vector<int32_t> ratios;
        dsv41_read_i32_vec(ml, "deepseek41.compress_ratios", ratios, true);
        if (ratios.size() < hparams.n_layer_all) {
            throw std::runtime_error("DeepSeek-V4.1 compress_ratios is shorter than num_hidden_layers");
        }
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.dsv4_compress_ratios[i] = (uint32_t) ratios[i];
        }
    }

    {
        std::vector<int32_t> tmp;
        dsv41_read_i32_vec(ml, "deepseek41.kv_source_layer_ids", tmp, false);
        hparams.n_dsv41_kv_sources = (uint32_t) std::min<size_t>(tmp.size(), hparams.dsv41_kv_sources.size());
        for (uint32_t i = 0; i < hparams.n_dsv41_kv_sources; ++i) hparams.dsv41_kv_sources[i] = tmp[i];

        tmp.clear();
        dsv41_read_i32_vec(ml, "deepseek41.index_source_layer_ids", tmp, false);
        hparams.n_dsv41_index_sources = (uint32_t) std::min<size_t>(tmp.size(), hparams.dsv41_index_sources.size());
        for (uint32_t i = 0; i < hparams.n_dsv41_index_sources; ++i) hparams.dsv41_index_sources[i] = tmp[i];
    }
    if (dsv41_read_num(ml, "deepseek41.candidate_source_layer_id", num)) hparams.dsv41_cand_layer  = (int32_t) num;
    if (dsv41_read_num(ml, "deepseek41.candidate_topk_blocks",     num)) hparams.dsv41_cand_blocks = (int32_t) num;
    if (dsv41_read_num(ml, "deepseek41.candidate_block_size",      num)) hparams.dsv41_cand_bsize  = (int32_t) num;

    // Engram metadata & multi-directory HF safetensors reader initialization
    {
        std::vector<int32_t> elayers;
        dsv41_read_i32_vec(ml, "deepseek41.engram.layer_ids", elayers, false);
        hparams.n_dsv41_engram_layers = (uint32_t) std::min<size_t>(elayers.size(), hparams.dsv41_engram_layers.size());
        for (uint32_t i = 0; i < hparams.n_dsv41_engram_layers; ++i) hparams.dsv41_engram_layers[i] = elayers[i];

        std::vector<int64_t> erows;
        dsv41_read_int_vec(ml, "deepseek41.engram.rows", erows);
        const uint32_t n_rows = (uint32_t) std::min<size_t>(erows.size(), hparams.dsv41_engram_rows.size());
        for (uint32_t i = 0; i < n_rows; ++i) hparams.dsv41_engram_rows[i] = erows[i];

        ml.get_key("deepseek41.engram.pad_id", hparams.dsv41_engram_pad, false);
        ml.get_key("deepseek41.engram.compressed_vocab_size", hparams.dsv41_engram_cvocab, false);
        std::string cfg_json;
        if (ml.get_key("deepseek41.config", cfg_json, false)) {
            double v = 0.0;
            if (dsv41_json_num(cfg_json, "engram_n_heads", v)) hparams.dsv41_engram_heads = (uint32_t) v;
            if (dsv41_json_num(cfg_json, "engram_head_dim", v)) hparams.dsv41_engram_dim = (uint32_t) v;
            if (dsv41_json_num(cfg_json, "engram_max_ngram_size", v)) hparams.dsv41_engram_ngram = (uint32_t) v;
        }

        // Open multi-dir Engram tables if configured via model params or ILLAMA_ENGRAM_DIRS
        std::string dirs_spec = engram_dirs;
        if (dirs_spec.empty()) {
            if (const char * env = std::getenv("ILLAMA_ENGRAM_DIRS"); env && env[0]) {
                dirs_spec = env;
            }
        }
        const auto dirs = llama_engram::split_dirs(dirs_spec.c_str());
        if (!dirs.empty() && hparams.n_dsv41_engram_layers > 0 && !hparams.no_alloc) {
            std::vector<int64_t> tm64, pr64, mult64;
            if (dsv41_read_int_vec(ml, "deepseek41.engram.token_map", tm64) &&
                dsv41_read_int_vec(ml, "deepseek41.engram.primes", pr64) &&
                dsv41_read_int_vec(ml, "deepseek41.engram.multipliers", mult64)) {
                llama_engram_config ecfg;
                ecfg.layers.assign(hparams.dsv41_engram_layers.begin(), hparams.dsv41_engram_layers.begin() + hparams.n_dsv41_engram_layers);
                ecfg.rows.assign(hparams.dsv41_engram_rows.begin(), hparams.dsv41_engram_rows.begin() + hparams.n_dsv41_engram_layers);
                ecfg.n_heads = hparams.dsv41_engram_heads;
                ecfg.dim     = hparams.dsv41_engram_dim;
                ecfg.ngram   = hparams.dsv41_engram_ngram;
                ecfg.pad_id  = hparams.dsv41_engram_pad;
                ecfg.token_map.resize(tm64.size());
                for (size_t i = 0; i < tm64.size(); ++i) ecfg.token_map[i] = (uint32_t) tm64[i];
                ecfg.primes.resize(pr64.size());
                for (size_t i = 0; i < pr64.size(); ++i) ecfg.primes[i] = (uint64_t) pr64[i];
                ecfg.multipliers = std::move(mult64);
                auto eng = std::make_shared<llama_engram>();
                std::string eerr;
                if (eng->open(ecfg, dirs, eerr)) {
                    engram = std::move(eng);
                } else {
                    LLAMA_LOG_WARN("deepseek41: %s\n", eerr.c_str());
                }
            }
        }
    }

    hparams.expert_gating_func = LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS;
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    hparams.set_swa_pattern(0);
    hparams.non_causal_type = LLAMA_NON_CAUSAL_TYPE_SWA_FULL;
    type = LLM_TYPE_UNKNOWN;
}

void llama_model_deepseek41::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t q_lora_rank     = hparams.n_lora_q;
    const int64_t n_ff_exp        = hparams.n_ff_exp();
    const int64_t n_expert_shared = hparams.n_expert_shared;
    const int64_t n_embd_head     = hparams.n_embd_head_k();
    const int64_t o_groups        = hparams.dsv4_o_group_count;
    const int64_t o_lora_rank     = hparams.dsv4_o_lora_rank;
    const int64_t hc_mult         = hparams.dsv4_hc_mult;
    const int64_t hc_dim          = hc_mult * n_embd;
    const int64_t hc_mix_dim      = (2 + hc_mult) * hc_mult;
    const int64_t n_embd_indexer  = hparams.indexer_head_size;

    // Detect per-expert mixed-quant V4.1 files (PTQ1_0 / Q2_0 / Q3_K split tensors).
    // When present, skip standard ffn_*_exps tensors and delegate routed MoE to the attached 3-tier backend.
    has_mixed_experts = (ml.get_weight("blk.0.ffn_exps_gu_type") != nullptr);
    if (has_mixed_experts) {
        LLAMA_LOG_INFO("deepseek41: detected per-expert mixed-quant GGUF (ffn_exps_gu_type); dense weights loaded in kllama, routed MoE delegated to 3-tier moe_ext backend\n");
    }

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    for (int i = 0; i < n_layer_all; ++i) {
        auto & layer = layers[i];
        const int flags = 0;

        layer.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, flags);
        layer.attn_sinks    = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,    "weight", i), {n_head}, flags);
        layer.wq_a          = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,      "weight", i), {n_embd, q_lora_rank}, flags);
        layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", i), {q_lora_rank}, flags);
        layer.wq_b          = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,      "weight", i), {q_lora_rank, n_head * n_embd_head}, flags);
        layer.wkv           = create_tensor(tn(LLM_TENSOR_ATTN_KV,       "weight", i), {n_embd, n_embd_head}, flags);
        layer.attn_kv_norm  = create_tensor(tn(LLM_TENSOR_ATTN_KV_NORM,  "weight", i), {n_embd_head}, flags);
        layer.wo_a          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_A,    "weight", i), {n_head * n_embd_head / o_groups, o_lora_rank, o_groups}, flags | TENSOR_ALLOW_RESHAPE);
        layer.wo_b          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_B,    "weight", i), {o_groups * o_lora_rank, n_embd}, flags);

        layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), {hc_dim, hc_mix_dim}, flags);
        layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), {hc_mix_dim}, flags);
        layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), {3}, flags);
        layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), {hc_dim, hc_mix_dim}, flags);
        layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), {hc_mix_dim}, flags);
        layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), {3}, flags);

        if (hparams.dsv41_is_kv_source(i)) {
            layer.attn_comp_wkv  = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_WKV,  "weight", i), {n_embd, n_embd_head}, flags);
            layer.attn_comp_norm = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_NORM, "weight", i), {n_embd_head}, flags);
            if (hparams.dsv4_compress_ratios[i] > 1) {
                layer.attn_comp_wgate = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_WGATE, "weight", i), {n_embd, n_embd_head}, flags);
            }
            layer.indexer_attn_k = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K, "weight", i), {n_embd_head, n_embd_indexer}, flags);
            layer.indexer_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", i), {n_embd_indexer}, flags);
        }
        if (hparams.dsv41_is_index_source(i)) {
            layer.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, hparams.indexer_n_head}, flags);
            layer.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {q_lora_rank, hparams.indexer_n_head * n_embd_indexer}, flags);
        }

        if (hparams.dsv41_engram_slot(i) >= 0 && hparams.dsv41_engram_ngram >= 2) {
            const int64_t eng_in = (int64_t) (hparams.dsv41_engram_ngram - 1) * hparams.dsv41_engram_heads * hparams.dsv41_engram_dim;
            layer.engram_q_norm = create_tensor(tn(LLM_TENSOR_ENGRAM_Q_NORM, "weight", i), {n_embd, hc_mult}, flags);
            layer.engram_k_norm = create_tensor(tn(LLM_TENSOR_ENGRAM_K_NORM, "weight", i), {n_embd, hc_mult}, flags);
            layer.engram_kv     = create_tensor(tn(LLM_TENSOR_ENGRAM_KV,     "weight", i), {eng_in, (hc_mult + 1) * n_embd}, flags);
        }

        layer.ffn_gate_inp       = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,       "weight", i), {n_embd, n_expert}, flags);
        layer.ffn_exp_probs_b    = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,    "bias",   i), {n_expert}, flags);
        layer.ffn_exp_probs_b_vl = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B_VL, "bias",   i), {n_expert}, flags | TENSOR_NOT_REQUIRED);
        layer.ffn_norm           = create_tensor(tn(LLM_TENSOR_FFN_NORM,           "weight", i), {n_embd}, flags);

        if (!has_mixed_experts) {
            layer.ffn_gate_exps  = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS,  "weight", i), {n_embd, n_ff_exp, n_expert}, flags);
            layer.ffn_down_exps  = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,  "weight", i), {n_ff_exp, n_embd, n_expert}, flags);
            layer.ffn_up_exps    = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,    "weight", i), {n_embd, n_ff_exp, n_expert}, flags);
        }

        layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_exp * n_expert_shared}, flags);
        layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_exp * n_expert_shared, n_embd}, flags);
        layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_exp * n_expert_shared}, flags);
    }
}

ggml_tensor * llama_model_deepseek41::graph::build_rope_v41(
        ggml_tensor * a,
        ggml_tensor * pos,
        int64_t       ratio,
        bool          back) const {
    const bool yarn = ratio != 0;
    const float base   = yarn ? hparams.dsv4_compress_rope_base : freq_base;
    const float fscale = yarn ? freq_scale : 1.0f;
    const float ext    = (yarn && fscale < 1.0f) ? 1.0f : 0.0f;
    const float attn   = (yarn && fscale < 1.0f) ? 1.0f / (1.0f + 0.1f * std::log(1.0f / fscale)) : 1.0f;
    const float bf     = yarn ? beta_fast : 0.0f;
    const float bsl    = yarn ? beta_slow : 0.0f;
    const int32_t orig = yarn ? n_ctx_orig : 0;
    const int32_t nd   = (int32_t) hparams.n_rot();
    ggml_tensor * r = back
        ? ggml_rope_ext_back(ctx0, a, pos, nullptr, nd, GGML_ROPE_TYPE_NORMAL, orig, base, fscale, ext, attn, bf, bsl)
        : ggml_rope_ext     (ctx0, a, pos, nullptr, nd, GGML_ROPE_TYPE_NORMAL, orig, base, fscale, ext, attn, bf, bsl);
    return ggml_rope_set_offset(r, (int32_t) (a->ne[0] - nd));
}

void llama_model_deepseek41::graph::build_hc_mixes_v41(
        ggml_tensor * x,
        ggml_tensor * hc_fn,
        ggml_tensor * hc_scale,
        ggml_tensor * hc_base,
        ggml_tensor ** pre_out,
        ggml_tensor ** post_out,
        ggml_tensor ** comb_out,
        int il) const {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];
    ggml_tensor * flat  = ggml_rms_norm(ctx0, ggml_reshape_2d(ctx0, x, hc * n_embd, nt), hparams.f_norm_rms_eps);
    ggml_tensor * mixes = ggml_mul_mat(ctx0, hc_fn, flat);
    ggml_mul_mat_set_prec(mixes, GGML_PREC_F32);
    cb(mixes, "dsv41_hc_mixes_raw", il);

    ggml_tensor * sc2   = ggml_view_1d(ctx0, hc_scale, 2, 0);
    ggml_tensor * bs2hc = ggml_view_1d(ctx0, hc_base, 2 * hc, 0);
    ggml_tensor * mix   = ggml_dsv41_hc_mixes(ctx0, mixes, sc2, bs2hc, hparams.dsv4_hc_eps);
    *pre_out  = ggml_view_2d(ctx0, mix, hc, nt, mix->nb[1], 0);
    *post_out = ggml_view_2d(ctx0, mix, hc, nt, mix->nb[1], (size_t) nt * mix->nb[1]);
    *comb_out = ggml_dsv4_hc_comb(ctx0, mixes, hc_scale, hc_base, hparams.dsv4_hc_eps, (int32_t) hparams.dsv4_hc_sinkhorn_iters);
}

ggml_tensor * llama_model_deepseek41::graph::build_engram_v41(
        const llama_model & model,
        ggml_tensor * x,
        ggml_tensor * engram_rows,
        ggml_tensor * img_mask,
        int il) const {
    const auto & layer = model.layers[il];
    if (!layer.engram_kv || !layer.engram_q_norm || !layer.engram_k_norm || !engram_rows) {
        return x;
    }
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];

    ggml_tensor * kv  = ggml_mul_mat(ctx0, layer.engram_kv, engram_rows); // [(hc + 1) * n_embd, nt]
    ggml_tensor * key = ggml_view_3d(ctx0, kv, n_embd, hc, nt, (size_t) n_embd * sizeof(float), kv->nb[1], 0);
    ggml_tensor * val = ggml_view_3d(ctx0, kv, n_embd, 1,  nt, (size_t) n_embd * sizeof(float), kv->nb[1], (size_t) hc * n_embd * sizeof(float));

    ggml_tensor * wqk  = ggml_mul(ctx0, layer.engram_q_norm, layer.engram_k_norm); // [n_embd, hc]
    ggml_tensor * hn   = ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps);
    ggml_tensor * kn   = ggml_rms_norm(ctx0, ggml_cont(ctx0, key), hparams.f_norm_rms_eps);
    ggml_tensor * dot  = ggml_sum_rows(ctx0, ggml_mul(ctx0, ggml_mul(ctx0, hn, wqk), kn)); // [1, hc, nt]
    dot = ggml_scale(ctx0, dot, 1.0f / std::sqrt((float) n_embd));

    // Signed square-root gate: sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6)))
    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, dot), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, dot), mag));
    if (img_mask != nullptr) {
        // Image positions receive zero Engram contribution (matches ds41_dense.cpp: gate * (1 - image))
        ggml_tensor * m = ggml_reshape_3d(ctx0, img_mask, 1, 1, nt);
        gate = ggml_mul(ctx0, gate, ggml_scale_bias(ctx0, m, -1.0f, 1.0f));
    }

    ggml_tensor * gv = ggml_mul(ctx0, ggml_repeat(ctx0, ggml_cont(ctx0, val), x), gate);
    x = ggml_add(ctx0, x, gv);
    cb(x, "dsv41_engram_out", il);
    return x;
}

ggml_tensor * llama_model_deepseek41::graph::build_attention_v41(
        const llama_model & model,
        llm_graph_input_dsv4 * inp_dsv4,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        ggml_tensor * blk_ramp,
        ggml_tensor * last_blk,
        ggml_tensor * & cand_blocks,
        std::vector<ggml_tensor *> & layer_top_k,
        bool act_quant,
        int il) const {
    const auto & layer = model.layers[il];
    llm_graph_input_dsv4_raw * inp_attn = inp_dsv4->get_raw();

    const int64_t DH          = hparams.n_embd_head_k();
    const int64_t NH          = n_head;
    const int64_t n_groups    = hparams.dsv4_o_group_count;
    const int64_t o_lora_rank = hparams.dsv4_o_lora_rank;
    const int64_t o_group_dim = (NH / n_groups) * DH;
    const int64_t ID          = hparams.indexer_head_size;
    const int64_t IH          = hparams.indexer_n_head;
    const int64_t nt          = cur->ne[1];
    const int64_t ratio       = hparams.dsv4_compress_ratios[il];
    const float   kq_scale    = 1.0f / std::sqrt((float) DH);

    GGML_ASSERT(DH == n_embd_head_v);
    GGML_ASSERT(NH % n_groups == 0);

    // 1) Query projection (no per-head Q norm in V4.1)
    ggml_tensor * qr = build_lora_mm(layer.wq_a, cur);
    qr = build_norm(qr, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(qr, "dsv41_qr", il);

    ggml_tensor * q = ggml_reshape_3d(ctx0, build_lora_mm(layer.wq_b, qr), DH, NH, nt);
    q = build_rope_v41(q, inp_pos, ratio, false);
    cb(q, "dsv41_q", il);

    // 2) Window K (= V) projection + FP8 fake quant (mode 0) -> SWA ring
    ggml_tensor * kv = build_lora_mm(layer.wkv, cur);
    kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
    kv = build_rope_v41(ggml_reshape_3d(ctx0, kv, DH, 1, nt), inp_pos, ratio, false);
    if (act_quant) {
        kv = ggml_dsv41_fake_quant(ctx0, ggml_cont(ctx0, kv), 0); // FP8_POW2_32
    }
    cb(kv, "dsv41_kv_raw", il);

    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, kv);
    const llama_kv_cache_dsv4_raw_context * mctx_raw = inp_attn->mctx;
    ggml_build_forward_expand(gf, mctx_raw->cpy_k(ctx0, kv, inp_attn->get_k_idxs(), il));
    ggml_tensor * raw_k = mctx_raw->get_k(ctx0, il);

    // 3) Compressed KV + indexer keys (only on kv_source layers)
    if (ratio > 0 && hparams.dsv41_is_kv_source(il)) {
        if (ratio == 1) {
            const auto & inp_c = inp_dsv4->get_csa();
            if (inp_c.state_write_idxs && inp_c.state_write_pos) {
                ggml_tensor * latent = build_lora_mm(layer.attn_comp_wkv, cur);
                latent = build_norm(latent, layer.attn_comp_norm, nullptr, LLM_NORM_RMS, il);
                cb(latent, "dsv41_comp_r1_latent", il);

                // Indexer keys from UNROTATED latent -> RoPE -> FP4 (mode 2)
                ggml_tensor * ik = build_lora_mm(layer.indexer_attn_k, latent);
                ik = build_norm(ik, layer.indexer_k_norm, nullptr, LLM_NORM_RMS, il);
                ik = build_rope_v41(ggml_reshape_3d(ctx0, ik, ID, 1, nt), inp_c.state_write_pos, ratio, false);
                if (act_quant) {
                    ik = ggml_dsv41_fake_quant(ctx0, ggml_cont(ctx0, ik), 2); // FP4_POW2_32
                }
                ggml_build_forward_expand(gf, inp_dsv4->mctx->get_lid()->cpy_k(ctx0, ik, inp_c.state_write_idxs, il));

                // Compressed KV -> RoPE -> FP4 (mode 1)
                ggml_tensor * lr = build_rope_v41(ggml_reshape_3d(ctx0, latent, DH, 1, nt), inp_c.state_write_pos, ratio, false);
                if (act_quant) {
                    lr = ggml_dsv41_fake_quant(ctx0, ggml_cont(ctx0, lr), 1); // FP4_E4M3_16
                }
                ggml_build_forward_expand(gf, inp_dsv4->mctx->get_csa()->cpy_k(ctx0, lr, inp_c.state_write_idxs, il));
            }
        } else if (ratio == 2) {
            const auto & inp_h = inp_dsv4->get_hca();
            if (inp_h.state_pos) {
                ggml_tensor * skv = build_lora_mm(layer.attn_comp_wkv, cur);
                ggml_tensor * ssc = build_lora_mm(layer.attn_comp_wgate, cur);
                ggml_mul_mat_set_prec(skv, GGML_PREC_F32);
                ggml_mul_mat_set_prec(ssc, GGML_PREC_F32);

                const auto * hca_state = inp_dsv4->mctx->get_hca_state();
                ggml_tensor * restored_kv = hca_state->get_kv_all(ctx0, il);
                ggml_tensor * restored_sc = hca_state->get_score_all(ctx0, il);
                if (inp_h.state_restore_src_idxs && inp_h.state_restore_dst_idxs) {
                    restored_kv = hca_state->cpy_kv(ctx0, ggml_get_rows(ctx0, restored_kv, inp_h.state_restore_src_idxs), inp_h.state_restore_dst_idxs, il);
                    restored_sc = hca_state->cpy_score(ctx0, ggml_get_rows(ctx0, restored_sc, inp_h.state_restore_src_idxs), inp_h.state_restore_dst_idxs, il);
                }

                ggml_tensor * base_kv = ggml_view_2d(ctx0, restored_kv, DH, hca_state->get_n_rows(), restored_kv->nb[1], 0);
                ggml_tensor * base_sc = ggml_view_2d(ctx0, restored_sc, DH, hca_state->get_n_rows(), restored_sc->nb[1], 0);
                ggml_tensor * src_kv  = ggml_concat(ctx0, base_kv, skv, 1);
                ggml_tensor * src_sc  = ggml_concat(ctx0, base_sc, ssc, 1);

                if (inp_h.state_write_idxs && inp_h.state_read_idxs && inp_h.state_write_pos) {
                    const int64_t n_blocks = inp_h.state_write_pos->ne[0];
                    ggml_tensor * vk = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, src_kv, inp_h.state_read_idxs), DH, 2, n_blocks);
                    ggml_tensor * vs = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, src_sc, inp_h.state_read_idxs), DH, 2, n_blocks);
                    vk = ggml_cont(ctx0, ggml_permute(ctx0, vk, 1, 0, 2, 3)); // [2, DH, n_blocks]
                    vs = ggml_cont(ctx0, ggml_permute(ctx0, vs, 1, 0, 2, 3));
                    ggml_tensor * latent = ggml_reshape_2d(ctx0, ggml_sum_rows(ctx0, ggml_mul(ctx0, vk, ggml_soft_max(ctx0, vs))), DH, n_blocks);
                    latent = build_norm(latent, layer.attn_comp_norm, nullptr, LLM_NORM_RMS, il);
                    cb(latent, "dsv41_comp_r2_latent", il);

                    // Indexer keys from UNROTATED latent -> RoPE -> FP4 (mode 2)
                    ggml_tensor * ik = build_lora_mm(layer.indexer_attn_k, latent);
                    ik = build_norm(ik, layer.indexer_k_norm, nullptr, LLM_NORM_RMS, il);
                    ik = build_rope_v41(ggml_reshape_3d(ctx0, ik, ID, 1, n_blocks), inp_h.state_write_pos, ratio, false);
                    if (act_quant) {
                        ik = ggml_dsv41_fake_quant(ctx0, ggml_cont(ctx0, ik), 2); // FP4_POW2_32
                    }
                    ggml_build_forward_expand(gf, inp_dsv4->mctx->get_lid_hca()->cpy_k(ctx0, ik, inp_h.state_write_idxs, il));

                    // Compressed KV -> RoPE -> FP4 (mode 1)
                    ggml_tensor * lr = build_rope_v41(ggml_reshape_3d(ctx0, latent, DH, 1, n_blocks), inp_h.state_write_pos, ratio, false);
                    if (act_quant) {
                        lr = ggml_dsv41_fake_quant(ctx0, ggml_cont(ctx0, lr), 1); // FP4_E4M3_16
                    }
                    ggml_build_forward_expand(gf, inp_dsv4->mctx->get_hca()->cpy_k(ctx0, lr, inp_h.state_write_idxs, il));
                }

                // Rollback snapshots + persist current state rows
                if (inp_h.state_snapshot_src_idxs && inp_h.state_snapshot_dst_idxs) {
                    ggml_tensor * snap_kv = ggml_concat(ctx0, restored_kv, skv, 1);
                    ggml_tensor * snap_sc = ggml_concat(ctx0, restored_sc, ssc, 1);
                    ggml_build_forward_expand(gf, hca_state->cpy_kv(ctx0, ggml_get_rows(ctx0, snap_kv, inp_h.state_snapshot_src_idxs), inp_h.state_snapshot_dst_idxs, il));
                    ggml_build_forward_expand(gf, hca_state->cpy_score(ctx0, ggml_get_rows(ctx0, snap_sc, inp_h.state_snapshot_src_idxs), inp_h.state_snapshot_dst_idxs, il));
                }
                ggml_build_forward_expand(gf, hca_state->cpy_kv(ctx0, ggml_get_rows(ctx0, skv, inp_h.state_persist_src_idxs), inp_h.state_persist_dst_idxs, il));
                ggml_build_forward_expand(gf, hca_state->cpy_score(ctx0, ggml_get_rows(ctx0, ssc, inp_h.state_persist_src_idxs), inp_h.state_persist_dst_idxs, il));
            }
        }
    }

    // 4) Attention core: raw SWA only (ratio 0) OR window + shared compressed top-k (ratio 1 / 2)
    ggml_tensor * out = nullptr;
    if (ratio == 0) {
        out = build_attn_mha(q, raw_k, raw_k, nullptr, inp_attn->get_kq_mask(), layer.attn_sinks, nullptr, 0, kq_scale, il);
        cb(out, "dsv41_attn_raw", il);
    } else {
        const int32_t kv_src_il  = hparams.dsv41_kv_src(il);
        const int32_t idx_src_il = hparams.dsv41_idx_src(il);
        GGML_ASSERT(kv_src_il >= 0 && idx_src_il >= 0);

        const auto & inp_comp = (ratio == 1) ? inp_dsv4->get_csa() : inp_dsv4->get_hca();
        const auto * comp_ctx = (ratio == 1) ? inp_dsv4->mctx->get_csa() : inp_dsv4->mctx->get_hca();
        const auto * idxk_ctx = (ratio == 1) ? inp_dsv4->mctx->get_lid() : inp_dsv4->mctx->get_lid_hca();
        GGML_ASSERT(inp_comp.kq_mask != nullptr);
        GGML_ASSERT(comp_ctx != nullptr && idxk_ctx != nullptr);

        const int64_t n_comp = inp_comp.kq_mask->ne[0];
        ggml_tensor * top_k = nullptr;

        if (hparams.dsv41_is_index_source(il)) {
            ggml_tensor * iq = build_lora_mm(layer.indexer_attn_q_b, qr);
            iq = build_rope_v41(ggml_reshape_3d(ctx0, iq, ID, IH, nt), inp_pos, ratio, false);
            if (act_quant) {
                iq = ggml_dsv41_fake_quant(ctx0, ggml_cont(ctx0, iq), 2); // FP4_POW2_32
            }
            ggml_tensor * iw = build_lora_mm(layer.indexer_proj, cur);
            iw = ggml_scale(ctx0, iw, 1.0f / std::sqrt((float) (ID * IH)));

            ggml_tensor * idxk = idxk_ctx->get_k(ctx0, kv_src_il);
            GGML_ASSERT(n_comp <= idxk->ne[2]);
            idxk = ggml_view_4d(ctx0, idxk, idxk->ne[0], idxk->ne[1], n_comp, idxk->ne[3],
                                idxk->nb[1], idxk->nb[2], idxk->nb[3], 0);

            const int64_t n_stream = idxk->ne[3];
            iq = ggml_view_4d(ctx0, iq, iq->ne[0], iq->ne[1], iq->ne[2] / n_stream, n_stream,
                              iq->nb[1], iq->nb[2], iq->nb[3] / n_stream, 0);
            iw = ggml_view_4d(ctx0, iw, iw->ne[0], iw->ne[1] / n_stream, iw->ne[2], n_stream,
                              iw->nb[1], iw->nb[2] / n_stream, iw->nb[3] / n_stream, 0);

            ggml_tensor * sc = nullptr;
            if (cparams.fused_lid) {
                ggml_tensor * lid_mask = inp_comp.kq_mask->type == GGML_TYPE_F16
                    ? inp_comp.kq_mask
                    : ggml_cast(ctx0, inp_comp.kq_mask, GGML_TYPE_F16);
                sc = ggml_lightning_indexer(ctx0, iq, idxk, iw, lid_mask);
                res->add_fused_node({LLM_FUSED_OP_LIGHTNING_INDEXER, sc, il});
            } else {
                ggml_tensor * iq_p = ggml_permute(ctx0, iq, 0, 2, 1, 3);
                ggml_tensor * ik_p = ggml_permute(ctx0, idxk, 0, 2, 1, 3);
                ggml_tensor * kq   = ggml_cont(ctx0, ggml_permute(ctx0, ggml_mul_mat(ctx0, ik_p, iq_p), 2, 1, 0, 3));
                sc = ggml_cont(ctx0, ggml_permute(ctx0, ggml_sum_rows(ctx0, ggml_mul(ctx0, ggml_relu(ctx0, kq), iw)), 2, 1, 0, 3));
                ggml_tensor * lid_mask = inp_comp.kq_mask->type == GGML_TYPE_F32
                    ? inp_comp.kq_mask
                    : ggml_cast(ctx0, inp_comp.kq_mask, GGML_TYPE_F32);
                sc = ggml_add(ctx0, sc, lid_mask);
            }
            cb(sc, "dsv41_idx_score", il);

            // 2-stage candidate block filtering / selection
            const int64_t CBS = hparams.dsv41_cand_bsize;
            const int64_t CB  = hparams.dsv41_cand_blocks;
            const int32_t cl  = hparams.dsv41_cand_layer;
            const bool cand_match = cl >= 0 && CBS > 0 && CB > 0 && (n_comp % CBS == 0) &&
                                    (int64_t) hparams.dsv4_compress_ratios[(size_t) cl] == ratio;
            if (cand_match && il > cl && cand_blocks != nullptr) {
                const int64_t nblk = n_comp / CBS;
                const int64_t ncb  = std::min<int64_t>(CB, nblk);
                ggml_tensor * m = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, CBS, nblk, nt), -INFINITY);
                ggml_tensor * z = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, CBS, ncb, nt), 0.0f);
                m = ggml_set_rows(ctx0, m, z, cand_blocks);
                m = ggml_reshape_4d(ctx0, m, n_comp, nt / n_stream, 1, n_stream);
                sc = ggml_add(ctx0, sc, m);
            }
            if (cand_match && il == cl && blk_ramp != nullptr && last_blk != nullptr) {
                const int64_t nblk = n_comp / CBS;
                const int64_t ncb  = std::min<int64_t>(CB, nblk);
                ggml_tensor * sc2 = ggml_reshape_2d(ctx0, sc, n_comp, nt);
                ggml_tensor * bm  = ggml_pool_2d(ctx0, sc2, GGML_OP_POOL_MAX, (int) CBS, 1, (int) CBS, 1, 0, 0);
                ggml_tensor * eq  = ggml_step(ctx0, ggml_scale_bias(ctx0, ggml_abs(ctx0, ggml_sub(ctx0, ggml_repeat(ctx0, blk_ramp, bm), last_blk)), -1.0f, 0.5f));
                bm = ggml_add(ctx0, bm, ggml_scale(ctx0, eq, 1e30f));
                cand_blocks = ggml_cont(ctx0, ggml_top_k(ctx0, bm, (int) ncb));
                cb(cand_blocks, "dsv41_cand_blocks", il);
            }

            const int64_t n_top_k = std::min<int64_t>(n_comp, hparams.indexer_top_k);
            top_k = ggml_cont(ctx0, ggml_top_k(ctx0, sc, (int) n_top_k));
            // Canonical ascending sort of top-k row ids for bit-reproducible Flash Attention accumulation
            ggml_tensor * tk2 = ggml_reshape_2d(ctx0, top_k, n_top_k, nt);
            tk2 = ggml_reshape_2d(ctx0,
                    ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, tk2, 1, n_top_k, nt),
                                  ggml_argsort(ctx0, ggml_cast(ctx0, tk2, GGML_TYPE_F32), GGML_SORT_ORDER_ASC)),
                    n_top_k, nt);
            top_k = ggml_reshape_4d(ctx0, tk2, n_top_k, nt / n_stream, 1, n_stream);
            cb(top_k, "dsv41_top_k", il);
            layer_top_k[(size_t) il] = top_k;
        } else {
            top_k = layer_top_k[(size_t) idx_src_il];
            GGML_ASSERT(top_k != nullptr);
        }

        ggml_tensor * comp_k = comp_ctx->get_k(ctx0, kv_src_il);
        GGML_ASSERT(n_comp <= comp_k->ne[2]);
        comp_k = ggml_view_4d(ctx0, comp_k, comp_k->ne[0], comp_k->ne[1], n_comp, comp_k->ne[3],
                              comp_k->nb[1], comp_k->nb[2], comp_k->nb[3], 0);

        ggml_tensor * k_all     = ggml_concat(ctx0, raw_k, comp_k, 2);
        ggml_tensor * raw_mask  = inp_attn->get_kq_mask();
        ggml_tensor * comp_mask = build_top_k_mask(inp_comp.kq_mask, top_k, "dsv41_comp_top_k_mask", il);
        ggml_tensor * kq_mask   = ggml_concat(ctx0, raw_mask, comp_mask, 0);

        const int64_t n_kv_max = std::min<int64_t>(raw_mask->ne[0], hparams.n_swa) + top_k->ne[0];
        out = build_attn_mha(q, k_all, k_all, nullptr, kq_mask, layer.attn_sinks, nullptr, n_kv_max, kq_scale, il);
        cb(out, "dsv41_attn_comp", il);
    }

    // 5) De-RoPE attention output + grouped output LoRA (wo_a -> wo_b)
    out = ggml_reshape_3d(ctx0, out, DH, NH, nt);
    out = build_rope_v41(out, inp_pos, ratio, true);
    cb(out, "dsv41_attn_derope", il);

    out = ggml_permute(ctx0, ggml_reshape_3d(ctx0, out, o_group_dim, n_groups, nt), 0, 2, 1, 3);
    ggml_tensor * oa = ggml_mul_mat(ctx0, layer.wo_a, out);
    oa = ggml_cont_2d(ctx0, ggml_permute(ctx0, oa, 0, 2, 1, 3), o_lora_rank * n_groups, nt);

    out = build_lora_mm(layer.wo_b, oa);
    cb(out, "dsv41_attn_out", il);
    return out;
}

llama_model_deepseek41::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llama_model_deepseek4::graph(params) {
    ggml_tensor * inp         = build_inp_embd(model.tok_embd);
    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();
    llm_graph_input_dsv4 * inp_dsv4 = build_inp_dsv4();
    llm_graph_input_dsv4_raw * inp_attn = inp_dsv4->get_raw();
    ggml_build_forward_expand(gf, inp_attn->self_kq_mask);

    // Register multi-dir Engram input tensors when Engram tables are attached.
    llm_graph_input_dsv41_engram * inp_eng = nullptr;
    if (model.engram && model.engram->enabled()) {
        auto eng = std::make_unique<llm_graph_input_dsv41_engram>(model);
        const int64_t width = model.engram->n_cols() * model.engram->row_dim();
        eng->slot_tensors.resize((size_t) model.engram->n_slots(), nullptr);
        for (int64_t s = 0; s < model.engram->n_slots(); ++s) {
            ggml_tensor * t = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, width, n_tokens);
            ggml_format_name(t, "dsv41_engram_in_%lld", (long long) s);
            ggml_set_input(t);
            eng->slot_tensors[(size_t) s] = t;
        }
        inp_eng = static_cast<llm_graph_input_dsv41_engram *>(res->add_input(std::move(eng)));
    }

    // Register 2-stage candidate block pinning inputs when candidate_source_layer_id is active.
    ggml_tensor * blk_ramp = nullptr;
    ggml_tensor * last_blk = nullptr;
    if (hparams.dsv41_cand_layer >= 0 && hparams.dsv41_cand_layer < (int32_t) n_layer &&
            hparams.dsv41_cand_bsize > 0 && hparams.dsv41_cand_blocks > 0) {
        const int64_t cand_ratio = hparams.dsv4_compress_ratios[(size_t) hparams.dsv41_cand_layer];
        const auto & cand_inp    = cand_ratio == 1 ? inp_dsv4->get_csa() : inp_dsv4->get_hca();
        if (cand_inp.kq_mask != nullptr && (cand_inp.kq_mask->ne[0] % hparams.dsv41_cand_bsize) == 0) {
            const int64_t nblk = cand_inp.kq_mask->ne[0] / hparams.dsv41_cand_bsize;
            auto cand = std::make_unique<llm_graph_input_dsv41_cand>(cand_ratio, hparams.dsv41_cand_bsize);
            cand->blk_ramp = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, nblk, 1);
            cand->last_blk = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_tokens);
            ggml_set_input(cand->blk_ramp);
            ggml_set_input(cand->last_blk);
            ggml_set_name(cand->blk_ramp, "dsv41_cand_blk_ramp");
            ggml_set_name(cand->last_blk, "dsv41_cand_last_blk");
            blk_ramp = cand->blk_ramp;
            last_blk = cand->last_blk;
            res->add_input(std::move(cand));
        }
    }

    // Register per-token vision mask when image embeddings or mixed image+text ubatches may appear.
    ggml_tensor * img_mask = nullptr;
    if (ubatch.embd != nullptr || ubatch.is_mixed()) {
        auto vis = std::make_unique<llm_graph_input_dsv41_vision>();
        vis->img_mask = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_tokens);
        ggml_set_input(vis->img_mask);
        ggml_set_name(vis->img_mask, "dsv41_img_mask");
        img_mask = vis->img_mask;
        res->add_input(std::move(vis));
    }

    const bool act_quant = dsv41_act_quant_enabled();
    ggml_tensor * cand_blocks = nullptr;
    std::vector<ggml_tensor *> layer_top_k((size_t) n_layer, nullptr);

    const int64_t hc = hparams.dsv4_hc_mult;
    // Layer 0 initial state: x = repeat(embd, hc), pre_state = [1, 0, ..., 0] (identity pre-mix)
    ggml_tensor * inpL = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, inp, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    ggml_tensor * pre_one = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_tokens), 1.0f);
    ggml_tensor * pre_state = ggml_pad(ctx0, pre_one, (int) (hc - 1), 0, 0, 0); // [hc, n_tokens]
    cb(inpL, "dsv41_hc_init", -1);

    for (int il = 0; il < n_layer; ++il) {
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = build_hc_mean(inpL);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        const auto & layer = model.layers[il];

        // 1) Pre-block Engram add (layers 1 & 14)
        const int32_t eslot = hparams.dsv41_engram_slot(il);
        if (eslot >= 0 && inp_eng && (size_t) eslot < inp_eng->slot_tensors.size()) {
            inpL = build_engram_v41(model, inpL, inp_eng->slot_tensors[(size_t) eslot], img_mask, il);
        }

        // 2) Single-pass V4.1 attention HC (pre-mix comes from previous FFN's pre_state)
        ggml_tensor * a_pre = nullptr, * a_post = nullptr, * a_comb = nullptr;
        build_hc_mixes_v41(inpL, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, &a_pre, &a_post, &a_comb, il);
        ggml_tensor * cur = ggml_dsv4_hc_pre(ctx0, inpL, pre_state);
        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // 3) V4.1 Attention (window SWA + shared compressed KV + shared lightning indexer + 2-stage candidates)
        cur = build_attention_v41(model, inp_dsv4, cur, inp_pos, blk_ramp, last_blk, cand_blocks, layer_top_k, act_quant, il);

        ggml_tensor * h = ggml_dsv4_hc_post(ctx0, cur, inpL, a_post, a_comb);
        cb(h, "dsv41_hc_attn_post", il);

        // 4) Single-pass V4.1 FFN HC (pre-mix comes from attention's a_pre; f_pre carried to next layer)
        ggml_tensor * f_pre = nullptr, * f_post = nullptr, * f_comb = nullptr;
        build_hc_mixes_v41(h, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, &f_pre, &f_post, &f_comb, il);
        cur = ggml_dsv4_hc_pre(ctx0, h, a_pre);
        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_build_forward_expand(gf, h);
        ggml_build_forward_expand(gf, f_post);
        ggml_build_forward_expand(gf, f_comb);

        // 5) MoE FFN (sqrtsoftplus + per-token VL bias blend + SwiGLU-clamp + shared expert)
        ggml_tensor * exp_probs_b = layer.ffn_exp_probs_b;
        if (img_mask != nullptr && layer.ffn_exp_probs_b_vl != nullptr) {
            if (ubatch.is_mixed()) {
                ggml_tensor * bt   = ggml_reshape_2d(ctx0, layer.ffn_exp_probs_b,    n_expert, 1);
                ggml_tensor * bv   = ggml_reshape_2d(ctx0, layer.ffn_exp_probs_b_vl, n_expert, 1);
                ggml_tensor * diff = ggml_repeat_4d(ctx0, ggml_sub(ctx0, bv, bt), n_expert, n_tokens, 1, 1);
                ggml_tensor * m    = ggml_reshape_2d(ctx0, img_mask, 1, n_tokens);
                exp_probs_b = ggml_add(ctx0, ggml_mul(ctx0, diff, m), bt);
            } else {
                exp_probs_b = layer.ffn_exp_probs_b_vl;
            }
        }

        ggml_tensor * moe_out = nullptr;
        if (layer.ffn_gate_exps != nullptr) {
            moe_out = build_moe_ffn(cur,
                    layer.ffn_gate_inp,
                    layer.ffn_up_exps,
                    layer.ffn_gate_exps,
                    layer.ffn_down_exps,
                    exp_probs_b,
                    n_expert, hparams.n_expert_used(),
                    LLM_FFN_SILU, hparams.expert_weights_norm,
                    hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il);
        } else {
            // External 3-tier mixed-quant MoE backend (e.g. Ds41MoeTier with PTQ1_0/Q2_0/Q3_K + O_DIRECT + SM120 MMQ)
            const int64_t n_used = hparams.n_expert_used();
            ggml_tensor * rl = build_lora_mm(layer.ffn_gate_inp, cur);
            ggml_mul_mat_set_prec(rl, GGML_PREC_F32);
            ggml_tensor * sc  = ggml_sqrt(ctx0, ggml_softplus(ctx0, rl));
            ggml_tensor * sel = exp_probs_b ? ggml_add(ctx0, sc, exp_probs_b) : sc;
            ggml_tensor * ids = ggml_argsort_top_k(ctx0, sel, (int) n_used);
            ggml_tensor * wts = ggml_reshape_2d(ctx0,
                    ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, sc, 1, n_expert, n_tokens), ids),
                    n_used, n_tokens);
            if (hparams.expert_weights_norm) {
                wts = ggml_div(ctx0, wts, ggml_scale_bias(ctx0, ggml_sum_rows(ctx0, wts), 1.0f, 1e-20f));
            }
            wts = ggml_scale(ctx0, wts, hparams.expert_weights_scale);

            model.moe_ext_layer_ctxs[(size_t) il] = { &model, il };
            ggml_tensor * args[3] = { cur, ids, wts };
            moe_out = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd, n_tokens, 1, 1,
                    args, 3, dsv41_moe_ext_custom_op, 1, (void *) &model.moe_ext_layer_ctxs[(size_t) il]);
        }
        cb(moe_out, "ffn_moe_out", il);

        ggml_tensor * ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp, nullptr, nullptr,
                layer.ffn_gate_shexp, nullptr, nullptr,
                layer.ffn_down_shexp, nullptr, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);

        inpL = ggml_dsv4_hc_post(ctx0, cur, h, f_post, f_comb);
        inpL = build_cvec(inpL, il);
        pre_state = f_pre;
        cb(inpL, "l_last", il);
    }

    if ((size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer]) {
        res->t_layer_inp[n_layer] = build_hc_mean(inpL);
        cb(res->t_layer_inp[n_layer], "layer_inp", n_layer);
        ggml_build_forward_expand(gf, res->t_layer_inp[n_layer]);
    }

    ggml_tensor * flat     = ggml_reshape_2d(ctx0, inpL, n_embd * hc, n_tokens);
    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    ggml_tensor * pre_out  = inp_out_ids ? ggml_get_rows(ctx0, pre_state, inp_out_ids) : pre_state;

    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : inpL;
    cb(res->t_h_nextn, "h_nextn", -1);

    if (inp_out_ids) {
        inpL = ggml_reshape_3d(ctx0, flat_out, n_embd, hc, n_outputs);
    }

    // V4.1 output head: hc_pre(x, final f_pre) -> output_norm -> output (no hc_head_fn)
    ggml_tensor * cur = ggml_dsv4_hc_pre(ctx0, inpL, pre_out);
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = ggml_mul_mat(ctx0, model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

std::unique_ptr<llm_graph_context> llama_model_deepseek41::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}
