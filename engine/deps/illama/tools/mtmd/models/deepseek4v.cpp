#include "models.h"

// DeepSeek-V4-Flash-Vision encoder (deepseek4v)
//
// native-resolution ViT (RMSNorm, SwiGLU, 2D RoPE, no CLS / learned pos-embd)
// then the "aligner": 3x3 patch merge (torch.nn.functional.unfold) + 2-layer GELU MLP
//
// the graph outputs the complete LLM token block, built from the aligner output and 4 learned sentinel embeddings:
//
//   [PAD]*lead_pad [START] <interleaved rows> [PAD]*pad_last [END]
//
// each aligner row ends with a NEWLINE, an odd row count is padded with a full row of PADs
// pairs of adjacent rows are interleaved column-wise ("N-layout")
// the mapping is precomputed on CPU as the "layout_idx" input (see set_input in clip.cpp)
//
// ref: inference/vision.py and inference/image_processor.py in the HF repo

ggml_cgraph * clip_graph_deepseek4v::build() {
    const int n_merge = hparams.n_merge;

    // 2D input positions
    ggml_tensor * positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_patches * 4);
    ggml_set_name(positions, "positions");
    ggml_set_input(positions);

    int sections[4] = {d_head/4, d_head/4, 0, 0};
    auto add_pos = [&](ggml_tensor * cur, const clip_layer &) {
        return ggml_rope_multi(ctx0, cur, positions, nullptr,
            d_head/2, sections, GGML_ROPE_TYPE_VISION,
            0, hparams.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    };

    const bool is_v41 = proj_type == PROJECTOR_TYPE_DEEPSEEK41V;
    const auto linear = [&](ggml_tensor * w, ggml_tensor * b, ggml_tensor * x) {
        auto * y = build_mm(w, x);
        ggml_prec_set_acc(y, GGML_PREC_F32);
        if (b && b->type != GGML_TYPE_F32) {
            b = ggml_cast(ctx0, b, GGML_TYPE_F32);
        }
        return b ? ggml_add(ctx0, y, b) : y;
    };
    ggml_tensor * cur;
    if (is_v41) {
        auto * image = build_inp_raw();
        auto * patch = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, patch_size, patch_size, 3);
        auto * patches = ggml_im2col(ctx0, patch, image, patch_size, patch_size, 0, 0, 1, 1, true, GGML_TYPE_F32);
        cb(patches, "patches", -1);
        const int patch_width = 3 * patch_size * patch_size;
        auto * weight = ggml_reshape_2d(ctx0, model.patch_embeddings_0, patch_width, n_embd);
        cur = linear(weight, model.patch_bias, ggml_reshape_2d(ctx0, patches, patch_width, n_patches));

        cb(cur, "patch", -1);
        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.layers[il];
            auto * norm = build_norm(cur, layer.ln_1_w, nullptr, NORM_TYPE_RMS, eps, il);
            cb(norm, "norm", il);
            auto * qkv = linear(layer.qkv_w, layer.qkv_b, norm);
            cb(qkv, "qkv", il);
            const auto head = [&](int index) {
                return ggml_view_3d(ctx0, qkv, d_head, n_head, n_patches,
                        d_head * qkv->nb[0], qkv->nb[1], index * n_embd * qkv->nb[0]);
            };
            auto * q = add_pos(head(0), layer);
            auto * k = add_pos(head(1), layer);
            auto * attn = build_attn(nullptr, nullptr, q, k, head(2), nullptr, kq_scale, il);
            auto * projected = linear(layer.o_w, layer.o_b, attn);
            cb(projected, "attn", il);
            cur = ggml_add(ctx0, cur, projected);
            norm = build_norm(cur, layer.ln_2_w, nullptr, NORM_TYPE_RMS, eps, il);

            ggml_tensor * gate;
            ggml_tensor * up;
            if (layer.ff_gate_w) {
                gate = linear(layer.ff_gate_w, nullptr, norm);
                up = linear(layer.ff_up_w, nullptr, norm);
            } else {
                auto * both = linear(layer.ff_up_w, nullptr, norm);
                const auto n_ff = hparams.n_ff;
                gate = ggml_view_2d(ctx0, both, n_ff, n_patches, both->nb[1], 0);
                up = ggml_view_2d(ctx0, both, n_ff, n_patches, both->nb[1], n_ff * both->nb[0]);
            }
            auto * hidden = ggml_mul(ctx0, ggml_silu(ctx0, gate), up);
            cur = ggml_add(ctx0, cur, linear(layer.ff_down_w, nullptr, hidden));
            cb(cur, "block", il);
        }
        cur = build_norm(cur, model.post_ln_w, nullptr, NORM_TYPE_RMS, eps, -1);
    } else {
        cur = build_vit(build_inp(), n_patches, NORM_TYPE_RMS, hparams.ffn_op, nullptr, add_pos);
    }
    cb(cur, "vit_out", -1);

    // aligner patch merge: zero-pad the patch grid to a multiple of n_merge
    // then F.unfold == im2col with a dummy kernel (same trick as pixtral)
    {
        cur = ggml_reshape_3d(ctx0, cur, n_embd, n_patches_x, n_patches_y);
        cur = ggml_permute(ctx0, cur, 2, 0, 1, 3); // [x, y, n_embd]
        cur = ggml_cont(ctx0, cur);

        const int pad_x = (n_merge - n_patches_x % n_merge) % n_merge;
        const int pad_y = (n_merge - n_patches_y % n_merge) % n_merge;
        if (pad_x || pad_y) {
            cur = ggml_pad(ctx0, cur, pad_x, pad_y, 0, 0);
        }

        ggml_tensor * kernel = is_v41
            ? ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_merge, n_merge, cur->ne[2])
            : ggml_view_3d(ctx0, cur, n_merge, n_merge, cur->ne[2], 0, 0, 0);
        cur = ggml_im2col(ctx0, kernel, cur, n_merge, n_merge, 0, 0, 1, 1, true, cur->type);
        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0], cur->ne[1] * cur->ne[2]);

        // aligner MLP (F.gelu in the reference == erf-based gelu)
        if (is_v41) {
            cur = linear(model.mm_1_w, model.mm_1_b, cur);
            cur = linear(model.mm_2_w, model.mm_2_b, ggml_gelu_erf(ctx0, cur));
        } else {
            cur = build_ffn(cur, model.mm_1_w, model.mm_1_b, nullptr, nullptr,
                            model.mm_2_w, model.mm_2_b, FFN_GELU_ERF, -1);
        }
        cb(cur, "aligner_out", -1);
    }

    // assemble the token block: append the sentinel embeddings as extra rows
    // then reorder everything with the precomputed layout index
    {
        const int64_t n_embd_out = cur->ne[0];
        const int64_t n_grid     = cur->ne[1]; // n_llm_w * n_llm_h

        // rows n_grid + 0..3, keep in sync with the index computation in set_input
        ggml_tensor * sentinels[] = {
            model.token_embd_img_start,
            model.token_embd_img_end,
            model.image_newline,
            model.token_embd_img_pad,
        };
        for (int i = 0; i < (is_v41 ? 3 : 4); ++i) {
            auto * tok = ggml_reshape_2d(ctx0, sentinels[i], n_embd_out, 1);
            if (is_v41 && tok->type != cur->type) {
                tok = ggml_cast(ctx0, tok, cur->type);
            }
            cur = ggml_concat(ctx0, cur, tok, 1);
        }

        const int n_llm_w = CLIP_ALIGN(n_patches_x, n_merge) / n_merge;
        const int n_llm_h = CLIP_ALIGN(n_patches_y, n_merge) / n_merge;
        const int n_out = is_v41 ? n_llm_h * (n_llm_w + 1) + 2
            : dsv4_get_block_layout(n_llm_w, n_llm_h, img.lead_pad).n_out;
        GGML_ASSERT(n_grid == n_llm_w * n_llm_h);

        ggml_tensor * layout_idx = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_out);
        ggml_set_name(layout_idx, "layout_idx");
        ggml_set_input(layout_idx);

        cur = ggml_get_rows(ctx0, cur, layout_idx);
    }

    // build the graph
    ggml_build_forward_expand(gf, cur);

    return gf;
}
