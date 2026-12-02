#include "moe_conversation.hpp"

#include "moe_exec.hpp"

#include <chrono>
#include <cstdio>

namespace illama::moe {

namespace {
using Clock = std::chrono::steady_clock;
}  // namespace

size_t MoeConvImage::bytes() const {
    size_t n = ids.size() * sizeof(int32_t) + stage0.size() + snap_logits.size() * sizeof(float);
    for (const auto & s : later_stages) n += s.size();
    for (const auto & c : checkpoints) n += c.bytes();
    return n;
}

MoeConversationServe::MoeConversationServe(int64_t cache_mib, int slots, int64_t min_tokens, int prompt_cache_every,
                                             const std::string & disk_root)
    : cache_((size_t) std::max<int64_t>(0, cache_mib) * 1024 * 1024, (size_t) std::max(0, slots), min_tokens),
      prompt_every_(std::max(0, prompt_cache_every)),
      disk_root_(disk_root) {}

bool MoeConversationServe::capture_image(MoePipeline & pipe, int64_t positions, MoeConvImage & out,
                                          std::string & err) const {
    out.stage0.clear();
    out.later_stages.clear();
    if (!pipe.dense(0).capture_conversation(positions, out.stage0)) {
        err = "stage0 capture: " + pipe.dense(0).last_error();
        return false;
    }
    for (int s = 1; s < pipe.n_stages(); ++s) {
        std::vector<uint8_t> blob;
        if (!pipe.dense(s).capture_conversation(positions, blob)) {
            err = "stage capture: " + pipe.dense(s).last_error();
            return false;
        }
        out.later_stages.push_back(std::move(blob));
    }
    return true;
}

bool MoeConversationServe::restore_image(MoePipeline & pipe, const MoeConvImage & in, std::string & err) const {
    if (!pipe.dense(0).restore_conversation(in.stage0)) {
        err = "stage0 restore: " + pipe.dense(0).last_error();
        return false;
    }
    if (in.later_stages.size() + 1 != (size_t) pipe.n_stages()) {
        err = "stage count mismatch";
        return false;
    }
    for (int s = 1; s < pipe.n_stages(); ++s)
        if (!pipe.dense(s).restore_conversation(in.later_stages[(size_t) s - 1])) {
            err = "stage restore: " + pipe.dense(s).last_error();
            return false;
        }
    return true;
}

illama::core::SavedConversation MoeConversationServe::pack(const MoeConvImage & img) const {
    illama::core::SavedConversation saved;
    saved.layer_lo = 0;
    saved.layer_hi = 0;
    saved.live.ids = img.ids;
    saved.checkpoints = img.checkpoints;
    saved.live.gdn = img.stage0;
    for (const auto & st : img.later_stages) {
        illama::core::SavedConversation part;
        part.live.gdn = st;
        saved.stage_images.push_back(std::move(part));
    }
    return saved;
}

bool MoeConversationServe::unpack(const illama::core::SavedConversation & saved, MoeConvImage & out) const {
    out.ids = saved.live.ids;
    out.checkpoints = saved.checkpoints;
    out.stage0 = saved.live.gdn;
    out.later_stages.clear();
    for (const auto & part : saved.stage_images) out.later_stages.push_back(part.live.gdn);
    return true;
}

bool MoeConversationServe::park_live(MoePipeline & pipe, const std::vector<int> & live_ids, int snap_len,
                                      int64_t positions, const std::vector<float> & snap_logits, std::string & err) {
    if (!enabled() || snap_len < 1 || (int64_t) live_ids.size() < snap_len) return true;
    if (!wants((int64_t) live_ids.size())) {
        std::fprintf(stderr,
                     "illama serve: conversation cache: skip parking (%zu tokens, below the minimum; parked=%zu)\n",
                     live_ids.size(), cache_.size());
        return true;
    }
    MoeConvImage img;
    img.ids.assign(live_ids.begin(), live_ids.begin() + snap_len);
    img.snap_logits = snap_logits;
    img.snap_pos = snap_len;
    const size_t est = img.bytes() + 4096;
    if (!cache_.make_room(est)) {
        std::fprintf(stderr,
                     "illama serve: conversation cache: skip parking (snapshot %zu MiB exceeds available budget)\n",
                     est >> 20);
        return true;
    }
    const auto t0 = Clock::now();
    if (!capture_image(pipe, positions, img, err)) {
        std::fprintf(stderr, "illama serve: conversation cache: skip parking (%s)\n", err.c_str());
        err.clear();
        return true;
    }
    illama::core::SavedConversation saved = pack(img);
    const size_t snap_bytes = saved.bytes();
    if (!cache_.put(std::move(saved))) {
        std::fprintf(stderr, "illama serve: conversation cache: skip parking (put refused)\n");
        return true;
    }
    std::fprintf(stderr,
                 "illama serve: conversation cache: parked %zu tokens in %.1f ms; parked=%zu bytes=%zu evictions=%zu "
                 "snapshot_bytes=%zu reused_kv_bytes=0\n",
                 img.ids.size(), std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), cache_.size(),
                 cache_.bytes(), cache_.evictions(), snap_bytes);
    return true;
}

int MoeConversationServe::try_restore(MoePipeline & pipe, const std::vector<int> & prompt, std::vector<int> & live_out,
                                       int & snap_len_out, std::vector<float> & snap_logits_out, std::string & err) {
    if (!enabled()) return 0;
    std::vector<illama::core::ConversationImageKey> imgs;
    const auto match = cache_.best(prompt, imgs, true);
    if (match.tokens <= 0) return 0;
    illama::core::SavedConversation saved = cache_.take(match.index);
    MoeConvImage img;
    if (!unpack(saved, img)) return 0;
    if (!restore_image(pipe, img, err)) {
        std::fprintf(stderr, "illama serve: conversation cache: restore failed (%s)\n", err.c_str());
        return 0;
    }
    live_out.assign(img.ids.begin(), img.ids.end());
    snap_len_out = (int) img.ids.size();
    snap_logits_out = img.snap_logits;
    std::fprintf(stderr, "illama serve: conversation cache: restored %zu tokens; parked=%zu bytes=%zu\n", img.ids.size(),
                 cache_.size(), cache_.bytes());
    return (int) match.tokens;
}

void MoeConversationServe::drop_all(MoePipeline & pipe) {
    (void) pipe;
    while (cache_.size() > 0) cache_.take(0);
}

void MoeConversationServe::maybe_checkpoint(MoePipeline & pipe, const std::vector<int> & ids, int64_t token_pos) {
    if (prompt_every_ <= 0 || token_pos <= 0 || token_pos % prompt_every_ != 0) return;
    MoeConvImage img;
    img.ids.assign(ids.begin(), ids.begin() + std::min<int64_t>((int64_t) ids.size(), token_pos));
    std::string err;
    if (!capture_image(pipe, token_pos, img, err)) return;
    illama::core::ConversationCheckpoint ck;
    ck.ids = img.ids;
    ck.gdn = img.stage0;
    for (const auto & st : img.later_stages) {
        illama::core::ConversationCheckpoint part;
        part.ids = ck.ids;
        part.gdn = st;
        ck.stage_parts.push_back(std::move(part));
    }
    (void) pipe;
    (void) ck;
}

}  // namespace illama::moe
