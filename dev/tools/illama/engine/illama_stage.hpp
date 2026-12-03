#pragma once
// illama stage protocol: any model split into contiguous layer ranges, one stage process per range, the stages
// chained over the common transport (illama_net: ordered frames, a writer thread, authenticated session resumption).
//
// Stage 0 (layers [0, k)) holds the command loop and the token ids; every later stage receives the previous one's
// output and passes its own on; the last stage (layers [m, n_layer)) returns the next tokens asked for.  One stage
// covering every layer is the single-PC case of the same thing.
//
// One process may run several stages (`--rows FILE`: any number of ranges, of one model file or several), all behind
// one listening port: the Hello a stage sends the next one names it (HOST:PORT#ID), and a dropped connection resumes
// into its own session whichever stage it is (illama::net::Hub).  So a PC needs one port for any number of stages.
//
// A step travels down the chain as frames, the generalisation of the two-host DeepSeek protocol:
//   Step     [pos0, n, mode, want, n token ids]  sent first, so the next stage can take inputs while this one computes
//                                                (want 3: a chain that ends before the last layer returns its output rows)
//   Patch    [layer, ...model bytes]             model state of an earlier stage's layer that a later stage reads (a
//                                                KV source, say); forwarded unchanged past stages that do not read it
//   Handoff  model bytes                         what the next stage's first layer needs (hidden state of each column)
//   StepEnd
// answered by Result [the asked tokens] - at once for a step that asks none, so stages overlap.  Reset, Context,
// Snapshot/Commit/Rollback (draft verification), Truncate, Memory, Draft, SavePrefix/LoadPrefix and Quit go down the chain and
// are acknowledged after every later stage has applied them.
//
// StepData appends input flags to Step: 1 = complete inputs, 2 = truncate to pos0, 4 = defer auxiliary KV.
// HandoffEnd has the same hidden bytes as Handoff and also ends the inputs.
// RoutePlan installs a direct result route and an optional KV fan-in route on an existing PC Hub. A direct result
// leaves [pos0, n] receipts on the original chain. Its hidden rows keep their original format.
//
// KvLayers [count, layers...] declares the KV replicas a later consumer needs. Native KvRows entries use type 3:
// [layer, part, 3, bytes+24, ggml_type, width, rotation, stored blocks]. Later entries may use the schema reference
// [high_bit | (2*layer+part), bytes, stored blocks]. The original result route can carry these after its hidden rows.
// A stage-kv/1 route prefixes each packet with [pos0, n]. A stage-kv/2 route uses [request, pos0, n]: request 0 is
// eager data; KvSync [request, keep_to] requests retained rows. Each KV owner ends it with [request, keep_to, 0,
// count, owned_layers...]. Main-chain Ready and every KV owner's completion are required before the replica is used.
//
// A model plugs in by registering a StageModel: its identity and geometry (ModelInfo), which boundaries are allowed,
// and how to load and run only layers [lo, hi).  Nothing here knows any particular model.
#include "illama_net.hpp"
#include "illama_stage_cache.hpp"

#include <climits>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace illama::stage {
using illama::net::Bytes;

constexpr const char * kProtocol = "illama-stage/5";

// What two neighbouring stages check agrees before any computation.
struct ModelInfo {
    std::string kind;           ///< the registered computation ("toy", "moe"; later "illama", "llama")
    std::string model_id;       ///< identity of the weights (the source file's SHA-256 for real models)
    int n_layer = 0;
    int vocab = 0;
    int eos = -1;               ///< end of sequence token (-1: none)
    size_t handoff_bytes = 0;   ///< bytes per column crossing a stage boundary
    std::string config;         ///< model settings every stage must share (precision, batch geometry, ...); after load
    std::string signature() const;
};

/// Settings every stage of a chain shares (the coordinator's), plus this stage's place and the model's own options.
struct Settings {
    std::string kind, model;
    // Stable occurrence and successor IDs distinguish repeated ranges in a preset.
    // Endpoint addresses are excluded so checkpoints survive reconnect/restart.
    std::string occurrence, successor;
    int lo = -1, hi = -1;
    int capacity = 1048576, context = 32768, batch = 128, span = 16, timeout = 120;
    std::string speculation = "off";   ///< off | lookup (copy from the history) | dspark (the model's own drafts)
    int draft_max = 5;
    float draft_confidence = 0.5f;
    bool batch_auto = false;
    std::vector<std::string> args;     ///< options the runner does not know, for the model
    size_t local_rows=1, local_remaining=1;
    bool head = true;                  ///< hi == n_layer: the output head too (false: the last layer's rows go back)
    bool first() const { return lo == 0; }
};

/// Columns pos0 .. pos0 + n - 1, after every earlier column.  Every stage gets the token ids (some layers read them,
/// e.g. n-gram tables).  mode: 0 = every layer; other values are the model's (DeepSeek: 1 = the encoder-only prefix
/// pass).  want: next tokens to return, 0 = none, 1 = the last column's, 2 = every column's.
struct Step { int pos0 = 0, n = 0, mode = 0, want = 0; std::vector<int32_t> tokens; bool defer_kv = false; int image_dim = 0; std::vector<int64_t> image_positions; std::vector<float> image_rows; };
struct KvChunk { int pos0, n; Bytes data; };
struct KvMetrics {
    uint64_t readback_calls=0, readback_waits=0, buffer_allocations=0, pinned_capacity=0;
    uint64_t async_readbacks=0, async_bytes=0, streamed_parts=0, queued_during_forward=0;
};

/// A saved conversation's identity; every stage's file of one save carries the same stamp.
struct PrefixMeta { std::string stamp; std::vector<int> history; int limit = 0, predicted = -1; };

struct Draft { int id; float confidence; };   ///< confidence: a logit, the coordinator applies a sigmoid

// Layers [lo, hi) of one model.
class StageModel {
public:
    virtual ~StageModel() = default;
    /// before load: kind, model_id, n_layer, vocab, eos; config and handoff_bytes may be filled only after load
    virtual ModelInfo info() const = 0;
    /// whether a stage boundary may sit right before `layer` (0 < layer < n_layer)
    virtual bool boundary_ok(int layer) const { (void) layer; return true; }
    /// the stages before may run other model files (even other architectures): the handshake warns instead of refusing
    virtual bool mixing() const { return false; }
    virtual void load(const Settings & s) = 0;
    // Optional expert cache: finalized only after every row allocated its baseline memory.
    virtual std::string placement_device() const { return {}; }
    virtual void finish_load(size_t remaining) { (void)remaining; }

    // ---- one step.  A later stage first gets its inputs: begin, then Patch frames and the Handoff, then inputs_done.
    virtual void image_input(const Step & step) { if (!step.image_positions.empty()) throw illama::net::RequestError("image embeddings unsupported by this stage model"); }
    virtual void begin(const Step & step) { (void) step; }
    virtual bool side_here(int layer) const { (void) layer; return false; }   ///< Patch frames of `layer` are read here
    virtual bool side_after(int layer) const { (void) layer; return false; }  ///< ... or by a later stage (forwarded)
    virtual void side(const Bytes & patch) { (void) patch; throw std::runtime_error("unexpected state patch"); }
    virtual void handoff(const Bytes & data) = 0;
    virtual void handoff(Bytes && data) { handoff(static_cast<const Bytes &>(data)); }
    virtual void inputs_done(const Step & step) { (void) step; }
    /// Run this stage's layers.  next: where this stage's own Patch frames go (nullptr on the last stage).  handoff: the
    /// next stage's input (left empty when it does not run its layers in this mode).  top: on the last stage, the next
    /// tokens step.want asks for.
    virtual void forward(const Step & step, illama::net::Sender * next, Bytes & handoff, std::vector<int32_t> & top) = 0;

    // ---- the conversation: every stage applies the same command
    virtual void reset() = 0;
    virtual void snapshot(int n) = 0;   ///< before n draft columns are tried
    virtual void commit() = 0;          ///< keep them
    virtual bool prefix_commit_enabled() const { return false; }
    virtual void commit_prefix(int n) { (void)n;throw net::RequestError("prefix commit unsupported"); }
    virtual void restore() = 0;         ///< back to the snapshot
    /// drop every column from position `to` on (a server reusing a cached prefix); before any state changed, a
    /// model that cannot throws illama::net::RequestError
    virtual void truncate(int to) { (void) to; throw illama::net::RequestError("this model cannot go back to an earlier position"); }
    /// the largest prompt batch this stage can run up to column target (memory)
    virtual int memory_batch(int target) { (void) target; return INT_MAX; }
    /// how many of a prompt's first columns may run in pass mode 1 (stage 0 decides; 0 = none)
    virtual int prefix_columns(int n, bool fresh) const { (void) n; (void) fresh; return 0; }
    /// stage 0: ask every column's next token (diagnostic dumps)
    virtual bool every_column() const { return false; }
    /// the last stage: draft tokens after the last column (speculation "dspark")
    virtual bool has_drafts() const { return false; }
    virtual std::vector<Draft> drafts() { return {}; }
    /// Small architecture-specific draft inputs, produced where the trunk embedding lives.
    virtual Bytes draft_request(int bonus) { (void)bonus;return {}; }
    virtual void set_draft_request(const Bytes & data) { if(!data.empty())throw illama::net::RequestError("unexpected draft inputs"); }

    /// Saved conversations.  Failures before any state changed throw illama::net::RequestError.
    virtual void prefix_supported() const { throw illama::net::RequestError("this model cannot save prefixes"); }
    virtual void save_prefix(const std::string & name, const PrefixMeta & meta) { (void) name; (void) meta; prefix_supported(); }
    /// validate this stage's file (stamp: the first stage's, or empty there); load_prefix() then restores it
    virtual PrefixMeta check_prefix(const std::string & name, const std::string & stamp) { (void) name; (void) stamp; prefix_supported(); return {}; }
    virtual void load_prefix() {}
    /// a server's draft reads the KV of `layers` (KvLayers): give what this stage's layers store each step (kv_rows);
    /// returns the layers this stage does not hold
    virtual std::vector<int> kv_out(const std::vector<int> & layers) { return layers; }
    /// after forward: this stage's KvRows entries for the step (empty: none)
    virtual Bytes kv_rows() { return {}; }
    virtual bool can_defer_kv() const { return false; }
    virtual std::vector<KvChunk> kv_retained(int keep_to) { (void) keep_to; return {}; }
    virtual uint64_t kv_retained_bytes() const { return 0; }
    virtual uint64_t kv_discarded_bytes() const { return 0; }
    virtual void kv_stream(std::function<void(KvChunk)> sink, std::function<void(const std::string &)> failed) { (void)sink; (void)failed; }
    virtual void kv_finish() {}
    virtual KvMetrics kv_metrics() const { return {}; }
    // ---- statistics
    virtual double busy_ms() const { return 0; }        ///< this stage's own compute, cumulative
    virtual int64_t busy_tokens() const { return 0; }
    virtual uint64_t side_bytes() const { return 0; }   ///< Patch bytes this stage sent (with frame headers)
    virtual MemoryCachePart memory_cache(const MemoryCacheRequest &) { throw net::RequestError("stage memory cache update is required"); }
    virtual bool owns_layer(int layer) const { (void)layer; return false; }
    virtual bool move_experts(int layer, const std::vector<int32_t> & experts, int target_tier, std::string & err) {
        (void)layer; (void)experts; (void)target_tier;
        err = "이 스테이지 모델은 실시간 전문가 이동을 지원하지 않습니다.";
        return false;
    }
    virtual bool set_layer_slot_limits(int, const std::array<int32_t, 3>&, std::string& err) {
        err = "이 모델은 레이어 슬롯 상한을 지원하지 않습니다.";
        return false;
    }
    virtual bool set_margins(double, double, std::string& err) {
        err = "이 모델은 실시간 여유 메모리 조정을 지원하지 않습니다.";
        return false;
    }
    virtual void set_lru_policy(int win, int min_miss, bool cpu_first = true) { (void)win; (void)min_miss; (void)cpu_first; }

};

using Factory = std::function<std::unique_ptr<StageModel>(const std::string & path, const std::vector<std::string> & args)>;
void register_model(const std::string & kind, Factory make);
std::unique_ptr<StageModel> make_model(const std::string & kind, const std::string & path, const std::vector<std::string> & args);
std::vector<std::string> model_kinds();
void register_builtin_models();   ///< every model this binary carries

/// `illama stage ...`: one stage process (see the usage text in illama_stage.cpp)
int stage_main(int argc, char ** argv);
std::string gguf_architecture(const std::string & path);
/// Embed this PC's prefix/tail rows beside its API sampler. The config contains quoted stage arguments.
void start_embedded_stages(const std::string & config);
}  // namespace illama::stage
