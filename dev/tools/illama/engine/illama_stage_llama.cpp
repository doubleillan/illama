// "llama": every architecture llama.cpp runs (the models `illama serve` serves) as a stage model of the common runner
// (illama_stage.hpp).  llama.cpp itself holds only layers [lo, hi) (llama_model_params.layer_lo/hi): the other
// layers' weights, KV and recurrent state are never loaded, the output of layer lo-1 comes in as the Handoff and the
// output of layer hi-1 goes out as it.  The architecture's own graph code is not touched; a boundary whose layers
// read state of a layer outside the range (a KV shared across layers, an embedding read by every layer) is refused
// when the context is created, with the reason.
//
// `illama serve --stage-prev HOST:PORT [--layers LO:N]` is the other end: llama.cpp's server holds the last layers
// (and the tokenizer, the chat template, the sampling and the API), and a chain of stages started with --hidden-out
// computes the earlier ones, answering each batch with its rows (PrefixLink below).
//
// Model options (after the runner's own): --model-id ID (the file's SHA-256; default: the file name and size, or the
// whole model's for a stage file), --mix (the stages before may run other files - a fine-tune's early layers and
// the base model's late ones, or even another architecture: the handshake only warns, and what does not fit stops
// the chain when it runs, with the reason),
// --gpu-layers N (default: all), --gpu N (this GPU only; -1: the CPU and RAM only, no GPU at all), --threads N, --rollback N (recurrent states kept for a server's rejected drafts), --flash-attn on|off|auto, --cache-type-k/-v TYPE, --dump-all FILE (the last stage: every
// column's logits, as int32 position + vocab floats, for the tests; the first stage then asks every column's token).
#include "illama_stage.hpp"
#include "illama_routes.hpp"
#include "illama_kv_wire.hpp"
#include "illama_llama_prefix.hpp"
#include "illama_expert_policy.hpp"
#include <atomic>
#include <thread>

#include "gguf.h"
#include "ggml-cpu.h"
#include "llama.h"
#include "illama-memory-report.h"
#ifdef ILLAMA_MOE_EXT
#include "illama_moe_tier.hpp"
#include "moe_sys.hpp"
#include "illama/program/placement_report.hpp"
#include <set>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <sstream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>

#ifdef ILLAMA_MOE_EXT
static void emit_llama_tier_placement(
        llama_context * ctx,
        const llama_model * model,
        illama::moe::IllamaMoeTier & tier,
        const std::string & path,
        const std::string & engram_file,
        int64_t l_begin,
        int64_t l_end,
        const std::string & dev_label,
        bool cpu_only,
        const char * engine_name) noexcept {
    if (!ctx || !model) return;
    try {
        std::vector<illama::placement::Row> rows;
        const int trunk = (int) model->hparams.n_layer();
        struct GroupKey {
            std::string kind, device;
            int layer;
            bool operator<(const GroupKey & o) const {
                return std::tie(kind, layer, device) < std::tie(o.kind, o.layer, o.device);
            }
        };
        std::map<GroupKey, illama::placement::Row> groups;
        std::set<std::tuple<const void *, const void *, size_t>> seen_tensors;
        for (const auto & entry : model->tensors_by_name) {
            const auto * tensor = entry.second;
            auto * buffer = tensor->buffer ? tensor->buffer : (tensor->view_src ? tensor->view_src->buffer : nullptr);
            if (!buffer || !tensor->data) continue;
            const auto key = std::make_tuple((const void *) buffer, (const void *) tensor->data, ggml_nbytes(tensor));
            if (!seen_tensors.insert(key).second) continue;
            const auto & name = entry.first;
            if (name.find("_exps.") != std::string::npos) continue;
            const bool engram = name.find("per_layer_token_embd") != std::string::npos ||
                                name.find("token_embd_per_layer") != std::string::npos ||
                                name.find("engram") != std::string::npos;
            int layer = -1;
            if (name.rfind("blk.", 0) == 0) std::sscanf(name.c_str(), "blk.%d.", &layer);
            std::string kind = engram ? "engram" : (layer >= trunk ? "mtp" : (layer >= 0 ? "layers" : "common"));
            std::string dev = ggml_backend_buffer_name(buffer) ? ggml_backend_buffer_name(buffer) : "unknown";
            const bool is_host_buf = ggml_backend_buffer_is_host(buffer);
            const bool is_mapped = dev.find("Mapped") != std::string::npos;
            auto & row = groups[{kind, dev, layer}];
            if (row.kind != kind || row.device != dev || row.layer != layer) {
                row.kind = kind;
                row.part = "weights";
                row.layer = layer;
                row.device = dev;
                row.path = (engram && !engram_file.empty()) ? engram_file : path;
                row.gpu = 0;
                row.ram = 0;
                row.file = 0;
            }
            const int64_t nb = (int64_t) ggml_nbytes(tensor);
            if (!is_host_buf) {
                row.gpu += nb;
            } else if (is_mapped || engram) {
                // Lazy CPU_Mapped tables (Engram/PLE, mmap'd token_embd) are backed on SSD, not pre-resident in RAM.
                row.file += nb;
            } else {
                row.ram += nb;
            }
        }
        for (auto & kv : groups) rows.push_back(std::move(kv.second));
        auto * memory = llama_get_memory(ctx);
        const auto kv_map = memory ? memory->memory_breakdown() : std::map<ggml_backend_buffer_type_t, size_t>{};
        for (const auto & entry : llama_get_memory_breakdown(ctx)) {
            const auto buft = entry.first;
            const auto & sizes = entry.second;
            const auto found = kv_map.find(buft);
            const size_t kv_bytes = found == kv_map.end() ? 0 : found->second;
            const char * dev = ggml_backend_buft_name(buft);
            const bool host = ggml_backend_buft_is_host(buft);
            if (kv_bytes > 0) {
                illama::placement::Row r;
                r.kind = "kv"; r.part = "K/V·순환 상태 버퍼"; r.layer = -1;
                r.device = dev ? dev : "unknown";
                r.gpu = host ? 0 : (int64_t) kv_bytes;
                r.ram = host ? (int64_t) kv_bytes : 0;
                r.file = 0;
                rows.push_back(std::move(r));
            }
            if (sizes.compute > 0) {
                illama::placement::Row r;
                r.kind = "state"; r.part = "작업 공간"; r.layer = -1;
                r.device = dev ? dev : "unknown";
                r.gpu = host ? 0 : (int64_t) sizes.compute;
                r.ram = host ? (int64_t) sizes.compute : 0;
                r.file = 0;
                rows.push_back(std::move(r));
            }
        }
        const auto & geom = tier.geom();
        const int64_t lo_clamped = std::max<int64_t>(0, l_begin);
        const int64_t hi_clamped = std::min<int64_t>(geom.n_layers, l_end);
        const auto frequencies = tier.recent_frequency_all_nonblocking(false);
        int64_t filled_gpu_experts = 0;
        for (int64_t l = lo_clamped; l < hi_clamped; ++l) {
            if (!geom.routed(l)) continue;
            illama::placement::Row row;
            row.kind = "layers";
            row.part = "experts";
            row.layer = (int) l;
            row.path = path;
            row.device = dev_label;
            row.gpu = 0; row.ram = 0; row.file = 0;
            for (int64_t e = 0; e < geom.n_experts; ++e) {
                const int64_t bytes = tier.expert_bytes(l, e);
                const bool gpu = tier.resident(l, e) || tier.in_remote(l, e);
                const bool ram = tier.in_arena(l, e) && !tier.in_remote(l, e);
                if (gpu) { row.gpu += bytes; row.gpu_experts.push_back((int) e); }
                if (ram) { row.ram += bytes; row.ram_experts.push_back((int) e); }
                if (!gpu && !ram) { row.file += bytes; row.file_experts.push_back((int) e); }
            }
            filled_gpu_experts += row.gpu;
            const size_t offset = (size_t) l * geom.n_experts;
            if (offset + geom.n_experts <= frequencies.size())
                row.recent_freq.assign(frequencies.begin() + offset, frequencies.begin() + offset + geom.n_experts);
            rows.push_back(std::move(row));
        }
        if (!cpu_only) {
            const int64_t mapped_gpu = (int64_t) tier.cache_mapped_bytes();
            if (mapped_gpu > filled_gpu_experts) {
                illama::placement::Row row;
                row.kind = "layers"; row.part = "expert_cache_free"; row.layer = -1;
                row.device = dev_label;
                row.gpu = mapped_gpu - filled_gpu_experts; row.ram = 0; row.file = 0;
                rows.push_back(std::move(row));
            }
            const int64_t tier_ws = (int64_t) tier.gpu_workspace_bytes();
            if (tier_ws > 0) {
                illama::placement::Row row;
                row.kind = "state"; row.part = "MoE staging/workspace"; row.layer = -1;
                row.device = dev_label;
                row.gpu = tier_ws; row.ram = 0; row.file = 0;
                rows.push_back(std::move(row));
            }
        }
        illama::placement::emit(rows, engine_name);
    } catch (...) {}
}
#endif

namespace illama::stage {
namespace {
namespace net = illama::net;
void require(bool ok, const std::string & what) { if (!ok) throw std::runtime_error("llama: " + what); }

// llama.cpp's log: warnings and errors to stderr, and the last error kept for the failure message
std::mutex g_log_mu;
std::string g_last_error;
void log_cb(ggml_log_level level, const char * text, void *) {
    if (level < GGML_LOG_LEVEL_WARN && !std::getenv("ILLAMA_STAGE_LOG")) return;
    std::fputs(text, stderr);
    if (level == GGML_LOG_LEVEL_ERROR) { std::lock_guard<std::mutex> l(g_log_mu); g_last_error = text; }
}
std::string last_error() {
    std::lock_guard<std::mutex> l(g_log_mu);
    std::string e = g_last_error;
    while (!e.empty() && (e.back() == '\n' || e.back() == '\r')) e.pop_back();
    return e.empty() ? "see the log" : e;
}

void backend_init() {
    static std::once_flag once;
    std::call_once(once, [] {
        llama_log_set(log_cb, nullptr);
        ggml_backend_load_all();
        llama_backend_init();
    });
}

// what two ends of a chain compare (ModelInfo), from the header and the vocabulary only (no weights)
struct Geometry {
    std::string arch, identity;   ///< identity: "file:size" of the whole model, the same in every stage file cut from it
    std::string mix;              ///< what files that may be mixed share: architecture, layers, width, the whole vocabulary
    int n_layer = 0, n_embd = 0, vocab = 0, eos = -1;
};
Geometry read_geometry(const std::string & path, const std::string & engram_file = {}) {
    Geometry g;
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.engram_file = engram_file.empty()?nullptr:engram_file.c_str();
    llama_model * m = llama_model_load_from_file(path.c_str(), mp);
    require(m != nullptr, "cannot read " + path + ": " + last_error());
    const llama_vocab * v = llama_model_get_vocab(m);
    g.vocab = llama_vocab_n_tokens(v);
    g.eos = llama_vocab_eos(v);
    // every token's text and the special ids (FNV-1a): files of one tokenizer agree, others almost surely not
    uint64_t tok = 1469598103934665603ull;
    auto mixin = [&](const void * p, size_t n) { for (size_t i = 0; i < n; ++i) { tok ^= ((const uint8_t *) p)[i]; tok *= 1099511628211ull; } };
    for (int32_t t = 0; t < g.vocab; ++t) {
        const char * s = llama_vocab_get_text(v, t);
        mixin(s, s ? std::strlen(s) + 1 : 0);
    }
    for (int32_t id : { llama_vocab_bos(v), llama_vocab_eos(v) }) mixin(&id, sizeof id);
    llama_model_free(m);
    // a vocabulary-only load reads no hyperparameters: the layer count and width come from the header
    gguf_init_params gp = {/*.no_alloc =*/ true, /*.ctx =*/ nullptr};
    gguf_context * h = gguf_init_from_file(path.c_str(), gp);
    require(h != nullptr, "cannot read the header of " + path);
    auto key = [&](const std::string & k) { return gguf_find_key(h, k.c_str()); };
    auto u32 = [&](const std::string & k, int64_t dflt) -> int64_t {
        const int64_t id = key(k);
        return id < 0 ? dflt : gguf_get_kv_type(h, id) == GGUF_TYPE_UINT32 ? (int64_t) gguf_get_val_u32(h, id) : (int64_t) gguf_get_val_i32(h, id);
    };
    const int64_t id_arch = key("general.architecture"), id_source = key("illama.stage.source");
    g.arch = id_arch < 0 ? "" : gguf_get_val_str(h, id_arch);
    int64_t n_blk = u32(g.arch + ".block_count", 0);
    if (n_blk <= 0) n_blk = u32(g.arch + ".num_hidden_layers", 0);
    g.n_layer = (int) (n_blk - u32(g.arch + ".nextn_predict_layers", 0));
    g.n_embd = (int) u32(g.arch + ".embedding_length", 0);
    if (g.n_embd <= 0) g.n_embd = (int) u32(g.arch + ".hidden_size", 0);
    g.identity = id_source >= 0 ? gguf_get_val_str(h, id_source)
                                : std::filesystem::path(path).filename().string() + ":" + std::to_string(std::filesystem::file_size(path));
    gguf_free(h);
    require(g.n_layer > 0 && g.n_embd > 0, "no layer count / width in the header of " + path);
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long) tok);
    g.mix = "mix:" + g.arch + ":" + std::to_string(g.n_layer) + ":" + std::to_string(g.n_embd) + ":" + std::to_string(g.vocab) + ":" + hex;
    return g;
}

ModelInfo info_of(const Geometry & g, const std::string & model_id, size_t row_bytes) {
    ModelInfo i;
    i.kind = "llama"; i.model_id = model_id.empty() ? g.identity : model_id;
    i.n_layer = g.n_layer; i.vocab = g.vocab; i.eos = g.eos;
    i.handoff_bytes = row_bytes;   // the layer output per column, as llama.cpp cut it (0: a single stage)
    i.config = g.arch;
    return i;
}

class Llama;
std::atomic<bool> g_embedded_stage{false};
std::atomic<bool> g_serve_loaded{false};
std::mutex g_deferred_stage_mu;
std::vector<Llama *> g_deferred_stages;
void finish_deferred_stages();


#ifdef ILLAMA_MOE_EXT
// Only the embedded sampler preloads. This is ordinary, bounded host RAM,
// without allocating VRAM or touching the final expert ranking / slot policy.
class StartupExpertReads final : public illama::moe::MoeBlobSource {
    using Id = std::pair<int32_t, int32_t>;
    std::unique_ptr<illama::moe::MoeBlobSource> source_;
    mutable std::mutex mutex_;
    mutable std::map<Id, std::vector<uint8_t>> ready_;
    mutable size_t hits_ = 0;
    std::atomic<bool> use_ready_{false};
    std::jthread reader_;
public:
    explicit StartupExpertReads(std::unique_ptr<illama::moe::MoeBlobSource> & source)
        : source_(std::move(source)) {}
    void start(const std::vector<Id> & order, size_t limit, uint64_t ram_floor) {
        std::vector<Id> jobs;
        for (const auto & id : order) {
            const size_t bytes = source_->expert_bytes(id.first, id.second);
            if (bytes == 0 || bytes > limit) break;
            limit -= bytes;
            jobs.push_back(id);
        }
        if (jobs.empty()) return;
        reader_ = std::jthread([this, jobs = std::move(jobs), ram_floor](std::stop_token stop) {
            size_t bytes_read = 0;
            try {
                for (const auto & id : jobs) {
                    const auto bytes = source_->expert_bytes(id.first, id.second);
                    const auto free = moe_sys::mem_available_bytes();
                    if (stop.stop_requested() || free <= ram_floor || free - ram_floor < bytes) break;
                    std::vector<uint8_t> blob(bytes);
                    source_->read(id.first, id.second, blob.data());
                    std::lock_guard<std::mutex> lock(mutex_);
                    ready_.emplace(id, std::move(blob));
                    bytes_read += bytes;
                }
            } catch (const std::exception & e) {
                // Optional optimization. Unread entries still use the regular source.
                std::fprintf(stderr, "stage-llama: startup expert read-ahead stopped: %s\n", e.what());
            }
            std::fprintf(stderr, "stage-llama: startup expert read-ahead staged %.1f MiB\n", double(bytes_read) / (1 << 20));
        });
    }
    void finish_reading() {
        if (reader_.joinable()) {
            reader_.request_stop();
            reader_.join();
        }
        use_ready_.store(!ready_.empty(), std::memory_order_release);
    }
    void release() {
        use_ready_.store(false, std::memory_order_release);
        std::lock_guard<std::mutex> lock(mutex_);
        if (!ready_.empty() || hits_) {
            std::fprintf(stderr, "stage-llama: startup expert read-ahead reused %zu experts\n", hits_);
        }
        ready_.clear();
    }

    const char * kind() const override { return source_->kind(); }
    bool open(std::string & err) override { return source_->open(err); }
    size_t blob_bytes() const override { return source_->blob_bytes(); }
    size_t blob_bytes(int64_t l) const override { return source_->blob_bytes(l); }
    size_t expert_bytes(int64_t l, int64_t e) const override { return source_->expert_bytes(l, e); }
    void read(int64_t l, int64_t e, uint8_t * dst) const override { source_->read(l, e, dst); }
    void read_for_move(int64_t l, int64_t e, uint8_t * dst) const override { source_->read_for_move(l, e, dst); }
    void read_part(int64_t l, int64_t e, int p, int n, uint8_t * dst) const override { source_->read_part(l, e, p, n, dst); }
    void read_staged(int64_t l, int64_t e, uint8_t * dst, uint8_t * scratch, size_t n) const override {
        source_->read_staged(l, e, dst, scratch, n);
    }
    size_t read_staged_scratch() const override { return source_->read_staged_scratch(); }
    void advise(int64_t l, int64_t e) const override { source_->advise(l, e); }
    bool read_resident(int64_t l, int64_t e, uint8_t * dst, uint8_t * scratch, size_t n) const override {
        if (use_ready_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto it = ready_.find({(int32_t) l, (int32_t) e});
            if (it != ready_.end()) {
                std::memcpy(dst, it->second.data(), it->second.size());
                ++hits_;
                return false; // staged data is not a new direct I/O read
            }
        }
        return source_->read_resident(l, e, dst, scratch, n);
    }
};
std::atomic<bool> g_startup_expert_reader_claimed{false};
#endif


class Llama final : public StageModel {
public:
    Llama(const std::string & path, const std::vector<std::string> & args) : path_(path) {
        backend_init();
        bool cache_floor_seen=false;
        for (size_t i = 0; i < args.size(); ++i) {
            const auto & a = args[i];
            auto value = [&]() -> std::string { require(i + 1 < args.size(), a + " needs a value"); return args[++i]; };
            if (a == "--model-id") model_id_ = value();
            else if (a == "--prefix-dir") prefix_dir_ = value();
            else if (a == "--mix") mix_ = true;
            else if (a == "--engram-file") engram_file_ = value();
            else if (a == "--engram") {
                const auto v = value();
                if (!engram_dirs_.empty()) engram_dirs_ += ';';
                engram_dirs_ += v;
            }
            else if (a == "--expert-rank" || a == "--ranked") expert_rank_ = value();
            else if (a == "--arena-gib") arena_gib_ = std::stod(value());
            else if (a == "--slots-gib") slots_gib_ = std::stod(value());
            else if (a == "--pcie-frac") pcie_frac_ = std::stod(value());
            else if (a == "--expert-placement") {const auto v=value();require(v=="on" || v=="off","--expert-placement on|off");expert_placement_=v=="on";}
            else if (a == "--gpu-layers") gpu_layers_ = std::stoi(value());
            else if (a == "--cpu") gpu_ = -1;
            else if (a == "--gpu" || a == "--device") gpu_ = std::stoi(value());   // this GPU only (stages of one process may use others); -1: none, CPU only
            else if (a == "--threads") threads_ = std::stoi(value());
            else if(a=="--cache-ram-floor-bytes"){const auto n=std::stoull(value());cache_ram_floor_=cache_floor_seen?std::max<uint64_t>(cache_ram_floor_,n):n;cache_floor_seen=true;}
            else if (a == "--rollback") rollback_ = std::stoi(value());   // the server's draft size: recurrent states kept to go back
            else if (a == "--dump-all") dump_path_ = value();
            else if (a == "--cache-type-k" || a == "--cache-type-v") {
                // the KV precision, as llama.cpp's server names it (f16, q8_0, ...): every stage as its server
                const auto v = value();
                ggml_type t = GGML_TYPE_COUNT;
                for (int i = 0; i < GGML_TYPE_COUNT; ++i)
                    if (ggml_type_name((ggml_type) i) && v == ggml_type_name((ggml_type) i)) t = (ggml_type) i;
                require(t != GGML_TYPE_COUNT, a + ": unknown type " + v);
                (a == "--cache-type-k" ? type_k_ : type_v_) = t;
            }
            else if (a == "--expert-vram-policy" || a == "--expert-ram-policy") {
                int & policy = a == "--expert-vram-policy" ? expert_vram_policy_ : expert_ram_policy_;
                policy = illama::moe::expert_policy_value(value());
                require(policy >= 0, a + ": expected auto, frequency, lru or fixed");
            }
            else if (a == "--flash-attn") {
                const auto v = value();
                require(v == "on" || v == "off" || v == "auto", "--flash-attn on|off|auto");
                flash_attn_ = v == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED : v == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
            } else throw std::runtime_error("llama: unknown option " + a);
        }
        geo_ = read_geometry(path,engram_file_);
        n_layer_ = geo_.n_layer; vocab_ = geo_.vocab; eos_ = geo_.eos;
        if (mix_ && model_id_.empty()) model_id_ = geo_.mix;   // any file of the same shape and vocabulary
    }
    ~Llama() override {
        {
            std::lock_guard<std::mutex> lock(g_deferred_stage_mu);
            g_deferred_stages.erase(std::remove(g_deferred_stages.begin(), g_deferred_stages.end(), this), g_deferred_stages.end());
        }
        if (dump_) std::fclose(dump_);
        if (batch_.token) llama_batch_free(batch_);
        if (ctx_) llama_free(ctx_);
        model_owner_.reset();
#ifdef ILLAMA_MOE_EXT
        if (moe_tier_) { moe_tier_->close(); moe_tier_.reset(); }
        moe_blobs_.reset();
#endif
    }

    ModelInfo info() const override { return info_of(geo_, model_id_, row_bytes_); }
    bool mixing() const override { return mix_; }

    void load(const Settings & set) override { load(set, false); }

    // inputs: also hold the input layer (token embedding tables), for architectures whose later layers read it
    void load(const Settings & set, bool inputs) {
        lo_ = set.lo; hi_ = set.hi; head_ = set.head;
        occurrence_ = set.occurrence; successor_ = set.successor;
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = gpu_layers_;
        mp.engram_file = engram_file_.empty()?nullptr:engram_file_.c_str();
        mp.engram_dirs = engram_dirs_.empty()?nullptr:engram_dirs_.c_str();
#ifdef ILLAMA_MOE_EXT
        use_uniform_moe_tier_ = false;
        startup_reads_ = nullptr;
        moe_blobs_.reset();
        moe_tier_.reset();
        if (lo_ < hi_ && (expert_placement_ || slots_gib_ >= 0.0 || arena_gib_ >= 0.0 || !expert_rank_.empty()) &&
                !std::getenv("ILLAMA_DISABLE_UNIFORM_MOE_TIER")) {
            std::string probe_err;
            illama::moe::MoeMoeGeom probed;
            if (probe_uniform_moe_tier(path_, probed, probe_err)) {
                use_uniform_moe_tier_ = true;
                moe_geom_ = std::move(probed);
                mp.skip_routed_experts = true;
            } else if (!probe_err.empty()) {
                std::fprintf(stderr, "stage-llama: uniform IllamaMoeTier skipped (%s); using llama_moe_cache\n", probe_err.c_str());
            }
        }
#endif
        llama_model_tensor_buft_override experts[] = {{"\\.ffn_(up|down|gate|gate_up)_(ch|)exps",ggml_backend_cpu_buffer_type()}, {nullptr,nullptr}};
        if (expert_placement_ && !mp.skip_routed_experts) mp.tensor_buft_overrides=experts;
        static ggml_backend_dev_t no_devices[] = { nullptr };
        if (gpu_ >= 0) { mp.split_mode = LLAMA_SPLIT_MODE_NONE; mp.main_gpu = gpu_; }
        else if (gpu_ == -1) { mp.devices = no_devices; mp.n_gpu_layers = 0; }   // the CPU and RAM only
        mp.layer_lo = lo_; mp.layer_hi = hi_; mp.layer_inputs = inputs;
        mp.layer_no_head = !head_;   // the last layer's rows go back to a server holding only the output head
        const auto canonical=std::filesystem::weakly_canonical(path_).u8string();
        std::ostringstream identity;
        identity << std::string(canonical.begin(),canonical.end()) << ':' << std::filesystem::file_size(path_) << ':'
                 << std::filesystem::last_write_time(path_).time_since_epoch().count() << ':' << lo_ << ':' << hi_ << ':'
                 << gpu_ << ':' << gpu_layers_ << ':' << inputs << ':' << head_ << ':' << expert_placement_ << ':' << mp.skip_routed_experts << ':' << engram_file_;
        static std::mutex weight_mutex;
        static std::map<std::string,std::weak_ptr<llama_model>> weights;
        {
            std::lock_guard<std::mutex> lock(weight_mutex);
            const char * share=std::getenv("ILLAMA_CLUSTER_SHARE_WEIGHTS");
            const bool enabled=share&&std::strcmp(share,"1")==0 && !mp.skip_routed_experts;
            if(enabled) model_owner_=weights[identity.str()].lock();
            if(model_owner_)std::fprintf(stderr,"stage: reusing immutable weights for layers [%d, %d), independent context\n",lo_,hi_);
            if (!model_owner_) {
                model_owner_.reset(llama_model_load_from_file(path_.c_str(),mp),llama_model_free);
                // The external-MoE model's callback points at this stage, so its owner cannot be shared.
                if (enabled && model_owner_ && !llama_model_has_mixed_experts(model_owner_.get())) {
                    weights[identity.str()] = model_owner_;
                }
                for (auto it=weights.begin();it!=weights.end();) {
                    if (it->second.expired()) it=weights.erase(it);else ++it;
                }
            }
            model_=model_owner_.get();
        }
        require(model_ != nullptr, "cannot load layers [" + std::to_string(lo_) + ", " + std::to_string(hi_) + "): " + last_error());

#ifdef ILLAMA_MOE_EXT
        if (llama_model_has_mixed_experts(model_)) {
            std::string err;
            auto fb = std::make_unique<illama::moe::MoeFileBlobs>(path_);
            require(fb->open(err), "mixed-quant MoeFileBlobs open failed: " + err);
            moe_geom_ = fb->geom();
            moe_blobs_ = std::move(fb);
        } else if (use_uniform_moe_tier_) {
            std::string err;
            auto gb = std::make_unique<illama::moe::MoeGgufBlobs>(moe_geom_, path_);
            require(gb->open(err), "uniform-quant MoeGgufBlobs open failed: " + err);
            moe_blobs_ = std::move(gb);
        }
        if (moe_blobs_) {
            llama_model_set_moe_ext(model_, &Llama::moe_ext_dispatch, this);
#ifdef GGML_USE_CUDA
            // Register before context reservation. A stage pinned to one GPU owns
            // its stream's expert buffers. Automatic multi-GPU splits may not.
            if (gpu_ >= 0 && gpu_layers_ != 0 && slots_gib_ != 0.0) {
                llama_model_set_moe_ext_cuda(model_, &Llama::moe_ext_dispatch_cuda,
                                             &Llama::moe_ext_graph_ok, this);
            }
#endif
        }
#endif

        // one ubatch per step: a later stage's input rows must fit one (llama_set_stage_input)
        n_ctx_ = set.context;
        n_ubatch_ = std::max({set.batch, set.draft_max + 1, 1});
        auto cp = llama_context_default_params();
        cp.n_ctx = (uint32_t) n_ctx_;
        cp.n_batch = cp.n_ubatch = (uint32_t) n_ubatch_;
        cp.n_seq_max = 1;
        cp.n_rs_seq = (uint32_t) std::max(rollback_, 0);   // llama.cpp clamps it to 0 where the architecture cannot go back
        // a sliding-window layer keeps its window, as the server does (llama.cpp's own default holds the whole context)
        cp.swa_full = false;
        cp.flash_attn_type = flash_attn_;
        if (type_k_ != GGML_TYPE_COUNT) cp.type_k = type_k_;
        if (type_v_ != GGML_TYPE_COUNT) cp.type_v = type_v_;
        if (threads_ > 0) cp.n_threads = cp.n_threads_batch = threads_;
        if (gpu_ == -1) cp.op_offload = false;   // no GPU for the CPU's own weights either
        ctx_ = llama_init_from_model(model_, cp);
#ifdef ILLAMA_MOE_EXT
        if (ctx_ && moe_blobs_) {
            llama_set_abort_callback(ctx_, [](void * data) {
                return static_cast<Llama *>(data)->moe_failed_.load(std::memory_order_acquire);
            }, this);
        }
#endif
        if (!ctx_ && !inputs && last_error().find("load them with layer_inputs") != std::string::npos) {
            std::fprintf(stderr, "stage: layers [%d, %d) read the input layer: loading it on this stage too\n", lo_, hi_);
#ifdef ILLAMA_MOE_EXT
            moe_blobs_.reset();
            moe_tier_.reset();
#endif
            model_owner_.reset(); model_ = nullptr;
            return load(set, true);
        }
        require(ctx_ == nullptr || llama_stage_context_local(ctx_), "stage context unexpectedly bound to the API source");
        require(ctx_ != nullptr, "layers [" + std::to_string(lo_) + ", " + std::to_string(hi_) + "): " + last_error());
        batch_ = llama_batch_init(n_ubatch_, 0, 1);
        row_bytes_ = llama_model_stage_row_bytes(model_);
        require(row_bytes_ > 0 || (lo_ == 0 && hi_ == n_layer_ && head_), "llama.cpp gave no stage row size");
        if (!dump_path_.empty() && hi_ == n_layer_ && head_) {
            dump_ = std::fopen(dump_path_.c_str(), "wb");
            require(dump_ != nullptr, "cannot write " + dump_path_);
        }
    }

    std::string placement_device() const override {
#ifdef ILLAMA_MOE_EXT
        if ((expert_placement_ || moe_blobs_ != nullptr) && gpu_ >= 0) return "gpu:" + std::to_string(gpu_);
        return "";
#else
        return expert_placement_ && gpu_>=0 ? "gpu:"+std::to_string(gpu_) : "";
#endif
    }
    int gpu_index() const { return gpu_; }

    void finish_load(size_t remaining) override {
        const bool needs_moe =
#ifdef ILLAMA_MOE_EXT
            (moe_blobs_ && !moe_tier_) ||
#endif
            (expert_placement_ && gpu_ >= 0);
        if (needs_moe && g_embedded_stage.load(std::memory_order_acquire) && !g_serve_loaded.load(std::memory_order_acquire)) {
            {
                std::lock_guard<std::mutex> lock(g_deferred_stage_mu);
                if (std::find(g_deferred_stages.begin(), g_deferred_stages.end(), this) == g_deferred_stages.end()) {
                    g_deferred_stages.push_back(this);
                }
            }
#ifdef ILLAMA_MOE_EXT
            start_expert_reads();
#endif
            std::fprintf(stderr, "stage-llama: deferring expert VRAM seeding for layers [%d, %d) until server target/draft load completes\n", lo_, hi_);
            return;
        }
        finish_expert_cache(remaining);
    }

    void finish_expert_cache(size_t remaining) {
        std::lock_guard<std::mutex> init_lock(expert_init_mu_);
        if (expert_cache_ready_.load(std::memory_order_relaxed)) return;
#ifdef ILLAMA_MOE_EXT
        if (moe_blobs_ && !moe_tier_) {
            if (startup_reads_) startup_reads_->finish_reading();
            const auto seed_start = std::chrono::steady_clock::now();
            std::string err;
            illama::moe::MoeMoeConfig mcfg;
            mcfg.expert_vram_policy = expert_vram_policy_;
            mcfg.expert_ram_policy = expert_ram_policy_;
            mcfg.cpu_only    = (gpu_ == -1);
            mcfg.cuda_device = std::max(0, gpu_);
            mcfg.threads     = threads_ > 0 ? threads_ : 0;
            mcfg.arena_gib   = arena_gib_ >= 0.0 ? arena_gib_ : 64.0;
            mcfg.max_arena_gib = std::max(mcfg.arena_gib, 128.0);
            mcfg.mem_floor_gib = std::max(3.0, (double) cache_ram_floor_ / 1073741824.0);
            mcfg.resident_load = true;
            mcfg.dynamic_arena = !mcfg.cpu_only;
#ifdef _WIN32
            // Trim stale read-only GGUF mmap pages before build_arena checks mem_available_bytes().
            SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
#endif
            double slot_gib = 0.0;
            if (!mcfg.cpu_only) {
                if (slots_gib_ >= 0.0) {
                    slot_gib = slots_gib_;
                } else {
                    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
                    int index = 0;
                    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                        auto d = ggml_backend_dev_get(i);
                        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU && index++ == std::max(0, gpu_)) {
                            dev = d;
                            break;
                        }
                    }
                    if (dev != nullptr) {
                        size_t free_b = 0, total_b = 0;
                        ggml_backend_dev_memory(dev, &free_b, &total_b);
                        double headroom_gib = 1.75;
                        if (const char * env_res = std::getenv("ILLAMA_VRAM_RESERVE_GIB"); env_res && env_res[0]) {
                            const double v = std::atof(env_res);
                            if (v >= 0.0 && v <= 16.0) headroom_gib = v;
                        }
                        const double usable_gib = std::max(0.0, (double) free_b / 1073741824.0 - headroom_gib);
                        slot_gib = usable_gib / (double) std::max<size_t>(1, remaining);
                    }
                }
            }
            const size_t blob_b = std::max<size_t>(1, moe_blobs_->blob_bytes());
            const int64_t max_stage_experts = (int64_t) std::max(0, hi_ - lo_) * moe_geom_.n_experts;
            if (slot_gib > 0.0 && max_stage_experts > 0) {
                mcfg.slot_gib = slot_gib;
                if (!moe_geom_.per_layer() && !moe_geom_.per_expert()) {
                    mcfg.slots = std::min<int64_t>(max_stage_experts, (int64_t) ((slot_gib * 1073741824.0) / (double) blob_b));
                } else {
                    mcfg.slots = max_stage_experts;
                }
                mcfg.no_cache = (mcfg.slots <= 0);
            } else {
                mcfg.slot_gib = 0.0;
                mcfg.slots = 0;
                mcfg.no_cache = true;
            }
            mcfg.pcie_frac = pcie_frac_ >= 0.0 ? pcie_frac_ : 0.25;
            mcfg.hybrid_verify = mcfg.pcie_frac < 1.0;
            // Preserve an explicit transfer budget. Otherwise use the grouped
            // batch policy (one transfer per distinct miss, not per row).
            if (pcie_frac_ >= 0.0) mcfg.tier_batch_pcie = pcie_frac_;
            mcfg.vram_lru = !mcfg.no_cache;
            mcfg.arena_skip_resident = true;
            mcfg.ranked_residency = !expert_rank_.empty();
            mcfg.arena_adapt = true;
            mcfg.chunk_mmq = !mcfg.cpu_only;
            mcfg.chunk_prefetch = true;
            moe_tier_ = std::make_unique<illama::moe::IllamaMoeTier>();
            require(moe_tier_->init(moe_geom_, moe_blobs_.get(), mcfg, err), "IllamaMoeTier init failed: " + err);
            size_t ranked_from_file = 0;
            auto ranked = ranked_experts(ranked_from_file, true);
            if (!expert_rank_.empty()) {
                std::fprintf(stderr, "stage-llama: expert rank %s -> %zu/%zu experts ranked for layers [%d, %d)\n",
                             expert_rank_.c_str(), ranked_from_file, ranked.size(), lo_, hi_);
            }
            require(moe_tier_->seed_from_ranked(ranked, err), "IllamaMoeTier seed failed: " + err);
            if (startup_reads_) startup_reads_->release();
            if (g_embedded_stage.load(std::memory_order_acquire)) {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - seed_start).count();
                std::fprintf(stderr, "stage-llama: embedded expert placement took %.0f ms\n", ms);
            }
            stage_activity_.open(occurrence_, lo_, hi_, *moe_tier_);
            std::fprintf(stderr, "stage-llama: attached 3-tier IllamaMoeTier for %s layers [%d, %d) (slot_gib=%.2f, vram=%lld, arena=%lld, file=%lld)\n",
                         use_uniform_moe_tier_ ? "uniform-quant" : "mixed-quant",
                         lo_, hi_, slot_gib,
                         (long long) moe_tier_->resident(), (long long) moe_tier_->arena_experts(), (long long) moe_tier_->file_tier());
            expert_cache_ready_.store(true, std::memory_order_release);
#ifdef _WIN32
            // Trim stale read-only GGUF mmap pages from the process Working Set after dense weights are copied to VRAM.
            // Pinned arena pages (cudaHostRegister) remain locked in physical RAM.
            SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
#endif
            report_placement(true);
            return;
        }
#endif
        if (!expert_placement_ || gpu_<0) {
            expert_cache_ready_.store(true, std::memory_order_release);
            illama_report_memory(ctx_, "stage", path_, lo_, hi_);
            return;
        }
        ggml_backend_dev_t dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        int index=0;
        for (size_t i=0;i<ggml_backend_dev_count();++i) {
            auto d=ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(d)==GGML_BACKEND_DEVICE_TYPE_GPU && index++==gpu_) {dev=d;break;}
        }
        require(dev!=nullptr,"expert placement requires the selected GPU");
        size_t free=0,total=0;ggml_backend_dev_memory(dev,&free,&total);
        double res_gib = 1.75;
        if (const char * env_res = std::getenv("ILLAMA_VRAM_RESERVE_GIB"); env_res && env_res[0]) {
            const double v = std::atof(env_res);
            if (v >= 0.0 && v <= 16.0) res_gib = v;
        }
        const size_t reserve_b = (size_t) (res_gib * double(1ULL << 30));
        const size_t usable_b = free > reserve_b ? (free - reserve_b) : 0;
        const size_t bytes=usable_b/std::max<size_t>(1,remaining);
        require(bytes>0 && llama_enable_expert_cache_ranked(ctx_,bytes,expert_rank_.empty()?nullptr:expert_rank_.c_str()),"cannot allocate expert cache in available VRAM after weights/KV/graphs; see log");
        std::fprintf(stderr,"stage: expert placement on, GPU cache budget %zu MiB%s, host experts mapped from source (RAM/page cache, SSD on misses)\n",
                     bytes>>20, expert_rank_.empty()?"":(" (rank: "+expert_rank_+")").c_str());
        expert_cache_ready_.store(true, std::memory_order_release);
        illama_report_memory(ctx_, "stage", path_, lo_, hi_);
    }

    // ---- inputs of a later stage
    void begin(const Step & st) override { require(st.mode == 0, "only pass mode 0"); in_.clear(); }
    void handoff(const Bytes & data) override { in_ = data; }
    void handoff(Bytes && data) override { in_ = std::move(data); }
    void inputs_done(const Step & st) override {
        require(lo_ == 0 || in_.size() == (size_t) st.n * info().handoff_bytes, "missing handoff");
    }

    void forward(const Step & st, illama::net::Sender * next, Bytes & handoff, std::vector<int32_t> & top) override {
        (void) next;
        if (!expert_cache_ready_.load(std::memory_order_acquire)) {
            finish_expert_cache(1);
        }
        forward_active_=true;
        struct Finish { std::atomic<bool> & active; ~Finish() { active=false; } } finish {forward_active_};
        require(st.pos0 == count_, "columns must follow position " + std::to_string(count_) + ", got " + std::to_string(st.pos0));
        require(st.n >= 1 && st.n <= n_ubatch_ && (int) st.tokens.size() == st.n, "a step of 1.." + std::to_string(n_ubatch_) + " columns");
        hold_kv_ = st.defer_kv; kv_pos_ = st.pos0; kv_count_ = st.n;
        if(stream_sink_) require(llama_set_stage_kv_stream(ctx_,stream_part,this,st.defer_kv),"KV stream setup failed");
        const bool last = hi_ == n_layer_ && head_;
        const auto t0 = std::chrono::steady_clock::now();
        if (lo_ > 0) require(llama_set_stage_input(ctx_, in_.data(), in_.size()), "stage input refused");
        llama_batch b = batch_;
        for (int c = 0; c < st.n; ++c) {
            b.token[c] = st.tokens[(size_t) c];
            b.pos[c] = st.pos0 + c;
            b.n_seq_id[c] = 1; b.seq_id[c][0] = 0;
            // without the head the last layer keeps only the rows asked for: ask every one (the server's head picks)
            b.logits[c] = !head_ || (last && (st.want == 2 || (st.want == 1 && c == st.n - 1)));
        }
        b.n_tokens = st.n;
#ifdef ILLAMA_MOE_EXT
        if (moe_tier_) {
            fit_stage_ram(st.n);
            std::lock_guard<std::mutex> lock(moe_error_mutex_);
            moe_error_.clear();
            moe_failed_.store(false, std::memory_order_release);
        }
#endif
        const int rc = llama_decode(ctx_, b);
#ifdef ILLAMA_MOE_EXT
        if (moe_failed_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(moe_error_mutex_);
            throw std::runtime_error(moe_error_);
        }
#endif
        require(rc == 0, "decode failed (" + std::to_string(rc) + "): " + last_error());
        const auto memory_now=std::chrono::steady_clock::now();
        if(memory_now-last_memory_report_>=std::chrono::seconds(10)) {
#ifdef ILLAMA_MOE_EXT
            if (moe_tier_) {
                if (st.n == 1) maybe_grow_stage_ram("heartbeat");
                report_placement(true);
            }
            else illama_report_memory(ctx_, "stage", path_, lo_, hi_);
#else
            illama_report_memory(ctx_, "stage", path_, lo_, hi_);
#endif
            last_memory_report_=memory_now;
        }
        if (!last) {
            size_t bytes = 0;
            const void * out = llama_get_stage_output(ctx_, &bytes);
            require(bytes == (size_t) st.n * info().handoff_bytes, "stage output of " + std::to_string(bytes) + " bytes for " + std::to_string(st.n) + " columns");
            handoff.assign((const uint8_t *) out, (const uint8_t *) out + bytes);
        } else if (st.want) {
            for (int c = st.want == 2 ? 0 : st.n - 1; c < st.n; ++c) {
                const float * l = llama_get_logits_ith(ctx_, c);
                require(l != nullptr, "no logits");
                if (dump_) {
                    const int32_t pos = st.pos0 + c;
                    std::fwrite(&pos, sizeof pos, 1, dump_);
                    std::fwrite(l, sizeof(float), (size_t) vocab_, dump_);
                    std::fflush(dump_);
                }
                top.push_back((int32_t) (std::max_element(l, l + vocab_) - l));
            }
        }
#ifdef ILLAMA_MOE_EXT
        // The stage protocol has no prompt/decode flag. Only short decode
        // and verification steps count toward the residency update cadence.
        // Run after handoff/logit readback, while this stage is still serialized.
        if (moe_tier_ && st.n <= illama::moe::IllamaMoeTier::kMaxMulti) {
            moe_tier_->rebalance_direct_decode("distributed");
        }
        if (moe_tier_) stage_activity_.sample(*moe_tier_);
#endif
        count_ += st.n; busy_tokens_ += st.n;
        history_.insert(history_.end(),st.tokens.begin(),st.tokens.end());
        busy_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // ---- the conversation
    void reset() override { kv_finish(); llama_memory_clear(llama_get_memory(ctx_), true); count_ = 0; snap_ = -1; saved_kv_.clear(); saved_bytes_ = 0; history_.clear(); }
    void snapshot(int n) override { require(n >= 1 && snap_ < 0, "invalid snapshot"); snap_ = count_; }
    void commit() override { require(snap_ >= 0, "no snapshot"); snap_ = -1; }
    void restore() override {
        require(snap_ >= 0, "no snapshot");
        require(llama_memory_seq_rm(llama_get_memory(ctx_), 0, snap_, -1), "this model's memory cannot go back to position " + std::to_string(snap_));
        trim_saved(snap_); count_ = snap_; history_.resize((size_t)count_); snap_ = -1;
    }

    std::vector<int> kv_out(const std::vector<int> & layers) override {
        kv_finish();
        std::vector<int> rest;
        kv_layers_.clear();
        for (int il : layers) (il >= lo_ && il < hi_ ? kv_layers_ : rest).push_back(il);
        llama_set_stage_kv_out_packed(ctx_, kv_layers_.data(), (int32_t) kv_layers_.size());
        if (!kv_layers_.empty()) std::fprintf(stderr, "stage: giving the KV of %zu layer(s) to the server's draft\n", kv_layers_.size());
        return rest;
    }
    Bytes kv_rows() override {
        if(stream_sink_) return {};
        Bytes out;
        SavedKv saved { kv_pos_, kv_count_, {} };
        for (int il : kv_layers_) {
            for (int part = 0; part < 2; ++part) {
                size_t bytes = 0;
                ggml_type type = GGML_TYPE_COUNT;
                uint32_t width = 0, rotation = 0;
                const void * v = llama_get_stage_kv_packed(ctx_, il, part, &type, &width, &rotation, &bytes);
                require(v != nullptr || part == 1, "layer " + std::to_string(il) + " stored no K values");
                if (!v) continue;   // no V (a model whose cache keeps K only)
                if (hold_kv_) {
                    require(bytes <= net::max_frame - saved_bytes_, "deferred KV exceeds the frame budget");
                    SavedPart value { il, part, type, width, rotation, {} };
                    value.data.assign((const uint8_t *) v, (const uint8_t *) v + bytes);
                    saved.parts.push_back(std::move(value)); saved_bytes_ += bytes;
                } else append_packed_kv(out, il, part, type, width, rotation, v, bytes, &kv_formats_);
            }
        }
        if (!saved.parts.empty()) saved_kv_.push_back(std::move(saved));
        return out;
    }

    bool can_defer_kv() const override { return true; }
    std::vector<KvChunk> kv_retained(int keep_to) override {
        kv_finish();
        trim_saved(keep_to);
        std::vector<KvChunk> chunks;
        for (const auto & saved : saved_kv_) {
            KvChunk chunk { saved.pos0, saved.n, {} };
            for (const auto & part : saved.parts) {
                append_packed_kv(chunk.data, part.layer, part.part, part.type, part.width, part.rotation,
                        part.data.data(), part.data.size(), &kv_formats_);
                retained_bytes_ += part.data.size();
            }
            chunks.push_back(std::move(chunk));
        }
        saved_kv_.clear(); saved_bytes_ = 0;
        return chunks;
    }
    uint64_t kv_retained_bytes() const override { return retained_bytes_; }
    uint64_t kv_discarded_bytes() const override { return discarded_bytes_; }
    void kv_stream(std::function<void(KvChunk)> sink, std::function<void(const std::string &)> failed) override {
        const char * enabled=std::getenv("ILLAMA_CLUSTER_ASYNC_KV");
        if(enabled && std::strcmp(enabled,"1")==0 && !kv_layers_.empty()) {stream_sink_=std::move(sink);stream_failed_=std::move(failed);}
    }
    void kv_finish() override { if(ctx_) require(llama_stage_finish_kv(ctx_),"KV stream failed"); }
    KvMetrics kv_metrics() const override {
        llama_stage_transfer_stats s {};llama_get_stage_transfer_stats(ctx_,&s);
        return {s.readback_calls,s.readback_waits,s.buffer_allocations,s.pinned_capacity,s.async_readbacks,s.async_bytes,s.streamed_parts,queued_during_forward_.load()};
    }

    bool every_column() const override { return !dump_path_.empty(); }
    void truncate(int to) override {
        kv_finish();
        if (to == count_) return;
        if (!llama_memory_seq_rm(llama_get_memory(ctx_), 0, to, -1))
            throw illama::net::RequestError("this model's memory cannot go back to position " + std::to_string(to));
        trim_saved(to);
        count_ = to;
        history_.resize((size_t)to);
    }
    void prefix_supported() const override {
        if(prefix_dir_.empty()||model_id_.size()!=64||model_id_.find_first_not_of("0123456789abcdefABCDEF")!=std::string::npos)
            throw net::RequestError("llama checkpoints require --prefix-dir and a SHA256 --model-id");
    }
    std::string prefix_placement() const {
        net::Bytes placement;net::put_string(placement,occurrence_);net::put_string(placement,successor_);
        net::put(placement,lo_);net::put(placement,hi_);net::put(placement,head_);
        illama::moe::ClusterSHA256 hash;hash.update(placement.data(),placement.size());
        const auto digest=hash.finish();std::string hex;
        for(uint8_t byte:digest) {hex.push_back("0123456789abcdef"[byte>>4]);hex.push_back("0123456789abcdef"[byte&15]);}
        return hex;
    }
    std::string prefix_role() const {return std::to_string(lo_)+"-"+std::to_string(hi_)+"-"+std::to_string(head_)+"-"+prefix_placement().substr(0,16);}
    std::string prefix_signature() const {
        return info().signature()+"|llama-state1|"+std::to_string(LLAMA_SESSION_VERSION)+"|"+std::to_string(n_ctx_)+"|"+std::to_string(type_k_)+"|"+std::to_string(type_v_)+"|"+std::to_string(rollback_)+"|"+std::to_string(flash_attn_)+"|"+prefix_placement();
    }
    void save_prefix(const std::string & name,const PrefixMeta & meta) override {
        prefix_supported();kv_finish();
        if(snap_>=0||history_.empty()||history_.size()!=(size_t)count_)throw net::RequestError("checkpoint requires a committed prefix");
        if(meta.limit<count_||meta.limit>n_ctx_||meta.predicted<0||meta.predicted>=vocab_)throw net::RequestError("checkpoint limit/token invalid");
        LlamaPrefix::save(ctx_,prefix_signature(),prefix_dir_,name,prefix_role(),{meta.stamp,history_,meta.limit,meta.predicted});
    }
    PrefixMeta check_prefix(const std::string & name,const std::string & stamp) override {
        prefix_supported();
        checked_prefix_=std::make_unique<LlamaPrefix::Checked>(LlamaPrefix::validate(prefix_signature(),prefix_dir_,name,prefix_role(),stamp,n_ctx_,vocab_));
        return checked_prefix_->meta;
    }
    void load_prefix() override {
        require(checked_prefix_!=nullptr,"checkpoint was not validated");kv_finish();
        LlamaPrefix::restore(ctx_,*checked_prefix_);
        history_=checked_prefix_->meta.history;count_=(int)history_.size();snap_=-1;saved_kv_.clear();saved_bytes_=0;in_.clear();checked_prefix_.reset();
    }
    MemoryCachePart memory_cache(const MemoryCacheRequest & requested) override {
        auto q=requested;q.floor=std::max(q.floor,cache_ram_floor_);
        try {
        if(q.action=="save"||q.action=="restore")kv_finish();
        PrefixMeta current{q.stamp,history_,q.context,0};
        if(q.storage=="disk") {
            const char * dir = std::getenv("ILLAMA_REASONING_PREFIX_DIR");
            if (!dir || q.name.rfind("irc1_",0)!=0 || q.stamp.size()!=32) throw net::RequestError("Invalid reasoning snapshot");
            const auto file = std::filesystem::u8path(path_);
            const auto signature = prefix_signature() + "|" + path_ + "|" + std::to_string(std::filesystem::file_size(file))
                + "|" + std::to_string(std::filesystem::last_write_time(file).time_since_epoch().count());
            MemoryCachePart part;
            part.occurrence=occurrence_; part.lo=lo_; part.hi=hi_; part.context=q.context;
            if(q.action=="save") {
                LlamaPrefix::save(ctx_,signature,dir,q.name,prefix_role(),current);
                part.tokens=count_;
            } else if(q.action=="validate") {
                checked_prefix_=std::make_unique<LlamaPrefix::Checked>(LlamaPrefix::validate(signature,dir,q.name,prefix_role(),q.stamp,n_ctx_,vocab_));
                part.tokens=(int)checked_prefix_->meta.history.size();
            } else if(q.action=="restore") {
                if(!checked_prefix_ || checked_prefix_->meta.stamp!=q.stamp) throw net::RequestError("Unvalidated stage snapshot");
                load_prefix(); part.tokens=count_;
            } else throw net::RequestError("Unsupported disk cache operation");
            part.exists=true;
            return part;
        }
        auto out=LlamaPrefix::memory_action(ctx_,prefix_signature(),prefix_role(),q,current,
            q.storage=="vram"?illama::cache::gpu_device(std::max(0,gpu_)):nullptr);
        out.occurrence=occurrence_;out.lo=lo_;out.hi=hi_;
        if(q.action=="restore") {
            // Metadata comes from the same validated immutable image.
            const auto key=prefix_role()+":"+q.name;history_=LlamaPrefix::memory_meta(prefix_role(),q.name).history;
            count_=out.tokens;snap_=-1;saved_kv_.clear();saved_bytes_=0;in_.clear();
        }
        return out;
        }catch(const std::exception& e){if(q.action=="restore")throw std::runtime_error(std::string("partial stage restore: ")+e.what());throw net::RequestError(e.what());}
    }
    double busy_ms() const override { return busy_ms_; }
    int64_t busy_tokens() const override { return busy_tokens_; }
    bool owns_layer(int layer) const override { return layer >= lo_ && layer < hi_; }
    bool move_experts(int layer, const std::vector<int32_t> & experts, int target_tier, std::string & err) override {
#ifdef ILLAMA_MOE_EXT
        if (moe_tier_) {
            const bool moved = moe_tier_->move_experts(layer, experts, target_tier, err);
            report_placement(true);
            return moved;
        }
#endif
        if (!ctx_) { err = "컨텍스트가 초기화되지 않았습니다."; return false; }
        if (!ctx_->move_experts(layer, experts, target_tier, err)) return false;
        illama_report_memory(ctx_, "stage", path_, lo_, hi_);
        return true;
    }
    bool set_layer_slot_limits(int layer, const std::array<int32_t, 3> & limits, std::string & err) override {
#ifdef ILLAMA_MOE_EXT
        if (moe_tier_) {
            if (!moe_tier_->set_layer_slot_limits(layer, limits, err)) return false;
            report_placement(true);
            return true;
        }
#endif
        err = "이 백엔드는 레이어별 슬롯 상한을 지원하지 않습니다.";
        return false;
    }
    void set_lru_policy(int win, int min_miss, bool cpu_first = true) override {
#ifdef ILLAMA_MOE_EXT
        if (moe_tier_) moe_tier_->set_lru_policy(win, min_miss, cpu_first);
#endif
        if (ctx_) ctx_->set_moe_lru_policy(win, min_miss);
        (void) cpu_first;
    }

private:
    std::string path_, model_id_, dump_path_, engram_file_, engram_dirs_, expert_rank_;
    int expert_vram_policy_ = -1, expert_ram_policy_ = -1;
    double arena_gib_ = -1.0, slots_gib_ = -1.0, pcie_frac_ = -1.0;
#ifdef ILLAMA_MOE_EXT
    bool use_uniform_moe_tier_ = false;
    illama::moe::MoeMoeGeom moe_geom_;
    std::unique_ptr<illama::moe::MoeBlobSource> moe_blobs_;
    StartupExpertReads * startup_reads_ = nullptr;

    std::vector<std::pair<int32_t, int32_t>> ranked_experts(size_t & ranked_from_file, bool verbose) const {
        std::vector<std::pair<int32_t, int32_t>> ranked;
        std::set<std::pair<int32_t, int32_t>> seen;
        if (!expert_rank_.empty()) {
            std::string rerr;
            auto loaded = illama::moe::moe_read_ranked(expert_rank_, rerr);
            if (rerr.empty()) {
                for (const auto & p : loaded) {
                    if (p.first >= lo_ && p.first < hi_ && p.second >= 0 && p.second < moe_geom_.n_experts && moe_geom_.routed(p.first)) {
                        if (seen.insert(p).second) ranked.push_back(p);
                    }
                }
                ranked_from_file = ranked.size();
            } else if (verbose) {
                std::fprintf(stderr, "stage-llama: ignoring --expert-rank %s: %s\n", expert_rank_.c_str(), rerr.c_str());
            }
        }
        // Round-robin across layers (expert outer, layer inner) so unranked experts are distributed
        // evenly across every layer in VRAM -> RAM -> SSD order instead of filling early layers first.
        for (int64_t e = 0; e < moe_geom_.n_experts; ++e) {
            for (int64_t l = std::max<int64_t>(0, lo_); l < std::min<int64_t>(moe_geom_.n_layers, hi_); ++l) {
                if (!moe_geom_.routed(l)) continue;
                std::pair<int32_t, int32_t> p{(int32_t) l, (int32_t) e};
                if (seen.insert(p).second) ranked.push_back(p);
            }
        }
        return ranked;
    }

    void start_expert_reads() {
        // Limit the first rollout to the uniform-quant reader used by Flash Next.
        if (!moe_blobs_ || !use_uniform_moe_tier_ || gpu_ < 0 || startup_reads_) return;
        long mib = 1024;
        if (const char * cfg = std::getenv("ILLAMA_EMBEDDED_PREFETCH_MIB")) {
            char * end = nullptr;
            const long value = std::strtol(cfg, &end, 10);
            if (end != cfg && *end == '\0') mib = std::clamp(value, 0L, 2048L);
        }
        if (mib == 0) return;
        const uint64_t floor = std::max<uint64_t>(3ull << 30, cache_ram_floor_) + (12ull << 30);
        const auto free = moe_sys::mem_available_bytes();
        const auto budget = uint64_t(mib) << 20;
        if (free <= floor || free - floor < budget) return;
        if (g_startup_expert_reader_claimed.exchange(true)) return;
        try {
            size_t from_file = 0;
            auto order = ranked_experts(from_file, false);
            if (order.empty()) return;
            auto reader = std::make_unique<StartupExpertReads>(moe_blobs_);
            startup_reads_ = reader.get();
            moe_blobs_ = std::move(reader);
            startup_reads_->start(order, static_cast<size_t>(budget), floor);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "stage-llama: cannot start expert read-ahead: %s\n", e.what());
        }
    }

    std::unique_ptr<illama::moe::IllamaMoeTier>  moe_tier_;
    std::atomic<bool> moe_failed_{false};
    std::mutex moe_error_mutex_;
    std::string moe_error_;
    bool ram_prompt_seen_ = false;
    double ram_pin_ceiling_gib_ = -1.0;

    void maybe_grow_stage_ram(const char * why) {
        if (!moe_tier_ || !moe_tier_->automatic_ram_replacement() || gpu_ == -1 || moe_tier_->file_tier() <= 0) return;
        const double floor_gib = std::max(3.0, (double) cache_ram_floor_ / 1073741824.0);
        const double avail_gib = (double) ::moe_sys::mem_available_bytes() / 1073741824.0;
        const double spare = avail_gib - floor_gib;
        const double have = moe_tier_->arena_gib();
        double ceiling = moe_tier_->arena_capacity_gib();
        if (arena_gib_ >= 0.0) ceiling = std::min(ceiling, arena_gib_);
        if (ram_pin_ceiling_gib_ >= 0.0) ceiling = std::min(ceiling, ram_pin_ceiling_gib_);
        if (spare < 1.5 || have + 0.5 >= ceiling) return;
        const double target = std::min(ceiling, have + spare - 0.5);
        const auto t0 = std::chrono::steady_clock::now();
        std::string gerr;
        const int64_t added = moe_tier_->grow_arena((uint64_t) (target * 1073741824.0), gerr);
        if (added < 0) {
            ram_pin_ceiling_gib_ = moe_tier_->arena_gib();
            std::fprintf(stderr, "stage: dynamic RAM (%s): grow capped at %.2f GiB (%s)\n", why, ram_pin_ceiling_gib_, gerr.c_str());
        } else if (added > 0) {
            std::fprintf(stderr, "stage: dynamic RAM (%s): arena %.2f -> %.2f GiB (+%.2f GiB), %.2f GiB available, %.2f s\n",
                         why, have, moe_tier_->arena_gib(), (double) added / 1073741824.0,
                         (double) ::moe_sys::mem_available_bytes() / 1073741824.0,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            report_placement(true);
        }
    }

    void fit_stage_ram(int n) {
        if (!moe_tier_ || gpu_ == -1) return;
        const double floor_gib = std::max(3.0, (double) cache_ram_floor_ / 1073741824.0);
        if (n > 8) {
            ram_prompt_seen_ = true;
            const double avail_gib = (double) ::moe_sys::mem_available_bytes() / 1073741824.0;
            const double deficit = floor_gib + 1.0 - avail_gib;
            if (deficit >= 0.5 && moe_tier_->arena_gib() > 0.0) {
                const double have = moe_tier_->arena_gib();
                const double keep = std::max(0.0, have - deficit - 0.5);
                std::string serr;
                const int64_t freed = moe_tier_->shrink_arena((uint64_t) (keep * 1073741824.0), serr);
                if (freed > 0) {
                    std::fprintf(stderr, "stage: dynamic RAM (prompt buffers): arena %.2f -> %.2f GiB, %.2f GiB available\n",
                                 have, moe_tier_->arena_gib(), (double) ::moe_sys::mem_available_bytes() / 1073741824.0);
                    report_placement(true);
                }
            }
        } else if (n == 1 && ram_prompt_seen_) {
            ram_prompt_seen_ = false;
#ifdef _WIN32
            SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
#endif
            maybe_grow_stage_ram("decode");
        }
    }

    static bool probe_uniform_moe_tier(const std::string & path, illama::moe::MoeMoeGeom & geom, std::string & reason) {
        try {
            illama::GgufFile f(path);
            std::string arch;
            if (const auto * a = f.get("general.architecture"); a && a->type == illama::MetaType::STRING) arch = a->s;
            static const std::set<std::string> supported_arches = {
                "qwen4exp", "qwen3moe", "qwen3next", "qwen35moe", "qwen2moe",
                "deepseek2", "deepseek4", "deepseek41", "mixtral", "mimo2",
                "glm4moe", "glm5_next", "minimax", "llama4", "maple", "hy_v4",
                "olmoe", "phimoe", "arctic", "dbrx", "jamba", "bailingmoe",
                "bailingmoe2", "dots1", "ernie4_5-moe", "hunyuan-moe",
                "lfm2moe", "pangu-embedded", "seed_oss", "solar"
            };
            if (!supported_arches.count(arch)) {
                reason = "architecture not in SwiGLU MoE allowlist: " + arch;
                return false;
            }
            for (const auto & t : f.tensors()) {
                if (t.name.find("_exps.bias") != std::string::npos) {
                    reason = "expert bias tensor present: " + t.name;
                    return false;
                }
            }
            if (!illama::moe::moe_moe_geom_from_gguf(path, geom, reason)) return false;
            if (geom.n_ff > illama::kernels::cpu::kNativeFFMax || geom.top_k < 1 || geom.top_k > 16) {
                reason = "expert geometry outside native kernel bounds (n_ff=" + std::to_string(geom.n_ff) +
                         ", top_k=" + std::to_string(geom.top_k) + ")";
                return false;
            }
            illama::kernels::cpu::NativeFmt fmt;
            if (!illama::moe::moe_moe_blob_layout(geom, fmt, reason)) return false;
            return true;
        } catch (const std::exception & e) {
            reason = e.what();
            return false;
        }
    }

    void report_placement(bool force = false) noexcept {
        (void) force;
        if (!ctx_ || !model_ || !moe_tier_) return;
        const std::string dev_label = (gpu_ == -1) ? "RAM" : ("GPU " + std::to_string(std::max(0, gpu_)));
        emit_llama_tier_placement(ctx_, model_, *moe_tier_, path_, engram_file_, lo_, hi_,
                                  dev_label, moe_tier_->config().cpu_only, "llama-stage");
    }

    static bool moe_ext_graph_ok(int32_t il, int32_t n_tokens, void * ud) {
        auto * self = static_cast<Llama *>(ud);
        // The tier is seeded after all stages reserve their context buffers.
        return self && self->moe_tier_ && self->moe_tier_->can_cuda_graph(il, n_tokens);
    }

    static bool moe_ext_dispatch_cuda(int32_t il, int32_t n_tokens, const float * x, const int32_t * ids,
                                      const float * weights, float * out, void * stream, void * ud) {
        auto * self = static_cast<Llama *>(ud);
        if (!self || !self->moe_tier_ || n_tokens <= 0) return false;
        // run_cuda_stream also handles large prompts and non-addressable experts
        // outside capture. Report failures through the same stage abort path.
        return self->moe_result(il, n_tokens,
                self->moe_tier_->run_cuda_stream(il, n_tokens, x, ids, weights, out, stream));
    }

    static bool moe_ext_dispatch(int32_t il, int32_t n_tokens, const float * x, const int32_t * ids,
                                 const float * weights, float * out, bool out_is_dev, void * ud) {
        auto * self = static_cast<Llama *>(ud);
        if (!self || !self->moe_tier_ || n_tokens <= 0) return false;
        const bool gpu_tier = !self->moe_tier_->config().cpu_only;
        if (out_is_dev && !gpu_tier) return false;
        bool ok = false;
        if (out_is_dev) {
            if (n_tokens == 1) {
                ok = self->moe_tier_->run_to_dev(il, ids, weights, x, out);
            } else if (n_tokens <= illama::moe::IllamaMoeTier::kMaxMulti) {
                ok = self->moe_tier_->run_multi_to_dev(il, n_tokens, ids, weights, x, out);
            } else {
                ok = self->moe_tier_->run_chunk_dev(il, n_tokens, ids, weights, x, out);
            }
        } else {
            if (n_tokens == 1) {
                ok = self->moe_tier_->run(il, ids, weights, x, out);
            } else if (n_tokens <= illama::moe::IllamaMoeTier::kMaxMulti) {
                ok = self->moe_tier_->run_multi(il, n_tokens, ids, weights, x, out);
            } else {
                ok = self->moe_tier_->run_chunk(il, n_tokens, ids, weights, x, out);
            }
        }
        return self->moe_result(il, n_tokens, ok);
    }

    bool moe_result(int32_t il, int32_t n_tokens, bool ok) {
        if (!ok) {
            std::lock_guard<std::mutex> lock(moe_error_mutex_);
            if (moe_failed_.load(std::memory_order_relaxed)) return true;
            moe_error_ = "IllamaMoeTier failed at layer " + std::to_string(il) +
                " (n_tokens=" + std::to_string(n_tokens) + ")";
            moe_failed_.store(true, std::memory_order_release);
        }
        return true;
    }
#endif
    std::chrono::steady_clock::time_point last_memory_report_{};
#ifdef ILLAMA_MOE_EXT
    illama::moe::StageActivity stage_activity_;
#endif
    bool expert_placement_=false;
    uint64_t cache_ram_floor_=uint64_t(2)<<30;
    std::string prefix_dir_;
    std::string occurrence_, successor_;
    std::vector<int> history_;
    std::unique_ptr<LlamaPrefix::Checked> checked_prefix_;
    bool mix_ = false;
    Geometry geo_;
    std::FILE * dump_ = nullptr;
    int gpu_layers_ = -1, gpu_ = -2, threads_ = 0, rollback_ = 0;   // gpu_ -2: every GPU, as llama.cpp chooses
    llama_flash_attn_type flash_attn_ = LLAMA_FLASH_ATTN_TYPE_AUTO;
    ggml_type type_k_ = GGML_TYPE_COUNT, type_v_ = GGML_TYPE_COUNT;   // COUNT: llama.cpp's default
    int n_layer_ = 0, vocab_ = 0, eos_ = -1, n_ctx_ = 0, n_ubatch_ = 0;
    size_t row_bytes_ = 0;
    llama_batch batch_ {};
    int lo_ = 0, hi_ = 0, count_ = 0, snap_ = -1;
    bool head_ = true;
    std::vector<int32_t> kv_layers_;   // the server's draft reads their KV (KvLayers)
    KvSchemas kv_formats_;
    struct SavedPart { int layer, part; ggml_type type; uint32_t width, rotation; Bytes data; };
    struct SavedKv { int pos0, n; std::vector<SavedPart> parts; };
    std::vector<SavedKv> saved_kv_;
    size_t saved_bytes_ = 0;
    uint64_t retained_bytes_ = 0, discarded_bytes_ = 0;
    bool hold_kv_ = false;
    int kv_pos_ = 0, kv_count_ = 0;
    std::function<void(KvChunk)> stream_sink_;
    std::function<void(const std::string &)> stream_failed_;
    std::mutex stream_mu_;
    std::atomic<bool> forward_active_ {false};
    std::atomic<uint64_t> queued_during_forward_ {0};
    static bool stream_part(void * user,int32_t pos0,int32_t n,bool deferred,int32_t layer,int32_t part,
            ggml_type type,uint32_t width,uint32_t rotation,const void * data,size_t bytes) {
        auto & self=*(Llama*)user;
        try {
            std::lock_guard<std::mutex> lock(self.stream_mu_);
            if(deferred) {
                require(bytes<=net::max_frame-self.saved_bytes_,"deferred KV exceeds the frame budget");
                auto at=std::find_if(self.saved_kv_.begin(),self.saved_kv_.end(),[&](const auto & item){return item.pos0==pos0 && item.n==n;});
                if(at==self.saved_kv_.end()) {self.saved_kv_.push_back({pos0,n,{}});at=std::prev(self.saved_kv_.end());}
                SavedPart value {layer,part,type,width,rotation,{}};
                value.data.assign((const uint8_t*)data,(const uint8_t*)data+bytes);
                at->parts.push_back(std::move(value));self.saved_bytes_+=bytes;
            } else {
                KvChunk chunk {pos0,n,{}};
                append_packed_kv(chunk.data,layer,part,type,width,rotation,data,bytes,&self.kv_formats_);
                self.stream_sink_(std::move(chunk));
            }
            if(self.forward_active_) ++self.queued_during_forward_;
            return true;
        } catch(const std::exception & e) {
            try {self.stream_failed_(e.what());} catch(...) {}
            return false;
        }
    }
    void trim_saved(int keep_to) {
        saved_bytes_ = 0;
        for (auto & saved : saved_kv_) {
            const int keep = std::max(0, std::min(saved.n, keep_to - saved.pos0));
            for (auto & part : saved.parts) {
                const size_t size = part.data.size() / (size_t) saved.n * (size_t) keep;
                discarded_bytes_ += part.data.size() - size;
                part.data.resize(size); saved_bytes_ += size;
            }
            saved.n = keep;
        }
        saved_kv_.erase(std::remove_if(saved_kv_.begin(), saved_kv_.end(), [](const auto & item) { return item.n == 0; }), saved_kv_.end());
    }
    std::mutex expert_init_mu_;
    std::atomic<bool> expert_cache_ready_{false};
    std::shared_ptr<llama_model> model_owner_;
    llama_model * model_ = nullptr;
    llama_context * ctx_ = nullptr;
    Bytes in_;
    double busy_ms_ = 0;
    int64_t busy_tokens_ = 0;
};

void finish_deferred_stages() {
    g_serve_loaded.store(true, std::memory_order_release);
    std::vector<Llama *> pending;
    {
        std::lock_guard<std::mutex> lock(g_deferred_stage_mu);
        pending.swap(g_deferred_stages);
    }
    for (size_t i = 0; i < pending.size(); ++i) {
        Llama * s = pending[i];
        const int g = s->gpu_index();
        size_t rem = 0;
        for (size_t j = i; j < pending.size(); ++j) {
            if (pending[j]->gpu_index() == g) ++rem;
        }
        s->finish_expert_cache(std::max<size_t>(1, rem));
    }
}

// The server's end of a chain of earlier stages (`illama serve --stage-prev`): llama.cpp asks it for the rows of each
// batch (llama_set_stage_source) and tells it about its memory operations; it speaks the stage protocol to the
// chain's first stage as that stage's previous peer, one sequence, steps of at most `batch` columns.
class PrefixLink {
public:
    PrefixLink(std::string model, std::string host, int port, std::string target, int batch, int timeout, bool mix,std::string route_hub)
        : model_(std::move(model)), host_(std::move(host)), target_(std::move(target)), route_hub_(std::move(route_hub)), port_(port), batch_(batch), timeout_(timeout), mix_(mix) {}
    ~PrefixLink() {   // the server is done: the chain may stop too
        if (!sock_) return;
        try {
            if(pending_truncate_>=0) {Bytes b;net::put(b,(uint64_t)pending_truncate_);sock_->send(net::Kind::Truncate,std::move(b));ready();}
            sock_->send(net::Kind::Quit, {}); sock_->flush_for(2);
        } catch (...) {}
    }

    bool rows(const llama_token * tokens, const llama_pos * pos, int32_t n, void * out, size_t bytes) {
        try {
            require(n > 0 && bytes % (size_t) n == 0, "row size");
            const size_t row = bytes / (size_t) n;
            connect(row);
            const bool defer=kv_pull_ && position_>0 && n>1 && llama_stage_rows_is_verification();
            if(defer) {llama_stage_defer_kv();deferred_outstanding_=true;}
            for (int32_t i = 0; i < n; ++i) require(pos[i] == position_ + i, "the remote stages take one sequence in order (position " +
                                                   std::to_string(position_ + i) + ", got " + std::to_string(pos[i]) + ")");
            struct Pending {int32_t at,n;};
            std::deque<Pending> pending;
            const int32_t start=position_;
            const size_t window=n>batch_?2u:1u;
            int32_t sent=0,received=0;
            while(received<n) {
                while(sent<n && pending.size()<window) {
                    const int32_t m=std::min(n-sent,batch_);
                    Bytes b;b.reserve(40+(size_t)m*8);
                    net::put(b,(uint64_t)(start+sent));net::put(b,(uint64_t)m);net::put(b,0);net::put(b,3);
                    for(int32_t i=0;i<m;++i) {require(tokens!=nullptr && tokens[sent+i]>=0,"token ids");net::put(b,(uint64_t)tokens[sent+i]);}
                    net::put(b,1|(sent==0 && pending_truncate_>=0?2:0)|(defer?4:0));
                    if(return_) receipts_.push_back({start+sent,m});
                    if(kv_return_ && !defer) kv_expected_[start+sent]=m;
                    sock_->send(net::Kind::StepData,std::move(b));
                    pending.push_back({sent,m});sent+=m;
                }
                const auto job=pending.front();pending.pop_front();
                const int32_t m=job.n;
                const net::Frame f = read_rows();
                require(f.kind == net::Kind::Result, "expected the remote stages' rows");
                size_t p = 0, n_rows = f.data.size();
                if (!kv_layers_.empty() && !kv_return_) n_rows = (size_t) net::get(f.data, p);
                require(n_rows == (size_t) m * row && n_rows <= f.data.size() - p, "the remote stages answered " +
                        std::to_string(n_rows) + " bytes for " + std::to_string(m) + " rows of " + std::to_string(row));
                std::memcpy((uint8_t *) out + (size_t) job.at * row, f.data.data() + p, n_rows);
                p += n_rows;
                if (kv_return_ && !defer) wait_kv(start+job.at,m);
                else if (!kv_layers_.empty()) kv_values(f.data, p, m);
                pending_truncate_=-1;
                received+=m;position_=start+received;
            }
            return true;
        } catch (const std::exception & e) {
            std::fprintf(stderr, "stage-prev: %s\n", e.what());
            broken_ = true;   // the chain's state is unknown now: every later request fails at once
            sock_.reset();
            return_.reset();
            kv_return_.reset();
            return false;
        }
    }

    bool memory(int32_t op, llama_seq_id seq, llama_pos p0, llama_pos p1) {
        try {
            if (op == LLAMA_STAGE_MEMORY_CLEAR || (op == LLAMA_STAGE_MEMORY_SEQ_RM && p0 <= 0 && p1 < 0)) {
                pending_truncate_=-1;
                deferred_outstanding_=false;
                if (!sock_) { position_ = 0; return true; }
                sock_->send(net::Kind::Reset, {});
                ready();
                position_ = 0;
                return true;
            }
            if (op == LLAMA_STAGE_MEMORY_SEQ_RM && seq <= 0 && p1 < 0) {   // the tail from p0 on
                if (p0 >= position_) return true;
                if (!sock_) return false;
                if (deferred_outstanding_) {
                    pending_truncate_ = p0;
                    position_ = p0;
                    return true;
                }
                Bytes b; net::put(b, (uint64_t) p0);
                sock_->send(net::Kind::Truncate, std::move(b));
                ready();
                pending_truncate_ = -1;
                position_ = p0;
                return true;
            }
            return false;   // copies, shifts, other sequences: not mirrored
        } catch (const net::RequestError & e) {
            // refused before anything changed (a recurrent state cannot go back): llama.cpp starts over instead
            std::fprintf(stderr, "stage-prev: %s\n", e.what());
            return false;
        } catch (const std::exception & e) {
            std::fprintf(stderr, "stage-prev: %s\n", e.what());
            broken_ = true;   // the chain's state is unknown now: every later request fails at once
            sock_.reset();
            return_.reset();
            kv_return_.reset();
            return false;
        }
    }

    MemoryCacheReply memory_cache(const MemoryCacheRequest & q) {
        if(broken_||!sock_)throw net::RequestError("stage chain is not ready for memory snapshots");
        auto receive=[&](){auto f=control_response();
            if(f.kind==net::Kind::Error){size_t at=0;const auto recoverable=net::get(f.data,at);const auto message=net::get_string(f.data,at);
                if(recoverable)throw net::RequestError(message);throw std::runtime_error(message);}return f;};
        if(!cache_capable_) {
            Bytes probe;net::put_string(probe,memory_cache_probe);net::put_string(probe,std::string(32,'0'));net::put(probe,0);
            sock_->send(net::Kind::SavePrefix,std::move(probe));net::Frame answer;
            try{answer=receive();}catch(const net::RequestError&){throw net::RequestError("Remote stage memory cache update is required");}
            if(answer.kind!=net::Kind::Ready||!answer.data.empty())throw net::RequestError("stage memory cache update is required");
            cache_capable_=true;
        }
        if(pending_truncate_>=0){Bytes b;net::put(b,(uint64_t)pending_truncate_);sock_->send(net::Kind::Truncate,std::move(b));ready();pending_truncate_=-1;}
        sock_->send(net::Kind::MemoryCache,memory_cache_pack(q));auto answer=receive();
        require(answer.kind==net::Kind::Result,"invalid stage snapshot response");auto out=memory_cache_reply(answer.data);
        if(q.action=="restore") {
            require(!out.empty(),"missing stage snapshot receipts");position_=out.front().tokens;
            for(const auto & r:out)require(r.exists&&r.tokens==position_,"stage snapshot positions differ");
            pending_truncate_=-1;deferred_outstanding_=false;kv_expected_.clear();kv_pending_.clear();
        }
        return out;
    }
    bool move_experts(int32_t layer, const int32_t * experts, size_t n_experts, int target_tier, char * err_buf, size_t err_cap) {
        auto set_err = [&](const std::string & msg) {
            if (err_buf && err_cap > 0) {
                std::snprintf(err_buf, err_cap, "%s", msg.c_str());
            }
        };
        if (broken_ || !sock_) {
            set_err("스테이지 체인 연결이 준비되지 않았습니다.");
            return false;
        }
        try {
            if (pending_truncate_ >= 0) {
                Bytes tb; net::put(tb, (uint64_t) pending_truncate_);
                sock_->send(net::Kind::Truncate, std::move(tb));
                ready();
                pending_truncate_ = -1;
            }
            Bytes b;
            net::put(b, (uint64_t) layer);
            net::put(b, (uint64_t) target_tier);
            net::put(b, (uint64_t) n_experts);
            for (size_t i = 0; i < n_experts; ++i) net::put(b, (uint64_t) experts[i]);
            sock_->send(net::Kind::MoveExperts, std::move(b));
            // Direct token rows and their upstream receipts use distinct sockets.
            // A receipt from the previous decode may still precede the move reply.
            ready(/* allow_request_error = */ true);
            return true;
        } catch (const net::RequestError & e) {
            set_err(e.what());
            return false;
        } catch (const std::exception & e) {
            set_err(e.what());
            // An invalid control frame / transport failure loses stream alignment.
            // Never let the next decode consume a stale control response.
            broken_ = true;
            sock_.reset();
            return_.reset();
            kv_return_.reset();
            return false;
        }
    }
    bool cache_capable_=false;
    bool sync_kv(int32_t keep_to) {
        if(!deferred_outstanding_) return true;
        try {
            require(kv_pull_ && kv_return_ && kv_sync_id_!=UINT64_MAX,"retained KV synchronization unavailable");
            kv_sync_active_=++kv_sync_id_;kv_sync_keep_=keep_to;kv_sync_done_.clear();kv_sync_bytes_=0;
            Bytes b;net::put(b,kv_sync_active_);net::put(b,(uint64_t)keep_to);sock_->send(net::Kind::KvSync,std::move(b));
            bool ready_seen=false;
            while(!ready_seen || kv_sync_done_.size()!=kv_layers_.size()) {
                auto f=net::Socket::receive_any({sock_.get(),return_.get(),kv_return_.get()});
                if(f.first==2) kv_frame(std::move(f.second));
                else if(f.first==0 && f.second.kind==net::Kind::Result) receipt(f.second);
                else {
                    require(f.first==0 && f.second.kind==net::Kind::Ready && f.second.data.empty() && !ready_seen && receipts_.empty(),"unexpected retained KV control response");
                    ready_seen=true;
                }
            }
            kv_sync_active_=0;deferred_outstanding_=false;
            return true;
        } catch(const std::exception & e) {
            std::fprintf(stderr,"stage-prev: retained KV: %s\n",e.what());broken_=true;
            sock_.reset();return_.reset();kv_return_.reset();return false;
        }
    }

private:
    std::string model_, host_, target_, route_hub_;
    int port_, batch_, timeout_;
    bool mix_;
    std::unique_ptr<net::Socket> sock_;
    std::unique_ptr<net::Socket> return_;
    std::unique_ptr<net::Socket> kv_return_;
    std::deque<std::pair<int32_t,int32_t>> receipts_;
    struct KvBatch {
        std::map<std::pair<int32_t,int32_t>,uint64_t> next;
        std::vector<Bytes> parts;
        size_t bytes=0;
    };
    std::map<int32_t,int32_t> kv_expected_;
    std::map<int32_t,KvBatch> kv_pending_;
    std::deque<net::Frame> rows_waiting_;
    int position_ = 0;
    int pending_truncate_ = -1;
    bool broken_ = false;
    std::vector<int32_t> kv_layers_;   // the layers whose KV the draft reads, computed by the chain
    std::vector<float> kv_unpack_;
    KvSchemas kv_formats_;
    bool kv_pull_=false,deferred_outstanding_=false;
    uint64_t kv_sync_id_=0,kv_sync_active_=0;
    int32_t kv_sync_keep_=0;
    size_t kv_sync_bytes_=0;
    std::set<int32_t> kv_sync_done_;

    void receipt(const net::Frame & f) {
        require(f.kind==net::Kind::Result && !receipts_.empty(),"unexpected direct-return receipt");
        size_t at=0;const auto pos=net::get(f.data,at),n=net::get(f.data,at);net::end(f.data,at);
        require(pos==(uint64_t)receipts_.front().first && n==(uint64_t)receipts_.front().second,"direct-return receipt position mismatch");
        receipts_.pop_front();
    }
    void kv_frame(net::Frame f) {
        require(f.kind==net::Kind::KvRows,"expected directly routed KV rows");
        size_t at=0;
        const auto request=kv_pull_?net::get(f.data,at):0;
        const auto pos=net::get(f.data,at),n=net::get(f.data,at);
        if(request) {
            require(request==kv_sync_active_ && pos<=(uint64_t)kv_sync_keep_ && n<=(uint64_t)kv_sync_keep_-pos,"retained KV request mismatch");
            if(!n) {
                require(pos==(uint64_t)kv_sync_keep_,"retained KV completion position mismatch");
                const auto count=net::get(f.data,at);require(count<=kv_layers_.size(),"too many retained KV completion layers");
                for(uint64_t i=0;i<count;++i) {
                    const auto il=net::get(f.data,at);
                    require(il<=INT32_MAX && std::find(kv_layers_.begin(),kv_layers_.end(),(int32_t)il)!=kv_layers_.end() &&
                            kv_sync_done_.insert((int32_t)il).second,"unexpected retained KV completion layer");
                }
                net::end(f.data,at);
            } else {
                require(f.data.size()<=net::max_frame-kv_sync_bytes_,"retained KV exceeds the frame budget");
                kv_sync_bytes_+=f.data.size();
                require(import_kv_rows(f.data,at,(int32_t)n,kv_unpack_,&kv_formats_,(int32_t)pos)>0,"empty retained KV chunk");
            }
            return;
        }
        require(pos<=INT32_MAX && n>0,"KV step position mismatch");
        auto expected=kv_expected_.upper_bound((int32_t)pos);
        require(expected!=kv_expected_.begin(),"KV step position mismatch");--expected;
        const auto base=(uint64_t)expected->first,end=base+(uint64_t)expected->second;
        require(pos>=base && pos<end && n<=end-pos,"KV chunk outside its step");
        auto & pending=kv_pending_[expected->first];
        require(f.data.size()<=net::max_frame-pending.bytes,"direct KV batch exceeds the frame budget");
        const size_t start=at;
        while(at<f.data.size()) {
            const auto word=net::get(f.data,at);
            uint64_t layer,part,bytes;
            if(word&(1ull<<63)) {
                const auto id=word&~(1ull<<63);layer=id/2;part=id%2;bytes=net::get(f.data,at);
            } else {
                layer=word;part=net::get(f.data,at);const auto wire=net::get(f.data,at);bytes=net::get(f.data,at);
                require(wire==3,"direct KV requires native blocks");
            }
            require(layer<=INT32_MAX && part<=1 && bytes && bytes<=f.data.size()-at &&
                    std::find(kv_layers_.begin(),kv_layers_.end(),(int32_t)layer)!=kv_layers_.end(),"unexpected direct KV part");
            const auto key=std::make_pair((int32_t)layer,(int32_t)part);
            const auto next=pending.next.find(key);
            require(pos==(next==pending.next.end()?base:next->second),"duplicate or out-of-order direct KV part");
            pending.next[key]=pos+n;
            at+=(size_t)bytes;
        }
        require(at>start,"empty direct KV frame");
        pending.bytes+=f.data.size();
        pending.parts.push_back(std::move(f.data));
    }
    net::Frame receive_routed_rows() {
        std::vector<net::Socket*> peers {sock_.get(),return_.get()};
        if(kv_return_) peers.push_back(kv_return_.get());
        for(;;) {
            auto result=net::Socket::receive_any(peers);
            if(result.first==1) return std::move(result.second);
            if(result.first==0) receipt(result.second);
            else kv_frame(std::move(result.second));
        }
    }
    net::Frame read_rows() {
        if(!return_) return sock_->receive();
        if(rows_waiting_.empty()) return receive_routed_rows();
        auto f=std::move(rows_waiting_.front());rows_waiting_.pop_front();return f;
    }
    void wait_kv(int32_t pos,int32_t n) {
        auto complete=[&] {
            const auto found=kv_pending_.find(pos);
            if(found==kv_pending_.end() || found->second.next.size()!=kv_layers_.size()*2) return false;
            for(const auto & entry:found->second.next) if(entry.second!=(uint64_t)pos+(uint64_t)n) return false;
            return true;
        };
        while(!complete()) {
            std::vector<net::Socket*> peers {sock_.get(),return_.get(),kv_return_.get()};
            auto f=net::Socket::receive_any(peers);
            if(f.first==0) receipt(f.second);
            else if(f.first==2) kv_frame(std::move(f.second));
            else {require(rows_waiting_.size()<2,"too many pending result frames");rows_waiting_.push_back(std::move(f.second));}
        }
        auto batch=std::move(kv_pending_.at(pos));kv_pending_.erase(pos);kv_expected_.erase(pos);
        for(const auto & part:batch.parts) {
            size_t at=0;if(kv_pull_) net::get(part,at);net::get(part,at);const auto count=net::get(part,at);
            kv_values(part,at,(int32_t)count);
        }
    }

    // the KvRows entries after the rows: every layer the draft reads, K and V, `m` columns each
    void kv_values(const Bytes & d, size_t p, int32_t m) {
        const size_t entries = import_kv_rows(d, p, m, kv_unpack_, &kv_formats_);
        require(kv_return_ || entries >= kv_layers_.size(), "the remote stages gave the KV of " + std::to_string(entries) + " parts for " +
                std::to_string(kv_layers_.size()) + " layer(s)");
    }

    void connect(size_t row) {
        require(!broken_, "the remote stages failed earlier; restart the chain and this server");
        if (sock_) return;
        const char * key = std::getenv("MOE_CLUSTER_KEY");
        require(key && std::strlen(key) >= 32, "the stages need MOE_CLUSTER_KEY of at least 32 characters");
        const Geometry geo = read_geometry(model_);
        const ModelInfo info = info_of(geo, mix_ ? geo.mix : "", row);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_);
        for (;;) {
            try { sock_ = std::make_unique<net::Socket>(net::Socket::resumable_connect(host_, port_, timeout_, key)); break; }
            catch (const net::NetworkError &) {
                if (std::chrono::steady_clock::now() > deadline) throw std::runtime_error("the first stage " + host_ + ":" + std::to_string(port_) + " did not answer");
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }
        }
        Bytes h; net::put_string(h, key); net::put_string(h, info.signature());
        net::put(h, 0); net::put(h, (uint64_t) 1048576); net::put(h, (uint64_t) 1048576);   // layers before 0; capacity; context
        net::put_string(h, target_);   // which stage of the process listening there
        sock_->send(net::Kind::Hello, h);
        ready();
        std::fprintf(stderr, "stage-prev: the earlier layers' chain answered at %s:%d\n", host_.c_str(), port_);
        // the draft reads the KV of layers the chain computes: the stages holding them give what they store
        int32_t layers[64];
        const int32_t n = std::min(llama_stage_kv_layers(layers, 64), (int32_t) 64);
        kv_layers_.assign(layers, layers + n);
        if (!kv_layers_.empty()) {
            Bytes b; net::put(b, kv_layers_.size());
            std::string list;
            for (int32_t il : kv_layers_) { net::put(b, (uint64_t) il); list += (list.empty() ? "" : ", ") + std::to_string(il); }
            sock_->send(net::Kind::KvLayers, std::move(b));
            ready();
            std::fprintf(stderr, "stage-prev: the draft reads the KV of layer %s from the chain\n", list.c_str());
        }
        if(!route_hub_.empty()) {
            const auto colon=route_hub_.rfind(':');
            require(colon!=std::string::npos && colon>0,"--stage-route-hub is HOST:PORT");
            std::random_device random;const char hex[]="0123456789abcdef";std::string channel;
            for(int i=0;i<32;++i) channel+=hex[random()&15];
            const bool direct_kv=!kv_layers_.empty() && geo.arch=="gemma4";
            const std::string schema="stage-result/4|"+std::to_string(row)+(kv_layers_.empty()?"|plain":direct_kv?"|kv-direct":"|kv-rows");
            return_=std::make_unique<net::Socket>(net::connect_route(route_hub_.substr(0,colon),std::stoi(route_hub_.substr(colon+1)),timeout_,key,channel,schema,true));
            std::string kv_channel,kv_schema;
            if(direct_kv) {
                for(int i=0;i<32;++i) kv_channel+=hex[random()&15];
                const char * retained=std::getenv("ILLAMA_CLUSTER_RETAINED_KV");
                kv_pull_=retained && std::strcmp(retained,"1")==0;
                kv_schema=std::string(kv_pull_?"stage-kv/2|retained|":"stage-kv/1|native|")+std::to_string(kv_layers_.size());
                kv_return_=std::make_unique<net::Socket>(net::connect_route(route_hub_.substr(0,colon),std::stoi(route_hub_.substr(colon+1)),timeout_,key,kv_channel,kv_schema,true));
            }
            Bytes b;net::put_string(b,route_hub_);net::put_string(b,channel);net::put_string(b,schema);
            net::put_string(b,kv_channel);net::put_string(b,kv_schema);
            sock_->send(net::Kind::RoutePlan,std::move(b));ready();
            std::fprintf(stderr,"stage-prev: direct result return through %s\n",route_hub_.c_str());
        }
    }
    net::Frame control_response() {
        for (;;) {
            auto f = sock_->receive();
            // Token receipts precede control replies on this socket. Some control
            // operations (including memory snapshots) also reply with Result.
            if (return_ && !receipts_.empty() && f.kind == net::Kind::Result) {
                receipt(f);
                continue;
            }
            require(receipts_.empty(), "control reply preceded an unfinished direct-return step");
            return f;
        }
    }
    void ready(bool allow_request_error = false) {
        const auto f = control_response();
        if(allow_request_error && f.kind==net::Kind::Error) {
            size_t at=0;
            const auto recoverable=net::get(f.data,at);
            const auto message=net::get_string(f.data,at);
            net::end(f.data,at);
            if(recoverable) throw net::RequestError(message);
            throw std::runtime_error(message);
        }
        require(f.kind == net::Kind::Ready && f.data.empty(), "expected Ready from the remote stages");
    }
};

std::unique_ptr<PrefixLink> g_link;
bool link_rows(void *, const llama_token * tokens, const llama_pos * pos, int32_t n, void * rows, size_t bytes) { return g_link->rows(tokens, pos, n, rows, bytes); }
bool link_memory(void *, int32_t op, llama_seq_id seq, llama_pos p0, llama_pos p1) { return g_link->memory(op, seq, p0, p1); }
bool link_sync_kv(void *, int32_t keep_to) { return g_link->sync_kv(keep_to); }
bool link_move_experts(void *, int32_t layer, const int32_t * experts, size_t n_experts, int target_tier, char * err_buf, size_t err_cap) {
    return g_link ? g_link->move_experts(layer, experts, n_experts, target_tier, err_buf, err_cap) : false;
}
}  // namespace
bool memory_cache_linked(){return g_link!=nullptr;}
MemoryCacheReply memory_cache_remote(const MemoryCacheRequest& q){return g_link?g_link->memory_cache(q):MemoryCacheReply{};}

// `illama serve ... --stage-prev HOST:PORT [--layers LO:N] [--stage-batch N]`: take those options out of `args` (the
// rest goes to llama.cpp's server) and connect llama.cpp to the chain of the earlier stages.  The model is either a
// stage file of the last layers (its range) or the whole file with --layers.  One sequence: --parallel 1, no context
// shift, no cache reuse.  Speculative decoding runs here (a draft model or the model's MTP head): a rejected draft
// goes back with Truncate, and the stages keep --rollback recurrent states for it.
static int32_t g_serve_stage_lo = 0;
static int32_t g_serve_stage_hi = 0;

void serve_stage_options(std::vector<char *> & args) {
    std::string prev, layers, model, draft, route_hub, local_config;
    int batch = 128;
    bool mix = false;   // --stage-mix: the earlier stages may run other files of the same architecture and vocabulary
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string a = args[i];
        if ((a == "-m" || a == "--model") && i + 1 < args.size()) model = args[i + 1];
        if ((a == "-md" || a == "--model-draft") && i + 1 < args.size()) draft = args[i + 1];
        if(a=="--stage-local-config"&&i+1<args.size()){local_config=args[i+1];args.erase(args.begin()+(long)i,args.begin()+(long)i+2);--i;continue;}
        if (a == "--stage-mix") { mix = true; args.erase(args.begin() + (long) i); --i; continue; }
        if ((a == "--stage-prev" || a == "--layers" || a == "--stage-batch" || a=="--stage-route-hub") && i + 1 < args.size()) {
            if (a == "--stage-prev") prev = args[i + 1];
            else if (a == "--layers") layers = args[i + 1];
            else if(a=="--stage-route-hub") route_hub=args[i+1];
            else batch = std::stoi(args[i + 1]);
            args.erase(args.begin() + (long) i, args.begin() + (long) i + 2);
            --i;
        }
    }
    if(!local_config.empty()){g_embedded_stage.store(true, std::memory_order_release); llama_set_stage_ready_cb(&finish_deferred_stages); start_embedded_stages(local_config);}
    if (prev.empty()) {
        require(layers.empty(), "--layers needs --stage-prev");
        require(route_hub.empty(),"--stage-route-hub needs --stage-prev");
        return;
    }
    const auto hash = prev.find('#');
    const std::string target = hash == std::string::npos ? "" : prev.substr(hash + 1);
    const auto c = prev.rfind(':', hash);
    require(c != std::string::npos && !model.empty(), "--stage-prev HOST:PORT[#ID] with -m MODEL");
    backend_init();
    if (!layers.empty()) {
        const auto k = layers.find(':');
        require(k != std::string::npos, "--layers LO:HI");
        const int lo = std::stoi(layers.substr(0, k)), hi = std::stoi(layers.substr(k + 1));
        g_serve_stage_lo = lo;
        g_serve_stage_hi = hi;
        // do these layers read the input layer (a token embedding every layer reads)?  A shapes-only load and a small
        // context answer it before the server loads anything: then this server holds the input layer too
        bool inputs = false;
        auto mp = llama_model_default_params();
        mp.no_alloc = true; mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = 0; mp.use_extra_bufts = false;
        mp.layer_lo = lo; mp.layer_hi = hi;
        if (llama_model * m = llama_model_load_from_file(model.c_str(), mp)) {
            auto cp = llama_context_default_params();
            cp.n_ctx = 256; cp.n_batch = cp.n_ubatch = 32; cp.n_seq_max = 1;
            llama_context * ctx = llama_init_from_model(m, cp);
            inputs = !ctx && last_error().find("load them with layer_inputs") != std::string::npos;
            if (ctx) llama_free(ctx);
            llama_model_free(m);
        }
        // an MTP draft head (NextN) embeds the drafted tokens itself: it needs the token embedding too
        const bool mtp = std::any_of(args.begin(), args.end(), [&](char * x) { return x && std::strstr(x, "draft-mtp") != nullptr; });
        if (inputs) std::fprintf(stderr, "stage-prev: layers [%d, %d) read the input layer: this server holds it too\n", lo, hi);
        else if (mtp) std::fprintf(stderr, "stage-prev: the MTP draft head reads the input layer: this server holds it too\n");
        llama_stage_set_default_range(model.c_str(), lo, hi, inputs || mtp);
    }
    // a draft reading the KV of the target's layers (Gemma 4's assistant): this server keeps a copy of those it does
    // not hold, written from what the stage computing them stores
    if (!draft.empty()) {
        int32_t kv[64];
        const int32_t n = llama_stage_draft_kv_layers(draft.c_str(), read_geometry(model).n_layer, kv, 64);
        require(n >= 0, "cannot read the draft " + draft + ": " + last_error());
        if (n > 0) llama_stage_set_default_kv(model.c_str(), kv, std::min(n, (int32_t) 64));
    }
    // the server's own state checkpoints (saved and restored around a recurrent model's cache) would not reach the
    // remote stages: without them, a prompt that cannot reuse the cache is read again from its start
    static char ctxcp[] = "--ctx-checkpoints", zero[] = "0";
    const bool asked = std::any_of(args.begin(), args.end(), [](char * x) { return x && (std::strcmp(x, "--ctx-checkpoints") == 0 ||
        std::strcmp(x, "-ctxcp") == 0 || std::strcmp(x, "--swa-checkpoints") == 0); });
    require(!asked, "--stage-prev runs without --ctx-checkpoints (the remote stages keep no checkpoints)");
    args.push_back(ctxcp); args.push_back(zero);
    // Remote stages have no speculative checkpoints, only a bounded --rollback ring sized to --spec-draft-n-max.
    // Cap ngram-simple's m-gram length (default 48) to --spec-draft-n-max so a rejected lookup draft never
    // asks the remote stages to roll back further than --rollback.
    const char * draft_n_max = nullptr;
    bool has_ngram_m = false;
    for (size_t i = 1; i < args.size(); ++i) {
        if (!args[i]) continue;
        if ((std::strcmp(args[i], "--spec-draft-n-max") == 0 || std::strcmp(args[i], "--draft-max") == 0) && i + 1 < args.size()) {
            draft_n_max = args[i + 1];
        } else if (std::strcmp(args[i], "--spec-ngram-simple-size-m") == 0) {
            has_ngram_m = true;
        }
    }
    if (draft_n_max && !has_ngram_m) {
        static char ngram_m_flag[] = "--spec-ngram-simple-size-m";
        static std::string ngram_m_val;
        ngram_m_val = draft_n_max;
        args.push_back(ngram_m_flag);
        args.push_back(ngram_m_val.data());
    }
    g_link = std::make_unique<PrefixLink>(model, prev.substr(0, c), std::stoi(prev.substr(c + 1, hash == std::string::npos ? std::string::npos : hash - c - 1)),
                                          target, batch, 1800, mix,route_hub);   // the stages may still be loading: wait for them
    llama_set_stage_source(link_rows, link_memory, nullptr);
    llama_set_stage_kv_sync(link_sync_kv);
    llama_set_stage_move_experts(link_move_experts);
    llama_stage_enable_packed_kv();
    std::fprintf(stderr, "stage-prev: layers before this server's come from %s\n", prev.c_str());
}

// `illama slice --model FILE --layers LO:HI [--inputs] --out FILE`: the stage file of layers [LO, HI) (llama_stage_slice)
int slice_main(int argc, char ** argv) {
    std::string model, out, layers;
    bool inputs = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        try {
            if (a == "--model") model = value();
            else if (a == "--out") out = value();
            else if (a == "--layers") layers = value();
            else if (a == "--inputs") inputs = true;
            else throw std::runtime_error("unknown option " + a);
        } catch (const std::exception & e) { std::fprintf(stderr, "slice: %s\n", e.what()); return 2; }
    }
    const auto colon = layers.find(':');
    if (model.empty() || out.empty() || colon == std::string::npos) {
        std::fprintf(stderr, "usage: illama slice --model FILE --layers LO:HI [--inputs] --out FILE\n"
                             "  --inputs  also keep the input layer, for architectures whose later layers read it\n");
        return 2;
    }
    backend_init();
    const int lo = std::stoi(layers.substr(0, colon)), hi = std::stoi(layers.substr(colon + 1));
    if (!llama_stage_slice(model.c_str(), lo, hi, inputs, out.c_str())) {
        std::fprintf(stderr, "slice: %s\n", last_error().c_str());
        return 1;
    }
    std::fprintf(stderr, "slice: layers %d:%d of %s -> %s\n", lo, hi, model.c_str(), out.c_str());
    return 0;
}

namespace {
#ifdef ILLAMA_MOE_EXT
struct ServeMoeTier {
    std::string path;
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    illama::moe::MoeMoeGeom geom;
    std::unique_ptr<illama::moe::MoeBlobSource> blobs;
    std::unique_ptr<illama::moe::IllamaMoeTier> tier;
    int32_t layer_lo = 0;
    int32_t layer_hi = 0;
    bool is_mixed = false;
    bool seeded = false;
    std::mutex placement_mutex; // Keep the HTTP activity snapshot out of a tier swap.

    static bool is_mixed_gguf(const std::string & p) {
        try {
            illama::GgufFile f(p);
            return f.get("illama.v41.expert_tiers") != nullptr;
        } catch (...) { return false; }
    }

    static bool probe_uniform(const std::string & p, illama::moe::MoeMoeGeom & g, std::string & reason) {
        try {
            illama::GgufFile f(p);
            std::string arch;
            if (const auto * a = f.get("general.architecture"); a && a->type == illama::MetaType::STRING) arch = a->s;
            static const std::set<std::string> supported_arches = {
                "qwen4exp", "qwen3moe", "qwen3next", "qwen35moe", "qwen2moe",
                "deepseek2", "deepseek4", "deepseek41", "mixtral", "mimo2",
                "glm4moe", "glm5_next", "minimax", "llama4", "maple", "hy_v4",
                "olmoe", "phimoe", "arctic", "dbrx", "jamba", "bailingmoe",
                "bailingmoe2", "dots1", "ernie4_5-moe", "hunyuan-moe",
                "lfm2moe", "pangu-embedded", "seed_oss", "solar"
            };
            if (!supported_arches.count(arch)) { reason = "arch " + arch; return false; }
            for (const auto & t : f.tensors()) {
                if (t.name.find("_exps.bias") != std::string::npos) { reason = "expert bias"; return false; }
            }
            if (!illama::moe::moe_moe_geom_from_gguf(p, g, reason)) return false;
            if (g.n_ff > illama::kernels::cpu::kNativeFFMax || g.top_k < 1 || g.top_k > 16) {
                reason = "geometry out of bounds"; return false;
            }
            illama::kernels::cpu::NativeFmt fmt;
            if (!illama::moe::moe_moe_blob_layout(g, fmt, reason)) return false;
            return true;
        } catch (const std::exception & e) { reason = e.what(); return false; }
    }

    static bool dispatch(int32_t il, int32_t n_tokens, const float * x, const int32_t * ids,
                         const float * weights, float * out, bool out_is_dev, void * ud) {
        auto * self = static_cast<ServeMoeTier *>(ud);
        if (!self || !self->tier || n_tokens <= 0) return false;
        const bool gpu_tier = !self->tier->config().cpu_only;
        if (out_is_dev && !gpu_tier) return false;
        if (out_is_dev) {
            if (n_tokens == 1) return self->tier->run_to_dev(il, ids, weights, x, out);
            if (n_tokens <= illama::moe::IllamaMoeTier::kMaxMulti)
                return self->tier->run_multi_to_dev(il, n_tokens, ids, weights, x, out);
            return self->tier->run_chunk_dev(il, n_tokens, ids, weights, x, out);
        }
        if (n_tokens == 1) return self->tier->run(il, ids, weights, x, out);
        if (n_tokens <= illama::moe::IllamaMoeTier::kMaxMulti)
            return self->tier->run_multi(il, n_tokens, ids, weights, x, out);
        return self->tier->run_chunk(il, n_tokens, ids, weights, x, out);
    }

    static bool dispatch_cuda(int32_t il, int32_t n_tokens, const float * dev_x, const int32_t * dev_ids,
                              const float * dev_weights, float * dev_out, void * cuda_stream, void * ud) {
        auto * self = static_cast<ServeMoeTier *>(ud);
        if (!self || !self->tier || n_tokens <= 0 || self->tier->config().cpu_only) return false;
        return self->tier->run_cuda_stream(il, n_tokens, dev_x, dev_ids, dev_weights, dev_out, cuda_stream);
    }

    static bool can_cuda_graph(int32_t il, int32_t n_tokens, void * ud) {
        auto * self = static_cast<ServeMoeTier *>(ud);
        if (!self || !self->tier || n_tokens <= 0 || self->tier->config().cpu_only) return false;
        return self->tier->can_cuda_graph(il, n_tokens);
    }

    void report_placement() noexcept {
        if (!ctx || !model || !tier) return;
        const std::string dev_label = tier->config().cpu_only ? "RAM" : ("GPU " + std::to_string(std::max(0, tier->config().cuda_device)));
        const int64_t l_begin = std::max<int64_t>(0, layer_lo);
        const int64_t l_end   = (layer_hi > 0) ? (int64_t) layer_hi : (int64_t) tier->geom().n_layers;
        emit_llama_tier_placement(ctx, model, *tier, path, std::string(), l_begin, l_end,
                                  dev_label, tier->config().cpu_only, "llama-serve");
        std::fflush(stderr);
    }
};

bool serve_moe_should_use_tier(const char * model_path, const char * mode, int32_t layer_lo, int32_t layer_hi) {
    if (!model_path || !model_path[0]) return false;
    // When an embedded local stage is running in this process (--stage-local-config),
    // the embedded stage owns IllamaMoeTier for this PC's layers and illama serve is head-only.
    if (g_embedded_stage.load(std::memory_order_acquire)) return false;
    if (layer_hi <= 0 && g_serve_stage_hi > 0) {
        layer_lo = g_serve_stage_lo;
        layer_hi = g_serve_stage_hi;
    }
    if (layer_hi > 0 && layer_lo >= layer_hi) return false; // head-only server (0 layers)
    const std::string m = mode ? mode : "auto";
    if (m == "dense" || m == "vram" || m == "off") return false;
    const bool mixed = ServeMoeTier::is_mixed_gguf(model_path);
    illama::moe::MoeMoeGeom g;
    std::string reason;
    if (!mixed && !ServeMoeTier::probe_uniform(model_path, g, reason)) return false;
    if (m == "moe" || m == "tier" || m == "on") {
        std::fprintf(stderr, "illama serve: IllamaMoeTier forced (mode=%s, layers=%d:%d) for %s\n",
                     m.c_str(), (int) layer_lo, (int) layer_hi, model_path);
        return true;
    }
    // auto: use IllamaMoeTier when this server's layer slice exceeds available VRAM headroom
    uint64_t file_bytes = 0;
    try { file_bytes = std::filesystem::file_size(model_path); } catch (...) {}
    uint64_t slice_bytes = file_bytes;
    if (layer_hi > 0 && g.n_layers > 0 && layer_hi <= g.n_layers) {
        const int64_t n_slice = std::max<int64_t>(0, (int64_t) layer_hi - std::max<int64_t>(0, layer_lo));
        // Add ~10% for output/common weights on the tail server.
        slice_bytes = (uint64_t) ((double) file_bytes * (double) n_slice / (double) g.n_layers) + (file_bytes / 20);
    }
    size_t free_vram = 0, total_vram = 0;
    if (auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
        ggml_backend_dev_memory(dev, &free_vram, &total_vram);
    }
    const uint64_t headroom = uint64_t(3) << 30;
    if (free_vram > headroom && slice_bytes > 0 && slice_bytes + headroom <= free_vram) {
        std::fprintf(stderr, "illama serve: MoE slice (%.2f GiB, layers=%d:%d) fits in VRAM (%.2f GiB free); using full VRAM\n",
                     slice_bytes / double(1ull << 30), (int) layer_lo, (int) layer_hi, free_vram / double(1ull << 30));
        return false;
    }
    std::fprintf(stderr, "illama serve: MoE slice (%.2f GiB, layers=%d:%d) exceeds VRAM (%.2f GiB free); using 3-tier IllamaMoeTier\n",
                 slice_bytes / double(1ull << 30), (int) layer_lo, (int) layer_hi, free_vram / double(1ull << 30));
    return true;
}

void * serve_moe_attach(llama_model * model, const char * model_path, int32_t layer_lo, int32_t layer_hi) {
    if (layer_hi <= 0 && g_serve_stage_hi > 0) {
        layer_lo = g_serve_stage_lo;
        layer_hi = g_serve_stage_hi;
    }
    auto s = std::make_unique<ServeMoeTier>();
    s->path = model_path;
    s->model = model;
    std::string err;
    if (llama_model_has_mixed_experts(model) || ServeMoeTier::is_mixed_gguf(model_path)) {
        auto fb = std::make_unique<illama::moe::MoeFileBlobs>(model_path);
        if (!fb->open(err)) {
            std::fprintf(stderr, "illama serve: MoeFileBlobs open failed: %s\n", err.c_str());
            return nullptr;
        }
        s->geom = fb->geom();
        s->blobs = std::move(fb);
        s->is_mixed = true;
    } else {
        if (!ServeMoeTier::probe_uniform(model_path, s->geom, err)) {
            std::fprintf(stderr, "illama serve: probe_uniform failed: %s\n", err.c_str());
            return nullptr;
        }
        auto gb = std::make_unique<illama::moe::MoeGgufBlobs>(s->geom, model_path);
        if (!gb->open(err)) {
            std::fprintf(stderr, "illama serve: MoeGgufBlobs open failed: %s\n", err.c_str());
            return nullptr;
        }
        s->blobs = std::move(gb);
    }
    s->layer_lo = std::max<int32_t>(0, layer_lo);
    s->layer_hi = (layer_hi > 0) ? std::min<int32_t>((int32_t) s->geom.n_layers, layer_hi) : (int32_t) s->geom.n_layers;
    llama_model_set_moe_ext(model, &ServeMoeTier::dispatch, s.get());
    llama_model_set_moe_ext_cuda(model, &ServeMoeTier::dispatch_cuda, &ServeMoeTier::can_cuda_graph, s.get());
    return s.release();
}

bool serve_moe_seed_and_report(void * handle, llama_context * ctx, const char * model_path, char * err_buf, size_t err_cap) {
    auto * s = static_cast<ServeMoeTier *>(handle);
    if (!s || !s->blobs) return false;
    s->ctx = ctx;
    if (s->seeded) { s->report_placement(); return true; }

    illama::moe::MoeMoeConfig mcfg;
    mcfg.cuda_device = 0;
    mcfg.vram_lru = true;
    mcfg.hybrid_verify = true;
    mcfg.arena_skip_resident = true;
    mcfg.ranked_residency = true;
    mcfg.arena_adapt = true;
    mcfg.chunk_prefetch = true;
    mcfg.pin = true;
    mcfg.resident_load = true;
    mcfg.mem_floor_gib = 3.0;

    const int64_t l_begin = std::max<int64_t>(0, s->layer_lo);
    const int64_t l_end   = (s->layer_hi > 0) ? std::min<int64_t>(s->geom.n_layers, s->layer_hi) : s->geom.n_layers;
    int64_t slice_routed = 0;
    for (int64_t l = l_begin; l < l_end; ++l) {
        if (s->geom.routed(l)) ++slice_routed;
    }
    const int64_t max_slice_experts = slice_routed * s->geom.n_experts;

    size_t free_b = 0, total_b = 0;
    if (auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
        ggml_backend_dev_memory(dev, &free_b, &total_b);
        double reserve_gib = 1.75;
        if (const char * env_res = std::getenv("ILLAMA_VRAM_RESERVE_GIB"); env_res && env_res[0]) {
            const double v = std::atof(env_res);
            if (v >= 0.0 && v <= 16.0) reserve_gib = v;
        }
        const double usable_gib = std::max(0.0, (double) free_b / double(1ull << 30) - reserve_gib);
        const size_t per_exp = std::max<size_t>(1, s->blobs->blob_bytes());
        mcfg.slot_gib = usable_gib;
        mcfg.slots = std::min<int64_t>(max_slice_experts, std::max<int64_t>(0, (int64_t) ((usable_gib * double(1ull << 30)) / (double) per_exp)));
        if (mcfg.slots == 0) mcfg.cpu_only = true;
    } else {
        mcfg.cpu_only = true;
        mcfg.slots = 0;
    }
#ifdef _WIN32
    // Trim stale read-only GGUF mmap pages BEFORE measuring available RAM for the pinned expert arena.
    SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
#endif
    const double avail_gib = (double) ::moe_sys::mem_available_bytes() / double(1ull << 30);
    // Leave 5.5 GiB headroom (mem_floor_gib=3.0 + 2.5 GiB OS/page-table/DMA buffer) so resident copy never trips reserve_ok.
    const double ram_budget_gib = std::max(0.0, avail_gib - 5.5);
    mcfg.arena_gib = ram_budget_gib;
    mcfg.max_arena_gib = std::max(ram_budget_gib, 64.0);
    mcfg.dynamic_arena = !mcfg.cpu_only;

    std::string err;
    s->tier = std::make_unique<illama::moe::IllamaMoeTier>();
    if (!s->tier->init(s->geom, s->blobs.get(), mcfg, err)) {
        if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "%s", err.c_str());
        return false;
    }
    std::vector<std::pair<int32_t, int32_t>> ranked;
    std::set<std::pair<int32_t, int32_t>> seen;
    if (const char * env_rank = std::getenv("ILLAMA_EXPERT_RANK"); env_rank && env_rank[0]) {
        std::string rerr;
        auto loaded = illama::moe::moe_read_ranked(env_rank, rerr);
        if (loaded.empty() && !rerr.empty()) {
            std::fprintf(stderr, "illama serve: rank file %s ignored (%s)\n", env_rank, rerr.c_str());
        } else {
            for (const auto & p : loaded) {
                if (p.first >= l_begin && p.first < l_end && p.second >= 0 && p.second < s->geom.n_experts && s->geom.routed(p.first)) {
                    if (seen.insert(p).second) ranked.push_back(p);
                }
            }
        }
    }
    for (int64_t e = 0; e < s->geom.n_experts; ++e) {
        for (int64_t l = l_begin; l < l_end; ++l) {
            if (!s->geom.routed(l)) continue;
            std::pair<int32_t, int32_t> p{(int32_t) l, (int32_t) e};
            if (seen.insert(p).second) ranked.push_back(p);
        }
    }
    if (!s->tier->seed_from_ranked(ranked, err)) {
        if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "%s", err.c_str());
        return false;
    }
    s->seeded = true;
#ifdef _WIN32
    // Trim stale read-only GGUF mmap pages from the process Working Set after dense weights are copied to VRAM.
    SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
#endif
    if (!mcfg.cpu_only && s->tier->file_tier() > 0) {
        const double avail_after = (double) ::moe_sys::mem_available_bytes() / double(1ull << 30);
        const double spare = avail_after - 5.5;
        if (spare >= 1.5) {
            const double target = std::min(s->tier->arena_capacity_gib(), s->tier->arena_gib() + spare - 0.5);
            std::string gerr;
            const int64_t added = s->tier->grow_arena((uint64_t) (target * double(1ull << 30)), gerr);
            if (added > 0) {
                std::fprintf(stderr, "illama serve: dynamic RAM (post-load): arena +%.2f GiB -> %.2f GiB\n",
                             (double) added / double(1ull << 30), s->tier->arena_gib());
            }
        }
    }
    const int64_t total_exp = max_slice_experts;
    const int64_t vram_exp  = s->tier->resident();
    const int64_t ram_exp   = s->tier->arena_experts();
    const int64_t file_exp  = std::max<int64_t>(0, total_exp - vram_exp - ram_exp);
    std::fprintf(stderr, "illama serve: 3-tier IllamaMoeTier ready for %s layers [%lld, %lld) (slot_gib=%.2f, vram=%lld, ram=%lld, file=%lld experts)\n",
                 model_path ? model_path : s->path.c_str(), (long long) l_begin, (long long) l_end, mcfg.slot_gib,
                 (long long) vram_exp, (long long) ram_exp, (long long) file_exp);
    s->report_placement();
    return true;
}

bool serve_moe_move_experts(void * handle, int32_t layer, const int32_t * experts, size_t n_experts,
                            int32_t target_tier, char * err_buf, size_t err_cap) {
    auto * s = static_cast<ServeMoeTier *>(handle);
    if (!s || !s->tier) {
        if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "IllamaMoeTier not initialized");
        return false;
    }
    std::lock_guard lock(s->placement_mutex);
    std::string err;
    if (target_tier == 3) {
        if (!experts || n_experts < 3) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "슬롯 상한은 VRAM/RAM/SSD 3개 값이 필요합니다.");
            return false;
        }
        const std::array<int32_t, 3> limits = {experts[0], experts[1], experts[2]};
        const bool ok = s->tier->set_layer_slot_limits(layer, limits, err);
        if (!ok && err_buf && err_cap) std::snprintf(err_buf, err_cap, "%s", err.c_str());
        if (ok) s->report_placement();
        return ok;
    }
    std::vector<int32_t> ids(experts, experts + n_experts);
    const bool ok = s->tier->move_experts(layer, ids, target_tier, err);
    if (!ok && err_buf && err_cap) std::snprintf(err_buf, err_cap, "%s", err.c_str());
    s->report_placement(); // A failed batch can have a committed prefix.
    return ok;
}

void serve_moe_set_lru_policy(void * handle, int32_t win, int32_t min_miss, bool cpu_first) {
    auto * s = static_cast<ServeMoeTier *>(handle);
    if (s && s->tier) s->tier->set_lru_policy(win, min_miss, cpu_first);
}

bool serve_moe_activity_snapshot(void * handle, void (*emit)(const char * data, size_t len, void * user), void * user) {
    auto * s = static_cast<ServeMoeTier *>(handle);
    if (!s || !s->tier || !emit) return false;
    std::lock_guard lock(s->placement_mutex);
    const auto & tier = *s->tier;
    const auto & geom = tier.geom();
    const int64_t NL = geom.n_layers;
    const int64_t NX = geom.n_experts;
    if (NL <= 0 || NX <= 0) return false;
    const int64_t lo = std::max<int64_t>(0, (int64_t) s->layer_lo);
    const int64_t hi = std::min<int64_t>(NL, (int64_t) s->layer_hi);
    const auto freqs = tier.recent_frequency_all_nonblocking();
    std::string out;
    out.reserve((size_t) std::max<int64_t>(1, hi - lo) * (size_t) NX * 6 + 256);
    out += "{\"ok\":true,\"live\":true,\"source\":\"illama-moe-tier\",\"n_layers\":";
    out += std::to_string(NL);
    out += ",\"n_experts\":";
    out += std::to_string(NX);
    out += ",\"layers\":[";
    bool first_layer = true;
    for (int64_t l = lo; l < hi; ++l) {
        if (!geom.routed(l)) continue;
        if (!first_layer) out += ',';
        first_layer = false;
        out += "{\"layer\":";
        out += std::to_string(l);
        out += ",\"tier\":[";
        for (int64_t e = 0; e < NX; ++e) {
            if (e) out += ',';
            int code = 2; // SSD / file
            if (tier.in_remote(l, e)) code = 3; // Peer card
            else if (tier.resident(l, e)) code = 0; // VRAM
            else if (tier.in_arena(l, e)) code = 1; // RAM
            out += (char) ('0' + code);
        }
        out += "],\"freq\":[";
        const size_t base = (size_t) l * (size_t) NX;
        const bool has_freq = base + (size_t) NX <= freqs.size();
        for (int64_t e = 0; e < NX; ++e) {
            if (e) out += ',';
            out += std::to_string(has_freq ? freqs[base + (size_t) e] : 0u);
        }
        out += "]}";
    }
    out += "]}";
    emit(out.data(), out.size(), user);
    return true;
}

void serve_moe_after_decode(void * handle) {
    auto * s = static_cast<ServeMoeTier *>(handle);
    if (!s || !s->tier) return;
    std::lock_guard lock(s->placement_mutex);
    s->tier->rebalance_direct_decode();
}

void serve_moe_detach(void * handle) {
    auto * s = static_cast<ServeMoeTier *>(handle);
    if (!s) return;
    if (s->tier) { s->tier->close(); s->tier.reset(); }
    delete s;
}
#endif
}  // namespace

void register_serve_moe_hooks() {
#ifdef ILLAMA_MOE_EXT
    llama_serve_moe_hooks hooks = {};
    hooks.should_use_tier = serve_moe_should_use_tier;
    hooks.attach_model    = serve_moe_attach;
    hooks.seed_and_report = serve_moe_seed_and_report;
    hooks.move_experts    = serve_moe_move_experts;
    hooks.set_lru_policy    = serve_moe_set_lru_policy;
    hooks.activity_snapshot = serve_moe_activity_snapshot;
    hooks.detach            = serve_moe_detach;
    hooks.after_decode      = serve_moe_after_decode;
    llama_set_serve_moe_hooks(&hooks);
#endif
}

namespace {
const bool registered = (register_model("llama", [](const std::string & path, const std::vector<std::string> & args) -> std::unique_ptr<StageModel> {
    return std::make_unique<Llama>(path, args);
}), true);
}  // namespace
}  // namespace illama::stage
