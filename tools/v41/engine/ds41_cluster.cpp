// Two-host DeepSeek V4.1 pipeline. Deliberately one connection / conversation;
// authenticated frame resumption preserves the live state across socket outages.
#include "ds41_dense.hpp"
#include "ds41_moe.hpp"
#include "ds41_net.hpp"
#include "ds41_cluster_transfer.hpp"
#include "ds41_cluster_prefix.hpp"
#include "ds41_dspark.hpp"
#include "ds41_sys.hpp"
#include "ds41_auto_batch.hpp"
#include "illama_profile.hpp"
#include <random>
#include <iomanip>
#include "ggml-cpu.h"
#ifdef STRATA_ENABLE_CUDA
#include "ggml-cuda.h"
#include <cuda_runtime.h>
#endif
#include <chrono>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>

using namespace strata::v41;
using namespace strata::v41::net;
namespace {
static_assert(sizeof(float) == 4 && std::endian::native == std::endian::little,
              "cluster wire tensors require IEEE float32 on little-endian hosts");
void require(bool ok, const std::string & why) { if (!ok) throw std::runtime_error(why); }
// Only operations known not to mutate live KV may become recoverable request errors.
template<class F> auto prefix_request(F && f) -> decltype(f()) {
    try { return f(); } catch(const std::runtime_error & e) { throw RequestError(e.what()); }
}
Bytes request_error(const std::exception & e,bool recoverable) {
    Bytes b;put(b,recoverable?1:0);put_string(b,e.what());return b;
}
std::string json_string(const std::string & s) {
    std::ostringstream out;out<<'"';
    for(unsigned char c:s) {if(c=='"'||c=='\\')out<<'\\'<<(char)c;
        else if(c<32)out<<"\\u"<<std::hex<<std::setw(4)<<std::setfill('0')<<(int)c;
        else out<<(char)c;}out<<'"';return out.str();
}

struct Options {
    std::string role = "solo", model, model_id, peer = "127.0.0.1", bind = "127.0.0.1", dump, ranked;
    std::vector<std::string> engram;
    int port = 19441, split = 21, capacity = 1048576, context = 32768, batch = 128, span = 16;
    int threads = 6, device = 0, timeout = 600;
    double arena = 48, slots = -1, margin = 4, ram_margin = 2;
    bool batch_auto = false;
    bool cpu = false, enc_skip = true, async_copy = false, vram_dynamic = true, ram_dynamic = true, vram_phase = true;
    std::string prefix_dir, speculation="off", draft_sidecar, engram_cache="legacy", engram_io="pread", dump_all;
    int draft_max=5, draft_noise_id=128799, engram_cache_mib=512;
    float draft_confidence=0.5f;
};
Options parse(int argc, char ** argv) {
    Options a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto value = [&] { require(++i < argc, "missing value for " + k); return std::string(argv[i]); };
        if (k == "--help") {
            std::cout << "ds41_cluster --role front|back|solo|reference --model FILE [--model-id SHA256]\n"
                         "  --peer IPv4 --bind IPv4 --port 19441 --cpu --device 0\n"
                         "  --split 21 --capacity 1048576 --context 32768 --batch 128 --batch-auto on|off --span 16\n"
                         "  --arena-gib 48 --ram-margin-gib 2 --slots-gib -1 --vram-margin-gib 4 --threads 6\n"
                         "  --vram-dynamic on|off --ram-dynamic on|off --vram-phase on|off\n"
                         "  --engram DIR (repeatable) --ranked FILE --no-enc-skip --dump-last FILE\n"
                         "  --engram-cache legacy|adaptive --engram-cache-mib 512 --engram-io pread|ring\n"
                         "  --async-copy --prefix-dir DIR (no automatic prefix writes)\n"
                         "  --speculation off|lookup|dspark --draft-max 5 --draft-confidence 0.5\n"
                         "  --draft-sidecar FILE (DSpark head node) --draft-noise-id 128799\n"
                         "Network roles require DS41_CLUSTER_KEY (>=32 characters). Trusted LAN/VPN only.\n"
                         "stdin: prompt N IDS... | append N IDS... | generate N | context N | reset | quit\n"
                         "       save-prefix NAME | load-prefix NAME | verify N DRAFT_IDS...\n";
            std::exit(0);
        } else if (k == "--role") a.role = value();
        else if (k == "--model") a.model = value();
        else if (k == "--model-id") a.model_id = value();
        else if (k == "--peer") a.peer = value();
        else if (k == "--bind") a.bind = value();
        else if (k == "--port") a.port = std::stoi(value());
        else if (k == "--split") a.split = std::stoi(value());
        else if (k == "--capacity") a.capacity = std::stoi(value());
        else if (k == "--context") a.context = std::stoi(value());
        else if (k == "--batch") a.batch = std::stoi(value());
        else if (k == "--batch-auto") {const auto v=value();require(v=="on"||v=="off","--batch-auto: on or off");a.batch_auto=v=="on";}
        else if (k == "--span") a.span = std::stoi(value());
        else if (k == "--threads") a.threads = std::stoi(value());
        else if (k == "--device") a.device = std::stoi(value());
        else if (k == "--timeout") a.timeout = std::stoi(value());
        else if (k == "--arena-gib") a.arena = std::stod(value());
        else if (k == "--slots-gib") a.slots = std::stod(value());
        else if (k == "--vram-margin-gib") a.margin = std::stod(value());
        else if (k == "--ram-margin-gib") a.ram_margin = std::stod(value());
        else if (k == "--vram-dynamic") { const auto v = value(); require(v == "on" || v == "off", "--vram-dynamic: on or off"); a.vram_dynamic = v == "on"; }
        else if (k == "--vram-phase") { const auto v = value(); require(v == "on" || v == "off", "--vram-phase: on or off"); a.vram_phase = v == "on"; }
        else if (k == "--ram-dynamic") { const auto v = value(); require(v == "on" || v == "off", "--ram-dynamic: on or off"); a.ram_dynamic = v == "on"; }
        else if (k == "--engram") a.engram.push_back(value());
        else if (k == "--ranked") a.ranked = value();
        else if (k == "--dump-last") a.dump = value();
        else if (k == "--prefix-dir") a.prefix_dir=value();
        else if (k == "--speculation") a.speculation=value();
        else if (k == "--draft-sidecar") a.draft_sidecar=value();
        else if (k == "--draft-noise-id") a.draft_noise_id=std::stoi(value());
        else if (k == "--draft-max") a.draft_max=std::stoi(value());
        else if (k == "--draft-confidence") a.draft_confidence=std::stof(value());
        else if (k == "--engram-cache") a.engram_cache=value();
        else if (k == "--engram-cache-mib") a.engram_cache_mib=std::stoi(value());
        else if (k == "--engram-io") a.engram_io=value();
        else if (k == "--dump-all") a.dump_all=value();
        else if (k == "--async-copy") a.async_copy=true;
        else if (k == "--cpu") a.cpu = true;
        else if (k == "--no-enc-skip") a.enc_skip = false;
        else throw std::runtime_error("unknown option: " + k);
    }
    require(a.role == "solo" || a.role == "front" || a.role == "back" || a.role == "reference", "invalid role");
    require(!a.model.empty(), "--model is required");
    require(a.batch >= 1 && a.batch <= 512 && a.span >= 1 && a.span <= a.batch, "batch 1..512; span 1..batch");
    require(a.capacity >= 1024 && a.capacity <= 1048576 && a.capacity % 256 == 0, "capacity must be 1024..1048576, multiple of 256");
    require(a.context >= 1 && a.context <= a.capacity, "context exceeds capacity");
    require(a.threads >= 1 && a.threads <= 1024 && a.device >= 0, "invalid threads/device");
    require(a.port > 0 && a.port < 65536 && a.timeout >= 1 && a.timeout <= 3600, "invalid port/timeout");
    // Budgets are the operator's: RAM is still bounded by mem_floor_gib at arena build, VRAM by the measured free memory.
    require(std::isfinite(a.arena) && a.arena >= 0 && std::isfinite(a.slots) && a.slots >= -1 &&
            std::isfinite(a.margin) && a.margin > 0 && std::isfinite(a.ram_margin) && a.ram_margin > 0, "invalid memory budget");
    require(a.speculation=="off" || a.speculation=="lookup" || a.speculation=="dspark", "speculation: off, lookup, dspark");
    require(a.draft_max>=1 && a.draft_max<=5 && (a.speculation=="off" || a.draft_max<a.batch),"draft-max must be 1..5 and less than batch");
    require(std::isfinite(a.draft_confidence) && a.draft_confidence>=0 && a.draft_confidence<=1,"draft confidence must be 0..1");
    require((a.engram_cache=="legacy" || a.engram_cache=="adaptive") && a.engram_cache_mib>=0,"invalid Engram cache policy/budget");
    require(a.engram_io=="pread" || a.engram_io=="ring","Engram I/O: pread or ring");
    if (a.role != "solo") {
        const char * key = std::getenv("DS41_CLUSTER_KEY");
        require(key && std::strlen(key) >= 32 && std::strlen(key) <= 256, "set DS41_CLUSTER_KEY to a shared secret of 32..256 characters");
        require(a.model_id.size() == 64 && a.model_id.find_first_not_of("0123456789abcdefABCDEF") == std::string::npos,
                "--model-id must be the verified model SHA-256 (64 hex digits)");
    }
    return a;
}
std::string secret() { const char * s = std::getenv("DS41_CLUSTER_KEY"); return s ? s : ""; }
bool constant_equal(const std::string & a, const std::string & b) {
    size_t diff = a.size() ^ b.size();
    for (size_t i = 0; i < std::max(a.size(), b.size()); ++i) diff |= (i < a.size() ? (unsigned char) a[i] : 0) ^ (i < b.size() ? (unsigned char) b[i] : 0);
    return diff == 0;
}
struct Stage {
    Options options;
    std::unique_ptr<Ds41FileBlobs> blobs;
    std::unique_ptr<Ds41Dense> dense;
    std::unique_ptr<Ds41MoeTier> tier;
    ggml_backend_t backend = nullptr;
    int lo = 0, hi = 0, cut_layer = 0, replay = 0;
    bool chunk_live = false, trial=false;
    std::unique_ptr<Ds41DSpark> draft;
    std::vector<float> hidden, draft_conf, trial_hidden;
    std::vector<int> draft_ids, history;
    struct Undo { Ds41Dense::WireRegion region; Bytes bytes; };
    std::vector<Undo> undo;
    int trial_position=0, trial_next=-1, last_pos=0, last_n=0, next_token=-1;
    std::vector<int64_t> imports;
    // --vram-dynamic: the expert cache takes all VRAM but the margin and the graph buffers' next growth (fit_pass).
    std::vector<std::pair<int32_t,int32_t>> ranking;
    double busy_ms = 0;          // layers() + (back) output-head time, cumulative
    int64_t busy_tokens = 0;     // columns those layers() calls processed
    double cache_gib = 0, chunk_gib = 1.5, pass_free = -1;
    bool reopen = false, prompt_seen = false;
    void * vram_hold = nullptr;
    // --ram-dynamic (fit_ram): host_gib = the first prompt's pinned bounce / landing pads (learned), kept afterwards
    double host_gib = 2.25, ram_before = -1;
    bool host_ready = false, ram_stuck = false;
    std::vector<char> ram_hold;
    Stage(const Options & a) : options(a) {
        std::string err;
        Ds41Geometry g;
        auto model = strata::GgufModel::open(a.model);
        err = ds41_read_geometry(model, g); require(err.empty(), err);
        hi = (int) g.n_layer;
        if (a.role != "solo") {
            require(g.split_boundary_ok(a.split), "invalid split boundary");
            imports = g.stage_import_layers(a.split, g.n_layer);
            if (a.role == "front" || a.role == "reference") hi = a.split; else lo = a.split;
        }
        if (ds41_is_stage(model)) {
            int64_t stored_lo = 0, stored_hi = 0;
            require((err = ds41_stage_range(model, g, stored_lo, stored_hi)).empty(), err);
            require((a.role == "front" || a.role == "back") && lo == stored_lo && hi == stored_hi,
                    "compact stage file does not match role/split; a full model is needed for solo/reference");
            require(a.model_id == model.meta().get("illama.stage.source_sha256")->s,
                    "compact stage source identity differs from verified model-id");
        }
        blobs = std::make_unique<Ds41FileBlobs>(a.model);
        require(blobs->open(err), err);
        require(a.capacity <= g.ctx_len, "capacity exceeds model context limit");
        for (auto x : g.kv_sources) cut_layer = std::max(cut_layer, (int) x);
        replay = (int) (g.n_swa * (g.n_layer - cut_layer));
        if (a.enc_skip) require(a.role == "solo" || a.split == cut_layer + 1,
                               "enc-skip requires split directly after the final KV source; use --no-enc-skip for other splits");
        bool need_engram = false;
        for (auto l : g.engram_layers) need_engram |= l >= lo && l < hi;
        require(!need_engram || !a.engram.empty(), "this stage owns Engram layers: supply --engram; refusing silently altered model");
        if (a.cpu) { backend = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(backend, a.threads); }
        else {
#ifdef STRATA_ENABLE_CUDA
            require(cudaSetDevice(a.device) == cudaSuccess, "cudaSetDevice failed");
            backend = ggml_backend_cuda_init(a.device);
#else
            throw std::runtime_error("CPU build: pass --cpu or build with CUDA");
#endif
        }
        require(backend != nullptr, "backend initialization failed");
        Ds41DenseConfig dc;
        dc.backend = backend; dc.ctx_max = a.capacity; dc.n_threads = a.threads;
        dc.max_pass = a.span; dc.prompt_batch = a.batch; dc.layer_lo = lo; dc.layer_hi = hi;
        dc.kv_type = GGML_TYPE_Q8_0; dc.cuda_device = a.device;
        if (need_engram) dc.engram_dirs = a.engram;
        if (a.role == "back") dc.shadow_layers = imports;
        dense = std::make_unique<Ds41Dense>(); require(dense->init(a.model, dc, err), err);
        if(a.speculation=="dspark" && dense->owns_head()) {
            require(!a.draft_sidecar.empty(),"dspark requires --draft-sidecar on the head node");
            require(g.n_layer>=3 && lo<=g.n_layer-3,"head node must own the final three layers for DSpark");
            Ds41DSparkConfig cfg;cfg.backend=backend;cfg.main_gguf=a.model;cfg.sidecar=a.draft_sidecar;
            require(a.draft_noise_id>=0 && a.draft_noise_id<g.vocab,"draft noise ID outside vocabulary");
            cfg.noise_id=a.draft_noise_id;cfg.max_append=16;cfg.shared_head=dense->weight("output.weight");cfg.cuda_device=a.cpu?-1:a.device;
            draft=std::make_unique<Ds41DSpark>();require(draft->init(cfg,err),err);
        }
        Ds41MoeConfig mc;
        mc.cpu_only = a.cpu; mc.cuda_device = a.device; mc.threads = a.threads;
        mc.arena_gib = a.arena; mc.max_arena_gib = a.arena; mc.mem_floor_gib = a.ram_margin;
        // An arena larger than the RAM free now minus the RAM margin starts smaller instead of refusing; the arena's
        // own check compares whole GiB, so the margin is rounded up here.
        if (!a.cpu && a.arena > 0) {
            const double avail = std::floor((double) ds41_sys::mem_available_bytes() / 1073741824.0);
            // dynamic RAM also leaves the first prompt's pinned host buffers, so that prompt need not shrink the arena
            const double fits = std::max(0.0, avail - std::ceil(a.ram_margin) - (a.ram_dynamic ? std::ceil(host_gib) : 0.0));
            if (avail > 0 && a.arena > fits) {
                mc.arena_gib = mc.max_arena_gib = fits;
                std::fprintf(stderr, "cluster: RAM arena %.1f GiB -> %.0f GiB (%.0f GiB available, RAM margin %.2f GiB)\n",
                             a.arena, fits, avail, a.ram_margin);
            }
        }
        mc.slots = 0; mc.slot_gib = std::max(0.0, a.slots); mc.no_cache = a.slots == 0;
        mc.arena_skip_resident = true; mc.vram_lru = true; mc.arena_adapt = true;
        mc.reclaim_host = [this](uint64_t bytes) { return recover_host_workspace(bytes); };
        mc.reclaim_device = [this](uint64_t bytes) { return recover_device_workspace(bytes); };
        mc.chunk_prefetch = false; // bound host usage; enable only after node measurements
        mc.chunk_mmq = true;
        if (!a.cpu) {
#ifdef STRATA_ENABLE_CUDA
            // STRATA_VRAM_HOLD_GIB (tests only): occupy this much VRAM first, so a small fixture meets a full card
            if (const char * hold = std::getenv("STRATA_VRAM_HOLD_GIB")) {
                const size_t bytes = (size_t) (std::atof(hold) * 1073741824.0);
                require(bytes == 0 || (cudaMalloc(&vram_hold, bytes) == cudaSuccess && cudaMemset(vram_hold, 1, bytes) == cudaSuccess),
                        "STRATA_VRAM_HOLD_GIB allocation failed");
            }
#endif
            size_t free = 0, total = 0; ggml_backend_dev_memory(ggml_backend_get_device(backend), &free, &total);
            // dynamic: also leave the graph buffers the first prompt span and decode step will allocate, and the
            // prompt's expert-side buffers (chunk_gib, learned at the first prompt)
            const double first = a.vram_dynamic ? (double) pass_growth(a.span, std::min(a.span, a.batch), true) / 1073741824.0 +
                                                  (double) pass_growth(1, 1, false) / 1073741824.0 + chunk_gib : 0.0;
            const double available = (double) free / 1073741824.0 - a.margin - first;
            if (a.vram_dynamic) {   // a tight card starts without the cache instead of refusing
                mc.slot_gib = std::max(0.0, a.slots < 0 ? available : std::min(mc.slot_gib, available));
                if (mc.slot_gib <= 0 || mc.slot_gib < cache_floor()) { mc.slot_gib = 0; mc.no_cache = true; }
            } else {
                require(available > 0, "dense/KV allocation leaves no requested workspace margin");
                if (a.slots < 0) mc.slot_gib = available;
                require(mc.slot_gib <= available, "expert VRAM budget exceeds free VRAM minus workspace margin");
            }
            cache_gib = mc.slot_gib;
        }
        const auto & mg = blobs->geom();
        mc.exclude.assign((size_t) (mg.n_layers * mg.n_experts), 0);
        for (int64_t l = 0; l < mg.n_layers; ++l) if (l < lo || l >= hi)
            for (int64_t e = 0; e < mg.n_experts; ++e) mc.exclude[(size_t) (l * mg.n_experts + e)] = 1;
        tier = std::make_unique<Ds41MoeTier>(); require(tier->init(mg, blobs.get(), mc, err), err);
        if (!a.ranked.empty()) { ranking = ds41_read_ranked(a.ranked, err); require(err.empty(), err); }
        // Without a calibration file, round-robin layers avoids filling only the first layers.
        // Exclude other stages explicitly even if a supplied calibration file contains them.
        if (ranking.empty()) for (int e = 0; e < mg.n_experts; ++e) for (int l = lo; l < hi; ++l) ranking.emplace_back(l, e);
        ranking.erase(std::remove_if(ranking.begin(), ranking.end(), [&](auto le) { return le.first < lo || le.first >= hi; }), ranking.end());
        require(!ranking.empty(), "ranked file contains no experts for this stage");
        require(tier->seed_from_ranked(ranking, err), err);
        if (!a.cpu) dense->set_oom_hook([this] { return give_vram(); });
        std::fprintf(stderr, "cluster: %s layers [%d,%d), Q8 KV capacity %d, RAM budget %.1f GiB, GPU expert budget %.2f GiB, dynamic VRAM %s\n%s\n",
                     a.role.c_str(), lo, hi, a.capacity, a.arena, mc.slot_gib, a.vram_dynamic ? "on" : "off", dense->vram_ledger().c_str());
    }
    // Bytes a graph allocator still has to grow by for a span of n columns ending at pos_end (0: it already fits).
    size_t pass_growth(int pos_end, int n, bool pass) {
        const size_t want = dense->span_graph_bytes(pos_end, n), have = dense->graph_buffer_bytes(pass);
        return want > have ? want - have : 0;
    }
    // Re-open the expert cache at gib (release + seed from the RAM arena / file).  The arena is not rebuilt.
    // An automatic cache under 0.25 GiB is not worth a seed; an explicit --slots-gib is honoured down to its value.
    double cache_floor() const { return options.slots > 0 ? std::min(0.25, options.slots) : 0.25; }
    void resize_cache(double gib, const char * why) {
        const auto t0 = std::chrono::steady_clock::now();
        if (options.slots > 0) gib = std::min(gib, options.slots);
        const bool room = gib > 0 && gib >= cache_floor();
        tier->release_cache();
        tier->set_cache_enabled(room);
        tier->set_slot_gib(room ? gib : 0.0);
        std::string err;
        require(tier->seed_from_ranked(ranking, err), err);
        cache_gib = room ? gib : 0.0;
        std::fprintf(stderr, "cluster: dynamic VRAM (%s): expert cache %.2f GiB, %lld experts, %.1f s\n", why, cache_gib,
                     (long long) tier->resident(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    // Allocation-failure feedback from MoE. These run before expert pointers are
    // collected, with chunk prefetch/prestage disabled in this controller.
    // Never call shrink_ram()/give_vram(): those may release the workspace that
    // is being constructed by the caller.
    bool recover_host_workspace(uint64_t bytes) {
        if (!options.ram_dynamic || options.cpu || ram_stuck || !tier) return false;
        const double have = tier->arena_gib();
        if (have <= 0) return false;
        const double wanted = (double) bytes / 1073741824.0;
        // Pinning can fail even when MemAvailable looks sufficient. In that
        // case still unpin a bounded slice, instead of retrying unchanged.
        const double deficit = std::max(1.0, options.ram_margin + wanted - ram_available_gib());
        std::string err;
        const int64_t freed = tier->shrink_arena((uint64_t) (std::max(0.0, have - deficit - 0.25) * 1073741824.0), err);
        if (freed < 0) ram_stuck = true;
        std::fprintf(stderr, "cluster: dynamic RAM (host allocation retry): arena %.2f -> %.2f GiB, request %.0f MiB%s%s\n",
                     have, tier->arena_gib(), (double) bytes / 1048576.0, err.empty() ? "" : "; ", err.c_str());
        return freed > 0;
    }
    bool recover_device_workspace(uint64_t bytes) {
        if (!options.vram_dynamic || options.cpu || !tier || tier->resident() <= 0) return false;
#ifdef STRATA_ENABLE_CUDA
        require(cudaDeviceSynchronize() == cudaSuccess, "workspace recovery: CUDA synchronization failed");
#endif
        // Allocation already failed despite fit_pass's estimate. Release the
        // optional expert cache, retaining dense weights/KV and partial workspace.
        // Decode's phase transition can grow it again after release_chunk().
        tier->release_cache();
        tier->set_cache_enabled(false);
        cache_gib = 0;
        prompt_seen = true;
        std::fprintf(stderr, "cluster: dynamic VRAM (expert allocation retry): cache released for %.0f MiB workspace\n",
                     (double) bytes / 1048576.0);
        return true;
    }
    // Before a pass: the cache keeps every byte but the margin and what this pass's graph buffer still has to grow
    // by.  Windows' CUDA falls back to system memory instead of failing an allocation, so this must happen before
    // the graph is allocated, not on a failure.  Shrinks only; a growth step of the buffer is rare (power-of-two
    // steps of the visible compressed rows).
    double free_gib() {
#ifdef STRATA_ENABLE_CUDA
        require(cudaSetDevice(options.device) == cudaSuccess, "cudaSetDevice failed");
#endif
        size_t free = 0, total = 0; ggml_backend_dev_memory(ggml_backend_get_device(backend), &free, &total);
        return (double) free / 1073741824.0;
    }
    int batch_budget(int pos) {
        int cap=options.batch;
        const double ram=(double)ds41_sys::mem_available_bytes()/1073741824.0;
        if(ram<options.ram_margin)cap=std::max(1,cap/2);
        if(!options.cpu) {
            const double available=free_gib()+(options.vram_dynamic?cache_gib:0)-options.margin;
            while(cap>1 && (double)pass_growth(pos+cap,std::min(cap,options.span),cap>1)/1073741824.0>available)cap=std::max(1,cap/2);
        }
        return cap;
    }
    void fit_pass(int n, int pos) {
        if (!options.vram_dynamic || options.cpu) return;
        // a prompt pass, not a speculative verify step of decode (draft_max + 1 columns at most)
        const bool pass = n > 1, prompt = n > std::max(options.draft_max + 1, 8);
        const bool first_span = prompt && !chunk_live;   // a prompt's first pass allocates its expert buffers
        const double need = (double) pass_growth(pos + n, pass ? std::min(n, options.span) : 1, pass) / 1073741824.0 +
                            (first_span ? chunk_gib : pass && !chunk_live ? 0.25 : 0.0);
        double free = free_gib();
        static const bool vram_log = std::getenv("STRATA_VRAM_LOG") != nullptr;
        if (vram_log) std::fprintf(stderr, "vram: pass n=%d pos=%d free %.3f GiB, needs %.3f GiB, cache %.2f GiB\n", n, pos, free, need, cache_gib);
        if (prompt) prompt_seen = true;
        if (reopen) { reopen = false; resize_cache(free - options.margin - need, "re-open"); free = free_gib(); }
        else if (const double deficit = options.margin + need - free; deficit > 0 && cache_gib > 0) {
            resize_cache(cache_gib - deficit - 0.25, first_span ? "prompt buffers" : "graph buffer grows");   // 0.25: not again in a few tokens
            free = free_gib();
        } else if (options.vram_phase && n == 1 && prompt_seen) {
            // --vram-phase: the prompt's buffers are gone (release_chunk): decode gets their VRAM back, once per prompt
            prompt_seen = false;
            const double grow = free - options.margin - need;
            if (grow >= 1.0) { resize_cache(cache_gib + grow, "decode"); free = free_gib(); }
        }
        pass_free = first_span ? free : -1;
    }
    // After a pass: learn what a prompt's buffers took, and give back what the estimate missed (on Windows the
    // excess went to system memory for this one pass).
    void after_pass() {
        if (!options.vram_dynamic || options.cpu) return;
        const double free = free_gib();
        if (pass_free >= 0) { chunk_gib = std::max(0.25, pass_free - free); pass_free = -1; }
        if (const double deficit = options.margin - free; deficit > 0 && cache_gib > 0) resize_cache(cache_gib - deficit - 0.25, "after pass");
    }
    // Called by the dense half when a graph buffer could not be allocated (hosts without system-memory fallback).
    bool give_vram() {
        if (tier->release_prestage()) return true;
        if (!options.vram_dynamic || reopen || tier->resident() <= 0) return false;
        tier->release_cache();
        reopen = true;   // the next pass re-opens the cache into what is free then
        std::fprintf(stderr, "cluster: dynamic VRAM: a graph buffer took the expert cache's VRAM\n");
        return true;
    }
    // --ram-dynamic: the same for host RAM.  The arena keeps all RAM but the RAM margin; before a pass that needs
    // host buffers (the first prompt allocates its pinned bounce, kept from then on) and after any pass that finds
    // less than the margin available (another program took RAM), the arena's tail - its lowest-ranked experts, which
    // then come from the model file - goes back to the OS.  Shrinks only.
    static double ram_available_gib() { return (double) ds41_sys::mem_available_bytes() / 1073741824.0; }
    void shrink_ram(double deficit, const char * why) {
        const double have = tier->arena_gib();
        if (deficit <= 0 || have <= 0) return;
        const auto t0 = std::chrono::steady_clock::now();
        if (chunk_live) { tier->release_chunk(); chunk_live = false; }   // no prestage slot may outlive the cut
        std::string err;
        const double keep = std::max(0.0, have - deficit - 0.5);        // 0.5: not again a few passes later
        const int64_t freed = tier->shrink_arena((uint64_t) (keep * 1073741824.0), err);
        if (freed < 0) { std::fprintf(stderr, "cluster: dynamic RAM (%s): %s\n", why, err.c_str()); ram_stuck = true; return; }
        std::fprintf(stderr, "cluster: dynamic RAM (%s): arena %.2f -> %.2f GiB, %.2f GiB available, %.1f s%s%s\n", why, have,
                     tier->arena_gib(), ram_available_gib(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                     err.empty() ? "" : " - ", err.c_str());
    }
    void fit_ram(int n) {
        // STRATA_RAM_HOLD_GIB (tests only): before the first pass, occupy this much host RAM - another program
        // taking RAM after the arena was built
        if (const char * hold = std::getenv("STRATA_RAM_HOLD_GIB"); hold && ram_hold.empty())
            ram_hold.assign((size_t) (std::atof(hold) * 1073741824.0) + 1, 1);
        if (!options.ram_dynamic || options.cpu || ram_stuck) return;
        const double need = n > 1 && !host_ready ? host_gib : 0.0, avail = ram_available_gib();
        static const bool ram_log = std::getenv("STRATA_RAM_LOG") != nullptr;
        if (ram_log) std::fprintf(stderr, "ram: pass n=%d available %.2f GiB, needs %.2f GiB, arena %.2f GiB\n", n, avail, need, tier->arena_gib());
        shrink_ram(options.ram_margin + need - avail, "prompt buffers");
        ram_before = n > 1 && !host_ready ? ram_available_gib() : -1;
    }
    void after_ram() {
        if (!options.ram_dynamic || options.cpu || ram_stuck) return;
        const double avail = ram_available_gib();
        if (ram_before >= 0) { host_gib = std::max(0.25, ram_before - avail); host_ready = true; ram_before = -1; }
        shrink_ram(options.ram_margin - avail, "after pass");
    }
    ~Stage() {
        if (tier) {
            const auto & t = tier->stats();
            std::fprintf(stderr,"cluster tiers: hits=%lld cpu=%lld pcie=%lld file=%lld arena_swaps=%lld vram_swaps=%lld\n",
                (long long)t.hits,(long long)t.cpu,(long long)t.pcie,(long long)t.file_tier,
                (long long)t.arena_swaps,(long long)t.vram_swaps);
        }
        draft.reset(); tier.reset(); dense.reset(); blobs.reset(); if (backend) ggml_backend_free(backend);
#ifdef STRATA_ENABLE_CUDA
        if (vram_hold) cudaFree(vram_hold);
#endif
    }
    void reset() {
        tier->release_chunk(); chunk_live = false;
        dense->reset_conversation(); history.clear(); undo.clear();trial=false;next_token=-1;draft_ids.clear();if(draft)draft->reset();
    }
    std::string signature() const {
        const auto & g = dense->geom();
        std::ostringstream s;
        s << options.model_id << ':' << options.split << ':' << options.capacity << ':' << options.batch << ':' << options.span << ':'
          << g.n_embd << ':' << g.n_layer << ':' << g.n_expert << ':' << g.vocab << ':' << g.hc << ":q8:" << options.enc_skip << ":v2:" << options.speculation;
        return s.str();
    }
    void layers(const std::vector<int> & tids, int pos, bool prefix, bool continued,
                const std::function<void(int, bool)> & on_cache = {}) {
        const int n = (int) tids.size();last_pos=pos;last_n=n;
        illama_profile::Record prof("stage",options.role.c_str(),pos,n);
        const auto stats_before=tier->stats();
        struct StatsLog {Stage& stage;illama_profile::Record& log;Ds41MoeStats before;
            ~StatsLog(){if(!log.on)return;const auto& t=stage.tier->stats();
                log.add("expert_hits",t.hits-before.hits);log.add("expert_cpu",t.cpu-before.cpu);
                log.add("expert_pcie",t.pcie-before.pcie);log.add("expert_file",t.file_tier-before.file_tier);
                log.add("expert_cpu_ms",t.cpu_ms-before.cpu_ms);log.add("expert_pcie_path_ms",t.pcie_ms-before.pcie_ms);
                log.add("expert_file_ms",t.file_ms-before.file_ms);log.add("expert_wall_ms",t.wall_ms-before.wall_ms);
            }} stats_log{*this,prof,stats_before};

        // this stage's own compute time (no waiting on the other PC): the per-PC prefill/decode rates
        struct Busy { Stage & s; int n; std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
            ~Busy() { s.busy_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); s.busy_tokens += n; } } busy{*this, n};
        hidden.assign(draft ? (size_t)n*3*dense->geom().n_embd : 0,0);
        // Decode can change VRAM/arena residency. Discard prompt prestage and
        // transcode copies before entering it, as the upstream generator does.
        if (n == 1 && chunk_live) { tier->release_chunk(); chunk_live = false; }
        illama_profile::timed("memory_plan_ms",[&]{fit_ram(n);fit_pass(n,pos);});
        if (n > 1) chunk_live = true;
        const int D = (int) dense->geom().n_embd, K = (int) dense->geom().n_used;
        // GPU tier: the experts' weighted sums go straight into the dense half's routed rows (no host round trip per
        // layer).  STRATA_DEC_HOSTSUM=1: through the host as before.
        static const bool host_sum = std::getenv("STRATA_DEC_HOSTSUM") != nullptr;
        float * rdev = options.cpu || host_sum ? nullptr : dense->routed_dev();
        // One token: the dense half's cached one-token graphs (built once, CUDA graphs replayed) instead of a one-column
        // batch span rebuilt every layer.  STRATA_CLUSTER_SPAN_DECODE=1: the batch path as before.
        static const bool span_decode = std::getenv("STRATA_CLUSTER_SPAN_DECODE") != nullptr;
        if (n == 1 && !prefix && !span_decode) {
            require(illama_profile::timed("begin_ms",[&]{return continued ? dense->begin_continued(tids.data(),1,pos) : dense->begin(tids.data(),1,pos);}),dense->last_error());
            std::vector<int> ids((size_t) K);
            std::vector<float> wts((size_t) K), routed(rdev ? 0 : (size_t) D);
            for (int l = lo; l < hi; ++l) {
                if (draft && l >= dense->geom().n_layer - 3) {
                    std::vector<float> states; require(dense->read_state_cols(0, 1, states), dense->last_error());
                    const int j = l - (int) dense->geom().n_layer + 3, hc = (int) dense->geom().hc;
                    for (int h = 0; h < hc; ++h) for (int d = 0; d < D; ++d) hidden[(size_t) j * D + d] += states[(size_t) h * D + d] / hc;
                }
                const float * fn = nullptr;
                require(illama_profile::timed("attention_router_ms",[&]{return dense->attn_router(l,ids.data(),wts.data(),&fn);}),dense->last_error());
                if (on_cache) on_cache(l, false);
                require(illama_profile::timed("expert_call_ms",[&]{return rdev ? tier->run_to_dev(l,ids.data(),wts.data(),fn,rdev) : tier->run(l,ids.data(),wts.data(),fn,routed.data());}),
                        "expert computation failed");
                require(illama_profile::timed("finish_ms",[&]{return dense->finish(l,rdev?nullptr:routed.data());}),dense->last_error());
            }
            after_pass();
            after_ram();
            return;
        }
        require(illama_profile::timed("begin_ms",[&]{return continued ? dense->begin_batch_continued(tids.data(),n,pos) : dense->begin_batch(tids.data(),n,pos);}),dense->last_error());
        std::vector<float> routed(rdev ? 0 : (size_t) n * D);
        for (int l = lo; l < hi; ++l) {
            if (prefix && l > cut_layer) break;
            if(draft && l>=dense->geom().n_layer-3) {
                std::vector<float> states;require(dense->read_state_cols(0,n,states),dense->last_error());
                const int j=l-(int)dense->geom().n_layer+3, hc=(int)dense->geom().hc;
                for(int t=0;t<n;++t)for(int h=0;h<hc;++h)for(int d=0;d<D;++d)
                    hidden[((size_t)t*3+j)*D+d]+=states[((size_t)t*hc+h)*D+d]/hc;
            }
            const bool kv_only = prefix && l == cut_layer;
            for (int c = 0; c < n; c += options.span) {
                const int count = std::min(options.span, n - c);
                require(kv_only ? dense->attn_router_span_kv(l, c, count) : dense->attn_router_span(l, c, count), dense->last_error());
            }
            if (on_cache) on_cache(l, kv_only);
            if (kv_only) continue;
            if (rdev) require(n == 1 ? tier->run_to_dev(l, dense->batch_ids(), dense->batch_wts(), dense->batch_fn(), rdev)
                                     : tier->run_chunk_dev(l, n, dense->batch_ids(), dense->batch_wts(), dense->batch_fn(), rdev),
                              "expert computation failed");
            else {
                require(n == 1 ? tier->run(l, dense->batch_ids(), dense->batch_wts(), dense->batch_fn(), routed.data())
                               : tier->run_chunk(l, n, dense->batch_ids(), dense->batch_wts(), dense->batch_fn(), routed.data()), "expert computation failed");
                require(dense->upload_routed(routed.data(), n), dense->last_error());
            }
            for (int c = 0; c < n; c += options.span)
                require(dense->finish_span(l, c, std::min(options.span, n - c)), dense->last_error());
        }
        after_pass();
        after_ram();
    }
    void start_trial(int n) {
        require(!trial && n>=1 && n<=options.batch,"invalid speculative snapshot");
        trial_position=(int)history.size();trial_next=next_token;require(dense->snapshot(trial_position),"speculative snapshot failed");undo.clear();
        // Preserve permanent/spare rows touched by verification; rings and
        // compressor state are retained by snapshot(). Include imported sources.
        for(int l=0;l<dense->geom().n_layer;++l)for(auto r:dense->wire_regions(l,trial_position,n,false))
            if(r.field==1 || r.field==2) {Undo u{r,Bytes(r.bytes)};ggml_backend_tensor_get(r.tensor,u.bytes.data(),r.offset,r.bytes);undo.push_back(std::move(u));}
        trial=true;trial_hidden.clear();
    }
    void rollback() {
        require(trial,"no speculative round to roll back");
        for(auto & u:undo)ggml_backend_tensor_set(u.region.tensor,u.bytes.data(),u.region.offset,u.region.bytes);
        require(dense->restore(),"speculative restore failed");history.resize(trial_position);next_token=trial_next;undo.clear();trial=false;
    }
    void accept_hidden() {
        if(!draft || hidden.empty()) return;
        const size_t stride=(size_t)3*dense->geom().n_embd;
        for(int i=std::max(0,last_n-128);i<last_n;i+=16) {
            int count=std::min(16,last_n-i);std::vector<int> positions(count);for(int k=0;k<count;++k)positions[k]=last_pos+i+k;
            int ids[5];float conf[5];const int bonus=i+count==last_n ? next_token : -1;
            require(draft->step(hidden.data()+(size_t)i*stride,positions.data(),count,bonus,ids,conf),draft->last_error());
            if(bonus>=0){draft_ids.assign(ids,ids+5);draft_conf.assign(conf,conf+5);}
        }
    }
    void commit() {
        require(trial,"no speculative round to commit");trial=false;undo.clear();
        if(draft){hidden=std::move(trial_hidden);last_pos=trial_position;last_n=(int)history.size()-trial_position;accept_hidden();}
    }
    void record_trial_hidden(){if(trial && draft)trial_hidden.insert(trial_hidden.end(),hidden.begin(),hidden.end());}
    std::vector<int> predictions(int n,bool all) {
        std::vector<int> ids;
        for(int row=all?0:n-1;row<n;++row) {
            std::vector<float> values((size_t)dense->geom().vocab);
            require(dense->logits(row,1,values.data()),dense->last_error());
            require(std::all_of(values.begin(),values.end(),[](float x){return std::isfinite(x);}),"non-finite logits");
            ids.push_back((int)(std::max_element(values.begin(),values.end())-values.begin()));
            if(!options.dump_all.empty()) {std::ofstream f(options.dump_all,std::ios::binary|std::ios::app);int32_t pos=last_pos+row;f.write((char*)&pos,4);f.write((char*)values.data(),values.size()*4);require((bool)f,"cannot dump per-position logits");}
            if(row==n-1 && !options.dump.empty()){std::ofstream f(options.dump,std::ios::binary);f.write((char*)values.data(),values.size()*4);require((bool)f,"cannot dump logits");}
        }
        next_token=ids.back();return ids;
    }
    void restore_prefix(ClusterPrefix::Loaded & file) {
        tier->release_chunk();chunk_live=false;ClusterPrefix::restore(*dense,file);history=file.meta.history;next_token=file.meta.predicted;
        trial=false;undo.clear();draft_ids.clear();if(draft)draft->reset();
    }
    std::vector<float> logits(int n) {
        std::vector<float> out((size_t) dense->geom().vocab);
        require(dense->logits(n - 1, 1, out.data()), dense->last_error());
        require(std::all_of(out.begin(), out.end(), [](float x) { return std::isfinite(x); }), "non-finite logits");
        if (!options.dump.empty()) { std::ofstream f(options.dump, std::ios::binary); f.write((const char *) out.data(), (std::streamsize) (out.size() * 4)); require((bool) f, "cannot write logits dump"); }
        return out;
    }
};

// Patch identifiers contain no pointers. The worker reconstructs the exact allowed
// ranges itself and refuses missing, duplicate, out-of-range or unexpected writes.
void apply_patch_frame(const Bytes & b, std::vector<Ds41Dense::WireRegion> & expected) {
    size_t p = 0; auto l = get(b,p), f = get(b,p), off = get(b,p), len = get(b,p);
    require(len == b.size() - p, "patch length mismatch");
    auto it = std::find_if(expected.begin(), expected.end(), [&](const auto & r) {
        return (uint64_t) r.layer == l && (uint64_t) r.field == f && r.offset == off && r.bytes == len;
    });
    require(it != expected.end(), "unexpected or duplicate cache patch");
    ggml_backend_tensor_set(it->tensor, b.data() + p, it->offset, it->bytes); expected.erase(it);
}
Bytes hello(const Stage & s) { Bytes b; put_string(b, secret()); put_string(b, s.signature()); put(b, s.options.context); return b; }
void worker(Stage & s, Socket & listener) {
    std::fprintf(stderr, "cluster: back weights loaded; accepting stage handshake\n");
    auto socket = listener.resumable_accept(s.options.timeout,secret());
    try {
    auto h = socket.receive(); require(h.kind == Kind::Hello, "expected handshake");
    size_t at = 0; const auto key = get_string(h.data,at), sig = get_string(h.data,at);
    require(constant_equal(key,secret()), "authentication rejected");
    require(sig == s.signature(), "model/configuration mismatch");
    int limit = (int) get(h.data,at); end(h.data,at);
    require(limit >= 1 && limit <= s.options.capacity, "invalid context");
    socket.send(Kind::Ready, {});
    int position = 0;
    for (;;) {
        auto f = socket.receive(); at = 0;
        if (f.kind == Kind::Quit) { require(f.data.empty(), "quit payload"); return; }
        if (f.kind == Kind::Reset) {
            require(f.data.empty(), "reset payload"); s.reset(); position = 0; socket.send(Kind::Ready, {}); continue;
        }
        if (f.kind == Kind::Memory) {
            const auto target=f.data.empty()?(uint64_t)position:get(f.data,at);end(f.data,at);require(target>=(uint64_t)position && target<=(uint64_t)limit,"invalid prefill memory horizon");Bytes b;put(b,s.batch_budget((int)target));socket.send(Kind::Result,b);continue;
        }
        if (f.kind == Kind::Context) {
            const auto value = get(f.data,at); end(f.data,at);
            require(value >= (uint64_t) std::max(1,position) && value <= (uint64_t) s.options.capacity, "context cannot discard existing state");
            limit = (int) value; socket.send(Kind::Ready, {}); continue;
        }
        if(f.kind==Kind::Snapshot) {const auto n=get(f.data,at);end(f.data,at);require(n>=1 && n<=(uint64_t)s.options.batch,"invalid trial size");s.start_trial((int)n);socket.send(Kind::Ready,{});continue;}
        if(f.kind==Kind::Rollback || f.kind==Kind::Commit) {
            end(f.data,at);if(f.kind==Kind::Rollback)s.rollback();else s.commit();position=(int)s.history.size();socket.send(Kind::Ready,{});continue;
        }
        if(f.kind==Kind::Draft) {
            end(f.data,at);Bytes b;put(b,s.draft_ids.size());
            for(size_t i=0;i<s.draft_ids.size();++i){put(b,s.draft_ids[i]);put(b,std::bit_cast<uint32_t>(s.draft_conf[i]));}
            socket.send(Kind::Result,b);continue;
        }
        if(f.kind==Kind::SavePrefix || f.kind==Kind::LoadPrefix) {
            require(!s.trial,"prefix operation during speculation");const auto name=get_string(f.data,at), stamp=get_string(f.data,at);end(f.data,at);
            std::unique_ptr<ClusterPrefix::Loaded> file;
            try {
                prefix_request([&] {
                    if(f.kind==Kind::SavePrefix) {
                        require(stamp.size()==32 && s.next_token>=0,"invalid prefix checkpoint");
                        ClusterPrefix::save(*s.dense,s.signature(),"back",s.options.prefix_dir,name,{stamp,s.history,limit,s.next_token});
                    } else {
                        file=ClusterPrefix::validate(*s.dense,s.signature(),"back",s.options.prefix_dir,name,s.options.capacity);
                        require(file->meta.stamp==stamp,"the two prefix files are from different saves");
                    }
                });
            } catch(const RequestError & e) {socket.send(Kind::Error,request_error(e,true));continue;}
            // A failure during restore may have changed KV: it must remain fatal.
            if(file) {s.restore_prefix(*file);position=(int)s.history.size();limit=file->meta.limit;}
            socket.send(Kind::Ready,{});continue;
        }
        require(f.kind == Kind::Step, "expected step");
        const auto pos = get(f.data,at), count = get(f.data,at), mode = get(f.data,at), want_logits = get(f.data,at);
        require(pos == (uint64_t) position && count >= 1 && count <= (uint64_t) s.options.batch && count <= (uint64_t) (limit - position), "step position/size rejected");
        require(mode <= 1 && want_logits <= 2 && !(mode && want_logits), "bad step flags");
        require(!mode || s.options.enc_skip, "encoder skip disabled");
        std::vector<int> tids;
        for (uint64_t i = 0; i < count; ++i) { const auto t = get(f.data,at); require(t < (uint64_t) s.dense->geom().vocab, "bad token"); tids.push_back((int)t); }
        end(f.data,at);
        illama_profile::Record prof("back_step",s.options.role.c_str(),position,(int)count);
        std::vector<Ds41Dense::WireRegion> expected;
        for (auto l : s.imports) {
            auto regions = s.dense->wire_regions((int)l, position, (int)count, mode && l == s.cut_layer);
            expected.insert(expected.end(), regions.begin(), regions.end());
        }
        bool handoff = false;
        for (;;) {
            auto part = illama_profile::timed("input_wait_ms",[&]{return socket.receive();});
            if (part.kind == Kind::Patch) apply_patch_frame(part.data,expected);
            else if (part.kind == Kind::Handoff) {
                require(!mode && !handoff && part.data.size() == count * s.dense->handoff_bytes_per_column(), "bad handoff");
                // Copy to aligned storage before casting; the wire buffer's alignment is unspecified.
                std::vector<float> values(part.data.size()/4); std::memcpy(values.data(),part.data.data(),part.data.size());
                require(s.dense->import_handoff(0,(int)count,values.data()), "handoff import failed"); handoff = true;
            } else {
                require(part.kind == Kind::StepEnd && part.data.empty(), "expected StepEnd"); break;
            }
        }
        require(expected.empty() && (mode || handoff), "step incomplete");
        illama_profile::timed("input_gpu_sync_ms",[&]{ggml_backend_synchronize(s.backend);}); // receive complete != GPU write complete
        if (!mode) s.layers(tids,position,false,true);
        Bytes answer;
        const auto head0 = std::chrono::steady_clock::now();
        if (want_logits) for(auto tok:s.predictions((int)count,want_logits==2)) put(answer,(uint64_t)tok);
        s.busy_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - head0).count();
        // cumulative, for the manager's per-PC rates (it reads the change over each front command)
        std::cout << "{\"event\":\"stage\",\"ms\":" << s.busy_ms << ",\"tokens\":" << s.busy_tokens << "}" << std::endl;
        position += (int)count;s.history.insert(s.history.end(),tids.begin(),tids.end());
        if(s.trial)s.record_trial_hidden();else if(!mode)s.accept_hidden();
        socket.send(Kind::Result,answer);
    }
    } catch(const std::exception & e) {
        // A protocol/computation rejection is not an invitation to reconnect forever.
        try {socket.send(Kind::Error,request_error(e,false));socket.flush_for(2);} catch(...) {}
        throw;
    }
}

class Coordinator {
    Stage & s_;
    Socket socket_;
    std::unique_ptr<ClusterTransfers> transfers_;
    std::unique_ptr<Sender> sender_;
    std::unique_ptr<Stage> reference_;
public:
    int position = 0, limit, predicted = -1;
    uint64_t sent_bytes = 0, spec_rounds=0, spec_proposed=0, spec_accepted=0;
    int draft_width=1, draft_cooldown=0;
    AutoBatch auto_batch;
    int prefill_batch=0, prefill_memory_cap=0;
    std::vector<int> row_predictions;
    double accepted_ewma=0.5;
    explicit Coordinator(Stage & s) : s_(s), limit(s.options.context), draft_width(s.options.draft_max) {
        if (s.options.role == "front") {
            socket_ = Socket::resumable_connect(s.options.peer,s.options.port,s.options.timeout,secret());
            socket_.send(Kind::Hello,hello(s)); expect_ready(); sender_ = std::make_unique<Sender>(socket_);
            transfers_=std::make_unique<ClusterTransfers>(s.backend,s.options.async_copy && !s.options.cpu,s.options.device);
        } else if (s.options.role == "reference") {
            // Numerical test baseline: identical stage ownership and tier budgets,
            // but use the upstream full-state copy, not our dirty-range protocol.
            Options back = s.options; back.role = "back";
            reference_ = std::make_unique<Stage>(back);
        }
    }
    void expect_ready() { auto f = socket_.receive(); require(f.kind == Kind::Ready && f.data.empty(), "expected Ready"); }
    // Prompt steps without logits are not waited for: the front computes the next chunk while the back computes this
    // one.  Their (empty) results arrive in order and are collected before anything else is read.
    int pending_ = 0;
    void collect(int keep = 0) {
        while (pending_ > keep) {
            auto f = socket_.receive(); require(f.kind == Kind::Result && f.data.empty(), "expected empty step result"); --pending_;
        }
    }
    void control(Kind k, Bytes b = {}) { if (sender_) { collect(); sender_->send(k,std::move(b)); sender_->flush(); expect_ready(); } }
    void reset() { control(Kind::Reset); s_.reset(); if (reference_) reference_->reset(); position = 0; predicted = -1; }
    void context(int n) {
        require(n >= std::max(1,position) && n <= s_.options.capacity, "context must retain current tokens and fit reserved capacity");
        Bytes b; put(b,(uint64_t)n); control(Kind::Context,std::move(b)); limit = n;
    }
    void step(const std::vector<int> & tids, bool prefix, int want_logits, bool overlap = false) {
        illama_profile::Record prof("front_step",s_.options.role.c_str(),position,(int)tids.size());
        const auto wire_before=sent_bytes;
        struct WireLog {uint64_t& total;uint64_t before;illama_profile::Record& log;~WireLog(){log.add("wire_bytes",double(total-before));}} wire_log{sent_bytes,wire_before,prof};
        const int n = (int)tids.size();
        require(n >= 1 && n <= s_.options.batch && n <= limit - position, "context limit reached");
        if (sender_) {
            Bytes b; put(b,(uint64_t)position); put(b,(uint64_t)n); put(b,prefix); put(b,want_logits);
            for (int t : tids) put(b,(uint64_t)t);
            sender_->send(Kind::Step,std::move(b));
            illama_profile::timed("source_copy_wait_ms",[&]{transfers_->protect_source();});   // copies of an earlier step not yet waited for read state this step rewrites
        }
        auto cache = [&](int l, bool kv_only) {
            if (!sender_ || std::find(s_.imports.begin(),s_.imports.end(),l) == s_.imports.end()) return;
            for (const auto & r : s_.dense->wire_regions(l,position,n,kv_only)) {
                sent_bytes += r.bytes+32+24; transfers_->enqueue(r,*sender_);
            }
        };
        s_.layers(tids,position,prefix,false,cache);
        if (sender_) {
            if (!prefix) {
                std::vector<float> state((size_t)n * s_.dense->handoff_bytes_per_column()/4);
                require(s_.dense->export_handoff(0,n,state.data()), "handoff export failed");
                Bytes b(state.size()*4); std::memcpy(b.data(),state.data(),b.size());
                sent_bytes += b.size() + 24; sender_->send(Kind::Handoff,std::move(b));
            }
            sender_->send(Kind::StepEnd,{});
            if (overlap && !want_logits) { ++pending_; collect(1); }   // at most one step ahead of the back
            else {
                illama_profile::timed("sender_flush_ms",[&]{sender_->flush();});
                illama_profile::timed("pending_result_wait_ms",[&]{collect();});
                auto result = illama_profile::timed("peer_result_wait_ms",[&]{return socket_.receive();}); require(result.kind == Kind::Result, "expected Result");
                size_t p = 0;
                row_predictions.clear();
                for(int i=0;i<(want_logits==2?n:want_logits?1:0);++i){const auto t=get(result.data,p);require(t<(uint64_t)s_.dense->geom().vocab,"bad result token");row_predictions.push_back((int)t);predicted=(int)t;}
                end(result.data,p);
            }
        } else if (reference_) {
            for (auto l : s_.imports)
                require(reference_->dense->import_layer_cache_from(*s_.dense,l,0,n), "reference cache copy failed");
            if (std::find(s_.imports.begin(),s_.imports.end(),s_.dense->geom().cand_layer) != s_.imports.end())
                require(reference_->dense->import_cand_from(*s_.dense,0,n), "reference candidate copy failed");
            if (!prefix) {
                std::vector<float> state((size_t)n * s_.dense->handoff_bytes_per_column()/4);
                require(s_.dense->export_handoff(0,n,state.data()), "reference export failed");
                require(reference_->dense->import_handoff(0,n,state.data()), "reference import failed");
                reference_->layers(tids,position,false,true);
            }
            if(want_logits){row_predictions=reference_->predictions(n,want_logits==2);predicted=row_predictions.back();}
            reference_->history.insert(reference_->history.end(),tids.begin(),tids.end());
            if(reference_->trial)reference_->record_trial_hidden();else if(!prefix)reference_->accept_hidden();
        } else if (want_logits) {row_predictions=s_.predictions(n,want_logits==2);predicted=row_predictions.back();}
        s_.history.insert(s_.history.end(),tids.begin(),tids.end());s_.next_token=predicted;
        if(!reference_ && !sender_){if(s_.trial)s_.record_trial_hidden();else if(!prefix)s_.accept_hidden();}
        position += n;
    }
    void prompt(const std::vector<int> & tids, bool fresh) {
        require(!tids.empty() && tids.size() <= (size_t)(limit - (fresh ? 0 : position)), "prompt exceeds context");
        for (int t : tids) require(t >= 0 && t < s_.dense->geom().vocab, "token outside vocabulary");
        if (fresh) reset();
        const auto began=std::chrono::steady_clock::now();
        const auto recovery_before=socket_.recoveries();
        const int sample_key=AutoBatch::key((int)tids.size(),position,fresh);
        int effective=s_.options.batch;
        prefill_memory_cap=s_.options.batch;
        if(s_.options.batch_auto) {
            prefill_memory_cap=s_.batch_budget(position+(int)tids.size());
            if(sender_) {
                collect();Bytes budget;put(budget,position+tids.size());sender_->send(Kind::Memory,std::move(budget));sender_->flush();
                auto f=socket_.receive();require(f.kind==Kind::Result,"expected memory budget");size_t at=0;
                auto cap=get(f.data,at);end(f.data,at);require(cap>=1 && cap<=(uint64_t)s_.options.batch,"invalid memory batch cap");
                prefill_memory_cap=std::min(prefill_memory_cap,(int)cap);
            } else if(reference_)prefill_memory_cap=std::min(prefill_memory_cap,reference_->batch_budget(position+(int)tids.size()));
            effective=auto_batch.choose(sample_key,s_.options.batch,s_.options.span,(int)tids.size(),prefill_memory_cap);
        }
        prefill_batch=effective;
        // The coordinator selects one boundary for this request, and sends every
        // actual count in Step. Both stages therefore compute the same chunks.
        const int raw_cut=fresh && s_.options.enc_skip?std::max(0,(int)tids.size()-s_.replay):0;
        const int cut=raw_cut/effective*effective;
        static const bool overlap=std::getenv("STRATA_CLUSTER_NO_OVERLAP")==nullptr;
        for(int p=0;p<(int)tids.size();) {
            const bool prefix=p<cut;
            const int endpos=prefix?cut:(int)tids.size();
            const int n=std::min(effective,endpos-p);
            std::vector<int> chunk(tids.begin()+p,tids.begin()+p+n);
            step(chunk,prefix,(!prefix && !s_.options.dump_all.empty())?2:(p+n==(int)tids.size()?1:0),overlap);p+=n;
        }
        if(s_.options.batch_auto) {
            const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-began).count();
            if(socket_.recoveries()==recovery_before)auto_batch.observe(sample_key,effective,(int)tids.size(),ms);
            std::fprintf(stderr,"cluster: auto batch=%d maximum=%d memory_cap=%d tokens=%zu ms=%.3f\n",effective,s_.options.batch,prefill_memory_cap,tids.size(),ms);
        }
    }

    void transaction(Kind k,int n=0) {
        Bytes b;if(k==Kind::Snapshot)put(b,n);control(k,b);
        auto apply=[&](Stage & stage){if(k==Kind::Snapshot)stage.start_trial(n);else if(k==Kind::Rollback)stage.rollback();else stage.commit();};
        apply(s_);if(reference_)apply(*reference_);
    }
    std::vector<int> drafts(int maximum) {
        std::vector<int> out;
        if(s_.options.speculation=="dspark") {
            std::vector<int> ids;std::vector<float> conf;
            if(sender_){sender_->send(Kind::Draft,{});sender_->flush();auto f=socket_.receive();require(f.kind==Kind::Result,"expected draft result");size_t at=0;auto count=get(f.data,at);require(count<=5,"too many drafts");for(size_t i=0;i<count;++i){auto id=get(f.data,at),bits=get(f.data,at);require(id<(uint64_t)s_.dense->geom().vocab && bits<=UINT32_MAX,"invalid draft");ids.push_back((int)id);conf.push_back(std::bit_cast<float>((uint32_t)bits));}end(f.data,at);}
            else {auto & head=reference_?*reference_:s_;ids=head.draft_ids;conf=head.draft_conf;}
            for(int i=0;i<std::min(maximum,(int)ids.size());++i){const float p=1.0f/(1.0f+std::exp(-conf[i]));if(!std::isfinite(p)||p<s_.options.draft_confidence)break;out.push_back(ids[i]);}
            return out;
        }
        // Copy speculation needs no extra model. Match recent accepted context
        // plus the known next token, then propose its prior continuation.
        auto query=s_.history;query.push_back(predicted);
        for(int width=std::min(8,(int)query.size());width>=2 && out.empty();--width)
            for(int i=(int)s_.history.size()-width-1;i>=0;--i) {
                if(std::equal(query.end()-width,query.end(),s_.history.begin()+i)) {
                    for(int j=i+width;j<(int)s_.history.size() && (int)out.size()<maximum;++j)out.push_back(s_.history[j]);break;
                }
            }
        return out;
    }
    void pipeline_trial(const std::vector<int> & trial) {
        // Keep the trunk's one-token graph and quantization exactly as ordinary
        // decode. Queue speculative front steps without waiting for each back
        // result, overlapping both stages and amortizing control round trips.
        std::vector<int> answers;
        if(!sender_) {for(int t:trial){step({t},false,1);answers.push_back(predicted);}row_predictions=std::move(answers);return;}
        illama_profile::Record prof("spec_pipeline",s_.options.role.c_str(),position,(int)trial.size());
        for(int t:trial) {
            Bytes b;put(b,position);put(b,1);put(b,0);put(b,1);put(b,t);sender_->send(Kind::Step,std::move(b));
            transfers_->protect_source();
            auto cache=[&](int l,bool kv_only){if(std::find(s_.imports.begin(),s_.imports.end(),l)==s_.imports.end())return;
                for(auto & r:s_.dense->wire_regions(l,position,1,kv_only)){sent_bytes+=r.bytes+56;transfers_->enqueue(r,*sender_);}};
            s_.layers({t},position,false,false,cache);
            std::vector<float> state(s_.dense->handoff_bytes_per_column()/4);
            require(s_.dense->export_handoff(0,1,state.data()),"trial handoff export failed");
            Bytes handoff(state.size()*4);std::memcpy(handoff.data(),state.data(),handoff.size());sent_bytes+=handoff.size()+24;
            sender_->send(Kind::Handoff,std::move(handoff));sender_->send(Kind::StepEnd,{});
            s_.history.push_back(t);++position;
        }
        illama_profile::timed("sender_flush_ms",[&]{sender_->flush();});
        for(size_t i=0;i<trial.size();++i){auto f=illama_profile::timed("peer_result_wait_ms",[&]{return socket_.receive();});require(f.kind==Kind::Result,"expected trial result");size_t at=0;auto t=get(f.data,at);end(f.data,at);require(t<(uint64_t)s_.dense->geom().vocab,"invalid trial token");answers.push_back((int)t);}
        row_predictions=std::move(answers);predicted=row_predictions.back();s_.next_token=predicted;
    }
    int verify(const std::vector<int> & proposals,double proposal_ms=0) {
        const auto began=std::chrono::steady_clock::now();
        require(predicted>=0 && !proposals.empty() && proposals.size()<(size_t)s_.options.batch && proposals.size()+1<=(size_t)(limit-position),"invalid draft block or context capacity");
        const int old_position=position, first=predicted;
        std::vector<int> trial{first};trial.insert(trial.end(),proposals.begin(),proposals.end());
        transaction(Kind::Snapshot,(int)trial.size());pipeline_trial(trial);
        int accepted=0;while(accepted<(int)proposals.size() && proposals[accepted]==row_predictions[accepted] && trial[accepted]!=s_.dense->geom().eos)++accepted;
        int keep=accepted+1;for(int i=0;i<keep;++i)if(trial[i]==s_.dense->geom().eos){keep=i+1;accepted=i;break;}
        const int bonus=row_predictions[keep-1];
        if(keep==(int)trial.size())transaction(Kind::Commit);
        else {
            transaction(Kind::Rollback);position=old_position;predicted=first;
            for(int i=0;i<keep;++i)step({trial[i]},false,1);
        }
        if(keep==(int)trial.size())predicted=bonus;
        ++spec_rounds;spec_proposed+=proposals.size();spec_accepted+=accepted;
        accepted_ewma=0.75*accepted_ewma+0.25*(double)accepted/proposals.size();
        if(accepted==(int)proposals.size())draft_width=std::min(s_.options.draft_max,draft_width+1);
        else if(accepted_ewma<0.5)draft_width=std::max(1,draft_width-1);
        if(accepted==0)draft_cooldown=8;
        const double verify_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-began).count();
        std::cout<<"{\"event\":\"speculation\",\"method\":\""<<s_.options.speculation<<"\",\"proposed\":"<<proposals.size()<<",\"accepted\":"<<accepted
                 <<",\"kept\":"<<keep<<",\"proposal_ms\":"<<proposal_ms<<",\"verify_ms\":"<<verify_ms<<",\"ms\":"<<proposal_ms+verify_ms<<"}"<<std::endl;
        for(int i=0;i<keep;++i)std::cout<<"{\"event\":\"token\",\"id\":"<<trial[i]<<"}"<<std::endl;
        return keep;
    }
    void generate(int n) {
        require(predicted>=0,"prefill a prompt before generate");require(n>=1 && n<=limit-position,"generation exceeds context");
        for(int generated=0;generated<n;) {
            const int token=predicted;
            if(draft_cooldown>0)--draft_cooldown;
            if(draft_cooldown==0 && s_.options.speculation!="off" && token!=s_.dense->geom().eos && n-generated>1) {
                const auto draft_began=std::chrono::steady_clock::now();
                auto proposed=drafts(std::min({draft_width,n-generated-1,limit-position-1}));
                if(!proposed.empty()) {generated+=verify(proposed,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-draft_began).count());if(s_.history.back()==s_.dense->geom().eos)break;continue;}
            }
            std::cout<<"{\"event\":\"token\",\"id\":"<<token<<"}"<<std::endl;
            step({token},false,1);++generated;if(token==s_.dense->geom().eos)break;
        }
    }
    void prefix(const std::string & name,bool save) {
        prefix_request([&] {require(s_.options.model_id.size()==64,"selected prefixes require --model-id SHA256; the Python client computes it");
        require(position>0 || !save,"cannot save empty prefix");});
        const std::string role=sender_||reference_?"front":"solo";
        if(save) {
            std::random_device random;std::ostringstream id;id<<std::hex<<std::setfill('0');for(int i=0;i<4;++i)id<<std::setw(8)<<random();
            ClusterPrefixMeta meta{id.str(),s_.history,limit,predicted};
            Bytes b;put_string(b,name);put_string(b,meta.stamp);control(Kind::SavePrefix,b);
            prefix_request([&] {if(reference_)ClusterPrefix::save(*reference_->dense,reference_->signature(),"back",s_.options.prefix_dir,name,meta);});
            prefix_request([&] {ClusterPrefix::save(*s_.dense,s_.signature(),role,s_.options.prefix_dir,name,meta);});
        } else {
            auto file=prefix_request([&] {return ClusterPrefix::validate(*s_.dense,s_.signature(),role,s_.options.prefix_dir,name,s_.options.capacity);});
            std::unique_ptr<ClusterPrefix::Loaded> back;
            prefix_request([&] {if(reference_){back=ClusterPrefix::validate(*reference_->dense,reference_->signature(),"back",s_.options.prefix_dir,name,s_.options.capacity);require(back->meta.stamp==file->meta.stamp,"prefix save pair mismatch");}});
            Bytes b;put_string(b,name);put_string(b,file->meta.stamp);control(Kind::LoadPrefix,b);
            s_.restore_prefix(*file);if(reference_)reference_->restore_prefix(*back);
            position=(int)s_.history.size();limit=file->meta.limit;predicted=file->meta.predicted;
        }
    }
    void quit() { if (sender_) { sender_->send(Kind::Quit,{}); sender_->flush(); } }
};
bool commands(Stage & stage) {
    bool failed=false;
    Coordinator c(stage);
    std::cout << "{\"event\":\"ready\",\"context\":" << c.limit << ",\"capacity\":" << stage.options.capacity << "}" << std::endl;
    std::string line;
    while (std::getline(std::cin,line)) {
        require(line.size() <= 16*1024*1024,"command too large");
        std::istringstream in(line); std::string op; in >> op;
        if (op.empty()) continue;
        if (op == "quit") { c.quit(); return !failed; }
        const auto start = std::chrono::steady_clock::now();
        const double busy0 = stage.busy_ms;
        const auto rounds0=c.spec_rounds, proposed0=c.spec_proposed, accepted0=c.spec_accepted;
        if (op == "prompt" || op == "append") {
            int n = 0; require((bool)(in>>n) && n >= 1 && n <= c.limit,"invalid prompt length");
            std::vector<int> tokens((size_t)n); for (int & t : tokens) require((bool)(in>>t),"missing token");
            std::string extra; require(!(in>>extra),"extra prompt data"); c.prompt(tokens,op=="prompt");
        } else if (op == "generate" || op == "context") {
            int n = 0; std::string extra; require((bool)(in>>n) && !(in>>extra),"invalid command argument");
            if (op == "generate") c.generate(n); else c.context(n);
        } else if(op=="save-prefix" || op=="load-prefix") {
            try {
                std::string name,extra;prefix_request([&] {require((bool)(in>>name) && !(in>>extra),"prefix command needs one name");});c.prefix(name,op=="save-prefix");
            } catch(const RequestError & e) {
                failed=true;std::fprintf(stderr,"cluster: request rejected: %s\n",e.what());
                std::cout<<"{\"event\":\"error\",\"recoverable\":true,\"error\":"<<json_string(e.what())<<",\"command\":"<<json_string(op)<<"}"<<std::endl;
                continue;
            }
        } else if(op=="verify") {
            int n=0;require((bool)(in>>n) && n>=1 && n<stage.options.batch,"invalid verify size");std::vector<int> ids(n);
            for(int & t:ids)require((bool)(in>>t) && t>=0 && t<stage.dense->geom().vocab,"invalid proposal");std::string extra;require(!(in>>extra),"extra verify data");c.verify(ids);
        } else if (op == "reset") c.reset();
        else throw std::runtime_error("unknown command");
        const double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        std::cout << "{\"event\":\"done\",\"position\":" << c.position << ",\"context\":" << c.limit
                  << ",\"ms\":" << ms << ",\"stage_ms\":" << (stage.busy_ms - busy0) << ",\"wire_bytes\":" << c.sent_bytes << ",\"spec_rounds\":" << c.spec_rounds << ",\"draft_proposed\":" << c.spec_proposed << ",\"draft_accepted\":" << c.spec_accepted
                  << ",\"command\":\"" << op << "\",\"prefill_batch\":" << c.prefill_batch << ",\"batch_auto\":" << (stage.options.batch_auto?"true":"false")
                  << ",\"batch_memory_cap\":" << c.prefill_memory_cap << ",\"draft_max\":" << stage.options.draft_max << ",\"draft_width\":" << c.draft_width
                  << ",\"command_spec_rounds\":" << c.spec_rounds-rounds0 << ",\"command_draft_proposed\":" << c.spec_proposed-proposed0 << ",\"command_draft_accepted\":" << c.spec_accepted-accepted0 << "}" << std::endl;
    }
    c.quit();return !failed;
}
} // namespace
#ifdef ILLAMA_WITH_LLAMA
int llama_server(int argc, char ** argv);   // llama.cpp's server (tools/server/server.cpp)
#endif
#ifdef ILLAMA_WITH_STRATA
int illama_strata_main(int argc, char ** argv);
#endif
int main(int argc,char ** argv) {
#ifdef ILLAMA_WITH_STRATA
    if (argc > 1 && (std::string(argv[1]) == "native" || std::string(argv[1]) == "strata"))
        return illama_strata_main(argc - 1, argv + 1);
#endif
#ifdef ILLAMA_WITH_LLAMA
    // `illama serve <llama-server options>`: every other architecture through llama.cpp's model code and server
    if (argc > 1 && std::string(argv[1]) == "serve") {
        // This build's ggml has no OpenMP (ds41 runs its own CPU threads), so ggml's CPU threadpool waits by spinning
        // at llama-server's default --poll 50: ~3 cores busy while idle and 14% slower decode (Qwen3.5 9B, RTX 5090).
        // Sleeping waits (--poll 0) match the OpenMP build's decode; an explicit --poll / --poll-batch is kept.
        std::vector<char *> args(argv + 1, argv + argc);
        args[0] = argv[0];
        static char poll[] = "--poll", poll_batch[] = "--poll-batch", zero[] = "0";
        auto given = [&](const char * flag) { return std::any_of(args.begin(), args.end(), [&](char * a) { return std::strcmp(a, flag) == 0; }); };
        if (!given(poll)) { args.push_back(poll); args.push_back(zero); }
        if (!given(poll_batch)) { args.push_back(poll_batch); args.push_back(zero); }
        args.push_back(nullptr);
        return llama_server((int) args.size() - 1, args.data());
    }
#endif
    // std::terminate() (an exception leaving a thread, a joinable std::thread destroyed) ended the process with no
    // message on Windows: say what was in flight, so the manager's last log lines show the cause
    std::set_terminate([] {
        if (auto e = std::current_exception()) {
            try { std::rethrow_exception(e); }
            catch (const std::exception & ex) { std::fprintf(stderr, "cluster: terminate: %s\n", ex.what()); }
            catch (...) { std::fprintf(stderr, "cluster: terminate: unknown exception\n"); }
        } else std::fprintf(stderr, "cluster: terminate without an active exception (a joinable thread destroyed?)\n");
        std::fflush(stderr);
        std::abort();
    });
    try { const auto a = parse(argc,argv);
        ds41_sys::setenv("STRATA_ENGRAM_CACHE_POLICY",a.engram_cache.c_str(),1);
        ds41_sys::setenv("STRATA_ENGRAM_CACHE_MIB",std::to_string(a.engram_cache_mib).c_str(),1);
        ds41_sys::setenv("STRATA_ENGRAM_IO",a.engram_io.c_str(),1);
        // CUDA graphs for the reused decode graphs only: one-shot span/head graphs re-captured every token
        ds41_sys::setenv("GGML_CUDA_GRAPH_UID_ONLY","1",0);
        if (a.role=="back") {
            // The front may start loading as soon as this port exists. Keep the
            // handshake behind Stage construction: no inference before both
            // stages have loaded and authenticated their model/configuration.
            auto listener = Socket::listen(a.bind,a.port);
            std::fprintf(stderr, "cluster: listening on %s:%d (back weights loading)\n", a.bind.c_str(),a.port);
            Stage s(a); worker(s,listener);
        } else { Stage s(a); return commands(s)?0:1; }
        return 0; }
    catch (const std::exception & e) { std::fprintf(stderr,"cluster: %s\n",e.what()); return 1; }
}
