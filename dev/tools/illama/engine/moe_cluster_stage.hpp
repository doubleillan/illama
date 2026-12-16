#pragma once
#include "illama_expert_policy.hpp"
// The DeepSeek V4.1 stage shared by the two-host cluster (moe_cluster.cpp: front/back/solo/reference roles) and the
// common layer-split runner (illama_stage_moe.cpp: role "stage", any contiguous layer range of an N-stage chain).

#include "moe_dense.hpp"
#include "illama_moe_tier.hpp"
#include "illama_net.hpp"
#include "moe_cluster_transfer.hpp"
#include "moe_cluster_prefix.hpp"
#include "moe_dspark.hpp"
#include "moe_sys.hpp"
#include "moe_auto_batch.hpp"
#include "illama_profile.hpp"
#include <random>
#include <iomanip>
#include "ggml-cpu.h"
#ifdef ILLAMA_ENABLE_CUDA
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

namespace illama::moe::cluster {
using namespace illama::net;
static_assert(sizeof(float) == 4 && std::endian::native == std::endian::little,
              "cluster wire tensors require IEEE float32 on little-endian hosts");
inline void require(bool ok, const std::string & why) { if (!ok) throw std::runtime_error(why); }
// Only operations known not to mutate live KV may become recoverable request errors.
template<class F> auto prefix_request(F && f) -> decltype(f()) {
    try { return f(); } catch(const std::runtime_error & e) { throw RequestError(e.what()); }
}
inline Bytes request_error(const std::exception & e,bool recoverable) {
    Bytes b;put(b,recoverable?1:0);put_string(b,e.what());return b;
}
inline std::string json_string(const std::string & s) {
    std::ostringstream out;out<<'"';
    for(unsigned char c:s) {if(c=='"'||c=='\\')out<<'\\'<<(char)c;
        else if(c<32)out<<"\\u"<<std::hex<<std::setw(4)<<std::setfill('0')<<(int)c;
        else out<<(char)c;}out<<'"';return out.str();
}

struct Options {
    std::string role = "solo", model, model_id, peer = "127.0.0.1", bind = "127.0.0.1", dump, ranked;
    std::vector<std::string> engram;
    std::string kv_type="int8";
    bool vision=false;
    bool lossless_patches=false, prefix_commit=false, chunk_prefetch=false;
    double chunk_prefetch_gib=1.5;
    int chunk_prefetch_min=128;
    bool arena_per_stage=false;
    int port = 19441, split = 21, capacity = 1048576, context = 32768, batch = 128, span = 16;
    int threads = 6, device = 0, timeout = 600;
    double arena = 48, slots = -1, margin = 4, ram_margin = 2;
    // share of the RAM-arena misses the GPU computes over PCIe (the rest: the CPU pool); < 0 = the tier's default
    double pcie_frac = -1, tier_batch_pcie = -1;
    int expert_vram_policy = -1, expert_ram_policy = -1;
    size_t local_share=1;
    bool batch_auto = false;
    bool cpu = false, enc_skip = true, async_copy = false, vram_dynamic = true, ram_dynamic = true, vram_phase = true;
    std::string prefix_dir, speculation="off", draft_sidecar, engram_cache="legacy", engram_io="pread", dump_all;
    std::string prefill_mode="async-chunk";   ///< async-chunk | sync-chunk | layer-rotate
    // DSpark routed experts: count each block's picks into draft_count, or load only the draft_keep_k most-used of a
    // counts file (ILLAMA_DSPARK_COUNT / ILLAMA_DSPARK_KEEP of moe_dspark); drafts are verified, so only acceptance moves
    std::string draft_count, draft_keep;
    int draft_keep_k=0;
    int draft_max=5, draft_noise_id=128799, engram_cache_mib=512;
    int layer_lo=-1, layer_hi=-1;   // role "stage": this stage's layers [layer_lo, layer_hi) of a chain (illama_stage_moe.cpp)
    float draft_confidence=0.5f;
};
inline Options parse(int argc, char ** argv) {
    Options a;
    if (const char * pm = std::getenv("ILLAMA_PREFILL_MODE"); pm && *pm) a.prefill_mode = pm;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto value = [&] { require(++i < argc, "missing value for " + k); return std::string(argv[i]); };
        if (k == "--help") {
            std::cout << "moe_cluster --role front|back|solo|reference --model FILE [--model-id SHA256]\n"
                         "  --peer IPv4 --bind IPv4 --port 19441 --cpu --device 0\n"
                         "  --split 21 --capacity 1048576 --context 32768 --batch 128 --batch-auto on|off --span 16\n"
                         "  --arena-gib 48 --ram-margin-gib 2 --slots-gib -1 --vram-margin-gib 4 --threads 6\n"
                         "  --pcie-frac 0..1 (one-token decode) --tier-batch-pcie 0..1 (prompt and verify passes)\n"
                         "  --vram-dynamic on|off --ram-dynamic on|off --vram-phase on|off\n"
                         "  --engram DIR (repeatable) --ranked FILE --no-enc-skip --dump-last FILE\n"
                         "  --engram-cache legacy|adaptive --engram-cache-mib 512 --engram-io pread|ring\n"
                         "  --async-copy --prefix-dir DIR (no automatic prefix writes)\n"
                         "  --speculation off|lookup|dspark|hybrid --draft-max 5 --draft-confidence 0.5\n"
                         "  --draft-sidecar FILE (DSpark head node) --draft-noise-id 128799\n"
                         "  --draft-count FILE (write DSpark expert counts) --draft-keep FILE --draft-keep-k K (load K experts per block)\n"
                         "Network roles require MOE_CLUSTER_KEY (>=32 characters). Trusted LAN/VPN only.\n"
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
        else if (k == "--vision") a.vision=true;
        else if (k == "--arena-per-stage") a.arena_per_stage=true;
        else if (k == "--kv-cache") { a.kv_type=value();require(a.kv_type=="int8"||a.kv_type=="fp16"||a.kv_type=="q4_0","unsupported KV type"); }
        else if (k == "--threads") a.threads = std::stoi(value());
        else if (k == "--device") a.device = std::stoi(value());
        else if (k == "--timeout") a.timeout = std::stoi(value());
        else if (k == "--arena-gib") a.arena = std::stod(value());
        else if (k == "--slots-gib") a.slots = std::stod(value());
        else if (k == "--vram-margin-gib") a.margin = std::stod(value());
        else if (k == "--ram-margin-gib") a.ram_margin = std::stod(value());
        else if (k == "--expert-vram-policy" || k == "--expert-ram-policy") {
            int & policy = k == "--expert-vram-policy" ? a.expert_vram_policy : a.expert_ram_policy;
            policy = expert_policy_value(value());
            require(policy >= 0, k + ": expected auto, frequency, lru or fixed");
        }
        else if (k == "--pcie-frac") a.pcie_frac = std::stod(value());
        else if (k == "--tier-batch-pcie") a.tier_batch_pcie = std::stod(value());
        else if (k == "--vram-dynamic") { const auto v = value(); require(v == "on" || v == "off", "--vram-dynamic: on or off"); a.vram_dynamic = v == "on"; }
        else if (k == "--vram-phase") { const auto v = value(); require(v == "on" || v == "off", "--vram-phase: on or off"); a.vram_phase = v == "on"; }
        else if (k == "--ram-dynamic") { const auto v = value(); require(v == "on" || v == "off", "--ram-dynamic: on or off"); a.ram_dynamic = v == "on"; }
        else if (k == "--engram") a.engram.push_back(value());
        else if (k == "--ranked") a.ranked = value();
        else if (k == "--dump-last") a.dump = value();
        else if (k == "--prefix-dir") a.prefix_dir=value();
        else if (k == "--speculation") a.speculation=value();
        else if (k == "--draft-sidecar") a.draft_sidecar=value();
        else if (k == "--draft-count") a.draft_count=value();
        else if (k == "--draft-keep") a.draft_keep=value();
        else if (k == "--draft-keep-k") a.draft_keep_k=std::stoi(value());
        else if (k == "--draft-noise-id") a.draft_noise_id=std::stoi(value());
        else if (k == "--draft-max") a.draft_max=std::stoi(value());
        else if (k == "--draft-confidence") a.draft_confidence=std::stof(value());
        else if (k == "--engram-cache") a.engram_cache=value();
        else if (k == "--engram-cache-mib") a.engram_cache_mib=std::stoi(value());
        else if (k == "--engram-io") a.engram_io=value();
        else if (k == "--dump-all") a.dump_all=value();
        else if (k == "--ds41-lossless-patches") {const auto v=value();require(v=="on"||v=="off","lossless patches: on/off");a.lossless_patches=v=="on";}
        else if (k == "--ds41-prefix-commit") {const auto v=value();require(v=="on"||v=="off","prefix commit: on/off");a.prefix_commit=v=="on";}
        else if (k == "--chunk-prefetch") {const auto v=value();require(v=="on"||v=="off","chunk prefetch: on/off");a.chunk_prefetch=v=="on";}
        else if (k == "--chunk-prefetch-gib") a.chunk_prefetch_gib=std::stod(value());
        else if (k == "--chunk-prefetch-min") a.chunk_prefetch_min=std::stoi(value());
        else if (k == "--prefill-mode") a.prefill_mode=value();
        else if (k == "--async-copy") a.async_copy=true;
        else if (k == "--cpu") a.cpu = true;
        else if (k == "--no-enc-skip") a.enc_skip = false;
        else throw std::runtime_error("unknown option: " + k);
    }
    require(a.role == "solo" || a.role == "front" || a.role == "back" || a.role == "reference" || a.role == "stage", "invalid role");
    require(!a.model.empty(), "--model is required");
    require(a.batch >= 1 && a.batch <= 512 && a.span >= 1 && a.span <= a.batch, "batch 1..512; span 1..batch");
    require(a.capacity >= 1024 && a.capacity <= 1048576 && a.capacity % 256 == 0, "capacity must be 1024..1048576, multiple of 256");
    require(a.context >= 1 && a.context <= a.capacity, "context exceeds capacity");
    require(std::isfinite(a.chunk_prefetch_gib) && a.chunk_prefetch_gib>0 && a.chunk_prefetch_min>=2,"invalid chunk prefetch budget/threshold");
    require((!a.lossless_patches && !a.prefix_commit) || a.role=="stage","new transport/commit options require common stage runner");
    require(a.prefill_mode == "async-chunk" || a.prefill_mode == "sync-chunk" || a.prefill_mode == "layer-rotate",
            "--prefill-mode: async-chunk, sync-chunk, or layer-rotate");
    require(a.threads >= 1 && a.threads <= 1024 && a.device >= 0, "invalid threads/device");
    require(a.port > 0 && a.port < 65536 && a.timeout >= 1 && a.timeout <= 3600, "invalid port/timeout");
    // Budgets are the operator's: RAM is still bounded by mem_floor_gib at arena build, VRAM by the measured free memory.
    require(std::isfinite(a.arena) && a.arena >= 0 && std::isfinite(a.slots) && a.slots >= -1 &&
            std::isfinite(a.margin) && a.margin > 0 && std::isfinite(a.ram_margin) && a.ram_margin > 0, "invalid memory budget");
    require((a.pcie_frac < 0 || a.pcie_frac <= 1) && (a.tier_batch_pcie < 0 || a.tier_batch_pcie <= 1) &&
            std::isfinite(a.pcie_frac) && std::isfinite(a.tier_batch_pcie), "PCIe shares must be 0..1");
    require(a.speculation=="off" || a.speculation=="lookup" || a.speculation=="dspark" || a.speculation=="hybrid", "speculation: off, lookup, dspark, hybrid");
    require(a.speculation!="hybrid" || a.role=="stage", "hybrid speculation requires the common stage runner");
    require(a.draft_max>=1 && a.draft_max<=5 && (a.speculation=="off" || a.draft_max<a.batch),"draft-max must be 1..5 and less than batch");
    require(std::isfinite(a.draft_confidence) && a.draft_confidence>=0 && a.draft_confidence<=1,"draft confidence must be 0..1");
    require(a.draft_keep_k>=0 && a.draft_keep.empty()==(a.draft_keep_k==0),"--draft-keep and --draft-keep-k go together");
    require(a.draft_count.empty() || a.draft_keep.empty(),"--draft-count counts every expert: not with --draft-keep");
    require((a.engram_cache=="legacy" || a.engram_cache=="adaptive") && a.engram_cache_mib>=0,"invalid Engram cache policy/budget");
    require(a.engram_io=="pread" || a.engram_io=="ring","Engram I/O: pread or ring");
    // role "stage": the chain runner checks the key and the model identity of chained stages itself
    if (a.role != "solo" && a.role != "stage") {
        const char * key = std::getenv("MOE_CLUSTER_KEY");
        require(key && std::strlen(key) >= 32 && std::strlen(key) <= 256, "set MOE_CLUSTER_KEY to a shared secret of 32..256 characters");
        require(a.model_id.size() == 64 && a.model_id.find_first_not_of("0123456789abcdefABCDEF") == std::string::npos,
                "--model-id must be the verified model SHA-256 (64 hex digits)");
    }
    return a;
}
inline std::string secret() { const char * s = std::getenv("MOE_CLUSTER_KEY"); return s ? s : ""; }
inline bool constant_equal(const std::string & a, const std::string & b) {
    size_t diff = a.size() ^ b.size();
    for (size_t i = 0; i < std::max(a.size(), b.size()); ++i) diff |= (i < a.size() ? (unsigned char) a[i] : 0) ^ (i < b.size() ? (unsigned char) b[i] : 0);
    return diff == 0;
}
struct Stage {
    Options options;
    std::unique_ptr<MoeFileBlobs> blobs;
    std::unique_ptr<MoeDense> dense;
    std::unique_ptr<IllamaMoeTier> tier;
    ggml_backend_t backend = nullptr;
    int lo = 0, hi = 0, cut_layer = 0, replay = 0;
    bool chunk_live = false, trial=false;
    std::unique_ptr<MoeDSpark> draft;
    bool draft_external_embeddings=false;
    std::vector<float> hidden, draft_conf, trial_hidden;
    std::vector<int> draft_ids, history;
    struct Undo { MoeDense::WireRegion region; Bytes bytes; };
    std::vector<Undo> undo;
    int trial_position=0, trial_next=-1, last_pos=0, last_n=0, next_token=-1;
    std::vector<int64_t> imports;
    // --vram-dynamic: the expert cache takes all VRAM but the margin and the graph buffers' next growth (fit_pass).
    std::vector<std::pair<int32_t,int32_t>> ranking;
    double busy_ms = 0;          // layers() + (back) output-head time, cumulative
    int64_t busy_tokens = 0;     // columns those layers() calls processed
    double cache_gib = 0, chunk_gib = 3.0, pass_free = -1;
    bool reopen = false, prompt_seen = false, rotate_active = false;
    void * vram_hold = nullptr;
    // --ram-dynamic (fit_ram): host_gib = the first prompt's pinned bounce / landing pads (learned), kept afterwards
    double host_gib = 2.25, ram_before = -1, ram_pin_ceiling_gib = -1.0;
    bool host_ready = false, ram_stuck = false, ram_prompt_seen = false;
    std::chrono::steady_clock::time_point last_ram_grow{};
    std::vector<char> ram_hold;
    Stage(const Options & a) : options(a) {
        std::string err;
        MoeGeometry g;
        auto model = illama::GgufModel::open(a.model);
        err = moe_read_geometry(model, g); require(err.empty(), err);
        hi = (int) g.n_layer;
        if (a.role == "stage") {
            // one link of an N-stage chain: shadow the layers below lo that its own layers read
            lo = a.layer_lo; hi = a.layer_hi;
            require(lo >= 0 && lo < hi && hi <= (int) g.n_layer, "stage layers outside the model");
            require((lo == 0 || g.split_boundary_ok(lo)) && (hi == (int) g.n_layer || g.split_boundary_ok(hi)), "invalid split boundary");
            if (lo > 0) imports = g.stage_import_layers(lo, hi);
        } else if (a.role != "solo") {
            require(g.split_boundary_ok(a.split), "invalid split boundary");
            imports = g.stage_import_layers(a.split, g.n_layer);
            if (a.role == "front" || a.role == "reference") hi = a.split; else lo = a.split;
        }
        if (moe_is_stage(model)) {
            int64_t stored_lo = 0, stored_hi = 0;
            require((err = moe_stage_range(model, g, stored_lo, stored_hi)).empty(), err);
            require((a.role == "front" || a.role == "back" || a.role == "stage") && lo >= stored_lo && hi <= stored_hi,
                    "compact stage file does not match role/split; a full model is needed for solo/reference");
            require(a.model_id == model.meta().get("illama.stage.source_sha256")->s,
                    "compact stage source identity differs from verified model-id");
        }
        blobs = std::make_unique<MoeFileBlobs>(a.model);
        require(blobs->open(err), err);
        require(a.capacity <= g.ctx_len, "capacity exceeds model context limit");
        for (auto x : g.kv_sources) cut_layer = std::max(cut_layer, (int) x);
        replay = (int) (g.n_swa * (g.n_layer - cut_layer));
        if (a.enc_skip && a.role == "stage") {
            // the prefix pass stops after the final KV source: the stage holding it must end there (any stages before
            // it run the prefix pass too; the ones after only take its KV)
            require((lo == 0 && hi == (int) g.n_layer) || cut_layer < lo || cut_layer >= hi || hi == cut_layer + 1,
                    "enc-skip requires a stage boundary directly after the final KV source (layer " + std::to_string(cut_layer + 1) +
                    "); use --no-enc-skip for other splits");
        } else if (a.enc_skip) require(a.role == "solo" || a.split == cut_layer + 1,
                               "enc-skip requires split directly after the final KV source; use --no-enc-skip for other splits");
        bool need_engram = false;
        for (auto l : g.engram_layers) need_engram |= l >= lo && l < hi;
        require(!need_engram || !a.engram.empty(), "this stage owns Engram layers: supply --engram; refusing silently altered model");
        if (a.cpu) { backend = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(backend, a.threads); }
        else {
#ifdef ILLAMA_ENABLE_CUDA
            require(cudaSetDevice(a.device) == cudaSuccess, "cudaSetDevice failed");
            backend = ggml_backend_cuda_init(a.device);
#else
            throw std::runtime_error("CPU build: pass --cpu or build with CUDA");
#endif
        }
        require(backend != nullptr, "backend initialization failed");
        MoeDenseConfig dc;
        dc.backend = backend; dc.ctx_max = a.capacity; dc.n_threads = a.threads;
        dc.max_pass = a.span; dc.prompt_batch = a.batch; dc.layer_lo = lo; dc.layer_hi = hi;
        dc.kv_type = a.kv_type=="fp16"?GGML_TYPE_F16:a.kv_type=="q4_0"?GGML_TYPE_Q4_0:GGML_TYPE_Q8_0; dc.cuda_device = a.device; dc.vision=a.vision;
        if (need_engram) dc.engram_dirs = a.engram;
        if (a.role == "back" || a.role == "stage") dc.shadow_layers = imports;
        dense = std::make_unique<MoeDense>(); require(dense->init(a.model, dc, err), err);
        if((a.speculation=="dspark" || a.speculation=="hybrid") && dense->owns_head()) {
            require(!a.draft_sidecar.empty(),"dspark requires --draft-sidecar on the head node");
            require(g.n_layer>=3 && lo<=g.n_layer-3,"head node must own the final three layers for DSpark");
            MoeDSparkConfig cfg;cfg.backend=backend;cfg.main_gguf=a.model;cfg.sidecar=a.draft_sidecar;
            cfg.external_embeddings=draft_external_embeddings=(a.role=="stage" && lo>0);
            require(a.draft_noise_id>=0 && a.draft_noise_id<g.vocab,"draft noise ID outside vocabulary");
            cfg.noise_id=a.draft_noise_id;cfg.max_append=16;cfg.shared_head=dense->weight("output.weight");cfg.cuda_device=a.cpu?-1:a.device;
            auto put_env=[](const char*name,const std::string&value){
#ifdef _WIN32
                _putenv_s(name,value.c_str());
#else
                setenv(name,value.c_str(),1);
#endif
            };
            if(!a.draft_count.empty()) put_env("ILLAMA_DSPARK_COUNT",a.draft_count);
            if(!a.draft_keep.empty()) put_env("ILLAMA_DSPARK_KEEP",a.draft_keep+":"+std::to_string(a.draft_keep_k));
            draft=std::make_unique<MoeDSpark>();require(draft->init(cfg,err),err);
        }
        MoeMoeConfig mc;
        mc.expert_vram_policy = a.expert_vram_policy;
        mc.expert_ram_policy = a.expert_ram_policy;
        mc.cpu_only = a.cpu; mc.cuda_device = a.device; mc.threads = a.threads;
        if (a.pcie_frac >= 0) mc.pcie_frac = a.pcie_frac;
        if (a.tier_batch_pcie >= 0) mc.tier_batch_pcie = a.tier_batch_pcie;
        mc.arena_gib = a.arena; mc.max_arena_gib = a.arena; mc.mem_floor_gib = a.ram_margin;
        mc.dynamic_arena = a.ram_dynamic;
        // An arena larger than the RAM free now minus the RAM margin starts smaller instead of refusing; the arena's
        // own check compares whole GiB, so the margin is rounded up here.
        if (!a.cpu && a.arena > 0) {
#ifdef _WIN32
            // Release read-only GGUF mmap pages left in Working Set after copying dense weights to VRAM
            // so mem_available_bytes() reflects the true RAM available for the pinned expert arena.
            SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
#endif
            const double avail = (double) moe_sys::mem_available_bytes() / 1073741824.0;
            const double async_ram = async_ram_headroom(a);
            // Leave the user's FINAL remaining RAM margin PLUS async pipelining / prompt host buffers.
            const double fits = std::max(0.0, std::floor((avail - a.ram_margin - (a.ram_dynamic ? host_gib : 0.0) - async_ram) * 4.0) / 4.0);
            if (avail > 0 && a.arena > fits) {
                mc.arena_gib = fits;
                if (!a.ram_dynamic) mc.max_arena_gib = fits;
                std::fprintf(stderr, "cluster: RAM arena %.1f GiB -> %.2f GiB (%.2f GiB available, final RAM margin %.2f GiB, async/host headroom %.2f GiB, reserve %.1f GiB)\n",
                             a.arena, fits, avail, a.ram_margin, (a.ram_dynamic ? host_gib : 0.0) + async_ram, mc.max_arena_gib);
            }
        }
        mc.slots = 0; mc.slot_gib = std::max(0.0, a.slots); mc.no_cache = a.slots == 0;
        mc.arena_skip_resident = true; mc.vram_lru = true; mc.arena_adapt = true;
        mc.ranked_residency = !a.ranked.empty();
        mc.resident_load = true;
        mc.reclaim_host = [this](uint64_t bytes) { return recover_host_workspace(bytes); };
        mc.reclaim_device = [this](uint64_t bytes) { return recover_device_workspace(bytes); };
        mc.chunk_prefetch = a.chunk_prefetch; // opt-in; never displace the user's RAM floor
        mc.chunk_prefetch_gib = a.chunk_prefetch_gib;
        mc.chunk_prefetch_min = a.chunk_prefetch_min;
        mc.chunk_mmq = true;
        if (!a.cpu) {
#ifdef ILLAMA_ENABLE_CUDA
            // ILLAMA_VRAM_HOLD_GIB (tests only): occupy this much VRAM first, so a small fixture meets a full card
            if (const char * hold = std::getenv("ILLAMA_VRAM_HOLD_GIB")) {
                const size_t bytes = (size_t) (std::atof(hold) * 1073741824.0);
                require(bytes == 0 || (cudaMalloc(&vram_hold, bytes) == cudaSuccess && cudaMemset(vram_hold, 1, bytes) == cudaSuccess),
                        "ILLAMA_VRAM_HOLD_GIB allocation failed");
            }
#endif
            size_t free = 0, total = 0; ggml_backend_dev_memory(ggml_backend_get_device(backend), &free, &total);
            // dynamic: also leave the graph buffers a full prompt batch and decode step will allocate, plus the
            // prompt's expert-side chunk/MMQ buffers (chunk_gib), so first inference does not immediately shed VRAM.
            const int init_ctx = std::max(a.span, a.batch);
            const double first = a.vram_dynamic ? (double) pass_growth(init_ctx, std::min(a.span, a.batch), true) / 1073741824.0 +
                                                  (double) pass_growth(1, 1, false) / 1073741824.0 + chunk_gib : 0.0;
            const double available = ((double) free / 1073741824.0 - a.margin - first)/std::max<size_t>(1,a.local_share);
            if (a.vram_dynamic) {   // a tight card starts without the cache instead of refusing
                mc.slot_gib = std::max(0.0, a.slots < 0 ? available : std::min(mc.slot_gib, available));
                if (mc.slot_gib <= 0 || mc.slot_gib < cache_floor()) { mc.slot_gib = 0; mc.no_cache = true; }
            } else {
                require(available > 0, "dense/KV allocation leaves no requested workspace margin");
                if (a.slots < 0) mc.slot_gib = available;
                require(mc.slot_gib <= available, "expert VRAM budget exceeds free VRAM minus workspace margin");
            }
            cache_gib = mc.slot_gib;
            if(a.vram_dynamic && !mc.no_cache) {
                const double capacity=std::max(0.0,((double)free/1073741824.0-a.margin-0.25)/std::max<size_t>(1,a.local_share));
                mc.cache_capacity_gib=std::max(mc.slot_gib,a.slots>0?std::min(a.slots,capacity):capacity);
            }
        }
        const auto & mg = blobs->geom();
        mc.exclude.assign((size_t) (mg.n_layers * mg.n_experts), 0);
        for (int64_t l = 0; l < mg.n_layers; ++l) if (l < lo || l >= hi)
            for (int64_t e = 0; e < mg.n_experts; ++e) mc.exclude[(size_t) (l * mg.n_experts + e)] = 1;
        if(a.local_share>1)options.slots=mc.slot_gib; // do not grow into another local row's budget
        tier = std::make_unique<IllamaMoeTier>(); require(tier->init(mg, blobs.get(), mc, err), err);
        if (!a.ranked.empty()) { ranking = moe_read_ranked(a.ranked, err); require(err.empty(), err); }
        // Without a calibration file, round-robin layers avoids filling only the first layers.
        // Exclude other stages explicitly even if a supplied calibration file contains them.
        if (ranking.empty()) for (int e = 0; e < mg.n_experts; ++e) for (int l = lo; l < hi; ++l) ranking.emplace_back(l, e);
        ranking.erase(std::remove_if(ranking.begin(), ranking.end(), [&](auto le) { return le.first < lo || le.first >= hi; }), ranking.end());
        require(!ranking.empty(), "ranked file contains no experts for this stage");
        require(tier->seed_from_ranked(ranking, err), err);
        if(!a.cpu)cache_gib=tier->cache_gib();
        if (!a.cpu) dense->set_oom_hook([this] { return give_vram(); });
        // Enforce the user's FINAL remaining VRAM margin after dense + KV + expert cache + CUDA context are all allocated.
        if (!a.cpu && a.vram_dynamic && cache_gib > 0) {
            const double vfree = free_gib();
            if (const double vdef = a.margin - vfree; vdef > 0.05) {
                resize_cache(std::max(0.0, cache_gib - vdef - 0.25), "post-load margin");
            }
        }
#ifdef _WIN32
        if (!a.cpu && a.ram_dynamic) {
            // Trim stale read-only GGUF mmap pages after dense + VRAM expert seed before checking final RAM margin.
            SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
        }
#endif
        if (!a.cpu && a.ram_dynamic) {
            const double avail_now = ram_available_gib();
            const double async_ram = async_ram_headroom(a);
            const double ram_def = a.ram_margin - avail_now;
            if (ram_def > 0.05 && tier->arena_gib() > 0) {
                shrink_ram(ram_def, "post-load margin");
            } else if (tier->file_tier() > 0) {
                const double spare = avail_now - a.ram_margin - host_gib - async_ram;
                if (spare >= 1.5) grow_ram(spare, "post-load");
            }
        }
        std::fprintf(stderr, "cluster: %s layers [%d,%d), Q8 KV capacity %d, RAM budget %.1f GiB, GPU expert budget %.2f GiB, dynamic VRAM %s\n%s\n",
                     a.role.c_str(), lo, hi, a.capacity, a.arena, mc.slot_gib, a.vram_dynamic ? "on" : "off", dense->vram_ledger().c_str());
        report_placement(true);
    }

    std::chrono::steady_clock::time_point placement_at{};
    void report_placement(bool force=false) noexcept {
        const auto now=std::chrono::steady_clock::now();
        if(!force && now-placement_at<std::chrono::seconds(10))return;
        placement_at=now;
        try {
            auto rows=dense->placement_rows();const auto & geom=tier->geom();
            const auto frequencies=tier->recent_frequency_all_nonblocking(false);
            int64_t filled_gpu_experts = 0;
            for(int64_t l=lo;l<hi;++l) {
                if(!geom.routed(l))continue;
                illama::placement::Row row;row.part="experts";row.layer=(int)l;
                row.device=options.cpu?"RAM":"GPU "+std::to_string(options.device);
                row.gpu=0;row.ram=0;row.file=0;
                for(int64_t e=0;e<geom.n_experts;++e) {
                    const int64_t bytes=tier->expert_bytes(l,e);
                    bool gpu=tier->resident(l,e)||tier->in_remote(l,e);
                    bool ram=tier->in_arena(l,e)&&!tier->in_remote(l,e);
                    if(gpu){row.gpu+=bytes;row.gpu_experts.push_back((int)e);}
                    if(ram){row.ram+=bytes;row.ram_experts.push_back((int)e);}
                    if(!gpu&&!ram){row.file+=bytes;row.file_experts.push_back((int)e);}
                }
                filled_gpu_experts += row.gpu;
                const auto offset=(size_t)l*geom.n_experts;
                if(offset+geom.n_experts<=frequencies.size())
                    row.recent_freq.assign(frequencies.begin()+offset,frequencies.begin()+offset+geom.n_experts);
                rows.push_back(row);
            }
            if (!options.cpu) {
                const int64_t mapped_gpu = (int64_t) tier->cache_mapped_bytes();
                if (mapped_gpu > filled_gpu_experts) {
                    illama::placement::Row row; row.kind = "layers"; row.part = "expert_cache_free"; row.layer = -1;
                    row.device = "GPU " + std::to_string(options.device);
                    row.gpu = mapped_gpu - filled_gpu_experts; row.ram = 0; row.file = 0;
                    rows.push_back(row);
                }
                const int64_t tier_ws = (int64_t) tier->gpu_workspace_bytes();
                if (tier_ws > 0) {
                    illama::placement::Row row; row.kind = "state"; row.part = "MoE staging/workspace"; row.layer = -1;
                    row.device = "GPU " + std::to_string(options.device);
                    row.gpu = tier_ws; row.ram = 0; row.file = 0;
                    rows.push_back(row);
                }
            }
            if(draft){
                illama::placement::Row row;row.kind="mtp";row.part="DSpark weights";
                row.gpu=(int64_t)draft->weight_bytes();row.ram=0;row.file=0;rows.push_back(row);
                const int64_t dstate = (int64_t) draft->state_bytes();
                if (dstate > 0) {
                    illama::placement::Row srow; srow.kind = "state"; srow.part = "DSpark state/graph"; srow.layer = -1;
                    srow.device = options.cpu ? "RAM" : "GPU " + std::to_string(options.device);
                    srow.gpu = dstate; srow.ram = 0; srow.file = 0; rows.push_back(srow);
                }
            }
            illama::placement::emit(rows,"deepseek-stage");
        }catch(...){}
    }

    // Bytes a graph allocator still has to grow by for a span of n columns ending at pos_end (0: it already fits).
    size_t pass_growth(int pos_end, int n, bool pass) {
        const size_t want = dense->span_graph_bytes(pos_end, n), have = dense->graph_buffer_bytes(pass);
        return want > have ? want - have : 0;
    }
    // Re-open the cache; explicit ranks reconcile only changed RAM experts after the GPU seed.
    // An automatic cache under 0.25 GiB is not worth a seed; an explicit --slots-gib is honoured down to its value.
    double cache_floor() const { return options.slots > 0 ? std::min(0.25, options.slots) : 0.25; }
    void resize_cache(double gib, const char * why) {
        const auto t0 = std::chrono::steady_clock::now();
        if (options.slots > 0) gib = std::min(gib, options.slots);
        const bool room = gib > 0 && gib >= cache_floor();
        if(tier->cache_resizable()) {
            std::string err;
            require(tier->resize_cache(room?gib:0,err),err);
            cache_gib=tier->cache_gib();
            std::fprintf(stderr,"cluster: partial VRAM (%s): expert cache %.2f GiB, %lld experts, %.3f s\n",why,cache_gib,
                         (long long)tier->resident(),std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count());
            report_placement(true);
            return;
        }
        tier->release_cache();
        tier->set_cache_enabled(room);
        tier->set_slot_gib(room ? gib : 0.0);
        std::string err;
        bool seeded=tier->seed_from_ranked(ranking,err);
        for(int retry=0;!seeded && retry<2 && options.ram_dynamic && err.find("physical RAM reserve")!=std::string::npos;++retry) {
#ifdef ILLAMA_ENABLE_CUDA
            require(cudaDeviceSynchronize()==cudaSuccess,"RAM reserve retry: pending CUDA work failed");
#endif
            tier->release_cache(); // seed readers have joined; no arena pointer survives this boundary
            if(!recover_host_workspace((uint64_t)(retry+1)<<30))break;
            tier->set_cache_enabled(room);tier->set_slot_gib(room?gib:0.0);
            std::fprintf(stderr,"cluster: retry expert seed after RAM reserve recovery (%d/2)\n",retry+1);
            err.clear();seeded=tier->seed_from_ranked(ranking,err);
        }
        require(seeded,err);
        cache_gib = tier->cache_gib();
        std::fprintf(stderr, "cluster: dynamic VRAM (%s): expert cache %.2f GiB, %lld experts, %.1f s\n", why, cache_gib,
                     (long long) tier->resident(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        report_placement(true);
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
#ifdef ILLAMA_ENABLE_CUDA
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
#ifdef ILLAMA_ENABLE_CUDA
        require(cudaSetDevice(options.device) == cudaSuccess, "cudaSetDevice failed");
#endif
        size_t free = 0, total = 0; ggml_backend_dev_memory(ggml_backend_get_device(backend), &free, &total);
        return (double) free / 1073741824.0;
    }
    int batch_budget(int pos) {
        int cap=options.batch;
        const double ram=(double)moe_sys::mem_available_bytes()/1073741824.0;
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
        static const bool vram_log = std::getenv("ILLAMA_VRAM_LOG") != nullptr;
        if (vram_log) std::fprintf(stderr, "vram: pass n=%d pos=%d free %.3f GiB, needs %.3f GiB, cache %.2f GiB\n", n, pos, free, need, cache_gib);
        if (prompt) prompt_seen = true;
        if (reopen) { reopen = false; resize_cache(free - options.margin - need, "re-open"); free = free_gib(); }
        else if (const double deficit = options.margin + need - free; deficit > 0 && cache_gib > 0) {
            resize_cache(cache_gib - deficit - 0.25, first_span ? "prompt buffers" : "graph buffer grows");   // 0.25: not again in a few tokens
            free = free_gib();
        } else if (options.vram_phase && n == 1 && prompt_seen) {
            // --vram-phase: the prompt's buffers are gone (release_chunk): decode gets their VRAM back, once per prompt
            prompt_seen = false;
            const double grow = free - options.margin - need - 0.5;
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
    // --ram-dynamic: the same for host RAM.  The arena keeps all RAM up to --arena-gib minus the RAM margin; before a
    // prompt pass that needs host buffers, or after any pass that finds less than the margin available, the arena's
    // tail returns to the OS.  When entering decode or after passes with spare RAM above margin, grow_ram expands the
    // resizable VA in place and pulls highest-ranked SSD experts into RAM without moving existing slots.
    static double ram_available_gib() { return (double) moe_sys::mem_available_bytes() / 1073741824.0; }
    static double async_ram_headroom(const Options& o) {
        double extra = 0.0;
        if (o.chunk_prefetch) extra += std::max(0.0, o.chunk_prefetch_gib);
        if (o.prefill_mode != "async-chunk") return extra;
        const char* no_ov = std::getenv("ILLAMA_CLUSTER_NO_OVERLAP");
        const bool overlap_on = !(no_ov && no_ov[0] == '1');
        const char* sa = std::getenv("ILLAMA_PREFILL_STREAM_AHEAD");
        const bool stream_ahead = !(sa && sa[0] == '0');
        const char* akv = std::getenv("ILLAMA_CLUSTER_ASYNC_KV");
        const bool async_kv = o.async_copy || (akv && akv[0] == '1');
        if (overlap_on || stream_ahead || async_kv) extra += 1.0;
        return extra;
    }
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
        if (freed > 0) report_placement(true);
    }
    void grow_ram(double spare_gib, const char * why) {
        if (!options.ram_dynamic || options.cpu || ram_stuck || !tier || tier->file_tier() <= 0) return;
        const double have = tier->arena_gib();
        double ceiling = std::min(options.arena, tier->arena_capacity_gib());
        if (ram_pin_ceiling_gib >= 0.0) ceiling = std::min(ceiling, ram_pin_ceiling_gib);
        if (spare_gib < 1.5 || have + 0.5 >= ceiling) return;
        const auto t0 = std::chrono::steady_clock::now();
        if (chunk_live) { tier->release_chunk(); chunk_live = false; }
        const double target = std::min(ceiling, have + spare_gib - 0.5);  // keep 0.5 GiB cushion above ram_margin
        std::string err;
        const int64_t added = tier->grow_arena((uint64_t) (target * 1073741824.0), err);
        last_ram_grow = std::chrono::steady_clock::now();
        if (added < 0) {
            ram_pin_ceiling_gib = tier->arena_gib();
            std::fprintf(stderr, "cluster: dynamic RAM (%s): grow capped at %.2f GiB (%s)\n", why, ram_pin_ceiling_gib, err.c_str());
            return;
        }
        if (added > 0) {
            std::fprintf(stderr, "cluster: dynamic RAM (%s): arena %.2f -> %.2f GiB (+%.2f GiB), %.2f GiB available, %.2f s\n",
                         why, have, tier->arena_gib(), (double) added / 1073741824.0, ram_available_gib(),
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            report_placement(true);
        }
    }
    void fit_ram(int n) {
        // ILLAMA_RAM_HOLD_GIB (tests only): before the first pass, occupy this much host RAM - another program
        // taking RAM after the arena was built
        if (const char * hold = std::getenv("ILLAMA_RAM_HOLD_GIB"); hold && ram_hold.empty())
            ram_hold.assign((size_t) (std::atof(hold) * 1073741824.0) + 1, 1);
        if (!options.ram_dynamic || options.cpu || ram_stuck) return;
        const bool prompt = n > std::max(options.draft_max + 1, 8);
        if (prompt) ram_prompt_seen = true;
        const double need = n > 1 ? (!host_ready ? host_gib : (prompt && !chunk_live ? std::min(host_gib, 1.0) : 0.0)) : 0.0;
        double avail = ram_available_gib();
        static const bool ram_log = std::getenv("ILLAMA_RAM_LOG") != nullptr;
        if (ram_log) std::fprintf(stderr, "ram: pass n=%d available %.2f GiB, needs %.2f GiB, arena %.2f GiB\n", n, avail, need, tier->arena_gib());
        const double deficit = options.ram_margin + need - avail;
        if (deficit >= 0.25) {
            shrink_ram(deficit, "prompt buffers");
        } else if (n == 1 && ram_prompt_seen) {
            ram_prompt_seen = false;
#ifdef _WIN32
            SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
#endif
            avail = ram_available_gib();
            const double spare = avail - options.ram_margin - async_ram_headroom(options);
            if (spare >= 1.5) grow_ram(spare, "decode");
        }
        ram_before = n > 1 && !host_ready ? ram_available_gib() : -1;
    }
    void after_ram() {
        if (!options.ram_dynamic || options.cpu || ram_stuck) return;
        const double avail = ram_available_gib();
        if (ram_before >= 0) { host_gib = std::max(0.25, ram_before - avail); host_ready = true; ram_before = -1; }
        const double deficit = options.ram_margin - avail;
        // Enforce the user's FINAL remaining RAM margin strictly.
        if (deficit >= 0.25) {
            shrink_ram(deficit, "after pass");
        } else if (last_n == 1 && tier && tier->file_tier() > 0) {
            const auto now = std::chrono::steady_clock::now();
            if (now - last_ram_grow >= std::chrono::seconds(10)) {
                const double spare = avail - options.ram_margin - async_ram_headroom(options);
                if (spare >= 2.0) grow_ram(spare, "after pass");
            }
        }
    }
    bool set_live_margins(double ram_gib, double vram_gib, std::string& err) {
        bool changed = false;
        if (ram_gib > 0.0 && std::isfinite(ram_gib)) {
            options.ram_margin = ram_gib;
            if (tier) tier->set_mem_floor_gib(ram_gib);
            changed = true;
            if (!options.cpu && options.ram_dynamic && !ram_stuck && tier) {
#ifdef _WIN32
                SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
#endif
                const double avail = ram_available_gib();
                const double def = options.ram_margin - avail;
                if (def > 0.05 && tier->arena_gib() > 0) {
                    shrink_ram(def, "live margin");
                } else if (tier->file_tier() > 0) {
                    const double spare = avail - options.ram_margin - async_ram_headroom(options);
                    if (spare >= 1.5) grow_ram(spare, "live margin");
                }
            }
        }
        if (vram_gib > 0.0 && std::isfinite(vram_gib)) {
            options.margin = vram_gib;
            changed = true;
            if (!options.cpu && options.vram_dynamic && tier) {
                const double vfree = free_gib();
                const double vdef = options.margin - vfree;
                if (vdef > 0.05 && cache_gib > 0) {
                    resize_cache(std::max(0.0, cache_gib - vdef - 0.25), "live margin");
                } else if (vfree > options.margin + 1.0) {
                    resize_cache(cache_gib + (vfree - options.margin - 0.5), "live margin");
                }
            }
        }
        if (!changed) { err = "변경할 여유 용량 값이 없습니다."; return false; }
        std::fprintf(stderr, "cluster: live margins updated (RAM margin=%.2f GiB, VRAM margin=%.2f GiB)\n",
                     options.ram_margin, options.margin);
        report_placement(true);
        return true;
    }
    ~Stage() {
        if (tier) {
            const auto & t = tier->stats();
            std::fprintf(stderr,"cluster tiers: hits=%lld cpu=%lld pcie=%lld file=%lld arena_swaps=%lld vram_swaps=%lld\n",
                (long long)t.hits,(long long)t.cpu,(long long)t.pcie,(long long)t.file_tier,
                (long long)t.arena_swaps,(long long)t.vram_swaps);
        }
        draft.reset(); tier.reset(); dense.reset(); blobs.reset(); if (backend) ggml_backend_free(backend);
#ifdef ILLAMA_ENABLE_CUDA
        if (vram_hold) cudaFree(vram_hold);
#endif
    }
    void reset() {
        tier->release_chunk(); chunk_live = false;
        dense->release_pass();
        dense->reset_conversation(); history.clear(); undo.clear();trial=false;next_token=-1;draft_ids.clear();if(draft)draft->reset();
    }
    std::string signature() const {
        const auto & g = dense->geom();
        std::ostringstream s;
        s << options.model_id << ':' << (options.role == "stage" ? std::string("chain") : std::to_string(options.split)) << ':' << options.capacity << ':' << options.batch << ':' << options.span << ':'
          << g.n_embd << ':' << g.n_layer << ':' << g.n_expert << ':' << g.vocab << ':' << g.hc << ":" << (options.kv_type=="int8"?"q8":options.kv_type) << ":" << options.enc_skip << ":v2:" << options.speculation;
        if(options.vision)s<<":vision1";
        if(options.lossless_patches)s<<":lossless-patch1";
        if(options.prefix_commit)s<<":prefix-commit1";
        return s.str();
    }
    void layers(const std::vector<int> & tids, int pos, bool prefix, bool continued,
                const std::function<void(int, bool)> & on_cache = {}) {
        const int n = (int) tids.size();last_pos=pos;last_n=n;
        illama_profile::Record prof("stage",options.role.c_str(),pos,n);
        const auto stats_before=tier->stats();
        struct StatsLog {Stage& stage;illama_profile::Record& log;MoeMoeStats before;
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
        const bool verify = !options.cpu && !prefix && n > 1 && n <= std::max(options.draft_max + 1, 8) &&
                            n <= IllamaMoeTier::kMaxMulti && !std::getenv("ILLAMA_DEC_HOSTSUM");
        // Decode can change VRAM/arena residency. Discard prompt prestage,
        // transcode copies, and the prefill graph buffer before entering decode.
        if ((n == 1 || verify) && chunk_live) {
            tier->release_chunk();
            dense->release_pass();
            chunk_live = false;
        }
        // Layer-rotation -> decode: release temporary rotation group and restore ranked hot experts into VRAM.
        if ((n == 1 || verify) && rotate_active && !options.cpu) {
            rotate_active = false;
            const auto t_res = std::chrono::steady_clock::now();
            dense->release_pass();
            tier->release_cache();
            double restore_gib = std::max(0.0, free_gib() - options.margin - 0.5);
            if (options.slots > 0) restore_gib = std::min(restore_gib, options.slots);
            std::string rerr;
            require(tier->restore_ranked_cache(restore_gib, rerr), rerr);
            cache_gib = tier->cache_gib();
            std::fprintf(stderr, "cluster: layer-rotate -> decode: restored ranked VRAM cache %.2f GiB (%lld experts) in %.2f s\n",
                         cache_gib, (long long) tier->resident(),
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t_res).count());
            report_placement(true);
        }
        const bool use_layer_rotate = !options.cpu && options.prefill_mode == "layer-rotate" && n > std::max(options.draft_max + 1, 8);
        if (use_layer_rotate) {
            if (chunk_live) { tier->release_chunk(); chunk_live = false; }
            tier->release_cache();
            cache_gib = 0;
            rotate_active = true;
            illama_profile::timed("memory_plan_ms", [&]{ fit_ram(n); });
        } else {
            illama_profile::timed("memory_plan_ms",[&]{fit_ram(n);fit_pass(n,pos);});
        }
        if (n > 1 && !verify) chunk_live = true;
        const int D = (int) dense->geom().n_embd, K = (int) dense->geom().n_used;
        // GPU tier: the experts' weighted sums go straight into the dense half's routed rows (no host round trip per
        // layer).  ILLAMA_DEC_HOSTSUM=1: through the host as before.
        static const bool host_sum = std::getenv("ILLAMA_DEC_HOSTSUM") != nullptr;
        float * rdev = options.cpu || host_sum ? nullptr : dense->routed_dev();
        // One token: the dense half's cached one-token graphs (built once, CUDA graphs replayed) instead of a one-column
        // batch span rebuilt every layer.  ILLAMA_CLUSTER_SPAN_DECODE=1: the batch path as before.
        static const bool span_decode = std::getenv("ILLAMA_CLUSTER_SPAN_DECODE") != nullptr;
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
        static const int pf = std::getenv("ILLAMA_D3_PF") ? std::atoi(std::getenv("ILLAMA_D3_PF")) : 1;
        std::vector<int> hints;
        if (verify && rdev && pf > 0 && tier->arena_experts() > 0 && !tier->config().no_cache)
            hints.resize((size_t) n * MoeMoeConfig::kPredW);
        auto run_layer = [&](int l) {
            if(draft && l>=dense->geom().n_layer-3) {
                std::vector<float> states;require(dense->read_state_cols(0,n,states),dense->last_error());
                const int j=l-(int)dense->geom().n_layer+3, hc=(int)dense->geom().hc;
                for(int t=0;t<n;++t)for(int h=0;h<hc;++h)for(int d=0;d<D;++d)
                    hidden[((size_t)t*3+j)*D+d]+=states[((size_t)t*hc+h)*D+d]/hc;
            }
            const bool kv_only = prefix && l == cut_layer;
            if (!hints.empty() && dense->predict_multi(l, hints.data()))
                tier->prefetch_rows(l, hints.data(), n, pf);
            for (int c = 0; c < n; c += options.span) {
                const int count = std::min(options.span, n - c);
                require(kv_only ? dense->attn_router_span_kv(l, c, count) : dense->attn_router_span(l, c, count), dense->last_error());
            }
            if (on_cache) on_cache(l, kv_only);
            if (kv_only) return;
            if (rdev) require(n == 1 ? tier->run_to_dev(l, dense->batch_ids(), dense->batch_wts(), dense->batch_fn(), rdev)
                                     : verify ? tier->run_multi_to_dev(l, n, dense->batch_ids(), dense->batch_wts(), dense->batch_fn(), rdev)
                                     : tier->run_chunk_dev(l, n, dense->batch_ids(), dense->batch_wts(), dense->batch_fn(), rdev),
                              "expert computation failed");
            else {
                require(n == 1 ? tier->run(l, dense->batch_ids(), dense->batch_wts(), dense->batch_fn(), routed.data())
                               : tier->run_chunk(l, n, dense->batch_ids(), dense->batch_wts(), dense->batch_fn(), routed.data()), "expert computation failed");
                require(dense->upload_routed(routed.data(), n), dense->last_error());
            }
            for (int c = 0; c < n; c += options.span)
                require(dense->finish_span(l, c, std::min(options.span, n - c)), dense->last_error());
        };
        const int end_l = prefix ? std::min(hi, cut_layer + 1) : hi;
        if (use_layer_rotate) {
            // Auto-cutoff layer groups to fit actual free VRAM minus final margin and graph headroom.
            const double usable_gib = std::max(0.0, free_gib() - options.margin - 1.25);
            const uint64_t usable_bytes = (uint64_t) (usable_gib * 1073741824.0);
            std::vector<std::pair<int, int>> groups;
            int gl = lo;
            while (gl < end_l) {
                uint64_t sum = 0;
                int gr = gl;
                int routed_in_grp = 0;
                while (gr < end_l) {
                    const uint64_t lb = tier->layer_expert_bytes(gr);
                    if (routed_in_grp > 0 && sum + lb > usable_bytes) break;
                    sum += lb;
                    if (lb > 0) ++routed_in_grp;
                    ++gr;
                }
                if (gr == gl) gr = gl + 1;
                groups.emplace_back(gl, gr);
                gl = gr;
            }
            std::fprintf(stderr, "cluster: layer-rotate prefill: %d tokens, layers [%d,%d) -> %zu group(s) (auto VRAM cutoff %.2f GiB)\n",
                         n, lo, end_l, groups.size(), usable_gib);
            for (const auto& grp : groups) {
                std::string gerr;
                if (tier->load_layer_group_cache(grp.first, grp.second, gerr)) {
                    for (int l = grp.first; l < grp.second; ++l) run_layer(l);
                } else {
                    // Single-layer fallback if a multi-layer group hit VRAM fragmentation.
                    std::fprintf(stderr, "cluster: layer-rotate group [%d,%d) fell back to single-layer (%s)\n",
                                 grp.first, grp.second, gerr.c_str());
                    for (int l = grp.first; l < grp.second; ++l) {
                        std::string lerr;
                        (void) tier->load_layer_group_cache(l, l + 1, lerr);
                        run_layer(l);
                    }
                }
            }
        } else {
            for (int l = lo; l < end_l; ++l) run_layer(l);
        }
        if (!use_layer_rotate) after_pass();
        after_ram();
        // Load and placement changes report explicitly. Live counters stay in shared memory.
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
        draft_ids.clear(); draft_conf.clear();
        const size_t stride=(size_t)3*dense->geom().n_embd;
        for(int i=std::max(0,last_n-128);i<last_n;i+=16) {
            int count=std::min(16,last_n-i);std::vector<int> positions(count);for(int k=0;k<count;++k)positions[k]=last_pos+i+k;
            int ids[5];float conf[5];const int bonus=options.speculation!="hybrid" && !draft_external_embeddings && i+count==last_n ? next_token : -1;
            require(draft->step(hidden.data()+(size_t)i*stride,positions.data(),count,bonus,ids,conf),draft->last_error());
            if(bonus>=0){draft_ids.assign(ids,ids+5);draft_conf.assign(conf,conf+5);}
        }
    }
    void prepare_drafts() {
        if ((options.speculation != "hybrid" && !draft_external_embeddings) || !draft || !draft_ids.empty() || history.empty()) return;
        const int pos = (int)history.size()-1; int ids[5]; float conf[5];
        require(draft->step(nullptr,&pos,0,next_token,ids,conf),draft->last_error());
        draft_ids.assign(ids,ids+5);draft_conf.assign(conf,conf+5);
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
inline void apply_patch_frame(const Bytes & b, std::vector<MoeDense::WireRegion> & expected) {
    size_t p = 0; auto l = get(b,p), f = get(b,p), off = get(b,p), len = get(b,p);
    require(len == b.size() - p, "patch length mismatch");
    auto it = std::find_if(expected.begin(), expected.end(), [&](const auto & r) {
        return (uint64_t) r.layer == l && (uint64_t) r.field == f && r.offset == off && r.bytes == len;
    });
    require(it != expected.end(), "unexpected or duplicate cache patch");
    ggml_backend_tensor_set(it->tensor, b.data() + p, it->offset, it->bytes); expected.erase(it);
}
} // namespace illama::moe::cluster
