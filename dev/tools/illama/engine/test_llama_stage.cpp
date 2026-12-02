// llama.cpp layer ranges (llama_model_params.layer_lo/hi), in one process: one model file run whole and as a chain
// of stages [b0, b1), [b1, b2), ..., each stage its own model + context holding only its layers, the hidden rows of
// one passed to the next as llama_get_stage_output -> llama_set_stage_input.  A prompt in chunks and greedy tokens
// after it must give the same logits bit for bit as the whole model.
//
//   test_llama_stage MODEL [--gpu-layers N] [--chunk N] [--prompt N] [--generate N] [--bounds b1,b2,..]... [--slice DIR]
//
// --slice DIR: every stage of a split runs from a file holding only its layers (llama_stage_slice, written to DIR).
// --head-only: the last stage of each chain gives its rows instead of logits (layer_no_head) and one more stage holds
// only the output head ([n_layer, n_layer)), as a server after a chain whose last layers are on another PC.
//
// Without --bounds: every 2-stage split, the 3-stage splits and an even 4-stage split that the layer count allows.
// Output: one line per chain, "ok", "refused: <reason>" (the boundary needs state outside the range) or "FAIL ...".
// Exit code: 0 when no chain failed (refusals are not failures), 1 otherwise.
#include "llama.h"
#include "illama_kv_wire.hpp"

#include <cmath>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace illama::stage { void serve_stage_options(std::vector<char *> & args); }

namespace {
std::mutex g_mu;
std::string g_last_error;
bool g_verbose = false;
void log_cb(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) { std::lock_guard<std::mutex> l(g_mu); g_last_error = text; }
    if (g_verbose || level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
}
std::string last_error() {
    std::lock_guard<std::mutex> l(g_mu);
    std::string e = g_last_error;
    while (!e.empty() && (e.back() == '\n' || e.back() == '\r')) e.pop_back();
    return e;
}

struct Opts {
    std::string model, slice_dir;   // slice_dir: each split stage runs from its own stage file (llama_stage_slice)
    int gpu_layers = 0, chunk = 7, prompt = 19, generate = 6;
    bool head_only = false;
    ggml_type packed_type = GGML_TYPE_COUNT;
    bool packed_fa = true;
    std::string packed_remote, packed_route;
    int packed_transfer_batch = 7;
    bool packed_retained = false;
    bool packed_fail_sink = false;
    std::vector<std::vector<int>> bounds;
};

struct Stage {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    int lo = 0, hi = 0;
    bool no_head = false;   // the last layer's rows out, for a head-only stage after it
    ~Stage() { if (ctx) llama_free(ctx); if (model) llama_model_free(model); }
};

struct Refused : std::runtime_error { using std::runtime_error::runtime_error; };

std::unique_ptr<Stage> load(const Opts & o, int lo, int hi, int n_layer, bool inputs = false, bool no_head = false) {
    auto s = std::make_unique<Stage>();
    s->lo = lo; s->hi = hi; s->no_head = no_head;
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = o.gpu_layers;
    std::string path = o.model;
    if (!(lo == 0 && hi == n_layer) && !no_head && !o.slice_dir.empty()) {
        // a file of this stage's layers only, which then gives the range itself
        path = o.slice_dir + "/stage-" + std::to_string(lo) + "-" + std::to_string(hi) + (inputs ? "-in" : "") + ".gguf";
        if (!std::ifstream(path).good() && !llama_stage_slice(o.model.c_str(), lo, hi, inputs, path.c_str()))
            throw std::runtime_error("slice [" + std::to_string(lo) + "," + std::to_string(hi) + "): " + last_error());
    } else if (!(lo == 0 && hi == n_layer) || no_head) { mp.layer_lo = lo; mp.layer_hi = hi; mp.layer_inputs = inputs; }
    mp.layer_no_head = no_head;
    s->model = llama_model_load_from_file(path.c_str(), mp);
    if (!s->model) throw std::runtime_error("load [" + std::to_string(lo) + "," + std::to_string(hi) + "): " + last_error());
    auto cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_batch = cp.n_ubatch = 32; cp.n_seq_max = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (o.packed_type != GGML_TYPE_COUNT) {
        cp.type_k = cp.type_v = o.packed_type;
        cp.n_ubatch = 7;
        if (!o.packed_remote.empty() && o.packed_transfer_batch > 7) cp.n_batch = cp.n_ubatch = o.packed_transfer_batch;
        cp.flash_attn_type = o.packed_fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    cp.n_threads = cp.n_threads_batch = 2;
    s->ctx = llama_init_from_model(s->model, cp);
    if (!s->ctx) {
        const auto e = last_error();
        // the layers read the input layer: load it on this stage too, as the runner does
        if (!inputs && e.find("load them with layer_inputs") != std::string::npos) { s.reset(); return load(o, lo, hi, n_layer, true, no_head); }
        if (e.find("stage:") != std::string::npos) throw Refused(e.substr(e.find("stage:")));
        throw std::runtime_error("context [" + std::to_string(lo) + "," + std::to_string(hi) + "): " + e);
    }
    return s;
}

// one step through the chain: the logits of every column (the last stage outputs all of them)
std::vector<float> step(std::vector<std::unique_ptr<Stage>> & chain, const std::vector<llama_token> & toks, int pos0, int vocab) {
    std::vector<uint8_t> hidden;
    std::vector<float> logits;
    for (size_t k = 0; k < chain.size(); ++k) {
        auto & s = *chain[k];
        const bool last = k + 1 == chain.size();
        if (k > 0 && !llama_set_stage_input(s.ctx, hidden.data(), hidden.size())) throw std::runtime_error("stage input refused");
        llama_batch b = llama_batch_init((int) toks.size(), 0, 1);
        for (size_t c = 0; c < toks.size(); ++c) {
            b.token[c] = toks[c]; b.pos[c] = pos0 + (int) c; b.n_seq_id[c] = 1; b.seq_id[c][0] = 0; b.logits[c] = last || s.no_head || getenv("TLS_ALL_OUT");
        }
        b.n_tokens = (int) toks.size();
        const int rc = llama_decode(s.ctx, b);
        llama_batch_free(b);
        if (rc != 0) throw std::runtime_error("decode rc " + std::to_string(rc) + " at stage " + std::to_string(k) + ": " + last_error());
        if (!last) {
            size_t bytes = 0;
            const auto * p = (const uint8_t *) llama_get_stage_output(s.ctx, &bytes);
            if (bytes == 0 || bytes % toks.size()) throw std::runtime_error("stage output of " + std::to_string(bytes) + " bytes");
            hidden.assign(p, p + bytes);
        } else {
            for (size_t c = 0; c < toks.size(); ++c) {
                const float * l = llama_get_logits_ith(s.ctx, (int) c);
                if (!l) throw std::runtime_error("no logits");
                logits.insert(logits.end(), l, l + vocab);
            }
        }
    }
    return logits;
}

// a prompt in chunks then greedy tokens: every column's logits, in order
std::vector<float> run(const Opts & o, const std::vector<int> & bounds, int n_layer, int vocab, const std::vector<llama_token> & prompt) {
    std::vector<std::unique_ptr<Stage>> chain;
    for (size_t i = 0; i + 1 < bounds.size(); ++i)
        chain.push_back(load(o, bounds[i], bounds[i + 1], n_layer, false, o.head_only && i + 2 == bounds.size()));
    if (o.head_only) chain.push_back(load(o, n_layer, n_layer, n_layer));
    std::vector<float> all;
    int pos = 0;
    for (size_t p = 0; p < prompt.size(); p += (size_t) o.chunk) {
        std::vector<llama_token> part(prompt.begin() + (long) p, prompt.begin() + (long) std::min(prompt.size(), p + (size_t) o.chunk));
        auto l = step(chain, part, pos, vocab);
        all.insert(all.end(), l.begin(), l.end());
        pos += (int) part.size();
    }
    for (int g = 0; g < o.generate; ++g) {
        const float * last = all.data() + all.size() - (size_t) vocab;
        llama_token t = 0;
        for (int v = 1; v < vocab; ++v) if (last[v] > last[t]) t = v;
        auto l = step(chain, {t}, pos++, vocab);
        all.insert(all.end(), l.begin(), l.end());
    }
    return all;
}

std::string str(const std::vector<int> & b) {
    std::string s;
    for (size_t i = 0; i < b.size(); ++i) s += (i ? "," : "") + std::to_string(b[i]);
    return s;
}

struct PackedSource {
    Stage * source;
    std::vector<int32_t> layers;
    size_t bytes = 0;
    size_t wire_bytes = 0;
    illama::stage::KvSchemas encoded, decoded;
    static bool rows(void * user, const llama_token * token, const llama_pos * pos, int32_t n, void * rows, size_t bytes) {
        auto & self = *(PackedSource *) user;
        auto b = llama_batch_init(n, 0, 1);
        for (int32_t i = 0; i < n; ++i) {
            b.token[i] = token[i]; b.pos[i] = pos[i]; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = true;
        }
        b.n_tokens = n;
        const int rc = llama_decode(self.source->ctx, b);
        llama_batch_free(b);
        if (rc) return false;
        size_t actual = 0;
        const void * data = llama_get_stage_output(self.source->ctx, &actual);
        if (actual != bytes) return false;
        std::memcpy(rows, data, bytes);
        illama::net::Bytes packet;
        for (int32_t il : self.layers) for (int part = 0; part < 2; ++part) {
            ggml_type type; uint32_t width, rotation;
            data = llama_get_stage_kv_packed(self.source->ctx, il, part, &type, &width, &rotation, &actual);
            if (!data && part == 1) continue;
            if (!data) return false;
            illama::stage::append_packed_kv(packet, il, part, type, width, rotation, data, actual, &self.encoded);
            self.bytes += actual;
        }
        std::vector<float> scratch;
        auto invalid = packet;
        invalid.resize(15);
        bool refused = false;
        try { illama::stage::import_kv_rows(invalid, 0, n, scratch, &self.decoded); }
        catch (const std::exception &) { refused = true; }
        if (!refused) return false;
        invalid.clear(); illama::net::put(invalid, (1ull << 63) | 100000); illama::net::put(invalid, 32);
        refused = false;
        try { illama::stage::import_kv_rows(invalid, 0, n, scratch, &self.decoded); }
        catch (const std::exception &) { refused = true; }
        if (!refused) return false;
        if (illama::stage::import_kv_rows(packet, 0, n, scratch, &self.decoded) < self.layers.size()) return false;
        self.wire_bytes += packet.size();
        return true;
    }
    static bool memory(void * user, int32_t op, llama_seq_id seq, llama_pos p0, llama_pos p1) {
        auto memory = llama_get_memory(((PackedSource *) user)->source->ctx);
        if (op == LLAMA_STAGE_MEMORY_CLEAR) { llama_memory_clear(memory, true); return true; }
        return op == LLAMA_STAGE_MEMORY_SEQ_RM && llama_memory_seq_rm(memory, seq, p0, p1);
    }
};

void test_packed(const Opts & o, int layers, int vocab) {
    auto reference = load(o, 0, layers, layers);
    auto source = load(o, 0, layers, layers, false, true);
    PackedSource link { source.get(), { 0, layers - 1 } };
    llama_set_stage_kv_out_packed(source->ctx, link.layers.data(), (int32_t) link.layers.size());
    llama_stage_set_default_kv(o.model.c_str(), link.layers.data(), (int32_t) link.layers.size());
    if (o.packed_remote.empty()) {
        llama_set_stage_source(PackedSource::rows, PackedSource::memory, &link);
        llama_stage_enable_packed_kv();
    } else {
        std::vector<std::string> options { "test", "-m", o.model, "--layers", std::to_string(layers) + ":" + std::to_string(layers),
            "--stage-prev", o.packed_remote, "--stage-batch", std::to_string(o.packed_transfer_batch) };
        if (!o.packed_route.empty()) { options.push_back("--stage-route-hub"); options.push_back(o.packed_route); }
        std::vector<char *> args;
        for (auto & value : options) args.push_back(value.data());
        illama::stage::serve_stage_options(args);
    }
    auto target = load(o, layers, layers, layers);
    llama_set_stage_kv_out_packed(target->ctx, link.layers.data(), (int32_t) link.layers.size());
    auto decode = [&](Stage & s, int pos, int count) {
        auto b = llama_batch_init(count, 0, 1);
        for (int i = 0; i < count; ++i) {
            b.token[i] = (pos + i + 7) % vocab; b.pos[i] = pos + i;
            b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = true;
        }
        b.n_tokens = count;
        const int rc = llama_decode(s.ctx, b);
        llama_batch_free(b);
        if (rc) throw std::runtime_error("packed KV decode failed: " + last_error());
    };
    if (o.packed_fail_sink) {
        if (!o.packed_remote.empty()) throw std::runtime_error("sink failure test runs locally");
        std::atomic<int> calls { 0 };
        auto reject = [](void * user, int32_t, int32_t, bool, int32_t, int32_t, ggml_type, uint32_t, uint32_t, const void *, size_t) {
            ++*(std::atomic<int> *) user;
            return false;
        };
        if (!llama_set_stage_kv_stream(source->ctx, reject, &calls, false)) throw std::runtime_error("cannot set test sink");
        bool decode_failed = false;
        try { decode(*source, 0, 7); } catch (const std::exception &) { decode_failed = true; }
        const bool finished = llama_stage_finish_kv(source->ctx);
        llama_stage_transfer_stats stats {};
        llama_get_stage_transfer_stats(source->ctx, &stats);
        if (!calls.load() || (!decode_failed && finished) || (o.gpu_layers > 0 && !stats.async_readbacks))
            throw std::runtime_error("sink failure was not propagated");
        target.reset(); source.reset();
        llama_set_stage_source(nullptr, nullptr, nullptr);
        llama_stage_set_default_kv(o.model.c_str(), nullptr, 0);
        std::printf("KV sink failure propagated; context destruction completed; async_readbacks=%llu\n", (unsigned long long) stats.async_readbacks);
        return;
    }
    int pos = 0;
    int batches = 0;
    size_t compared_bytes = 0;
    std::vector<int> counts { o.packed_transfer_batch > 7 ? 128 : 19, 7, 1, 5, 13 };
    if (o.packed_retained) counts.insert(counts.end(), { 128, 7, 1, 5, 13 });
    for (int count : counts) {
        if (batches == 5) {
            llama_memory_clear(llama_get_memory(reference->ctx), true);
            llama_memory_clear(llama_get_memory(source->ctx), true);
            llama_memory_clear(llama_get_memory(target->ctx), true);
            pos = 0;
        }
        decode(*reference, pos, count);
        if (!o.packed_remote.empty()) decode(*source, pos, count);
        decode(*target, pos, count);
        llama_stage_transfer_stats stats {};
        llama_get_stage_transfer_stats(target->ctx, &stats);
        if (o.packed_retained && count > 1 && pos > 0 && !stats.pending_kv_parts) throw std::runtime_error("verification result waited for KV");
        for (int i = 0; i < count; ++i) {
            if (std::memcmp(llama_get_logits_ith(reference->ctx, i), llama_get_logits_ith(target->ctx, i), vocab * sizeof(float))) {
                throw std::runtime_error("packed KV changed logits");
            }
        }
        int kept = count;
        if (o.packed_retained && (batches % 5 == 1 || batches % 5 == 3)) {
            kept = batches % 5 == 1 ? count - 3 : 0;
            if (!llama_memory_seq_rm(llama_get_memory(reference->ctx), 0, pos + kept, -1) ||
                !llama_memory_seq_rm(llama_get_memory(source->ctx), 0, pos + kept, -1) ||
                !llama_memory_seq_rm(llama_get_memory(target->ctx), 0, pos + kept, -1)) throw std::runtime_error("retained KV rejection failed");
        }
        if (!llama_stage_sync_kv(target->ctx)) throw std::runtime_error("retained KV consumer synchronization failed");
        llama_get_stage_transfer_stats(target->ctx, &stats);
        if (stats.pending_kv_parts) throw std::runtime_error("retained KV remained pending after synchronization");
        for (int32_t il : link.layers) for (int part = 0; part < 2; ++part) {
            size_t a, b; ggml_type ta, tb; uint32_t wa, wb, ra, rb;
            const void * va = llama_get_stage_kv_packed(source->ctx, il, part, &ta, &wa, &ra, &a);
            const void * vb = llama_get_stage_kv_packed(target->ctx, il, part, &tb, &wb, &rb, &b);
            if (!a && !b) continue;
            const size_t bytes = a / (size_t) count * (size_t) kept;
            if (ta != tb || wa != wb || ra != rb || a != b || std::memcmp(va, vb, bytes)) throw std::runtime_error("packed KV bytes changed");
            compared_bytes += bytes;
        }
        pos += kept;
        if (++batches % 5 == 3) {
            if (!llama_memory_seq_rm(llama_get_memory(reference->ctx), 0, pos - 6, -1) ||
                !llama_memory_seq_rm(llama_get_memory(target->ctx), 0, pos - 6, -1)) throw std::runtime_error("packed KV truncate failed");
            pos -= 6;
            if (!o.packed_remote.empty() && !llama_memory_seq_rm(llama_get_memory(source->ctx), 0, pos, -1)) throw std::runtime_error("reference KV truncate failed");
        }
    }
    target.reset();
    llama_set_stage_source(nullptr, nullptr, nullptr);
    llama_stage_set_default_kv(o.model.c_str(), nullptr, 0);
    if (o.packed_remote.empty() && link.wire_bytes != link.bytes + link.layers.size() * 2 * (56 + (batches - 1) * 16)) throw std::runtime_error("KV static format was repeated");
    if (o.packed_remote.empty()) std::printf("packed KV ok: type=%s fa=%d batches=%d bytes=%zu wire_bytes=%zu, cache bytes and logits identical\n", ggml_type_name(o.packed_type), o.packed_fa, batches, link.bytes, link.wire_bytes);
    else std::printf("remote packed KV ok: type=%s fa=%d batches=%d compared_cache_bytes=%zu, cache bytes and logits identical\n", ggml_type_name(o.packed_type), o.packed_fa, batches, compared_bytes);
}
}  // namespace

int main(int argc, char ** argv) {
    Opts o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--gpu-layers") o.gpu_layers = std::stoi(val());
        else if (a == "--chunk") o.chunk = std::stoi(val());
        else if (a == "--prompt") o.prompt = std::stoi(val());
        else if (a == "--generate") o.generate = std::stoi(val());
        else if (a == "--verbose") g_verbose = true;
        else if (a == "--slice") o.slice_dir = val();
        else if (a == "--head-only") o.head_only = true;
        else if (a == "--packed-fa-off") o.packed_fa = false;
        else if (a == "--packed-remote") o.packed_remote = val();
        else if (a == "--packed-route") o.packed_route = val();
        else if (a == "--packed-transfer-batch") o.packed_transfer_batch = std::stoi(val());
        else if (a == "--packed-retained") o.packed_retained = true;
        else if (a == "--packed-fail-sink") o.packed_fail_sink = true;
        else if (a == "--packed-kv") {
            const auto type = val();
            for (int t = 0; t < GGML_TYPE_COUNT; ++t) if (ggml_type_name((ggml_type) t) && type == ggml_type_name((ggml_type) t)) o.packed_type = (ggml_type) t;
            if (o.packed_type == GGML_TYPE_COUNT) throw std::runtime_error("unknown KV type");
        }
        else if (a == "--bounds") {
            std::vector<int> b; std::stringstream ss(val()); std::string x;
            while (std::getline(ss, x, ',')) b.push_back(std::stoi(x));
            o.bounds.push_back(b);
        } else if (o.model.empty() && a[0] != '-') o.model = a;
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (o.model.empty()) { std::fprintf(stderr, "usage: test_llama_stage MODEL [options]\n"); return 2; }
    llama_log_set(log_cb, nullptr);
    ggml_backend_load_all();
    llama_backend_init();

    int n_layer = 0, vocab = 0;
    {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        llama_model * m = llama_model_load_from_file(o.model.c_str(), mp);
        if (!m) { std::printf("FAIL load: %s\n", last_error().c_str()); return 1; }
        n_layer = llama_model_n_layer(m);
        vocab = llama_vocab_n_tokens(llama_model_get_vocab(m));
        llama_model_free(m);
    }
    std::vector<llama_token> prompt;
    if (o.packed_type != GGML_TYPE_COUNT) {
        try { test_packed(o, n_layer, vocab); }
        catch (const std::exception & e) { std::printf("FAIL %s\n", e.what()); return 1; }
        return 0;
    }
    std::mt19937 gen(7);
    std::uniform_int_distribution<int> dis(0, vocab - 1);
    for (int i = 0; i < o.prompt; ++i) prompt.push_back(dis(gen));

    if (o.bounds.empty()) {
        if (o.head_only) o.bounds.push_back({0, n_layer});   // every layer in one stage, the head in the next
        for (int k = 1; k < n_layer; ++k) o.bounds.push_back({0, k, n_layer});
        for (int a = 1; a < n_layer; ++a) for (int b = a + 1; b < n_layer; ++b) o.bounds.push_back({0, a, b, n_layer});
        if (n_layer >= 4) o.bounds.push_back({0, n_layer / 4, n_layer / 2, 3 * n_layer / 4, n_layer});
    }

    std::vector<float> ref;
    try {
        Opts whole = o; whole.head_only = false;
        ref = run(whole, {0, n_layer}, n_layer, vocab, prompt);
    } catch (const std::exception & e) {
        std::printf("FAIL whole model: %s\n", e.what());
        return 1;
    }
    int failed = 0;
    for (const auto & b : o.bounds) {
        std::printf("%s: ", str(b).c_str());
        try {
            const auto got = run(o, b, n_layer, vocab, prompt);
            if (got.size() != ref.size()) { std::printf("FAIL %zu logits, expected %zu\n", got.size(), ref.size()); ++failed; continue; }
            double max_diff = 0; size_t first = got.size();
            for (size_t i = 0; i < got.size(); ++i) {
                const double d = std::fabs((double) got[i] - (double) ref[i]);
                if (std::memcmp(&got[i], &ref[i], sizeof(float)) != 0 && first == got.size()) first = i;
                if (d > max_diff || std::isnan(d)) max_diff = std::isnan(d) ? INFINITY : d;
            }
            if (first == got.size()) std::printf("ok\n");
            else { std::printf("FAIL logits differ from column %zu, max diff %g\n", first / (size_t) vocab, max_diff); ++failed; }
        } catch (const Refused & e) {
            std::printf("refused: %s\n", e.what());
        } catch (const std::exception & e) {
            std::printf("FAIL %s\n", e.what()); ++failed;
        }
        std::fflush(stdout);
    }
    llama_backend_free();
    return failed ? 1 : 0;
}
