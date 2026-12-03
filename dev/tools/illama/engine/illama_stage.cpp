// illama stage runner: one process per contiguous layer range of any registered model (see illama_stage.hpp).
// The first stage's command loop is the two-host DeepSeek coordinator's (moe_cluster.cpp), over a chain of any
// length: the same commands, events and chunking, so a chain of two DeepSeek stages runs exactly what front + back ran.
#include "illama_stage.hpp"
#include "illama_image_ram.hpp"
#include <iomanip>
#include <future>
#include <atomic>
#include "illama_routes.hpp"
#include "moe_auto_batch.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iomanip>
#include <iostream>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace illama::stage {
namespace net = illama::net;
using net::Frame;
using net::Kind;
using net::RequestError;
using net::Socket;

std::string ModelInfo::signature() const {
    std::ostringstream s;
    s << kProtocol << '|' << kind << '|' << model_id << '|' << n_layer << '|' << vocab << '|' << eos << '|' << handoff_bytes << '|' << config;
    return s.str();
}

namespace {
std::map<std::string, Factory> & registry() { static std::map<std::string, Factory> r; return r; }
std::mutex & registry_mu() { static std::mutex m; return m; }

std::string detect_gguf_stage_kind(const std::string & path, std::string * architecture = nullptr) {
    if (path.empty()) return "llama";
    std::ifstream in(path, std::ios::binary);
    if (!in) return "llama";
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    auto rd = [&](void * dst, size_t n) -> bool { return static_cast<bool>(in.read(static_cast<char *>(dst), (std::streamsize) n)); };
    if (!rd(&magic, 4) || magic != 0x46554747u || !rd(&version, 4) || !rd(&n_tensors, 8) || !rd(&n_kv, 8)) return "llama";
    auto scalar_sz = [](uint32_t t) -> size_t {
        switch (t) { case 0: case 1: case 7: return 1; case 2: case 3: return 2; case 4: case 5: case 6: return 4; case 10: case 11: case 12: return 8; default: return 0; }
    };
    auto skip_str = [&]() -> bool { uint64_t n = 0; if (!rd(&n, 8) || n > (1ull << 24)) return false; return static_cast<bool>(in.seekg((std::streamoff) n, std::ios::cur)); };
    bool deepseek = false;
    bool tokenizer = false;
    for (uint64_t i = 0; i < n_kv; ++i) {
        uint64_t kl = 0;
        if (!rd(&kl, 8) || kl > 4096) break;
        std::string key((size_t) kl, '\0');
        if (!rd(key.data(), (size_t) kl)) break;
        uint32_t vtype = 0;
        if (!rd(&vtype, 4)) break;
        if (vtype == 8) {
            if (key == "tokenizer.ggml.model") {
                tokenizer = true;
                if (deepseek) return "llama";
            }
            if (key == "general.architecture") {
                uint64_t vl = 0;
                if (!rd(&vl, 8) || vl > 256) break;
                std::string arch((size_t) vl, '\0');
                if (!rd(arch.data(), (size_t) vl)) break;
                if (architecture) {
                    *architecture = arch;
                    return "llama";
                }
                if (arch != "deepseek41") return "llama";
                const char * legacy = std::getenv("ILLAMA_MOE_USE_LEGACY");
                if (legacy && legacy[0] == '1') return "moe";
                if (tokenizer) return "llama";
                deepseek = true;
                continue;
            }
            if (!skip_str()) break;
        } else if (vtype == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!rd(&et, 4) || !rd(&cnt, 8)) break;
            if (et == 8) { for (uint64_t j = 0; j < cnt; ++j) if (!skip_str()) return "llama"; }
            else { const size_t s = scalar_sz(et); if (!s || !in.seekg((std::streamoff) (s * cnt), std::ios::cur)) break; }
        } else {
            const size_t s = scalar_sz(vtype);
            if (!s || !in.seekg((std::streamoff) s, std::ios::cur)) break;
        }
    }
    return deepseek ? "moe" : "llama";
}

void require(bool ok, const std::string & what) { if (!ok) throw std::runtime_error(what); }

bool constant_equal(const std::string & a, const std::string & b) {
    size_t diff = a.size() ^ b.size();
    for (size_t i = 0; i < std::max(a.size(), b.size()); ++i)
        diff |= (i < a.size() ? (unsigned char) a[i] : 0) ^ (i < b.size() ? (unsigned char) b[i] : 0);
    return diff == 0;
}

// The same key the ds41 stages use (the connection manager sets it for every engine it starts).
std::string secret() { const char * s = std::getenv("MOE_CLUSTER_KEY"); return s ? s : ""; }

Bytes error_frame(const std::exception & e, bool recoverable) { Bytes b; net::put(b, recoverable ? 1 : 0); net::put_string(b, e.what()); return b; }
constexpr char residency_control_probe[] = "@illama-residency-control/1";
// Older stages reject this reserved target as an unsupported tier without dropping the link.
constexpr int set_layer_slot_limits_target = 3;
constexpr int set_margins_target = 4;
void change_expert_residency(StageModel& model, int layer, int target, const std::vector<int32_t>& args) {
    std::string err;
    if (target == set_layer_slot_limits_target) {
        if (args.size() != 3) throw RequestError("VRAM·RAM·SSD 슬롯 상한 세 개가 필요합니다.");
        if (!model.set_layer_slot_limits(layer, {args[0], args[1], args[2]}, err)) throw RequestError(err);
    } else if (target == set_margins_target) {
        if (args.size() != 2) throw RequestError("RAM·VRAM 여유 용량(MiB) 두 값이 필요합니다.");
        const double ram_gib = args[0] > 0 ? (double) args[0] / 1024.0 : -1.0;
        const double vram_gib = args[1] > 0 ? (double) args[1] / 1024.0 : -1.0;
        if (!model.set_margins(ram_gib, vram_gib, err)) throw RequestError(err);
    } else if (!model.move_experts(layer, args, target, err)) {
        throw RequestError(err.empty() ? "전문가 이동 실패" : err);
    }
}

std::string json_string(const std::string & s) {
    std::ostringstream out; out << '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') out << '\\' << (char) c;
        else if (c < 32) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << (int) c << std::dec;
        else out << (char) c;
    }
    out << '"'; return out.str();
}

const char * kUsage =
    "illama stage --kind KIND --model PATH --layers LO:HI [options] [model options]\n"
    "  one stage of a model split into layer ranges; LO inclusive, HI exclusive\n"
    "  --capacity N --context N --batch N --batch-auto on|off --span N   every stage of a chain must agree\n"
    "  --speculation off|lookup|dspark|hybrid --draft-max 5 --draft-confidence 0.5   (first stage)\n"
    "  --bind IPv4 --port N   a later stage: where the previous stage connects (Tailscale or loopback address)\n"
    "  --next HOST:PORT[#ID]  every stage but the last: the next stage (#ID: which stage of the process listening there)\n"
    "  --rows FILE         several stages in this one process, all reached at --bind/--port: one line per stage,\n"
    "                      ID <tab> LO:HI <tab> HOST:PORT#ID | hidden-out | last <tab> MODEL <tab> model options\n"
    "                      (the stages connect to it with #ID; the options on the command line apply to every one)\n"
    "  --hidden-out        this stage ends a chain at an `illama serve` that holds the rest: a step that asks for it\n"
    "                      (want 3) gets this stage's output rows back - on the last layer, its rows for the server's\n"
    "                      output head (`--layers N:N`)\n"
    "  The first stage with --port serves a client (`illama serve --stage-prev`) instead of reading stdin.\n"
    "  --timeout S         connect/accept/read timeout in seconds (default 120)\n"
    "  --list-kinds        print the registered model kinds and exit\n"
    "Any other option goes to the model (e.g. moe: --model-id SHA256 --device 0 --arena-gib 48 --no-enc-skip ...).\n"
    "The stages authenticate with MOE_CLUSTER_KEY (at least 32 characters when stages are chained).\n"
    "The first stage reads commands from stdin and writes one JSON event per line:\n"
    "  prompt N IDS... | append N IDS... | generate N | context N | verify N DRAFT_IDS... | reset | quit\n"
    "  save-prefix NAME | load-prefix NAME\n";

struct Options : Settings {
    std::string bind = "127.0.0.1", next;
    int port = 0;
    bool list = false;
    bool hidden_out = false;   ///< ends the chain before the last layer, answering want 3 with its output rows
    std::string rows;          ///< --rows FILE: several stages in this process
    bool routes_only=false;
    std::string coordinator;
    std::string id;            ///< this stage's id within its process (#ID of the stages connecting to it)
};

// HOST:PORT[#ID]
struct Address { std::string host, target; int port = 0; };
Address address(const std::string & s) {
    const auto hash = s.find('#');
    const std::string hp = s.substr(0, hash);
    const auto c = hp.rfind(':');
    require(c != std::string::npos && c > 0, "an address is HOST:PORT[#ID], not " + s);
    Address a; a.host = hp.substr(0, c); a.port = std::stoi(hp.substr(c + 1));
    if (hash != std::string::npos) a.target = s.substr(hash + 1);
    return a;
}

// the stage a Hello is for (the last field; empty: the only stage of the process)
std::string hello_target(const Frame & h) {
    size_t at = 0;
    net::get_string(h.data, at); net::get_string(h.data, at);
    net::get(h.data, at); net::get(h.data, at); net::get(h.data, at);
    return at < h.data.size() ? net::get_string(h.data, at) : std::string();
}

Options parse(int argc, char ** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string { require(i + 1 < argc, "missing value for " + a); return argv[++i]; };
        auto on_off = [&] { const auto v = value(); require(v == "on" || v == "off", a + ": on or off"); return v == "on"; };
        if (a == "--kind") o.kind = value();
        else if (a == "--model") o.model = value();
        else if (a == "--layers") {
            const auto v = value(); const auto c = v.find(':');
            require(c != std::string::npos, "--layers is LO:HI");
            o.lo = std::stoi(v.substr(0, c)); o.hi = std::stoi(v.substr(c + 1));
        }
        else if (a == "--capacity") o.capacity = std::stoi(value());
        else if (a == "--context") o.context = std::stoi(value());
        else if (a == "--batch") o.batch = std::stoi(value());
        else if (a == "--batch-auto") o.batch_auto = on_off();
        else if (a == "--span") o.span = std::stoi(value());
        else if (a == "--speculation") o.speculation = value();
        else if (a == "--draft-max") o.draft_max = std::stoi(value());
        else if (a == "--draft-confidence") o.draft_confidence = std::stof(value());
        else if (a == "--bind") o.bind = value();
        else if (a == "--port") o.port = std::stoi(value());
        else if (a == "--next") o.next = value();
        else if (a == "--timeout") o.timeout = std::stoi(value());
        else if (a == "--list-kinds") o.list = true;
        else if (a == "--hidden-out") o.hidden_out = true;
        else if (a == "--rows") o.rows = value();
        else if (a == "--coordinator") o.coordinator = value();
        else if (a == "--routes-only") o.routes_only=true;
        else if (a == "--help" || a == "-h") { std::fputs(kUsage, stdout); std::exit(0); }
        else o.args.push_back(a);   // the model's (its values too: the model refuses what it does not know)
    }
    if (o.list) return o;
    if(o.routes_only) {
        require(o.port>0 && o.rows.empty() && o.lo<0 && o.next.empty(),"route host needs one port and no layers");
        require(secret().size()>=32,"route host needs MOE_CLUSTER_KEY");
        return o;
    }
    if (o.kind.empty() && !o.model.empty()) o.kind = "auto";
    if (o.kind == "auto" && !o.model.empty()) o.kind = detect_gguf_stage_kind(o.model);
    require(!o.kind.empty(), "--kind is required (or pass --model for auto-detection)");
    require(o.rows.empty() || (o.lo < 0 && o.next.empty() && !o.hidden_out && o.model.empty() && o.port > 0),
            "--rows gives each stage's layers, next stage and model; it needs --port");
    require(o.capacity >= 1 && o.context >= 1 && o.context <= o.capacity, "context exceeds capacity");
    require(o.batch >= 1 && o.batch <= 512 && o.span >= 1 && o.span <= o.batch, "batch 1..512; span 1..batch");
    require(o.speculation == "off" || o.speculation == "lookup" || o.speculation == "dspark" || o.speculation == "hybrid", "speculation: off, lookup, dspark, hybrid");
    require(o.speculation != "hybrid" || o.kind == "moe", "hybrid speculation is supported on moe stages");
    require(o.draft_max >= 1 && o.draft_max <= 5 && (o.speculation == "off" || o.draft_max < o.batch), "draft-max must be 1..5 and less than batch");
    require(std::isfinite(o.draft_confidence) && o.draft_confidence >= 0 && o.draft_confidence <= 1, "draft confidence must be 0..1");
    require(o.timeout >= 1 && o.timeout <= 3600, "invalid timeout");
    return o;
}

class ResultQueue {
    Socket & next_;
    Socket & prev_;
    std::mutex mu_;
    std::condition_variable cv_;
    size_t queued_=0,outstanding_=0;
    bool stop_=false;
    std::exception_ptr error_;
    std::thread thread_;
    void run() {
        try {
            for(;;) {
                {std::unique_lock<std::mutex> l(mu_);cv_.wait(l,[&]{return stop_||queued_>0;});
                 if(stop_) return;--queued_;}
                auto f=next_.receive();require(f.kind==Kind::Result,"expected pipelined result");
                prev_.send(Kind::Result,std::move(f.data));
                {std::lock_guard<std::mutex> l(mu_);--outstanding_;}cv_.notify_all();
            }
        } catch(const std::exception & e) {
            {std::lock_guard<std::mutex> l(mu_);error_=std::current_exception();}cv_.notify_all();
            try {prev_.send(Kind::Error,error_frame(e,false));} catch(...) {}
        }
    }
public:
    ResultQueue(Socket & next,Socket & prev):next_(next),prev_(prev),thread_([this]{run();}) {}
    ~ResultQueue() {
        bool cancel;
        {std::lock_guard<std::mutex> l(mu_);cancel=outstanding_>0;stop_=true;}cv_.notify_all();
        if(cancel) {next_.interrupt();prev_.interrupt();}
        thread_.join();
    }
    void push() {
        std::unique_lock<std::mutex> l(mu_);cv_.wait(l,[&]{return error_||outstanding_<2;});
        if(error_) std::rethrow_exception(error_);
        ++queued_;++outstanding_;cv_.notify_all();
    }
    void drain() {
        std::unique_lock<std::mutex> l(mu_);cv_.wait(l,[&]{return error_||outstanding_==0;});
        if(error_) std::rethrow_exception(error_);
    }
};

// One stage of the chain: the model's layers and the link to the next stage.
class Stage {
public:
    explicit Stage(const Options & o) : o_(o) {
        model_ = make_model(o.kind, o.model, o.args);
        info_ = model_->info();
        require(o.lo >= 0 && o.lo < o.hi && o.hi <= info_.n_layer,
                "--layers " + std::to_string(o.lo) + ":" + std::to_string(o.hi) + " is outside 0:" + std::to_string(info_.n_layer));
        require(o.lo == 0 || model_->boundary_ok(o.lo), "a stage boundary cannot sit before layer " + std::to_string(o.lo));
        require(o.hi == info_.n_layer || model_->boundary_ok(o.hi), "a stage boundary cannot sit before layer " + std::to_string(o.hi));
        // --hidden-out on the last layer: its rows go back to a server holding only the output head
        last_ = o.hi == info_.n_layer && !o.hidden_out;
        o_.head = !(o.hi == info_.n_layer && o.hidden_out);
        o_.occurrence = o.id;
        const auto next_id = o.next.find('#');
        o_.successor = o.next.empty() ? "terminal" : next_id == std::string::npos ? "anonymous" : o.next.substr(next_id + 1);
        end_ = last_ || o.hidden_out;
        require(end_ == o.next.empty(), end_ ? "the stage that ends the chain has no --next" : "this stage needs --next HOST:PORT (layers after " + std::to_string(o.hi) + ")");
        require(o.first() || o.port > 0, "a later stage needs --port");
        const bool alone = o.first() && last_ && o.port == 0;
        require(alone || secret().size() >= 32, "chained stages need MOE_CLUSTER_KEY of at least 32 characters");
        require(alone || !info_.model_id.empty(), "chained stages need the model identity (e.g. moe: --model-id SHA256)");
        model_->load(o_);
        stats_routed_ = o.kind == "llama";
        if (const char * interval = std::getenv("ILLAMA_STAGE_STATS_MS")) {
            stats_interval_ms_ = std::clamp(std::stoi(interval), 0, 1000);
            stats_routed_ = false;
        }
        info_ = model_->info();
        limit = o.context;
        std::fprintf(stderr, "stage: %s layers %d-%d of %d loaded (%s)\n", info_.kind.c_str(), o.lo, o.hi - 1, info_.n_layer,
                     o.first() && last_ ? "single stage" : o.first() ? "first stage" : last_ ? "last stage" : "middle stage");
    }

    std::string placement_device() const { return model_->placement_device(); }
    void finish_load(size_t remaining=1) { model_->finish_load(remaining); }
    bool first() const { return o_.first(); }
    ~Stage() {
        try { emit_stats(true); } catch(...) {}
        if(kv_route_) kv_route_->interrupt();
        try {if(model_) model_->kv_finish();} catch(...) {}
    }
    bool last() const { return last_; }
    bool serves() const { return !o_.first() || o_.port > 0; }   ///< takes its steps from a previous peer
    bool chained() const { return sender_ != nullptr; }
    const ModelInfo & info() const { return info_; }
    const Options & options() const { return o_; }
    StageModel & model() { return *model_; }
    uint64_t recoveries() { return next_ ? next_->recoveries() : 0; }
    uint64_t handoff_bytes = 0;   ///< Handoff frames this stage sent (with frame headers)
    int limit = 0;                ///< the logical context

    MemoryCacheReply memory_cache_next(const MemoryCacheRequest& q) {
        if(!sender_)return {};
        if(!memory_cache_capable_) {
            Bytes b;net::put_string(b,memory_cache_probe);net::put_string(b,std::string(32,'0'));net::put(b,0);
            try{control(Kind::SavePrefix,b);}catch(const RequestError&){throw RequestError("Remote stage memory cache update is required");}
            memory_cache_capable_=true;
        }
        return memory_cache_reply(ask(Kind::MemoryCache,memory_cache_pack(q)));
    }
    bool memory_cache_capable_=false;
    /// Connect the next stage (retrying until the timeout: it may still be loading) and complete its handshake.
    void connect_next() {
        if (end_) return;
        const Address next = address(o_.next);
        const std::string & host = next.host;
        const int port = next.port;
        const int connect_budget = std::max(o_.timeout, 1800);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(connect_budget);
        for (;;) {
            try { next_ = std::make_unique<Socket>(Socket::resumable_connect(host, port, o_.timeout, secret())); break; }
            catch (const net::NetworkError &) {
                if (std::chrono::steady_clock::now() > deadline) throw std::runtime_error("next stage " + o_.next + " did not answer");
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }
        }
        Bytes h; net::put_string(h, secret()); net::put_string(h, info_.signature());
        net::put(h, (uint64_t) o_.hi); net::put(h, (uint64_t) o_.capacity); net::put(h, (uint64_t) limit);
        net::put_string(h, next.target);
        next_->send(Kind::Hello, h);
        expect_ready();   // an Error frame from the next stage throws its message here
        sender_ = std::make_unique<net::Sender>(*next_);
    }

    // ---- toward the next stage
    /// Send step's columns down the chain and run this stage's layers; the next stage's answer is collected by result().
    void send_step(const Step & st, std::vector<int32_t> & top) {
        if(coordinator_return_ && !st.want)drain_receipts();
        if (sender_) {
            Bytes b; net::put(b, (uint64_t) st.pos0); net::put(b, (uint64_t) st.n); net::put(b, (uint64_t) st.mode); net::put(b, (uint64_t) st.want);
            for (auto t : st.tokens) net::put(b, (uint64_t) t);
            net::put(b,st.image_positions.empty()?0:8);
            if(!st.image_positions.empty()) image_wire_write(b,st);
            sender_->send(Kind::StepData, std::move(b));
        }
        if(coordinator_return_&&st.want)return_receipts_.emplace_back(st.pos0,st.n);
        run(st, top);
    }
    /// A step that asks no tokens is not waited for: this stage computes the next one while the next stage computes
    /// this one.  Their (empty) results arrive in order and are collected before anything else is read.
    void overlap() { ++pending_; collect(1); }
    void collect(int keep = 0) {
        if(replies_) replies_->drain();
        while (pending_ > keep) {
            const Frame f = next_->receive();
            if(coordinator_return_ && f.kind==Kind::Result && !f.data.empty()){receipt(f);continue;}
            require(f.kind == Kind::Result && f.data.empty(), "expected empty step result"); --pending_;
        }
    }
    /// The next stage's answer to a step that asked `count` tokens.
    std::vector<int32_t> result(size_t count) {
        sender_->drain(); collect();
        if(count==0){const auto f=next_->receive();require(f.kind==Kind::Result&&f.data.empty(),"expected empty step result");return {};}
        return tokens(receive_result(), count);
    }
    std::vector<int32_t> tokens(const Bytes & r, size_t count) const {
        size_t at = 0; std::vector<int32_t> ids;
        for (size_t i = 0; i < count; ++i) {
            const auto t = net::get(r, at); require(t < (uint64_t) info_.vocab, "bad result token"); ids.push_back((int32_t) t);
        }
        net::end(r, at); return ids;
    }
    void receipt(const Frame & f) {
        require(f.kind==Kind::Result,"expected direct return receipt");size_t at=0;const auto pos=net::get(f.data,at),n=net::get(f.data,at);net::end(f.data,at);
        require(!return_receipts_.empty()&&return_receipts_.front()==std::make_pair((int)pos,(int)n),"direct token return receipt differs");return_receipts_.pop_front();
    }
    void drain_receipts(){while(!return_receipts_.empty())receipt(next_->receive());}
    void direct_return(const std::string & endpoint) {
        if(!sender_)return;
        const auto a=address(endpoint);std::random_device random;const char hex[]="0123456789abcdef";std::string channel;
        for(int i=0;i<32;++i)channel+=hex[random()&15];const std::string schema="stage-tokens/1";
        coordinator_return_=std::make_unique<Socket>(net::connect_route(a.host,a.port,o_.timeout,secret(),channel,schema,true));
        Bytes b;net::put_string(b,endpoint);net::put_string(b,channel);net::put_string(b,schema);net::put_string(b,"");net::put_string(b,"");
        control(Kind::RoutePlan,std::move(b));std::fprintf(stderr,"local-loop: terminal tokens return directly to the coordinator in this process\n");
    }
    Bytes receive_result() {
        if(!coordinator_return_){const Frame f=next_->receive();require(f.kind==Kind::Result,"expected Result");return f.data;}
        for(;;){auto got=Socket::receive_any({next_.get(),coordinator_return_.get()});if(got.first==0){receipt(got.second);continue;}require(got.second.kind==Kind::Result,"expected direct token result");return std::move(got.second.data);}
    }
    void flush() { if (sender_) sender_->flush(); }
    bool has_next() const { return (bool) sender_; }
    /// A command every later stage applies before answering Ready.
    void control(Kind k, Bytes b = {}) {
        if (!sender_) return;
        if (k == Kind::MoveExperts || k == Kind::SetLruPolicy) require_residency_control();
        collect(); drain_receipts(); sender_->send(k, std::move(b)); sender_->drain(); expect_ready();
    }
    void require_residency_control() {
        if (!sender_ || residency_control_capable_) return;
        // Older stages know SavePrefix and reject the intentionally invalid
        // predicted token without saving anything or ending the session.
        Bytes b;
        net::put_string(b, residency_control_probe);
        net::put_string(b, "");
        net::put(b, UINT64_MAX);
        try {
            control(Kind::SavePrefix, std::move(b));
        } catch (const RequestError &) {
            throw RequestError("분산 작업기의 가중치 이동·LRU 제어를 지원하려면 해당 illama 엔진을 업데이트하십시오.");
        }
        residency_control_capable_ = true;
    }
    /// A question the next stage answers with a Result.
    Bytes ask(Kind k, Bytes b = {}) {
        collect(); drain_receipts(); sender_->send(k, std::move(b)); sender_->drain(); const auto f=next_->receive();require(f.kind==Kind::Result,"expected control result");return f.data;
    }
    void quit() {
        if (!sender_) return;
        sender_->send(Kind::Quit, {}); sender_->flush();
    }
    /// After a failure: tell the later stages to stop, without waiting on a peer that may be gone (a resumable
    /// session would wait for it to come back).
    void abandon() {
        if (!sender_) return;
        try { sender_->send(Kind::Quit, {}); } catch (...) {}
        sender_.reset();
        try { next_->flush_for(2); } catch (...) {}
    }

    const std::string & id() const { return o_.id; }
    /// A later stage: the previous stage's connection and its Hello (the process's listener took them); check it
    /// matches, connect the next one, then serve until Quit.
    void serve(Socket & prev, const Frame & hello) {
        try { serve_steps(prev, hello); }
        catch (const std::exception & e) {
            if(kv_route_) kv_route_->interrupt();
            try {model_->kv_finish();} catch(...) {}
            replies_.reset();
            // a protocol or computation failure stops the chain: the stages' states may no longer agree
            const std::runtime_error tagged("layers " + std::to_string(o_.lo) + "-" + std::to_string(o_.hi - 1) + ": " + e.what());
            try { prev.send(Kind::Error, error_frame(tagged, false)); prev.flush_for(2); } catch (...) {}
            abandon();
            throw;
        }
    }

private:
    Options o_;
    std::unique_ptr<StageModel> model_;
    ModelInfo info_;
    bool last_ = false, end_ = false;
    bool residency_control_capable_ = false;
    std::unique_ptr<Socket> next_;
    std::unique_ptr<net::Sender> sender_;
    std::unique_ptr<ResultQueue> replies_;
    std::unique_ptr<Socket> result_route_;
    std::unique_ptr<Socket> kv_route_;
    std::unique_ptr<Socket> coordinator_return_;
    std::deque<std::pair<int,int>> return_receipts_;
    uint64_t direct_result_bytes_=0;
    uint64_t direct_kv_bytes_=0;
    int stats_interval_ms_ = 0;
    bool stats_routed_ = false;
    bool stats_dirty_ = false, stats_fused_ = false;
    std::chrono::steady_clock::time_point stats_at_ {};
    void emit_stats(bool force = false) {
        if (!stats_dirty_) return;
        const auto now = std::chrono::steady_clock::now();
        if (!force && std::chrono::duration_cast<std::chrono::milliseconds>(now-stats_at_).count() < stats_interval_ms_) return;
        static std::mutex out;
        std::lock_guard<std::mutex> lock(out);
        std::cout << "{\"event\":\"stage\",\"layers\":[" << o_.lo << "," << o_.hi << "],\"ms\":" << model_->busy_ms()
                  << ",\"tokens\":" << model_->busy_tokens() << ",\"fused_truncate\":" << (stats_fused_ ? "true" : "false") << "}" << std::endl;
        stats_dirty_ = false;
        stats_at_ = now;
    }
    int pending_ = 0;
    bool kv_on_ = false;        ///< a server's draft reads the KV of some layers (KvLayers)
    bool kv_pull_ = false;
    uint64_t kv_sync_id_ = 0;
    std::vector<int> kv_owned_;
    Bytes kv_given_, kv_own_;   ///< the stage ending the chain: the step's KvRows entries of the earlier stages, its own

    void expect_ready() { const Frame f = next_->receive(); require(f.kind == Kind::Ready && f.data.empty(), "expected Ready"); }
    void send_result(Socket & prev,const Step & st,Bytes rows) {
        if(result_route_ && st.want) {
            direct_result_bytes_+=rows.size();result_route_->send(Kind::Result,std::move(rows));
            Bytes receipt;net::put(receipt,(uint64_t)st.pos0);net::put(receipt,(uint64_t)st.n);
            prev.send(Kind::Result,std::move(receipt));
        } else prev.send(Kind::Result,std::move(rows));
    }

    void serve_steps(Socket & prev, const Frame & h) {
        require(h.kind == Kind::Hello, "expected the stage handshake");
        size_t at = 0;
        const auto key = net::get_string(h.data, at), sig = net::get_string(h.data, at);
        const auto prev_hi = net::get(h.data, at), capacity = net::get(h.data, at), context = net::get(h.data, at);
        if (at < h.data.size()) net::get_string(h.data, at);   // the target: the listener chose this stage by it
        net::end(h.data, at);
        require(constant_equal(key, secret()), "authentication rejected");
        // mixing (the model's --mix): other files, even other architectures, may sit before this stage; what does not fit
        // shows when it runs (a hidden width that differs, a token outside a vocabulary)
        if (sig != info_.signature()) {
            require(model_->mixing(), "model/configuration mismatch: the previous stage runs " + sig + ", this one " + info_.signature());
            std::fprintf(stderr, "stage: mixing models: the previous stage runs %s, this one %s\n", sig.c_str(), info_.signature().c_str());
        }
        if (prev_hi != (uint64_t) o_.lo) {
            require(model_->mixing(), "layer gap or overlap: the previous stage ends before layer " + std::to_string(prev_hi) +
                    ", this stage starts at " + std::to_string(o_.lo));
            std::fprintf(stderr, "stage: mixing models: the previous stage ends before its layer %llu, this one starts at its layer %d\n",
                         (unsigned long long) prev_hi, o_.lo);
        }
        require(capacity == (uint64_t) o_.capacity, "context capacity differs: " + std::to_string(capacity) + " vs " + std::to_string(o_.capacity));
        require(context >= 1 && context <= (uint64_t) o_.capacity, "invalid context");
        limit = (int) context;
        connect_next();
        if(sender_) replies_=std::make_unique<ResultQueue>(*next_,prev);
        prev.send(Kind::Ready, {});
        std::fprintf(stderr, "stage: chain connected (layers %d-%d)\n", o_.lo, o_.hi - 1);
        int position = 0, snap = -1;
        auto relay_request = [&](auto && local) {   // a failure that changed nothing goes back as a recoverable error
            try { local(); return true; }
            catch (const RequestError & e) { prev.send(Kind::Error, error_frame(e, true)); return false; }
        };
        for (;;) {
            const Frame f = prev.receive(); at = 0;
            if (f.kind != Kind::Step && f.kind != Kind::StepData) emit_stats(true);
            if(f.kind!=Kind::Step && f.kind!=Kind::StepData && replies_) replies_->drain();
            if (f.kind == Kind::Quit) {
                require(f.data.empty(), "quit payload");model_->kv_finish();quit();
                if(result_route_) {result_route_->send(Kind::Quit,{});result_route_->flush_for(2);}
                if(kv_route_) {kv_route_->send(Kind::Quit,{});kv_route_->flush_for(2);}
                if(sender_) sender_->flush();prev.flush_for(2);
                auto shared=prev.shared_counts();
                for(auto * peer:{next_.get(),result_route_.get(),kv_route_.get()}) if(peer) {
                    const auto n=peer->shared_counts();shared.first+=n.first;shared.second+=n.second;
                }
                auto process_local=prev.local_counts();
                for(auto * peer:{next_.get(),result_route_.get(),kv_route_.get()})if(peer){auto n=peer->local_counts();process_local.first+=n.first;process_local.second+=n.second;}
                const auto kv_metrics=model_->kv_metrics();
                std::cout<<"{\"event\":\"transport\",\"layers\":["<<o_.lo<<","<<o_.hi<<"],\"direct_result_bytes\":"<<direct_result_bytes_<<",\"direct_kv_bytes\":"<<direct_kv_bytes_
                         <<",\"local_shared_wire_bytes_sent\":"<<shared.first<<",\"local_shared_wire_bytes_received\":"<<shared.second
                         <<",\"process_local_bytes_sent\":"<<process_local.first<<",\"process_local_bytes_received\":"<<process_local.second
                         <<",\"kv_retained_bytes\":"<<model_->kv_retained_bytes()<<",\"kv_discarded_bytes\":"<<model_->kv_discarded_bytes()
                         <<",\"kv_readback_calls\":"<<kv_metrics.readback_calls<<",\"kv_readback_waits\":"<<kv_metrics.readback_waits
                         <<",\"kv_buffer_allocations\":"<<kv_metrics.buffer_allocations<<",\"kv_pinned_capacity\":"<<kv_metrics.pinned_capacity
                         <<",\"kv_async_readbacks\":"<<kv_metrics.async_readbacks<<",\"kv_async_bytes\":"<<kv_metrics.async_bytes
                         <<",\"kv_streamed_parts\":"<<kv_metrics.streamed_parts<<",\"kv_queued_during_forward\":"<<kv_metrics.queued_during_forward<<"}"<<std::endl;
                return;
            }
            if(f.kind==Kind::RoutePlan) {
                const auto endpoint=net::get_string(f.data,at),channel=net::get_string(f.data,at),schema=net::get_string(f.data,at);
                std::string kv_channel,kv_schema;
                if(at<f.data.size()) {kv_channel=net::get_string(f.data,at);kv_schema=net::get_string(f.data,at);}
                net::end(f.data,at);require(position==0 && snap<0,"return route changes require an empty context");
                if (stats_routed_) stats_interval_ms_ = 100;
                control(Kind::RoutePlan,f.data);
                if(end_) {
                    const auto sink=address(endpoint);
                    result_route_=std::make_unique<Socket>(net::connect_route(sink.host,sink.port,o_.timeout,secret(),channel,schema,false));
                }
                if(!kv_channel.empty()) {
                    kv_pull_=kv_schema.rfind("stage-kv/2|",0)==0;
                    require(kv_on_ && (kv_pull_ || kv_schema.rfind("stage-kv/1|",0)==0),"unexpected direct KV route");
                    const auto sink=address(endpoint);
                    kv_route_=std::make_unique<Socket>(net::connect_route(sink.host,sink.port,o_.timeout,secret(),kv_channel,kv_schema,false));
                    model_->kv_stream([this](KvChunk chunk){
                        Bytes b;if(kv_pull_) net::put(b,0);net::put(b,(uint64_t)chunk.pos0);net::put(b,(uint64_t)chunk.n);
                        b.insert(b.end(),chunk.data.begin(),chunk.data.end());
                        direct_kv_bytes_+=b.size();kv_route_->send(Kind::KvRows,std::move(b));
                    },[this](const std::string & message){kv_route_->send(Kind::Error,error_frame(std::runtime_error(message),false));});
                }
                prev.send(Kind::Ready,{});continue;
            }
            if(f.kind==Kind::KvSync) {
                const auto id=net::get(f.data,at),keep=net::get(f.data,at);net::end(f.data,at);
                require(kv_route_ && kv_pull_ && id>kv_sync_id_ && keep<=(uint64_t)position,"invalid retained KV request");
                kv_sync_id_=id;
                if(sender_) {collect();sender_->send(Kind::KvSync,f.data);}
                for(auto & chunk:model_->kv_retained((int)keep)) {
                    require(chunk.pos0>=0 && chunk.n>0 && (uint64_t)chunk.pos0+chunk.n<=keep,"retained KV outside the accepted prefix");
                    Bytes b;net::put(b,id);net::put(b,(uint64_t)chunk.pos0);net::put(b,(uint64_t)chunk.n);
                    b.insert(b.end(),chunk.data.begin(),chunk.data.end());direct_kv_bytes_+=b.size();kv_route_->send(Kind::KvRows,std::move(b));
                }
                if(!kv_owned_.empty()) {
                    Bytes done;net::put(done,id);net::put(done,keep);net::put(done,0);net::put(done,kv_owned_.size());
                    for(int il:kv_owned_) net::put(done,(uint64_t)il);
                    kv_route_->send(Kind::KvRows,std::move(done));
                }
                if(sender_) {sender_->drain();expect_ready();}
                prev.send(Kind::Ready,{});continue;
            }
            if (f.kind == Kind::Reset) {
                require(f.data.empty(), "reset payload"); control(Kind::Reset); model_->reset(); position = 0; snap = -1; prev.send(Kind::Ready, {}); continue;
            }
            if (f.kind == Kind::Context) {
                const auto value = net::get(f.data, at); net::end(f.data, at);
                require(value >= (uint64_t) std::max(1, position) && value <= (uint64_t) o_.capacity, "context cannot discard existing state");
                Bytes b; net::put(b, value); control(Kind::Context, std::move(b)); limit = (int) value; prev.send(Kind::Ready, {}); continue;
            }
            if (f.kind == Kind::Memory) {
                const auto target = f.data.empty() ? (uint64_t) position : net::get(f.data, at); net::end(f.data, at);
                require(target >= (uint64_t) position && target <= (uint64_t) limit, "invalid prefill memory horizon");
                uint64_t cap = (uint64_t) std::max(1, std::min(o_.batch, model_->memory_batch((int) target)));
                if (sender_) { Bytes b; net::put(b, target); const Bytes r = ask(Kind::Memory, std::move(b)); size_t p = 0; cap = std::min(cap, net::get(r, p)); net::end(r, p); }
                Bytes b; net::put(b, cap); prev.send(Kind::Result, b); continue;
            }
            if (f.kind == Kind::KvLayers) {
                // a server's draft reads the KV of these layers: this stage gives what it holds, the later stages the rest
                const auto n = net::get(f.data, at);
                require(n <= 64, "too many KV layers");
                std::vector<int> layers;
                for (uint64_t i = 0; i < n; ++i) {
                    const auto il = net::get(f.data, at);
                    require(il < (uint64_t) info_.n_layer, "a KV layer outside the model");
                    layers.push_back((int) il);
                }
                net::end(f.data, at);
                require(std::set<int>(layers.begin(),layers.end()).size()==layers.size(),"duplicate KV layer");
                const auto rest = model_->kv_out(layers);
                kv_owned_.clear();
                for(int il:layers) if(std::find(rest.begin(),rest.end(),il)==rest.end()) kv_owned_.push_back(il);
                if (sender_) {
                    Bytes b; net::put(b, rest.size()); for (int il : rest) net::put(b, (uint64_t) il);
                    control(Kind::KvLayers, std::move(b));
                } else if (!rest.empty()) {
                    std::string list;
                    for (int il : rest) list += (list.empty() ? "" : ", ") + std::to_string(il);
                    throw std::runtime_error("the server's draft reads the KV of layer " + list + ", which no stage holds");
                }
                kv_on_ = true;
                prev.send(Kind::Ready, {}); continue;
            }
            if (f.kind == Kind::Truncate) {
                // drop every column from `to` on (a server reusing a cached prefix)
                const auto to = net::get(f.data, at); net::end(f.data, at);
                require(snap < 0 && to <= (uint64_t) position, "invalid truncation");
                if (!relay_request([&] { model_->truncate((int) to); })) continue;
                Bytes b; net::put(b, to); control(Kind::Truncate, std::move(b)); position = (int) to; prev.send(Kind::Ready, {}); continue;
            }
            if (f.kind == Kind::Snapshot) {
                const auto n = net::get(f.data, at); net::end(f.data, at);
                require(n >= 1 && n <= (uint64_t) o_.batch, "invalid trial size");
                Bytes b; net::put(b, n); control(Kind::Snapshot, std::move(b)); model_->snapshot((int) n); snap = position; prev.send(Kind::Ready, {}); continue;
            }
            if (f.kind == Kind::Rollback || f.kind == Kind::Commit) {
                int keep=0;if(f.kind==Kind::Commit && !f.data.empty()) {const auto v=net::get(f.data,at);require(v>0 && v<=(uint64_t)(position-snap) && model_->prefix_commit_enabled(),"invalid prefix commit");keep=(int)v;}
                net::end(f.data, at); require(snap >= 0, "no speculative round");
                control(f.kind,f.data);
                if (f.kind == Kind::Rollback) { model_->restore(); position = snap; }
                else if(keep) {model_->commit_prefix(keep);position=snap+keep;}
                else model_->commit();
                snap = -1; prev.send(Kind::Ready, {}); continue;
            }
            if (f.kind == Kind::Draft) {
                require(f.data.size() <= 1024*1024,"draft input limit");
                if (sender_) { prev.send(Kind::Result, ask(Kind::Draft,std::move(f.data))); continue; }
                model_->set_draft_request(f.data);
                const auto d = model_->drafts();
                Bytes b; net::put(b, d.size());
                for (const auto & x : d) { net::put(b, (uint64_t) x.id); net::put(b, std::bit_cast<uint32_t>(x.confidence)); }
                prev.send(Kind::Result, b); continue;
            }
            if(f.kind==Kind::MemoryCache) {
                require(snap<0,"memory snapshot during speculation");MemoryCacheReply report;
                const auto request=memory_cache_unpack(f.data);
                if(!relay_request([&]{
                    // Validate every stage before the separate restore pass writes any state.
                    try {
                    auto own=model_->memory_cache(request);
                    if(sender_){auto next=memory_cache_reply(ask(Kind::MemoryCache,f.data));report.insert(report.end(),next.begin(),next.end());}
                    report.insert(report.begin(),own);
                    if(request.action=="restore"){position=own.tokens;limit=own.context;snap=-1;}
                    }catch(const std::exception& e){if(request.action=="restore")throw std::runtime_error(std::string("partial distributed restore: ")+e.what());throw;}
                }))continue;
                prev.send(Kind::Result,memory_cache_pack(report));continue;
            }
            if (f.kind == Kind::SetLruPolicy) {
                const int win = (int) net::get(f.data, at);
                const int min_miss = (int) net::get(f.data, at);
                const bool cpu_first = at < f.data.size() ? (net::get(f.data, at) != 0) : true;
                net::end(f.data, at);
                if (!relay_request([&] {
                    control(Kind::SetLruPolicy, f.data);
                    model_->set_lru_policy(win, min_miss, cpu_first);
                })) continue;
                prev.send(Kind::Ready, {}); continue;
            }
            if (f.kind == Kind::MoveExperts) {
                const int layer = (int) net::get(f.data, at);
                const int target = (int) net::get(f.data, at);
                const uint64_t count = net::get(f.data, at);
                require(count <= 1024, "too many experts");
                std::vector<int32_t> ids((size_t) count);
                for (uint64_t i = 0; i < count; ++i) ids[(size_t) i] = (int32_t) net::get(f.data, at);
                net::end(f.data, at);
                if (!relay_request([&] {
                    if (model_->owns_layer(layer)) {
                        change_expert_residency(*model_, layer, target, ids);
                    } else if (sender_) {
                        control(Kind::MoveExperts, f.data);
                    } else {
                        throw RequestError("요청한 레이어를 담당하는 스테이지가 없습니다.");
                    }
                })) continue;
                prev.send(Kind::Ready, {}); continue;
            }
            if (f.kind == Kind::SavePrefix || f.kind == Kind::LoadPrefix) {
                require(snap < 0, "prefix operation during speculation");
                const auto name = net::get_string(f.data, at), stamp = net::get_string(f.data, at);
                const int predicted = f.kind == Kind::SavePrefix ? (int) (int64_t) net::get(f.data, at) : -1;
                net::end(f.data, at);
                if (f.kind == Kind::SavePrefix && name == residency_control_probe) {
                    if (!relay_request([&] { require_residency_control(); })) continue;
                    prev.send(Kind::Ready, {});
                    continue;
                }
                if(f.kind==Kind::SavePrefix&&name==memory_cache_probe){
                    if(!relay_request([&]{MemoryCacheRequest ping;ping.action="ping";ping.name="probe";model_->memory_cache(ping);control(Kind::SavePrefix,f.data);}))continue;
                    prev.send(Kind::Ready,{});continue;
                }
                if (f.kind == Kind::SavePrefix) {
                    // the later stages first; then this one (a failure here leaves files of a save nothing loads)
                    if (!relay_request([&] { control(Kind::SavePrefix, f.data); })) continue;
                    if (!relay_request([&] { model_->save_prefix(name, PrefixMeta{stamp, {}, limit, predicted}); })) continue;
                } else {
                    PrefixMeta meta;
                    if (!relay_request([&] { meta = model_->check_prefix(name, stamp); })) continue;
                    if (!relay_request([&] { control(Kind::LoadPrefix, f.data); })) continue;
                    model_->load_prefix();   // a failure while restoring may have changed state: it stays fatal
                    position = (int) meta.history.size(); limit = meta.limit;
                }
                prev.send(Kind::Ready, {}); continue;
            }
            require(f.kind == Kind::Step || f.kind == Kind::StepData, "expected step");
            Step st;
            const auto pos0=net::get(f.data,at);
            require(pos0<=(uint64_t)limit,"step position outside context");
            st.pos0 = (int) pos0;
            const auto count = net::get(f.data, at), mode = net::get(f.data, at), want = net::get(f.data, at);
            require(st.pos0 >= 0 && count >= 1 && count <= (uint64_t) o_.batch && st.pos0 <= limit && count <= (uint64_t) (limit - st.pos0), "step position/size rejected");
            require(want <= 3 && mode <= 255, "bad step flags");
            require((want == 3) <= (!last_), "want 3 asks for the output rows of a stage before the last");
            st.n = (int) count; st.mode = (int) mode; st.want = (int) want;
            for (uint64_t i = 0; i < count; ++i) {
                const auto t = net::get(f.data, at);
                require(t < (uint64_t) info_.vocab, "token " + std::to_string(t) + " is outside this stage's vocabulary of " + std::to_string(info_.vocab));
                st.tokens.push_back((int32_t) t);
            }
            const size_t flags_at=at;
            const uint64_t flags=f.kind==Kind::StepData?net::get(f.data,at):0;
            require((flags&~15ull)==0,"bad step input flags");
            if(flags&8) image_wire_read(f.data,at,st);
            st.defer_kv=(flags&4)!=0;
            require(!st.defer_kv || (kv_pull_ && kv_route_ && model_->can_defer_kv()),"this stage cannot defer KV");
            net::end(f.data, at);
            if(!st.want && replies_) replies_->drain();
            if(flags&2) {
                if(replies_) replies_->drain();
                require(snap<0 && st.pos0<=position,"invalid fused truncation");
                model_->truncate(st.pos0);position=st.pos0;
            }
            require(st.pos0==position,"step position rejected");
            if (sender_) {
                if(f.kind==Kind::StepData) {
                    Bytes b=f.data;
                    for(size_t i=flags_at;i<flags_at+8;++i) b[i]=0;
                    b[flags_at]=(uint8_t)(flags&14);
                    sender_->send(Kind::StepData,std::move(b));
                } else sender_->send(Kind::Step,f.data);
            }
            model_->begin(st);
            for (bool handoff = false;!(flags&1);) {
                Frame part = prev.receive();
                if (part.kind == Kind::Patch) {
                    size_t p = 0; const auto layer = net::get(part.data, p);
                    require(layer < (uint64_t) info_.n_layer, "patch of a layer outside the model");
                    const bool here = model_->side_here((int) layer), after = sender_ && model_->side_after((int) layer);
                    require(here || after, "unexpected or duplicate cache patch");
                    if (here && after) { sender_->send(Kind::Patch, part.data); model_->side(part.data); }
                    else if (after) sender_->send(Kind::Patch, std::move(part.data));
                    else model_->side(part.data);
                } else if (part.kind == Kind::KvRows) {
                    require(kv_on_ && !kv_route_, "unexpected KV rows");
                    if (sender_) sender_->send(Kind::KvRows, std::move(part.data));
                    else kv_given_.insert(kv_given_.end(), part.data.begin(), part.data.end());
                } else if (part.kind == Kind::Handoff || part.kind==Kind::HandoffEnd) {
                    require(!handoff, "duplicate handoff");
                    require(part.data.size() == (size_t) st.n * info_.handoff_bytes, "the previous stage sent " +
                            std::to_string(part.data.size() / std::max(1, st.n)) + " bytes per column, this one takes " +
                            std::to_string(info_.handoff_bytes) + " (models of different hidden widths cannot be chained)");
                    model_->handoff(std::move(part.data)); handoff = true;
                    if(part.kind==Kind::HandoffEnd) break;
                } else {
                    require(part.kind == Kind::StepEnd && part.data.empty(), "expected StepEnd"); break;
                }
            }
            model_->inputs_done(st);
            std::vector<int32_t> top;
            Bytes rows = run(st, top);
            stats_dirty_ = true;
            stats_fused_ = (flags & 2) != 0;
            if (!stats_interval_ms_) emit_stats(true);
            position += st.n;
            if (last_) {
                require(top.size() == (st.want == 2 ? (size_t) st.n : st.want ? 1u : 0u), "the model returned the wrong number of tokens");
                Bytes b; for (auto t : top) net::put(b, (uint64_t) t);
                send_result(prev,st,std::move(b));
            } else if (end_) {
                require(st.want == 0 || st.want == 3, "the stage ending the chain early returns output rows (want 3), not tokens");
                require(st.want == 0 || rows.size() == (size_t) st.n * info_.handoff_bytes, "the model gave no output rows");
                if (kv_on_ && !kv_route_ && st.want) {
                    // the rows, then every stage's KV rows of the step
                    Bytes r; net::put(r, rows.size());
                    r.insert(r.end(), rows.begin(), rows.end());
                    r.insert(r.end(), kv_given_.begin(), kv_given_.end());
                    r.insert(r.end(), kv_own_.begin(), kv_own_.end());
                    rows = std::move(r);
                }
                kv_given_.clear(); kv_own_.clear();
                send_result(prev,st,st.want?std::move(rows):Bytes{});
            } else if (st.want == 0) { prev.send(Kind::Result, {}); overlap(); }
            else {
                if(pending_) collect();
                replies_->push();
            }
            // Native coordinators keep per-step statistics for their done event.
            emit_stats();
        }
    }
    // this stage's layers, then its Handoff and the end of the step for the next stage (the Step frame went ahead);
    // without a next stage, the output rows (a chain ending before the last layer)
    Bytes run(const Step & st, std::vector<int32_t> & top) {
        Bytes h;
        model_->image_input(st);
        model_->forward(st, sender_.get(), h, top);
        kv_own_ = kv_on_ ? model_->kv_rows() : Bytes{};
        if (sender_) {
            if (!kv_route_ && !kv_own_.empty()) { handoff_bytes += kv_own_.size() + 24; sender_->send(Kind::KvRows, std::move(kv_own_)); kv_own_.clear(); }
            if (!h.empty()) { handoff_bytes += h.size() + 24; sender_->send(Kind::HandoffEnd, std::move(h)); }
            else sender_->send(Kind::StepEnd, {});
        }
        if(kv_route_ && !kv_own_.empty()) {
            Bytes b;if(kv_pull_) net::put(b,0);net::put(b,(uint64_t)st.pos0);net::put(b,(uint64_t)st.n);
            b.insert(b.end(),kv_own_.begin(),kv_own_.end());kv_own_.clear();
            direct_kv_bytes_+=b.size();kv_route_->send(Kind::KvRows,std::move(b));
        }
        if(sender_) return {};
        return h;
    }
};

// The first stage's command loop: the ds41 front's coordinator (moe_cluster.cpp), over the chain.
class Coordinator {
    Stage & s_;
    StageModel & m_;
public:
    int position = 0, predicted = -1, snap = -1;
    uint64_t spec_rounds = 0, spec_proposed = 0, spec_accepted = 0, draft_input_bytes = 0;
    int draft_width = 1, draft_cooldown = 0;
    illama::moe::AutoBatch auto_batch;
    int prefill_batch = 0, prefill_memory_cap = 0;
    std::vector<int> history;
    ImageRAM images;
    std::vector<int32_t> row_predictions;
    double accepted_ewma = 0.5;
    struct Arm {
        int rounds=0, cooldown=0, width=5;
        double acceptance=.5, proposal_ms=0, work_ms=0, mean_proposed=1;
        double score(int n, double baseline) const {
            if (n <= 0) return 0;
            const double length=rounds?std::min((double)n,mean_proposed):(double)n;
            const double kept=1+length*acceptance;
            const double work=length+1+(1-acceptance)*kept;
            return kept/std::max(.001,proposal_ms+(work_ms>0?work_ms:baseline)*work);
        }
    } lookup_arm, dspark_arm;
    uint64_t hybrid_decisions=0;
    double single_ms=1; // replaced by actual no-draft decode wall time
    void reset_hybrid() { lookup_arm=Arm{};dspark_arm=Arm{};lookup_arm.width=dspark_arm.width=o().draft_max;hybrid_decisions=0;single_ms=1; }

    explicit Coordinator(Stage & s) : s_(s), m_(s.model()), draft_width(s.options().draft_max) { reset_hybrid(); }
    const Settings & o() const { return s_.options(); }
    int limit() const { return s_.limit; }
    uint64_t sent_bytes() const { return m_.side_bytes() + s_.handoff_bytes + draft_input_bytes; }

    void reset() { s_.control(Kind::Reset); m_.reset(); position = 0; predicted = -1; history.clear(); snap = -1; if(o().speculation=="hybrid")reset_hybrid(); }
    void context(int n) {
        require(n >= std::max(1, position) && n <= o().capacity, "context must retain current tokens and fit reserved capacity");
        Bytes b; net::put(b, (uint64_t) n); s_.control(Kind::Context, std::move(b)); s_.limit = n;
    }
    void step(const std::vector<int32_t> & tids, bool prefix, int want, bool overlap = false) {
        const int n = (int) tids.size();
        require(n >= 1 && n <= o().batch && n <= limit() - position, "context limit reached");
        Step st{position, n, prefix ? 1 : 0, want, tids};
        images.slice(st);
        std::vector<int32_t> top;
        s_.send_step(st, top);
        if (s_.chained()) {
            if (overlap && !want) s_.overlap();
            else { row_predictions = s_.result(want == 2 ? n : want ? 1 : 0); if (want) predicted = row_predictions.back(); }
        } else if (want) { row_predictions = top; predicted = row_predictions.back(); }
        history.insert(history.end(), tids.begin(), tids.end());
        position += n;
    }
    void prompt(const std::vector<int32_t> & tids, bool fresh) {
        require(!tids.empty() && tids.size() <= (size_t) (limit() - (fresh ? 0 : position)), "prompt exceeds context");
        for (int t : tids) require(t >= 0 && t < s_.info().vocab, "token outside vocabulary");
        if (fresh) reset();
        const auto began = std::chrono::steady_clock::now();
        const auto recovery_before = s_.recoveries();
        const int sample_key = illama::moe::AutoBatch::key((int) tids.size(), position, fresh);
        int effective = o().batch;
        prefill_memory_cap = o().batch;
        if (o().batch_auto) {
            prefill_memory_cap = std::max(1, std::min(o().batch, m_.memory_batch(position + (int) tids.size())));
            if (s_.chained()) {
                Bytes budget; net::put(budget, (uint64_t) (position + tids.size()));
                const Bytes r = s_.ask(Kind::Memory, std::move(budget));
                size_t at = 0; const auto cap = net::get(r, at); net::end(r, at);
                require(cap >= 1 && cap <= (uint64_t) o().batch, "invalid memory batch cap");
                prefill_memory_cap = std::min(prefill_memory_cap, (int) cap);
            }
            effective = auto_batch.choose(sample_key, o().batch, o().span, (int) tids.size(), prefill_memory_cap);
        }
        prefill_batch = effective;
        // One boundary for this request; every stage computes the same chunks (each Step carries its count).
        const int raw_cut = m_.prefix_columns((int) tids.size(), fresh);
        const int cut = raw_cut / effective * effective;
        const char * no_ov_env = std::getenv("ILLAMA_CLUSTER_NO_OVERLAP");
        const bool overlap = !(no_ov_env && no_ov_env[0] == '1');
        auto reported = began;
        for (int p = 0; p < (int) tids.size();) {
            const bool prefix = p < cut;
            const int endpos = prefix ? cut : (int) tids.size();
            const int n = std::min(effective, endpos - p);
            std::vector<int32_t> chunk(tids.begin() + p, tids.begin() + p + n);
            const int want = (!prefix && m_.every_column()) ? 2 : (p + n == (int) tids.size() ? 1 : 0);
            step(chunk, prefix, want, overlap); p += n;
            // overlap keeps at most the current chunk pending; count acknowledged chunks only.
            const int completed = p - (s_.chained() && overlap && !want ? n : 0);
            const auto tick = std::chrono::steady_clock::now();
            if (completed > 0 && std::chrono::duration<double, std::milli>(tick - reported).count() >= 500.0) {
                reported = tick;
                std::cout << "{\"event\":\"progress\",\"command\":\"" << (fresh ? "prompt" : "append")
                          << "\",\"processed_tokens\":" << completed << ",\"ms\":"
                          << std::chrono::duration<double, std::milli>(tick - began).count() << "}" << std::endl;
            }
        }
        if (o().batch_auto) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
            if (s_.recoveries() == recovery_before) auto_batch.observe(sample_key, effective, (int) tids.size(), ms);
            std::fprintf(stderr, "cluster: auto batch=%d maximum=%d memory_cap=%d tokens=%zu ms=%.3f\n", effective, o().batch, prefill_memory_cap, tids.size(), ms);
        }
    }
    void transaction(Kind k, int n = 0) {
        Bytes b; if (k == Kind::Snapshot) net::put(b, (uint64_t) n);
        s_.control(k, b);
        if (k == Kind::Snapshot) { m_.snapshot(n); snap = position; }
        else if (k == Kind::Rollback) { m_.restore(); history.resize((size_t) snap); snap = -1; }
        else { m_.commit(); snap = -1; }
    }
    std::vector<int32_t> drafts(int maximum, const std::string & method = "") {
        std::vector<int32_t> out;
        if ((method.empty()?o().speculation:method) == "dspark") {
            std::vector<Draft> d;
            if (s_.chained()) {
                Bytes input=m_.draft_request(predicted);draft_input_bytes+=input.size();
                const Bytes r = s_.ask(Kind::Draft,std::move(input));
                size_t at = 0; const auto count = net::get(r, at); require(count <= 5, "too many drafts");
                for (size_t i = 0; i < count; ++i) {
                    const auto id = net::get(r, at), bits = net::get(r, at);
                    require(id < (uint64_t) s_.info().vocab && bits <= UINT32_MAX, "invalid draft");
                    d.push_back({(int) id, std::bit_cast<float>((uint32_t) bits)});
                }
                net::end(r, at);
            } else d = m_.drafts();
            for (int i = 0; i < std::min(maximum, (int) d.size()); ++i) {
                const float p = 1.0f / (1.0f + std::exp(-d[(size_t) i].confidence));
                if (!std::isfinite(p) || p < o().draft_confidence) break;
                out.push_back(d[(size_t) i].id);
            }
            return out;
        }
        // Copy speculation needs no extra model: match recent accepted context plus the known next token, then
        // propose its prior continuation.
        auto query = history; query.push_back(predicted);
        for (int width = std::min(8, (int) query.size()); width >= 2 && out.empty(); --width)
            for (int i = (int) history.size() - width - 1; i >= 0; --i) {
                if (std::equal(query.end() - width, query.end(), history.begin() + i)) {
                    for (int j = i + width; j < (int) history.size() && (int) out.size() < maximum; ++j) out.push_back(history[(size_t) j]);
                    break;
                }
            }
        return out;
    }
    // Every draft column as an ordinary one-token decode step (the same graphs and quantisation as decode), queued
    // without waiting for each result so the stages overlap.
    void pipeline_trial(const std::vector<int32_t> & trial) {
        std::vector<int32_t> answers;
        if (!s_.chained()) { for (int t : trial) { step({t}, false, 1); answers.push_back(predicted); } row_predictions = std::move(answers); return; }
        for (int t : trial) {
            std::vector<int32_t> none;
            s_.send_step(Step{position, 1, 0, 1, {t}}, none);
            history.push_back(t); ++position;
        }
        s_.flush(); s_.collect();
        for (size_t i = 0; i < trial.size(); ++i) answers.push_back(s_.tokens(s_.receive_result(), 1)[0]);
        row_predictions = std::move(answers); predicted = row_predictions.back();
    }
    int verify(const std::vector<int32_t> & proposals, double proposal_ms = 0, const std::string & method = "") {
        const auto began = std::chrono::steady_clock::now();
        require(predicted >= 0 && !proposals.empty() && proposals.size() < (size_t) o().batch && proposals.size() + 1 <= (size_t) (limit() - position),
                "invalid draft block or context capacity");
        const int old_position = position, first = predicted, eos = s_.info().eos;
        std::vector<int32_t> trial{first}; trial.insert(trial.end(), proposals.begin(), proposals.end());
        transaction(Kind::Snapshot, (int) trial.size()); pipeline_trial(trial);
        int accepted = 0; while (accepted < (int) proposals.size() && proposals[(size_t) accepted] == row_predictions[(size_t) accepted] && trial[(size_t) accepted] != eos) ++accepted;
        int keep = accepted + 1; for (int i = 0; i < keep; ++i) if (trial[(size_t) i] == eos) { keep = i + 1; accepted = i; break; }
        const int bonus = row_predictions[(size_t) keep - 1];
        if (keep == (int) trial.size()) transaction(Kind::Commit);
        else if(m_.prefix_commit_enabled()) {
            Bytes b;net::put(b,(uint64_t)keep);s_.control(Kind::Commit,b);m_.commit_prefix(keep);
            history.resize((size_t)old_position+keep);position=old_position+keep;predicted=bonus;snap=-1;
        } else {
            transaction(Kind::Rollback); position = old_position; predicted = first;
            for (int i = 0; i < keep; ++i) step({trial[(size_t) i]}, false, 1);
        }
        if (keep == (int) trial.size()) predicted = bonus;
        ++spec_rounds; spec_proposed += proposals.size(); spec_accepted += accepted;
        const double verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
        if (o().speculation=="hybrid") {
            Arm & arm=method=="lookup"?lookup_arm:dspark_arm;
            const double weight=arm.rounds? .25:1.0;
            arm.acceptance=(1-weight)*arm.acceptance+weight*(double)accepted/proposals.size();
            arm.proposal_ms=(1-weight)*arm.proposal_ms+weight*proposal_ms;
            arm.mean_proposed=(1-weight)*arm.mean_proposed+weight*proposals.size();
            const double work=proposals.size()+1+(keep<(int)trial.size() && !m_.prefix_commit_enabled()?keep:0);
            arm.work_ms=(1-weight)*arm.work_ms+weight*verify_ms/work;
            ++arm.rounds;
            if(accepted==(int)proposals.size())arm.width=std::min(o().draft_max,arm.width+1);
            else if(arm.acceptance<.5)arm.width=std::max(1,arm.width-1);
            if(accepted==0)arm.cooldown=8;
        } else {
            accepted_ewma = 0.75 * accepted_ewma + 0.25 * (double) accepted / proposals.size();
            if (accepted == (int) proposals.size()) draft_width = std::min(o().draft_max, draft_width + 1);
            else if (accepted_ewma < 0.5) draft_width = std::max(1, draft_width - 1);
            if (accepted == 0) draft_cooldown = 8;
        }
        std::cout << "{\"event\":\"speculation\",\"method\":\"" << (method.empty()?o().speculation:method) << "\",\"proposed\":" << proposals.size() << ",\"accepted\":" << accepted
                  << ",\"kept\":" << keep << ",\"proposal_ms\":" << proposal_ms << ",\"verify_ms\":" << verify_ms << ",\"ms\":" << proposal_ms + verify_ms << "}" << std::endl;
        for (int i = 0; i < keep; ++i) std::cout << "{\"event\":\"token\",\"id\":" << trial[(size_t) i] << "}" << std::endl;
        return keep;
    }
    int hybrid(int maximum) {
        const auto began=std::chrono::steady_clock::now();
        if(lookup_arm.cooldown>0)--lookup_arm.cooldown;
        if(dspark_arm.cooldown>0)--dspark_arm.cooldown;
        auto lookup=lookup_arm.cooldown?std::vector<int32_t>{}:drafts(std::min(maximum,lookup_arm.width),"lookup");
        const double lookup_score=lookup_arm.score((int)lookup.size(),single_ms);
        const double dspark_score=dspark_arm.cooldown?0:dspark_arm.score(std::min(maximum,dspark_arm.width),single_ms);
        const bool probe=(++hybrid_decisions%32)==0;
        std::string method="lookup", reason="lookup-score";
        if(lookup.empty()){method="dspark";reason="no-lookup-match";}
        else if(lookup_arm.rounds<3)reason="lookup-calibration";
        else if(!dspark_arm.cooldown && probe) {
            method=lookup_score>=dspark_score?"dspark":"lookup";reason="periodic-probe";
        } else if(!dspark_arm.cooldown && dspark_arm.rounds && dspark_score>lookup_score*1.10) {
            method="dspark";reason="dspark-score";
        }
        std::vector<int32_t> proposed;
        if(method=="lookup")proposed=lookup;
        else if(!dspark_arm.cooldown) {
            proposed=drafts(std::min(maximum,dspark_arm.width),"dspark");
            if(proposed.empty()) {
                dspark_arm.cooldown=8;
                dspark_arm.proposal_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-began).count();
                if(!lookup.empty()){method="lookup";reason="dspark-empty-use-lookup";proposed=lookup;}
            }
        }
        const double proposal_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-began).count();
        std::cout << "{\"event\":\"draft_choice\",\"selected\":\"" << (proposed.empty()?"none":method)
                  << "\",\"reason\":\"" << reason << "\",\"lookup_candidates\":" << lookup.size()
                  << ",\"lookup_expected_tps\":" << lookup_score*1000 << ",\"dspark_expected_tps\":" << dspark_score*1000
                  << ",\"proposal_ms\":" << proposal_ms << ",\"lookup_rounds\":" << lookup_arm.rounds << ",\"dspark_rounds\":" << dspark_arm.rounds
                  << ",\"exploration_due\":" << (probe?"true":"false") << ",\"lookup_cooldown\":" << lookup_arm.cooldown << ",\"dspark_cooldown\":" << dspark_arm.cooldown << "}" << std::endl;
        return proposed.empty()?0:verify(proposed,proposal_ms,method);
    }
    std::function<void()> live_drain;
    void generate(int n) {
        require(predicted >= 0, "prefill a prompt before generate"); require(n >= 1 && n <= limit() - position, "generation exceeds context");
        const int eos = s_.info().eos;
        for (int generated = 0; generated < n;) {
            if (live_drain) live_drain();
            const int token = predicted;
            if(o().speculation=="hybrid" && token!=eos && n-generated>1) {
                const int kept=hybrid(std::min({o().draft_max,n-generated-1,limit()-position-1}));
                if(kept){generated+=kept;if(history.back()==eos)break;continue;}
            }
            if (draft_cooldown > 0) --draft_cooldown;
            if (draft_cooldown == 0 && o().speculation != "off" && o().speculation != "hybrid" && token != eos && n - generated > 1) {
                const auto draft_began = std::chrono::steady_clock::now();
                auto proposed = drafts(std::min({draft_width, n - generated - 1, limit() - position - 1}));
                if (!proposed.empty()) {
                    generated += verify(proposed, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - draft_began).count());
                    if (history.back() == eos) break;
                    continue;
                }
            }
            std::cout << "{\"event\":\"token\",\"id\":" << token << "}" << std::endl;
            const auto single_began=std::chrono::steady_clock::now();
            step({token}, false, 1);
            if(o().speculation=="hybrid")single_ms=.75*single_ms+.25*std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-single_began).count();
            ++generated; if (token == eos) break;
        }
    }
    void prefix(const std::string & name, bool save) {
        if(name.rfind("ar_",0)==0||name.rfind("av_",0)==0||name.rfind("at_",0)==0) {
            if(s_.info().kind!="moe")throw RequestError("This command path has no DeepSeek memory cache");
            const auto a=name.find('_',3),b=name.find('_',a==std::string::npos?a:a+1);
            if(a==std::string::npos||b==std::string::npos)throw RequestError("Invalid memory cache name");
            MemoryCacheRequest q;q.name=name.substr(b+1);q.limit=std::stoull(name.substr(3,a-3));q.floor=std::stoull(name.substr(a+1,b-a-1));
            q.storage=name.rfind("av_",0)==0?"vram":"ram";q.context=limit();q.predicted=predicted;
            q.action=name.rfind("at_",0)==0?"stat":save?(q.limit?"save":"erase"):"restore";
            // Validate the opaque ID even when no other stage is connected.
            q=memory_cache_unpack(memory_cache_pack(q));MemoryCacheReply report;
            if(q.action=="save") {
                if(position<=0)throw RequestError("Cannot save an empty memory prefix");
                std::random_device random;const char * hex="0123456789abcdef";for(int i=0;i<32;++i)q.stamp+=hex[random()&15];
                auto own=m_.memory_cache(q);report=s_.memory_cache_next(q);report.insert(report.begin(),own);
            }else if(q.action=="restore") {
                const auto meta=m_.check_prefix(name,"");q.stamp=meta.stamp;
                auto check=q;check.action="validate";m_.memory_cache(check);s_.memory_cache_next(check);
                try {auto own=m_.memory_cache(q);report=s_.memory_cache_next(q);report.insert(report.begin(),own);}
                catch(const std::exception& e){throw std::runtime_error(std::string("partial DeepSeek chain restore: ")+e.what());}
                history=meta.history;position=(int)history.size();s_.limit=meta.limit;predicted=meta.predicted;
            }else {auto own=m_.memory_cache(q);report=s_.memory_cache_next(q);report.insert(report.begin(),own);}
            uint64_t ram=0,vram=0,own_ram=0,own_vram=0;bool complete=!report.empty();
            for(size_t i=0;i<report.size();++i){ram+=report[i].ram;vram+=report[i].vram;complete&=report[i].exists;
                if(!i){own_ram=report[i].ram;own_vram=report[i].vram;}}
            std::cout<<"{\"event\":\"ram_cache\",\"tokens\":"<<position<<",\"bytes\":"<<(ram+vram)
                <<",\"ram_bytes\":"<<ram<<",\"vram_bytes\":"<<vram<<",\"local_bytes\":"<<(own_ram+own_vram)
                <<",\"remote_bytes\":"<<(ram+vram-own_ram-own_vram)<<",\"local_ram_bytes\":"<<own_ram
                <<",\"local_vram_bytes\":"<<own_vram<<",\"remote_ram_bytes\":"<<(ram-own_ram)
                <<",\"remote_vram_bytes\":"<<(vram-own_vram)<<",\"stage_count\":"<<report.size()
                <<",\"complete\":"<<(complete?"true":"false")<<"}"<<std::endl;
            return;
        }
        m_.prefix_supported();
        if (save && position <= 0) throw RequestError("cannot save empty prefix");
        if (save) {
            std::random_device random; std::ostringstream id; id << std::hex << std::setfill('0');
            for (int i = 0; i < 4; ++i) id << std::setw(8) << random();
            const PrefixMeta meta{id.str(), history, limit(), predicted};
            Bytes b; net::put_string(b, name); net::put_string(b, meta.stamp); net::put(b, (uint64_t) (int64_t) predicted);
            s_.control(Kind::SavePrefix, b);
            m_.save_prefix(name, meta);
        } else {
            const auto meta = m_.check_prefix(name, "");
            Bytes b; net::put_string(b, name); net::put_string(b, meta.stamp);
            s_.control(Kind::LoadPrefix, b);
            m_.load_prefix();
            history = meta.history; position = (int) history.size(); s_.limit = meta.limit; predicted = meta.predicted;
        }
    }
    void set_lru_policy(int win, int min_miss, bool cpu_first = true) {
        Bytes b; net::put(b, (uint64_t) win); net::put(b, (uint64_t) min_miss); net::put(b, (uint64_t) (cpu_first ? 1 : 0));
        s_.control(Kind::SetLruPolicy, b);
        m_.set_lru_policy(win, min_miss, cpu_first);
    }
    void move_experts(int layer, int target, const std::vector<int32_t> & ids) {
        if (m_.owns_layer(layer)) {
            change_expert_residency(m_, layer, target, ids);
            return;
        }
        if (!s_.has_next()) {
            throw RequestError("요청한 레이어를 담당하는 스테이지가 없습니다.");
        }
        Bytes b;
        net::put(b, (uint64_t) layer);
        net::put(b, (uint64_t) target);
        net::put(b, (uint64_t) ids.size());
        for (int32_t e : ids) net::put(b, (uint64_t) e);
        s_.control(Kind::MoveExperts, b);
    }
    void quit() { s_.quit(); }
};

// --rows FILE: ID <tab> LO:HI <tab> HOST:PORT#ID | hidden-out | last <tab> MODEL <tab> model options (space-separated)
std::vector<Options> rows_of(const Options & base) {
    std::ifstream in(base.rows);
    require(in.good(), "cannot read " + base.rows);
    std::vector<Options> rows;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::vector<std::string> f;
        for (size_t at = 0;;) {
            const auto tab = line.find('\t', at);
            f.push_back(line.substr(at, tab == std::string::npos ? std::string::npos : tab - at));
            if (tab == std::string::npos) break;
            at = tab + 1;
        }
        require(f.size() == 4 || f.size() == 5, "a --rows line is ID, LO:HI, next, MODEL[, options]: " + line);
        Options o = base;
        o.rows.clear();
        o.id = f[0];
        const auto c = f[1].find(':');
        require(c != std::string::npos, "layers are LO:HI: " + f[1]);
        o.lo = std::stoi(f[1].substr(0, c)); o.hi = std::stoi(f[1].substr(c + 1));
        if (f[2] == "hidden-out") o.hidden_out = true;
        else if (f[2] != "last") o.next = f[2];
        o.model = f[3];
        if (f.size() == 5) {
            std::istringstream extra(f[4]);
            for (std::string a; extra >> std::quoted(a);) o.args.push_back(a);
        }
        for (const auto & r : rows) require(r.id != o.id, "two stages with the id " + o.id);
        rows.push_back(o);
    }
    require(!rows.empty() && rows.size() <= 256, "--rows lists 1..256 stages");
    return rows;
}

// Every stage of this process behind one listener (--bind/--port): each previous stage's connection says in its Hello
// which stage it is for (#ID), and a reconnection finds its own session again (illama::net::Hub).  The stages load one
// after the other, then each serves its connection on a thread of its own; a failure of any ends the process.
void route_client(std::shared_ptr<net::RouteRegistry> routes,Socket peer,Frame hello) {
    std::thread([routes,peer=std::move(peer),hello=std::move(hello)]() mutable {
        try {routes->serve(peer,hello,secret());}
        catch(const std::exception & e) {
            try {peer.send(Kind::Error,error_frame(e,false));peer.flush_for(2);} catch(...) {}
        }
    }).detach();
}

int route_host(const Options & o) {
    net::Hub hub(o.bind,o.port,secret());
    auto routes=std::make_shared<net::RouteRegistry>();
    std::fprintf(stderr,"stage: waiting for the previous stage on %s:%d (routes only)\n",o.bind.c_str(),o.port);
    for(;;) {
        Socket peer=hub.accept(3600);auto hello=peer.receive();
        if(hello.kind==Kind::Quit && hello.data.empty()) {routes->stop();peer.send(Kind::Ready,{});peer.flush_for(2);return 0;}
        if(net::RouteRegistry::is_route(hello)) route_client(routes,std::move(peer),std::move(hello));
        else {const std::runtime_error e("this port runs routes only");peer.send(Kind::Error,error_frame(e,false));peer.flush_for(2);}
    }
}

bool commands(Stage & stage);
int host(const std::vector<Options> & rows, std::function<void()> ready = {}, bool deferred_cache=false) {
    std::vector<std::unique_ptr<Stage>> stages;
    for (size_t i=0;i<rows.size();++i) {
        auto row=rows[i];row.local_rows=rows.size();
        auto device=[](const Options & o){std::string key="gpu:0";for(size_t a=0;a<o.args.size();++a){if(o.args[a]=="--cpu")key="cpu";else if((o.args[a]=="--device"||o.args[a]=="--gpu")&&a+1<o.args.size())key="gpu:"+o.args[a+1];}return key;};
        row.local_remaining=0;for(size_t j=i;j<rows.size();++j)if(device(rows[j])==device(row))++row.local_remaining;
        stages.push_back(std::make_unique<Stage>(row));
    }
    std::map<std::string,size_t> remaining;
    for (const auto & s : stages) if (!s->placement_device().empty()) ++remaining[s->placement_device()];
    auto finish=[&] {for(const auto & s:stages){const auto device=s->placement_device();s->finish_load(device.empty()?1:remaining[device]--);}};
    if(!deferred_cache)finish();
    const Options & o = rows.front();
    auto hub = std::make_shared<net::Hub>(o.bind, o.port, secret());
    auto routes=std::make_shared<net::RouteRegistry>();
    std::fprintf(stderr, "stage: waiting for the previous stage on %s:%d (%zu stage(s))\n", o.bind.c_str(), o.port, stages.size());
    std::vector<std::thread> threads;
    std::vector<bool> taken(stages.size());
    size_t initial=0;
    if(ready)ready();
    if(!o.coordinator.empty()) {
        size_t at=0;while(at<stages.size()&&stages[at]->id()!=o.coordinator)++at;
        require(at<stages.size()&&stages[at]->first(),"local coordinator must name this PC's first stage");
        taken[at]=true;initial=1;
        threads.emplace_back([stage=stages[at].get()]{try{commands(*stage);}catch(const std::exception & e){std::fprintf(stderr,"local-loop coordinator: %s\n",e.what());std::_Exit(1);}});
    }
    bool cache_ready=!deferred_cache;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(std::max(o.timeout, 1800));
    for (size_t connected = initial; connected < stages.size();) {
        const auto left = std::chrono::duration_cast<std::chrono::seconds>(deadline - std::chrono::steady_clock::now()).count();
        Socket prev = hub->accept((int) std::max<long long>(1, left));
        Frame hello;
        std::string target;
        try {
            hello = prev.receive();
            require(hello.kind == Kind::Hello, "expected the stage handshake");
            if(net::RouteRegistry::is_route(hello)) {route_client(routes,std::move(prev),std::move(hello));continue;}
            target = hello_target(hello);
        } catch (const std::exception & e) { std::fprintf(stderr, "stage: a connection without a handshake: %s\n", e.what()); continue; }
        size_t i = 0;
        while (i < stages.size() && !(stages[i]->id() == target || (target.empty() && stages.size() == 1))) ++i;
        if (i == stages.size() || taken[i]) {
            const std::runtime_error e(i == stages.size() ? "this PC runs no stage " + target : "stage " + target + " is connected already");
            try { prev.send(Kind::Error, error_frame(e, false)); prev.flush_for(2); } catch (...) {}
            std::fprintf(stderr, "stage: refused a connection: %s\n", e.what());
            continue;
        }
        if(!cache_ready){finish();cache_ready=true;}
        taken[i] = true; ++connected;
        threads.emplace_back([stage = stages[i].get(), prev = std::move(prev), hello = std::move(hello)]() mutable {
            try { stage->serve(prev, hello); }
            catch (const std::exception & e) {
                // the chain cannot go on: every stage of this process stops
                std::fprintf(stderr, "stage: %s\n", e.what()); std::fflush(stderr); std::fflush(stdout);
                std::_Exit(1);
            }
        });
    }
    // every stage is connected: a later connection is refused with the reason (the hub still takes reconnections)
    std::vector<std::string> ids;
    for (const auto & st : stages) ids.push_back(st->id());
    std::thread([hub, ids, routes] {
        for (;;) {
            try {
                Socket c = hub->accept(3600);
                const Frame hello = c.receive();
                if(net::RouteRegistry::is_route(hello)) {route_client(routes,std::move(c),hello);continue;}
                const std::string target = hello.kind == Kind::Hello ? hello_target(hello) : "";
                const bool known = std::find(ids.begin(), ids.end(), target) != ids.end();
                const std::runtime_error e(known ? "stage " + target + " is connected already" : "this PC runs no stage " + target);
                std::fprintf(stderr, "stage: refused a connection: %s\n", e.what());
                c.send(Kind::Error, error_frame(e, false)); c.flush_for(2);
            } catch (...) {}
        }
    }).detach();
    for (auto & t : threads) t.join();
    routes->stop();
    return 0;
}

bool command_loop(Stage & stage, Coordinator & c);
bool commands(Stage & stage) {
    stage.connect_next();
    if(!stage.options().coordinator.empty())stage.direct_return(stage.options().bind+":"+std::to_string(stage.options().port));
    Coordinator c(stage);
    // a refused command ends the conversation: the later stages stop too instead of waiting for this one to return
    try { return command_loop(stage, c); }
    catch (...) { stage.abandon(); throw; }
}
bool command_loop(Stage & stage, Coordinator & c) {
    bool failed = false;
    std::cout << "{\"event\":\"ready\",\"layer_slot_limits\":true,\"live_control\":true,\"ram_cache\":"<<(stage.info().kind=="moe"?"true":"false")<<",\"vram_cache\":"<<(stage.info().kind=="moe"?"true":"false")<<",\"context\":" << c.limit() << ",\"capacity\":" << stage.options().capacity << ",\"kind\":"
              << json_string(stage.info().kind) << ",\"n_layer\":" << stage.info().n_layer << ",\"layers\":[" << stage.options().lo << ","
              << stage.options().hi << "]}" << std::endl;
    // Background stdin reader splits live control ops (move-experts, set-margins, set-layer-slot-limits,
    // set-lru-policy) into a separate queue so generate() can execute them cleanly at token boundaries!
    struct StdinQueues {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> live;
        std::deque<std::string> cmds;
        bool eof = false;
    };
    auto q = std::make_shared<StdinQueues>();
    auto is_live_op = [](const std::string& line) {
        size_t i = 0; while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
        size_t j = i; while (j < line.size() && line[j] != ' ' && line[j] != '\t' && line[j] != '\r') ++j;
        const std::string op = line.substr(i, j - i);
        return op == "move-experts" || op == "set-layer-slot-limits" || op == "set-lru-policy" || op == "set-margins";
    };
    std::thread([q, is_live_op]() {
        std::string ln;
        while (std::getline(std::cin, ln)) {
            std::lock_guard<std::mutex> lk(q->mu);
            if (is_live_op(ln)) q->live.push_back(std::move(ln));
            else q->cmds.push_back(std::move(ln));
            q->cv.notify_one();
        }
        std::lock_guard<std::mutex> lk(q->mu);
        q->eof = true;
        q->cv.notify_all();
    }).detach();

    auto run_live_line = [&](const std::string& line) {
        require(line.size() <= 16 * 1024 * 1024, "command too large");
        std::istringstream in(line); std::string op; in >> op;
        if (op.empty()) return;
        const auto start = std::chrono::steady_clock::now();
        try {
            if (op == "set-lru-policy") {
                int win = 4, min_miss = 2, cpu_first_i = 1;
                if (!(in >> win >> min_miss) || win < 1 || win > 4096 || min_miss < 1 || min_miss > 16)
                    throw RequestError("invalid set-lru-policy");
                if (in >> cpu_first_i) cpu_first_i = cpu_first_i ? 1 : 0;
                c.set_lru_policy(win, min_miss, cpu_first_i != 0);
            } else if (op == "set-layer-slot-limits") {
                int layer = -1, gpu = -1, ram = -1, file = -1;
                std::string extra;
                if (!(in >> layer >> gpu >> ram >> file) || (in >> extra))
                    throw RequestError("set-layer-slot-limits needs a layer and three limits");
                c.move_experts(layer, set_layer_slot_limits_target, {gpu, ram, file});
            } else if (op == "set-margins") {
                int layer = -1, ram_mib = -1, vram_mib = -1;
                std::string extra;
                if (!(in >> layer >> ram_mib >> vram_mib) || (in >> extra))
                    throw RequestError("set-margins needs layer, ram_mib, and vram_mib");
                c.move_experts(layer, set_margins_target, {ram_mib, vram_mib});
            } else if (op == "move-experts") {
                int layer = -1; std::string target_str;
                if (!(in >> layer >> target_str)) throw RequestError("move-experts needs layer and target");
                int target = target_str == "gpu" ? 0 : target_str == "ram" ? 1 : target_str == "file" || target_str == "ssd" ? 2 : -1;
                if (target < 0) throw RequestError("invalid move-experts target");
                std::vector<int32_t> ids; int32_t eid = 0;
                while (in >> eid) ids.push_back(eid);
                if (ids.empty()) throw RequestError("move-experts needs at least one expert id");
                c.move_experts(layer, target, ids);
            }
        } catch (const RequestError & e) {
            std::fprintf(stderr, "stage: %s rejected: %s\n", op.c_str(), e.what());
            std::cout << "{\"event\":\"error\",\"recoverable\":true,\"error\":" << json_string(e.what())
                      << ",\"command\":" << json_string(op) << "}" << std::endl;
            return;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::cout << "{\"event\":\"done\",\"position\":" << c.position << ",\"context\":" << c.limit()
                  << ",\"ms\":" << ms << ",\"command\":" << json_string(op) << "}" << std::endl;
    };

    auto drain_live = [&]() {
        for (;;) {
            std::string ln;
            {
                std::lock_guard<std::mutex> lk(q->mu);
                if (q->live.empty()) break;
                ln = std::move(q->live.front());
                q->live.pop_front();
            }
            run_live_line(ln);
        }
    };
    c.live_drain = drain_live;

    for (;;) {
        std::string line;
        bool is_live = false;
        {
            std::unique_lock<std::mutex> lk(q->mu);
            q->cv.wait(lk, [&] { return !q->live.empty() || !q->cmds.empty() || q->eof; });
            if (!q->live.empty()) {
                line = std::move(q->live.front()); q->live.pop_front(); is_live = true;
            } else if (!q->cmds.empty()) {
                line = std::move(q->cmds.front()); q->cmds.pop_front();
            } else {
                break;
            }
        }
        if (is_live) { run_live_line(line); continue; }
        require(line.size() <= 16 * 1024 * 1024, "command too large");
        std::istringstream in(line); std::string op; in >> op;
        if (op.empty()) continue;
        if (op == "quit") { c.quit(); return !failed; }
        const auto start = std::chrono::steady_clock::now();
        const double busy0 = stage.model().busy_ms();
        const auto rounds0 = c.spec_rounds, proposed0 = c.spec_proposed, accepted0 = c.spec_accepted;
        if (op == "prompt" || op == "append") {
            int n = 0; require((bool) (in >> n) && n >= 1 && n <= c.limit(), "invalid prompt length");
            std::vector<int32_t> tokens((size_t) n); for (auto & t : tokens) require((bool) (in >> t), "missing token");
            std::string extra; require(!(in >> extra), "extra prompt data"); c.prompt(tokens, op == "prompt");
        } else if (op == "image") {
            std::string name,extra; uint64_t bytes=0;
            require((bool)(in>>name),"image needs a shared-memory name or none");
            if(name=="none") { require(!(in>>extra),"extra image argument");c.images.clear(); }
            else { require((bool)(in>>bytes)&&!(in>>extra),"invalid image mapping arguments");c.images.load(name,bytes,c.limit()); }
        } else if (op == "generate" || op == "context") {
            int n = 0; std::string extra; require((bool) (in >> n) && !(in >> extra), "invalid command argument");
            if (op == "generate") c.generate(n); else c.context(n);
        } else if (op == "save-prefix" || op == "load-prefix") {
            try {
                std::string name, extra;
                if (!(in >> name) || (in >> extra)) throw RequestError("prefix command needs one name");
                c.prefix(name, op == "save-prefix");
            } catch (const RequestError & e) {
                failed = true; std::fprintf(stderr, "cluster: request rejected: %s\n", e.what());
                std::cout << "{\"event\":\"error\",\"recoverable\":true,\"error\":" << json_string(e.what()) << ",\"command\":" << json_string(op) << "}" << std::endl;
                continue;
            }
        } else if (op == "verify") {
            int n = 0; require((bool) (in >> n) && n >= 1 && n < stage.options().batch, "invalid verify size"); std::vector<int32_t> ids((size_t) n);
            for (auto & t : ids) require((bool) (in >> t) && t >= 0 && t < stage.info().vocab, "invalid proposal");
            std::string extra; require(!(in >> extra), "extra verify data"); c.verify(ids);
        } else if (op == "release-image") { c.images.clear();stage.model().image_input(Step{}); }
        else if (op == "reset") c.reset();
        else throw std::runtime_error("unknown command");
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::cout << "{\"event\":\"done\",\"position\":" << c.position << ",\"context\":" << c.limit()
                  << ",\"ms\":" << ms << ",\"stage_ms\":" << (stage.model().busy_ms() - busy0) << ",\"wire_bytes\":" << c.sent_bytes() << ",\"spec_rounds\":" << c.spec_rounds
                  << ",\"draft_proposed\":" << c.spec_proposed << ",\"draft_accepted\":" << c.spec_accepted
                  << ",\"command\":\"" << op << "\",\"prefill_batch\":" << c.prefill_batch << ",\"batch_auto\":" << (stage.options().batch_auto ? "true" : "false")
                  << ",\"batch_memory_cap\":" << c.prefill_memory_cap << ",\"draft_max\":" << stage.options().draft_max << ",\"draft_width\":" << c.draft_width
                  << ",\"command_spec_rounds\":" << c.spec_rounds - rounds0 << ",\"command_draft_proposed\":" << c.spec_proposed - proposed0
                  << ",\"command_draft_accepted\":" << c.spec_accepted - accepted0 << "}" << std::endl;
    }
    c.quit(); return !failed;
}
}  // namespace

std::string gguf_architecture(const std::string & path) {
    std::string arch;
    detect_gguf_stage_kind(path, &arch);
    return arch;
}

void register_model(const std::string & kind, Factory make) {
    std::lock_guard<std::mutex> l(registry_mu());
    registry()[kind] = std::move(make);
}

std::unique_ptr<StageModel> make_model(const std::string & kind, const std::string & path, const std::vector<std::string> & args) {
    const std::string resolved_kind = (kind.empty() || kind == "auto") ? detect_gguf_stage_kind(path) : kind;
    Factory make;
    {
        std::lock_guard<std::mutex> l(registry_mu());
        const auto it = registry().find(resolved_kind);
        if (it == registry().end()) {
            std::string known;
            for (const auto & [k, f] : registry()) known += (known.empty() ? "" : ", ") + k;
            throw std::runtime_error("unknown model kind " + resolved_kind + " (this engine has: " + known + ")");
        }
        make = it->second;
    }
    auto m = make(path, args);
    require(m != nullptr, "model kind " + resolved_kind + " could not open " + path);
    return m;
}

std::vector<std::string> model_kinds() {
    std::lock_guard<std::mutex> l(registry_mu());
    std::vector<std::string> v;
    for (const auto & [k, f] : registry()) v.push_back(k);
    return v;
}

void start_embedded_stages(const std::string & config) {
    std::ifstream file(config);require(file.good(),"cannot read local stage config");
    std::vector<std::string> words{"stage"};for(std::string word;file>>std::quoted(word);){require(words.size()<4096&&word.size()<32768,"local stage config limit");words.push_back(word);}
    std::vector<char*> argv;for(auto & word:words)argv.push_back(word.data());
    register_builtin_models();auto options=parse((int)argv.size(),argv.data());auto rows=rows_of(options);
    auto ready=std::make_shared<std::promise<void>>();auto future=ready->get_future();
    std::thread([rows=std::move(rows),ready]{bool loaded=false;try{host(rows,[&]{loaded=true;ready->set_value();},false);}catch(...){if(!loaded)ready->set_exception(std::current_exception());else{std::fprintf(stderr,"embedded local stage stopped unexpectedly\n");std::_Exit(1);}}}).detach();
    future.get();std::fprintf(stderr,"local-loop: this PC's stage rows share the sampler process\n");
}

int stage_main(int argc, char ** argv) {
    try {
        register_builtin_models();
        const Options o = parse(argc, argv);
        if (o.list) { for (const auto & k : model_kinds()) std::puts(k.c_str()); return 0; }
        if(o.routes_only) return route_host(o);
        if (!o.rows.empty()) return host(rows_of(o));
        if (o.first() && o.port == 0) {   // the first stage, reading commands from stdin
            Stage s(o);
            s.finish_load();
            return commands(s) ? 0 : 1;
        }
        return host({o});
    } catch (const std::exception & e) {
        std::fprintf(stderr, "stage: %s\n", e.what());
        return 1;
    }
}
}  // namespace illama::stage
