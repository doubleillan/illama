// "toy": a small deterministic model with no weights, for testing the stage protocol.  Each layer keeps per-position
// state (a running sum of its inputs: the causal context, standing in for a KV cache), and the last layer also reads
// layer 2's state, the way DeepSeek's later layers read an earlier KV source: when layer 2 is on an earlier stage its
// rows come as Patch frames, forwarded by every stage between.  So a split chain, a draft rollback and a reset can be
// checked against one stage running every layer: the same arithmetic in the same order gives the same tokens bit for
// bit.  --model is "LAYERS" or "LAYERS:SEED" (default "24").
#include "illama_stage.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace illama::stage {
namespace {
namespace net = illama::net;
constexpr int kDim = 16;
constexpr int kVocab = 97;
constexpr int kNoBoundary = 7;   // a boundary is refused before this layer, like a model's layer that needs its neighbour
constexpr int kSource = 2;       // the layer whose state the last layer reads

void require(bool ok, const std::string & what) { if (!ok) throw std::runtime_error("toy: " + what); }

class Toy final : public StageModel {
public:
    Toy(int n_layer, unsigned seed) : n_layer_(n_layer), seed_(seed) {}

    ModelInfo info() const override {
        ModelInfo i;
        i.kind = "toy";
        i.model_id = "toy-v2-" + std::to_string(n_layer_) + "-" + std::to_string(seed_);
        i.n_layer = n_layer_; i.vocab = kVocab; i.handoff_bytes = kDim * sizeof(float);
        i.config = "f32";
        return i;
    }
    bool boundary_ok(int layer) const override { return layer != kNoBoundary; }

    void load(const Settings & s) override {
        require(s.head, "the last stage computes the output head itself (no --hidden-out)");
        require(s.args.empty(), "unknown option " + (s.args.empty() ? std::string() : s.args[0]));
        lo_ = s.lo; hi_ = s.hi;
        sums_.assign((size_t) (hi_ - lo_), {});
        source_.clear(); count_ = 0;
    }

    // layer 2's rows: read by the last layer; a stage between the two forwards them
    bool reads_source() const { return n_layer_ - 1 > kSource && hi_ == n_layer_ && lo_ > kSource; }
    bool side_here(int layer) const override { return layer == kSource && reads_source(); }
    bool side_after(int layer) const override { return layer == kSource && n_layer_ - 1 > kSource && lo_ > kSource && hi_ < n_layer_; }
    void side(const Bytes & patch) override {
        size_t at = 0;
        const auto layer = net::get(patch, at), pos0 = net::get(patch, at), n = net::get(patch, at);
        require(layer == kSource && pos0 == (uint64_t) step_.pos0 && n == (uint64_t) step_.n && patch.size() - at == n * kDim * sizeof(float) && !got_side_,
                "unexpected or duplicate state patch");
        source_.resize(((size_t) pos0 + n) * kDim);
        std::memcpy(source_.data() + pos0 * kDim, patch.data() + at, n * kDim * sizeof(float));
        got_side_ = true;
    }

    void begin(const Step & step) override {
        require(step.mode == 0, "only pass mode 0");
        step_ = step; in_.clear(); got_side_ = false;
    }
    void handoff(const Bytes & data) override { in_ = data; }
    void inputs_done(const Step & step) override {
        require(lo_==0 || in_.size() == (size_t) step.n * kDim * sizeof(float), "missing handoff");
        require(got_side_ == reads_source(), "step incomplete");
    }

    void forward(const Step & step, net::Sender * next, Bytes & out, std::vector<int32_t> & top) override {
        require(step.pos0 == count_, "columns must follow position " + std::to_string(count_) + ", got " + std::to_string(step.pos0));
        require(step.mode == 0 && (int) step.tokens.size() == step.n, "wrong step");
        std::vector<int32_t> all;
        for (int c = 0; c < step.n; ++c) {
            float h[kDim];
            if (lo_ == 0) for (int j = 0; j < kDim; ++j) h[j] = std::sin((float) step.tokens[(size_t) c] * 0.37f + (float) j * 0.11f);
            else std::memcpy(h, in_.data() + (size_t) c * sizeof h, sizeof h);
            const size_t p = (size_t) count_ + (size_t) c;
            for (int l = lo_; l < hi_; ++l) {
                auto & s = sums_[(size_t) (l - lo_)];
                s.resize((p + 1) * kDim);
                for (int j = 0; j < kDim; ++j) s[p * kDim + j] = (p ? s[(p - 1) * kDim + j] : 0.0f) + h[j];
                const bool reads = l == n_layer_ - 1 && l > kSource;
                const float * src = !reads ? nullptr : lo_ <= kSource ? sums_[(size_t) (kSource - lo_)].data() : source_.data();
                for (int j = 0; j < kDim; ++j) {
                    float ctx = s[p * kDim + j] / (float) (p + 1);
                    if (src) ctx += 0.5f * src[p * kDim + j] / (float) (p + 1);
                    h[j] = std::tanh(h[j] * w(l, j, 0) + ctx * w(l, j, 1) + 0.1f * w(l, j, 2));
                }
            }
            if (hi_ == n_layer_) {
                int best = 0; float best_v = -1e30f;
                for (int v = 0; v < kVocab; ++v) {
                    float z = 0.0f;
                    for (int j = 0; j < kDim; ++j) z += h[j] * std::cos((float) v * 0.13f + (float) j * 0.29f);
                    if (z > best_v) { best_v = z; best = v; }
                }
                all.push_back(best);
            } else {
                const auto at = out.size(); out.resize(at + sizeof h); std::memcpy(out.data() + at, h, sizeof h);
            }
        }
        // this stage holds layer 2 and the last layer is further on: send its new rows
        if (next && lo_ <= kSource && kSource < hi_ && n_layer_ - 1 > kSource) {
            Bytes b; net::put(b, (uint64_t) kSource); net::put(b, (uint64_t) step.pos0); net::put(b, (uint64_t) step.n);
            const auto & s = sums_[(size_t) (kSource - lo_)];
            const auto at = b.size(); b.resize(at + (size_t) step.n * kDim * sizeof(float));
            std::memcpy(b.data() + at, s.data() + (size_t) step.pos0 * kDim, (size_t) step.n * kDim * sizeof(float));
            side_bytes_ += b.size() + 24;
            next->send(net::Kind::Patch, std::move(b));
        }
        count_ += step.n; busy_tokens_ += step.n;
        if (hi_ == n_layer_ && step.want == 1) top = {all.back()};
        else if (hi_ == n_layer_ && step.want == 2) top = all;
    }

    void reset() override { truncate(0); snap_ = -1; }
    void snapshot(int n) override { require(n >= 1 && snap_ < 0, "invalid snapshot"); snap_ = count_; }
    void commit() override { require(snap_ >= 0, "no snapshot"); snap_ = -1; }
    void restore() override { require(snap_ >= 0, "no snapshot"); truncate(snap_); snap_ = -1; }
    int64_t busy_tokens() const override { return busy_tokens_; }
    uint64_t side_bytes() const override { return side_bytes_; }

private:
    int n_layer_;
    unsigned seed_;
    int lo_ = 0, hi_ = 0, count_ = 0, snap_ = -1;
    int64_t busy_tokens_ = 0;
    uint64_t side_bytes_ = 0;
    std::vector<std::vector<float>> sums_;   // per layer: running sums of its inputs, one row per position
    std::vector<float> source_;              // layer 2's rows, received
    Step step_;
    Bytes in_;
    bool got_side_ = false;

    void truncate(int pos) {
        for (auto & s : sums_) s.resize(std::min(s.size(), (size_t) pos * kDim));
        source_.resize(std::min(source_.size(), (size_t) pos * kDim));
        count_ = pos;
    }
    float w(int l, int j, int which) const {
        return std::sin((float) (seed_ % 1000) * 0.001f + (float) l * 1.3f + (float) j * 0.7f + (float) which * 2.1f);
    }
};
}  // namespace

// Every model this binary carries.  Others (ds41 in illama.exe) register themselves from their own source files.
void register_builtin_models() {
    register_model("toy", [](const std::string & path, const std::vector<std::string> &) -> std::unique_ptr<StageModel> {
        int layers = 24; unsigned seed = 1;
        if (!path.empty()) {
            const auto c = path.find(':');
            layers = std::stoi(path.substr(0, c));
            if (c != std::string::npos) seed = (unsigned) std::stoul(path.substr(c + 1));
        }
        if (layers < 1 || layers > 4096) throw std::runtime_error("toy: 1..4096 layers");
        return std::make_unique<Toy>(layers, seed);
    });
}
}  // namespace illama::stage
