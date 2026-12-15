// "moe": DeepSeek V4.1 as a stage model of the common runner (illama_stage.hpp).  The computation is the two-host
// cluster's own Stage (moe_cluster_stage.hpp, role "stage"), so a chain of two stages split at the same layer runs
// exactly what --role front / --role back ran; more stages and other boundaries follow the same rules:
//   - a stage reads, as shadow layers, the KV / indexer state of earlier layers its own layers use
//     (stage_import_layers); the stage owning such a layer sends its new rows as Patch frames, and stages between
//     forward them unchanged;
//   - with enc-skip, a fresh prompt's first columns run only the layers up to the final KV source (pass mode 1): the
//     stages before that point run it, the ones after only take its KV;
//   - draft verification snapshots and restores every stage; DSpark drafts come from the last stage.
#include "moe_cluster_stage.hpp"
#include "illama_stage.hpp"
#include "moe_lossless.hpp"

#include <algorithm>
#include <chrono>

namespace illama::stage {
namespace {
using namespace illama::moe;
namespace cluster = illama::moe::cluster;

bool has(const std::vector<int64_t> & v, int64_t x) { return std::find(v.begin(), v.end(), x) != v.end(); }

class Moe final : public StageModel {
public:
    Moe(const std::string & path, const std::vector<std::string> & args) : path_(path), args_(args) {
        auto model = illama::GgufModel::open(path);
        const auto err = moe_read_geometry(model, g_);
        cluster::require(err.empty(), err);
        for (size_t i = 0; i + 1 < args.size(); ++i) if (args[i] == "--model-id") model_id_ = args[i + 1];
    }

    ModelInfo info() const override {
        ModelInfo i;
        i.kind = "moe"; i.model_id = model_id_;
        i.n_layer = (int) g_.n_layer; i.vocab = (int) g_.vocab; i.eos = (int) g_.eos;
        if (s_) { i.handoff_bytes = s_->dense->handoff_bytes_per_column(); i.config = s_->signature(); }
        return i;
    }
    bool boundary_ok(int layer) const override { return g_.split_boundary_ok(layer); }

    void load(const Settings & set) override {
        occurrence_=set.occurrence;
        if (!set.head) throw std::runtime_error("moe: the last layers' stage computes the output head itself (no --hidden-out)");
        // the cluster's own option parser, with the chain's shared settings
        std::vector<std::string> a{"moe", "--role", "stage", "--model", path_, "--capacity", std::to_string(set.capacity),
            "--context", std::to_string(set.context), "--batch", std::to_string(set.batch), "--span", std::to_string(set.span),
            "--batch-auto", set.batch_auto ? "on" : "off", "--speculation", set.speculation, "--draft-max", std::to_string(set.draft_max),
            "--draft-confidence", std::to_string(set.draft_confidence), "--timeout", std::to_string(set.timeout)};
        a.insert(a.end(), args_.begin(), args_.end());
        std::vector<char *> argv; for (auto & x : a) argv.push_back(x.data());
        auto o = cluster::parse((int) argv.size(), argv.data());
        if(!o.arena_per_stage)o.arena/=std::max<size_t>(1,set.local_rows);
        o.local_share=std::max<size_t>(1,set.local_remaining);
        o.draft_confidence = set.draft_confidence;   // exactly the coordinator's value, not its decimal text
        o.layer_lo = lo_ = set.lo; o.layer_hi = hi_ = set.hi;
        s_ = std::make_unique<cluster::Stage>(o);
        stage_activity_.open(occurrence_, lo_, hi_, *s_->tier);
        if (hi_ < (int) g_.n_layer)
            for (auto l : g_.stage_import_layers(hi_, g_.n_layer)) (l >= lo_ ? produce_ : after_).push_back(l);
        const char * async = std::getenv("ILLAMA_CLUSTER_ASYNC_KV");
        if (hi_ < (int) g_.n_layer) transfers_ = std::make_unique<ClusterTransfers>(s_->backend, (o.async_copy || (async && std::string(async)=="1")) && !o.cpu, o.device);
    }

    void image_input(const Step & st) override {
        if(st.image_positions.empty()) { s_->dense->clear_vision();return; }
        cluster::require(st.image_dim==g_.n_embd,"image embedding width differs from model");
        s_->dense->set_vision(st.image_rows.data(),st.image_positions.data(),(int)st.image_positions.size());
    }

    // ---- inputs of a later stage
    bool runs(int mode) const { return mode == 0 || lo_ <= s_->cut_layer; }   ///< this stage computes in pass mode
    void begin(const Step & st) override {
        cluster::require(st.mode <= 1 && !(st.mode && st.want), "bad step flags");
        cluster::require(!st.mode || s_->options.enc_skip, "encoder skip disabled");
        checkpoint(st);
        step_ = st; got_handoff_ = false; expected_.clear();
        if(s_->options.lossless_patches)s_->dense->init_wire_candidates(st.pos0,st.n);
        for (auto l : s_->imports) {
            if (st.mode && l > s_->cut_layer) continue;   // the prefix pass never reaches it (as in one process)
            auto regions = s_->dense->wire_regions((int) l, st.pos0, st.n, st.mode && l == s_->cut_layer);
            for(auto r:regions)if(!(s_->options.lossless_patches && r.field==7 && s_->dense->wire_candidates_trivial(st.pos0,st.n)))expected_.push_back(r);
        }
    }
    bool side_here(int layer) const override { return has(s_->imports, layer); }
    bool side_after(int layer) const override { return has(after_, layer); }
    void side(const Bytes & patch) override {
        size_t at=0;auto l=net::get(patch,at),f=net::get(patch,at);
        if(f!=8){cluster::apply_patch_frame(patch,expected_);return;}
        cluster::require(s_->options.lossless_patches,"packed selection not enabled");
        const auto off=net::get(patch,at),len=net::get(patch,at);
        cluster::require(len==patch.size()-at && len%4==0,"invalid packed selection length");
        Bytes ids,mask;moe_lossless::unpack(patch.data()+at,len,ids,mask);
        for(auto entry:{std::make_pair(5,&ids),std::make_pair(6,&mask)}) {
            Bytes b;net::put(b,l);net::put(b,entry.first);net::put(b,off);net::put(b,len);b.insert(b.end(),entry.second->begin(),entry.second->end());
            cluster::apply_patch_frame(b,expected_);
        }
    }
    void handoff(const Bytes & data) override {
        cluster::require(runs(step_.mode) && !got_handoff_ && data.size() == (size_t) step_.n * s_->dense->handoff_bytes_per_column(), "bad handoff");
        // Copy to aligned storage before casting; the wire buffer's alignment is unspecified.
        std::vector<float> values(data.size() / 4); std::memcpy(values.data(), data.data(), data.size());
        cluster::require(s_->dense->import_handoff(0, step_.n, values.data()), "handoff import failed"); got_handoff_ = true;
    }
    void inputs_done(const Step & st) override {
        cluster::require(expected_.empty() && got_handoff_ == runs(st.mode), "step incomplete");
        illama_profile::timed("input_gpu_sync_ms", [&] { ggml_backend_synchronize(s_->backend); });   // receive complete != GPU write complete
    }

    void forward(const Step & st, illama::net::Sender * next, Bytes & handoff, std::vector<int32_t> & top) override {
        checkpoint(st);
        const bool prefix = st.mode == 1;
        const std::vector<int> tids(st.tokens.begin(), st.tokens.end());
        if (next) illama_profile::timed("source_copy_wait_ms", [&] { transfers_->protect_source(); });   // copies of an earlier step not yet waited for read state this step rewrites
        auto cache = [&](int l, bool kv_only) {
            if (!next || !has(produce_, l)) return;
            auto regions=s_->dense->wire_regions(l,st.pos0,st.n,kv_only);
            bool packed=false;
            for(const auto & r:regions) {
                if(s_->options.lossless_patches && r.field==7 && s_->dense->wire_candidates_trivial(st.pos0,st.n))continue;
                if(s_->options.lossless_patches && r.field==5) {
                    auto mask=std::find_if(regions.begin(),regions.end(),[&](const auto & m){return m.field==6 && m.offset==r.offset && m.bytes==r.bytes;});
                    if(mask!=regions.end()) {
                        std::vector<uint8_t> ids(r.bytes),ms(r.bytes);Bytes data;
                        ggml_backend_tensor_get(r.tensor,ids.data(),r.offset,r.bytes);ggml_backend_tensor_get(mask->tensor,ms.data(),mask->offset,mask->bytes);
                        if(moe_lossless::pack(ids.data(),ms.data(),r.bytes,data)) {
                            Bytes b;net::put(b,l);net::put(b,8);net::put(b,r.offset);net::put(b,data.size());b.insert(b.end(),data.begin(),data.end());
                            side_bytes_+=b.size()+24;next->send(net::Kind::Patch,std::move(b));packed=true;continue;
                        }
                    }
                }
                if(packed && r.field==6)continue;
                side_bytes_+=r.bytes+32+24;transfers_->enqueue(r,*next);
            }
        };
        if (lo_ == 0) s_->layers(tids, st.pos0, prefix, false, cache);
        else if (runs(st.mode)) s_->layers(tids, st.pos0, prefix, true, cache);
        if (next && (st.mode == 0 || hi_ <= s_->cut_layer)) {   // the next stage runs its layers in this pass
            std::vector<float> state((size_t) st.n * s_->dense->handoff_bytes_per_column() / 4);
            cluster::require(s_->dense->export_handoff(0, st.n, state.data()), "handoff export failed");
            handoff.resize(state.size() * 4); std::memcpy(handoff.data(), state.data(), handoff.size());
        }
        if (!next && st.want) {
            const auto head0 = std::chrono::steady_clock::now();
            for (int t : s_->predictions(st.n, st.want == 2)) top.push_back(t);
            if (lo_ > 0) s_->busy_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - head0).count();
        }
        s_->history.insert(s_->history.end(), tids.begin(), tids.end());
        if (s_->trial) s_->record_trial_hidden(); else if (!prefix) s_->accept_hidden();
        if(s_->trial && s_->options.prefix_commit && !journal_.empty())journal_.back().next=s_->next_token;
        stage_activity_.sample(*s_->tier);
    }

    Bytes draft_request(int bonus) override {
        if(!embedding_source_)embedding_source_=std::make_unique<illama::GgufModel>(illama::GgufModel::open(path_));
        size_t sh=0;const auto * te=embedding_source_->find("token_embd.weight",&sh);
        const int noise=s_->options.draft_noise_id;
        cluster::require(te && te->type==GGML_TYPE_F16 && te->shape.size()==2 && te->shape[0]==(uint64_t)g_.n_embd &&
                         te->shape[1]==(uint64_t)g_.vocab && bonus>=0 && bonus<g_.vocab && noise>=0 && noise<g_.vocab,"invalid DSpark source embedding");
        const auto * base=(const uint8_t*)embedding_source_->shard(sh).tensor_data(*te);
        std::vector<float> rows((size_t)2*g_.n_embd);
        ggml_fp16_to_fp32_row((const ggml_fp16_t*)(base+(size_t)bonus*g_.n_embd*2),rows.data(),g_.n_embd);
        ggml_fp16_to_fp32_row((const ggml_fp16_t*)(base+(size_t)noise*g_.n_embd*2),rows.data()+g_.n_embd,g_.n_embd);
        Bytes b;net::put(b,1);net::put(b,(uint64_t)bonus);net::put(b,(uint64_t)noise);net::put(b,(uint64_t)g_.n_embd);
        const auto * raw=(const uint8_t*)rows.data();b.insert(b.end(),raw,raw+rows.size()*sizeof(float));return b;
    }
    void set_draft_request(const Bytes & b) override {
        if(b.empty())return;
        size_t at=0;const auto version=net::get(b,at),bonus=net::get(b,at),noise=net::get(b,at),dim=net::get(b,at);
        cluster::require(version==1 && dim==(uint64_t)g_.n_embd && bonus==(uint64_t)s_->next_token && noise==(uint64_t)s_->options.draft_noise_id &&
                         b.size()-at==2*dim*sizeof(float) && s_->draft && !s_->trial,"invalid DSpark embedding request");
        std::vector<float> rows((size_t)dim*2);std::memcpy(rows.data(),b.data()+at,rows.size()*sizeof(float));
        cluster::require(s_->draft->set_embeddings((int)bonus,rows.data(),rows.data()+dim,(int)dim),s_->draft->last_error());
    }

    // ---- the conversation
    void reset() override { journal_.clear();s_->reset(); }
    void snapshot(int n) override {
        journal_.clear();journal_bytes_=0;
        if(s_->options.prefix_commit) {
            const uint64_t available=moe_sys::mem_available_bytes();
            cluster::require(available>uint64_t(s_->options.ram_margin*1073741824.0)+(64ull<<20),"prefix journal requires 64 MiB above RAM reserve");
        }
        s_->start_trial(n);
    }
    void commit() override { s_->commit();journal_.clear();journal_bytes_=0; }
    bool prefix_commit_enabled() const override { return s_->options.prefix_commit; }
    void commit_prefix(int n) override {
        cluster::require(s_->trial && n>0 && n<=(int)journal_.size(),"invalid partial commit point");
        if(transfers_)transfers_->protect_source();
        for(size_t j=journal_.size();j>(size_t)n;--j)for(auto & u:journal_[j-1].undo)
            ggml_backend_tensor_set(u.region.tensor,u.bytes.data(),u.region.offset,u.region.bytes);
        ggml_backend_synchronize(s_->backend);
        s_->history.resize((size_t)s_->trial_position+n);s_->next_token=journal_[(size_t)n-1].next;
        if(s_->draft)s_->trial_hidden.resize((size_t)n*3*g_.n_embd);
        commit();
    }
    void restore() override { s_->rollback();journal_.clear();journal_bytes_=0; }
    int memory_batch(int target) override { return s_->batch_budget(target); }
    int prefix_columns(int n, bool fresh) const override { return fresh && s_->options.enc_skip ? std::max(0, n - s_->replay) : 0; }
    bool every_column() const override { return !s_->options.dump_all.empty(); }
    bool has_drafts() const override { return s_->draft != nullptr; }
    std::vector<Draft> drafts() override {
        s_->prepare_drafts();
        std::vector<Draft> d;
        for (size_t i = 0; i < s_->draft_ids.size(); ++i) d.push_back({s_->draft_ids[i], s_->draft_conf[i]});
        return d;
    }
    void prefix_supported() const override {
        cluster::prefix_request([&] { cluster::require(model_id_.size() == 64, "selected prefixes require --model-id SHA256; the Python client computes it"); });
    }
    std::string role() const { return lo_ == 0 && hi_ == (int) g_.n_layer ? "solo" : "stage " + std::to_string(lo_) + "-" + std::to_string(hi_); }
    std::string memory_role() const {return role()+"@"+occurrence_;}
    void save_prefix(const std::string & name, const PrefixMeta & meta) override {
        cluster::prefix_request([&] {
            cluster::require(meta.stamp.size() == 32 && meta.predicted >= 0, "invalid prefix checkpoint");
            ClusterPrefix::save(*s_->dense, s_->signature(), role(), s_->options.prefix_dir, name, {meta.stamp, s_->history, meta.limit, meta.predicted},uint64_t(s_->options.ram_margin*1024*1024*1024));
        });
    }
    PrefixMeta check_prefix(const std::string & name, const std::string & stamp) override {
        cluster::prefix_request([&] {
            const bool memory=name.rfind("ar_",0)==0||name.rfind("av_",0)==0||name.rfind("at_",0)==0;
            checked_ = ClusterPrefix::validate(*s_->dense, s_->signature(), memory?memory_role():role(), s_->options.prefix_dir, name, s_->options.capacity);
            cluster::require(stamp.empty() || checked_->meta.stamp == stamp, "the two prefix files are from different saves");
        });
        const auto & m = checked_->meta;
        return {m.stamp, m.history, m.limit, m.predicted};
    }
    void load_prefix() override { s_->restore_prefix(*checked_); checked_.reset(); }

    MemoryCachePart memory_cache(const MemoryCacheRequest & q) override {
        MemoryCachePart out;out.occurrence=occurrence_;out.lo=lo_;out.hi=hi_;
        if(q.action=="ping")return out;
        const auto name=(q.action=="stat"?"at_0_0_":q.action=="erase"?"ar_0_0_":q.storage=="vram"?"av_":"ar_")+
            ((q.action=="stat"||q.action=="erase")?std::string{}:std::to_string(q.limit)+"_"+std::to_string(q.floor)+"_")+q.name;
        cluster::prefix_request([&]{
            if(q.action=="save"||q.action=="erase")ClusterPrefix::save(*s_->dense,s_->signature(),memory_role(),{},name,{q.stamp,s_->history,q.context,q.predicted},uint64_t(s_->options.ram_margin*1024*1024*1024));
            else if(q.action=="validate"||q.action=="restore") {
                checked_=ClusterPrefix::validate(*s_->dense,s_->signature(),memory_role(),{},name,s_->options.capacity);
                cluster::require(checked_->meta.stamp==q.stamp,"stage memory snapshot generation differs");
            }else cluster::require(q.action=="stat","invalid stage snapshot action");
        });
        if(q.action=="restore"){s_->restore_prefix(*checked_);checked_.reset();}
        auto sizes=ClusterPrefix::memory_sizes(name,memory_role());auto meta=ClusterPrefix::memory_meta(name,memory_role());
        out.ram=sizes.first;out.vram=sizes.second;out.tokens=(int)meta.history.size();out.context=meta.limit;out.exists=!meta.history.empty();return out;
    }
    double busy_ms() const override { return s_->busy_ms; }
    int64_t busy_tokens() const override { return s_->busy_tokens; }
    uint64_t side_bytes() const override { return side_bytes_; }
    bool owns_layer(int layer) const override { return layer >= lo_ && layer < hi_; }
    bool move_experts(int layer, const std::vector<int32_t> & experts, int target_tier, std::string & err) override {
        if (!s_ || !s_->tier) { err = "스테이지가 초기화되지 않았습니다."; return false; }
        std::fprintf(stderr, "stage: move-experts layer=%d target=%d experts=%zu\n", layer, target_tier, experts.size());
        const bool moved = s_->tier->move_experts(layer, experts, target_tier, err);
        if (!moved) std::fprintf(stderr, "stage: move-experts layer=%d rejected: %s\n", layer, err.c_str());
        s_->report_placement(true);
        return moved;
    }
    void set_lru_policy(int win, int min_miss, bool cpu_first = true) override {
        if (s_ && s_->tier) s_->tier->set_lru_policy(win, min_miss, cpu_first);
    }
    bool set_layer_slot_limits(int layer, const std::array<int32_t, 3>& limits, std::string& err) override {
        if (!s_ || !s_->tier) { err = "스테이지가 초기화되지 않았습니다."; return false; }
        if (!s_->tier->set_layer_slot_limits(layer, limits, err)) return false;
        s_->report_placement(true);
        return true;
    }
    bool set_margins(double ram_margin_gib, double vram_margin_gib, std::string& err) override {
        if (!s_) { err = "스테이지가 초기화되지 않았습니다."; return false; }
        return s_->set_live_margins(ram_margin_gib, vram_margin_gib, err);
    }

private:
    struct Journal {int pos,next=-1;std::vector<cluster::Stage::Undo> undo;};
    std::vector<Journal> journal_;
    size_t journal_bytes_=0;
    void checkpoint(const Step & st) {
        if(!s_->trial || !s_->options.prefix_commit || (!journal_.empty() && journal_.back().pos==st.pos0))return;
        cluster::require(st.n==1,"prefix journal requires token pipeline");
        if(transfers_)transfers_->protect_source();
        auto regions=s_->dense->trial_write_regions(st.pos0,st.n);size_t bytes=0;for(auto r:regions)bytes+=r.bytes;
        cluster::require(bytes<=(64ull<<20)-std::min<size_t>(journal_bytes_,64ull<<20),"prefix journal exceeds 64 MiB bound");
        cluster::require(moe_sys::mem_available_bytes()>uint64_t(s_->options.ram_margin*1073741824.0)+bytes,"prefix journal would cross RAM reserve");
        Journal j;j.pos=st.pos0;
        for(auto r:regions){cluster::Stage::Undo u{r,Bytes(r.bytes)};ggml_backend_tensor_get(r.tensor,u.bytes.data(),r.offset,r.bytes);j.undo.push_back(std::move(u));}
        journal_bytes_+=bytes;journal_.push_back(std::move(j));
    }
    std::string path_, model_id_;
    std::string occurrence_;
    std::vector<std::string> args_;
    MoeGeometry g_;
    std::unique_ptr<cluster::Stage> s_;
    illama::moe::StageActivity stage_activity_;
    std::unique_ptr<illama::GgufModel> embedding_source_;
    std::unique_ptr<ClusterTransfers> transfers_;
    std::vector<int64_t> produce_, after_;   // later stages read these: this stage's own layers / earlier ones it forwards
    std::vector<MoeDense::WireRegion> expected_;
    std::unique_ptr<ClusterPrefix::Loaded> checked_;
    Step step_;
    int lo_ = 0, hi_ = 0;
    bool got_handoff_ = false;
    uint64_t side_bytes_ = 0;
};

const bool registered = (register_model("moe", [](const std::string & path, const std::vector<std::string> & args) -> std::unique_ptr<StageModel> {
    return std::make_unique<Moe>(path, args);
}), true);
}  // namespace
}  // namespace illama::stage
