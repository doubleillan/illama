// Real decode CPU/file groups through gpu_run, with tiny mixed-format weights.
// Run once with ILLAMA_DECODE_READ_OVERLAP=0 and once with =1. Both must match
// the CPU reference bit for bit; no timing threshold is used as a correctness test.
#include "illama_moe_tier.hpp"
#include "ggml.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <thread>
using namespace illama::moe;

static int checks=0;
static void check(bool ok,const char* why) {
    ++checks;
    if(!ok)throw std::runtime_error(why);
}
struct Blobs final:MoeBlobSource {
    std::vector<std::vector<uint8_t>> data;
    size_t largest=0;
    mutable std::atomic<int> active{0},parts{0},failures{0};
    int fail_expert=-1;
    const char* kind()const override{return "decode overlap fixture";}
    bool open(std::string&)override{return true;}
    size_t blob_bytes()const override{return largest;}
    size_t expert_bytes(int64_t,int64_t e)const override{return data.at((size_t)e).size();}
    void read(int64_t,int64_t e,uint8_t* dst)const override {
        const auto& b=data.at((size_t)e);std::memcpy(dst,b.data(),b.size());
    }
    void read_part(int64_t,int64_t e,int p,int n,uint8_t* dst)const override {
        struct Active {std::atomic<int>& value;Active(std::atomic<int>& v):value(v){++value;}~Active(){--value;}} guard(active);
        ++parts;
        // Make outstanding tasks observable on the failure path; independent parts own disjoint bytes.
        std::this_thread::sleep_for(std::chrono::milliseconds(p==0?1:3));
        if(e==fail_expert && p==0){++failures;throw std::runtime_error("injected overlap read failure");}
        const auto& b=data.at((size_t)e);
        const size_t lo=b.size()*(size_t)p/(size_t)n,hi=b.size()*(size_t)(p+1)/(size_t)n;
        std::memcpy(dst+lo,b.data()+lo,hi-lo);
    }
};
static void setenv_local(const char* key,const char* value) {
#ifdef _WIN32
    _putenv_s(key,value);
#else
    setenv(key,value,1);
#endif
}
int main()try {
    // Exercise both adaptive direct-to-arena reads and scratch reads on the CPU path.
    setenv_local("ILLAMA_FILE_GPU","0");
    MoeMoeGeom g;g.n_embd=256;g.n_ff=256;g.n_layers=1;g.n_experts=12;g.top_k=4;
    g.gu_type=GGML_TYPE_Q2_K;g.d_type=GGML_TYPE_Q2_K;
    g.cls_gu={GGML_TYPE_Q2_K,GGML_TYPE_Q3_K};g.cls_d=g.cls_gu;
    for(int e=0;e<12;++e)g.eclass.push_back((int16_t)(e%2));
    Blobs src;std::string err;std::mt19937 rng(181118);
    std::normal_distribution<float> nd(0.f,0.05f);
    std::vector<float> f32(256*256),importance(256,1.f),x(256);
    for(auto& v:x)v=nd(rng)*4;
    for(int e=0;e<12;++e) {
        illama::kernels::cpu::NativeFmt f;
        check(moe_moe_class_layout(g,g.cls(0,e),f,err),err.c_str());
        std::vector<uint8_t> b((size_t)f.bytes);
        for(int role=0;role<3;++role) {
            for(auto& v:f32)v=nd(rng);
            const size_t off=role==0?0:role==1?f.up_off:f.down_off;
            ggml_quantize_chunk((ggml_type)g.cls_gu[g.cls(0,e)],f32.data(),b.data()+off,
                                0,256,256,importance.data());
        }
        src.largest=std::max(src.largest,b.size());src.data.push_back(std::move(b));
    }
    const std::array<float,4> weights={0.15f,0.2f,0.3f,0.35f};
    const std::array<std::array<int32_t,4>,6> cases={{{5,2,4,3},{6,7,8,9},{2,7,4,9},
                                                   {7,2,9,4},{6,7,2,9},{2,3,4,7}}};
    IllamaMoeTier cpu;MoeMoeConfig base;base.cpu_only=true;base.threads=2;base.pin=false;
    check(cpu.init(g,&src,base,err),err.c_str());
    std::vector<std::pair<int32_t,int32_t>> rank;
    for(int e=0;e<12;++e)rank.emplace_back(0,e);
    auto config=[&](bool adaptive) {
        MoeMoeConfig c;c.threads=2;c.pin=false;c.slots=2;c.pf_b=0;c.pcie_frac=0;
        c.dither=false;c.arena_skip_resident=true;c.ranked_residency=true;
        c.vram_lru=false;c.arena_adapt=adaptive;c.chunk_prefetch=false;c.mem_floor_gib=4;
        size_t bytes=0;for(int e=2;e<6;++e)bytes+=src.data[e].size();
        c.arena_gib=c.max_arena_gib=bytes/1073741824.0;
        return c;
    };
    for(bool adaptive:{false,true})for(size_t ci=0;ci<cases.size();++ci) {
        const auto& ids=cases[ci];std::vector<float> reference(256),out(256);
        check(cpu.run(0,ids.data(),weights.data(),x.data(),reference.data()),"CPU reference");
        IllamaMoeTier tier;check(tier.init(g,&src,config(adaptive),err),err.c_str());
        check(tier.seed_from_ranked(rank,err),err.c_str());
        for(int e=2;e<6;++e)check(tier.in_arena(0,e),"fixture RAM seed");
        tier.reset_stats();src.parts=0;
        check(tier.run(0,ids.data(),weights.data(),x.data(),out.data()),"mixed decode run");
        check(std::memcmp(reference.data(),out.data(),out.size()*sizeof(float))==0,"decode output differs bitwise");
        int missing=0;for(int e:ids)missing+=e>=6;
        const auto& st=tier.stats();
        check(st.cpu==4 && st.hits==0 && st.pcie==0,"CPU routing group coverage");
        check(st.file_tier==missing,"file group count mismatch");
        check((src.parts.load()>0)==(missing>0),"fixture did not exercise split reads");
        check(src.active.load()==0,"decode returned with active readers");
        check(st.file_ms>=0 && std::isfinite(st.file_ms),"invalid file timing");
        std::printf("PASS adaptive=%d case=%zu RAM=%d file=%d parts=%d\n",adaptive,ci,4-missing,missing,src.parts.load());
    }
    for(bool adaptive:{false,true}) {
        IllamaMoeTier tier;check(tier.init(g,&src,config(adaptive),err),err.c_str());
        check(tier.seed_from_ranked(rank,err),err.c_str());
        const auto& ids=cases[2];std::vector<float> out(256);
        src.fail_expert=7;src.parts=0;src.failures=0;
        bool threw=false;
        try {tier.run(0,ids.data(),weights.data(),x.data(),out.data());}
        catch(const std::exception& e){threw=std::string(e.what()).find("injected overlap read failure")!=std::string::npos;}
        check(threw && src.failures.load()==1,"reader exception not propagated");
        check(src.active.load()==0,"failed decode left readers using call locals");
        check(src.parts.load()==8,"reader failure skipped outstanding parts");
        src.fail_expert=-1;
        // A failed direct read may have partially overwritten an unpublished victim; destroy this tier.
    }
    // Shared routes in two rows must consume a single staged copy. The second
    // prediction extends the first while its DMA may still be in flight.
    {
        const int32_t ids[]={2,3,4,5, 5,4,2,3};
        const int32_t more[]={2,3,3};
        std::vector<float> rows=x, w(weights.begin(),weights.end());
        rows.insert(rows.end(),x.begin(),x.end());
        w.insert(w.end(),weights.begin(),weights.end());
        std::vector<float> expected(512),actual(512);
        auto cfg=config(false);cfg.pf_b=2;cfg.tier_batch_pcie=1;
        IllamaMoeTier tier;
        check(tier.init(g,&src,cfg,err),err.c_str());
        check(tier.seed_from_ranked(rank,err),err.c_str());
        check(tier.run_multi(0,2,ids,w.data(),rows.data(),expected.data()),"verify baseline");
        tier.reset_stats();
        std::array<int32_t,2*MoeMoeConfig::kPredW> predictions;
        predictions.fill(-1);
        predictions[0]=5; predictions[1]=2; predictions[MoeMoeConfig::kPredW]=2;
        tier.prefetch_rows(0,predictions.data(),2,1);
        tier.prefetch_multi(0,more,3,2);
        check(tier.stats().prefetch_issued==2,"duplicate prediction DMA");
        check(tier.run_multi(0,2,ids,w.data(),rows.data(),actual.data()),"verify prefetched");
        check(tier.stats().prefetched_useful==2,"verify did not reuse both predictions");
        check(expected==actual,"verify order changed output");
    }
    std::printf("PASS %d decode overlap checks (mode=%s)\n",checks,
                std::getenv("ILLAMA_DECODE_READ_OVERLAP")?std::getenv("ILLAMA_DECODE_READ_OVERLAP"):"default");
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL after %d checks: %s\n",checks,e.what());return 1;}
