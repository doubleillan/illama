// Tiny real CPU/CUDA expert calculations: no model files or large arena.
// The rank must not disable caller-requested GPU/RAM replacement. Check both
// switches independently, exclusive ownership, file reuse and numerical output.
#include "illama_moe_tier.hpp"
#include "ggml.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
using namespace illama::moe;

static int checks=0;
static void check(bool ok,const char* why) {
    ++checks;
    if(!ok)throw std::runtime_error(why);
}
struct Blobs final:MoeBlobSource {
    std::vector<std::vector<uint8_t>> data;
    size_t largest=0;
    mutable std::atomic<int> reads{0};
    const char* kind()const override{return "adaptive regression fixture";}
    bool open(std::string&)override{return true;}
    size_t blob_bytes()const override{return largest;}
    size_t expert_bytes(int64_t,int64_t e)const override{return data.at((size_t)e).size();}
    void read(int64_t,int64_t e,uint8_t* dst)const override {
        ++reads;
        const auto& v=data.at((size_t)e);std::memcpy(dst,v.data(),v.size());
    }
};
static double relative(const std::vector<float>& a,const std::vector<float>& b) {
    double n=0,d=0;
    for(size_t i=0;i<a.size();++i){double v=a[i]-b[i];n+=v*v;d+=(double)b[i]*b[i];}
    return std::sqrt(n/std::max(d,1e-30));
}
int main()try {
    MoeMoeGeom g;g.n_embd=256;g.n_ff=256;g.n_layers=1;g.n_experts=8;g.top_k=1;
    g.gu_type=GGML_TYPE_Q2_K;g.d_type=GGML_TYPE_Q2_K;
    g.cls_gu={GGML_TYPE_Q2_K,GGML_TYPE_Q3_K};g.cls_d=g.cls_gu;
    g.eclass={0,1,0,1,0,1,0,1};
    Blobs src;std::string err;std::mt19937 rng(6188);
    std::normal_distribution<float> nd(0.f,0.05f);
    std::vector<float> f32(256*256),importance(256,1.f),x(256);
    for(auto& v:x)v=nd(rng)*4;
    for(int e=0;e<8;++e) {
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
    const float weight=1.f;
    std::vector<std::vector<float>> reference(8,std::vector<float>(256));
    {
        IllamaMoeTier cpu;MoeMoeConfig c;c.cpu_only=true;c.threads=1;c.pin=false;
        check(cpu.init(g,&src,c,err),err.c_str());
        for(int32_t e=0;e<8;++e)check(cpu.run(0,&e,&weight,x.data(),reference[e].data()),"CPU reference");
    }
    std::vector<std::pair<int32_t,int32_t>> rank;
    for(int e=0;e<8;++e)rank.emplace_back(0,e);
    // A fully cached stage has an empty RAM complement even without a rank file.
    // The stage can also build the RAM side separately before opening its cache.
    const std::vector<std::pair<int32_t,int32_t>> local_rank{{0,0},{0,1}};
    for (bool prebuild_ram : {false, true}) {
        MoeMoeConfig c;
        c.threads=1; c.slots=2; c.arena_skip_resident=true; c.dynamic_arena=true;
        c.arena_gib=c.max_arena_gib=0.125;
        c.mem_floor_gib=1;
        IllamaMoeTier tier;
        check(tier.init(g,&src,c,err),err.c_str());
        const int reads_before=src.reads.load();
        if (prebuild_ram) check(tier.build_arena_ranked(local_rank,err),err.c_str());
        check(tier.seed_from_ranked(local_rank,err),err.c_str());
        check(tier.resident()==2 && tier.resident(0,0) && tier.resident(0,1),"full stage GPU residency");
        check(tier.arena_experts()==0 && tier.arena_gib()==0,"empty RAM complement allocated an arena");
        check(src.reads.load()==reads_before+2,"fully cached stage reread GPU or out-of-stage experts");
    }
    {
        MoeMoeConfig c;
        c.threads=1; c.slots=2; c.arena_skip_resident=true; c.ranked_residency=true;
        c.arena_gib=c.max_arena_gib=0.125;
        c.mem_floor_gib=1;
        IllamaMoeTier tier;
        check(tier.init(g,&src,c,err),err.c_str());
        check(tier.build_arena_ranked(local_rank,err),err.c_str());
        check(tier.arena_experts()==0,"prebuild should reserve no RAM for an entirely planned GPU stage");
        tier.set_slot_gib((src.data[0].size()+255)/256*256/1073741824.0);
        check(tier.seed_from_ranked(local_rank,err),err.c_str());
        check(tier.resident()==1 && tier.resident(0,0),"actual GPU slot count");
        check(tier.arena_experts()==1 && tier.in_arena(0,1),"RAM complement ignored the actual GPU slot count");
    }
    double worst=0;
    for(bool ranked:{false,true})for(bool gpu_adapt:{false,true})for(bool ram_adapt:{false,true}) {
        MoeMoeConfig c;c.threads=1;c.slots=2;c.pf_b=0;c.pcie_frac=1;c.tier_batch_pcie=1;
        c.dither=false;c.arena_skip_resident=true;c.ranked_residency=ranked;
        c.vram_lru=gpu_adapt;c.arena_adapt=ram_adapt;c.chunk_prefetch=false;
        c.arena_gib=c.max_arena_gib=(src.data[2].size()+src.data[3].size())/1073741824.0;
        c.mem_floor_gib=4;
        IllamaMoeTier tier;check(tier.init(g,&src,c,err),err.c_str());
        check(tier.seed_from_ranked(rank,err),err.c_str());
        check(tier.resident(0,0)&&tier.resident(0,1),"initial GPU rank");
        check(tier.in_arena(0,2)&&tier.in_arena(0,3),"initial RAM complement");
        auto exclusive=[&] {
            for(int e=0;e<8;++e)check(!(tier.resident(0,e)&&tier.in_arena(0,e)),"duplicate GPU/RAM expert");
            check(tier.resident()==2,"GPU slot budget changed");
            check(tier.arena_experts()==2,"RAM slot budget changed");
        };
        auto run=[&](int32_t e) {
            std::vector<float> out(256);
            check(tier.run(0,&e,&weight,x.data(),out.data()),"CUDA run");
            double r=relative(out,reference[e]);worst=std::max(worst,r);
            check(std::isfinite(r)&&r<0.03,"cache transfer changed expert output");
            exclusive();
        };
        exclusive();tier.reset_stats();
        // Existing RAM -> GPU after the second recent miss, preserving the victim in RAM.
        run(2);run(2);
        check(tier.resident(0,2)==gpu_adapt,"GPU replacement flag not respected");
        if(gpu_adapt)check(tier.in_arena(0,0)&&!tier.in_arena(0,2),"GPU demotion did not preserve RAM ownership");
        // Source/file -> RAM on first access, then no source read on reuse.
        const auto old_reads=tier.stats().file_tier;
        run(7);
        check(tier.stats().file_tier>old_reads,"fixture failed to exercise file tier");
        check(tier.in_arena(0,7)==ram_adapt,"RAM replacement flag not respected");
        const auto reads=tier.stats().file_tier;
        run(7);
        check((tier.stats().file_tier==reads)==ram_adapt,"RAM reuse did not suppress source read");
        if(gpu_adapt&&ram_adapt)check(tier.resident(0,7)&&tier.in_arena(0,1),"file -> RAM -> GPU/demotion chain failed");
        // Subsequent reads must still compute the original experts after multiple exchanges.
        for(int32_t e:{0,0,1,1,6,6,3,3,7,7,2,2})run(e);
        check((tier.stats().vram_swaps>0)==gpu_adapt,"GPU swap counter mismatch");
        check((tier.stats().arena_swaps>0)==ram_adapt,"RAM swap counter mismatch");
        if(ranked && ram_adapt) {
            std::vector<int> before;
            for(int e=0;e<8;++e)if(tier.in_arena(0,e))before.push_back(e);
            const int reads_before=src.reads.load();
            const auto freed=tier.shrink_arena((uint64_t)(tier.arena_gib()*1073741824.0/2),err);
            check(freed>0,"RAM pressure did not free bytes");
            check(src.reads.load()==reads_before,"RAM shrink reread ranked experts");
            for(int e=0;e<8;++e)if(tier.in_arena(0,e))
                check(std::find(before.begin(),before.end(),e)!=before.end(),"RAM shrink changed the working set");
        }
        std::printf("PASS ranked=%d GPU=%d RAM=%d: gpu_swaps=%lld ram_swaps=%lld demotes=%lld file_reads=%lld\n",
                    ranked,gpu_adapt,ram_adapt,(long long)tier.stats().vram_swaps,(long long)tier.stats().arena_swaps,
                    (long long)tier.stats().vram_demotes,(long long)tier.stats().file_tier);
    }
    std::printf("PASS %d checks; worst CPU/CUDA relative difference %.6g\n",checks,worst);
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL after %d checks: %s\n",checks,e.what());return 1;}
