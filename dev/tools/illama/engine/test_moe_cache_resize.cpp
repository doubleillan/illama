// Real CUDA cache resize: preserve hot slots, read only added slots, and free an empty RAM tail.
#include "illama_moe_tier.hpp"
#include "ggml.h"
#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#endif
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
using namespace illama::moe;
static int checks=0;
static void check(bool ok,const std::string& why){++checks;if(!ok)throw std::runtime_error(why);}
struct Blobs final:MoeBlobSource {
    std::vector<std::vector<uint8_t>> data;
    mutable std::atomic<int> reads{0};
    bool fail_move_read = false;
    const char* kind()const override{return "cache resize fixture";}
    bool open(std::string&)override{return true;}
    size_t blob_bytes()const override{return data[0].size();}
    size_t expert_bytes(int64_t,int64_t)const override{return blob_bytes();}
    void read(int64_t,int64_t e,uint8_t* out)const override{++reads;std::memcpy(out,data[e].data(),blob_bytes());}
    void read_for_move(int64_t layer,int64_t e,uint8_t* out)const override {
        if(fail_move_read) throw std::runtime_error("injected expert file read failure");
        read(layer,e,out);
    }
};
int main()try {
    MoeMoeGeom g;g.n_embd=2048;g.n_ff=2048;g.n_layers=1;g.n_experts=16;g.top_k=1;
    g.gu_type=GGML_TYPE_Q8_0;g.d_type=GGML_TYPE_Q8_0;
    illama::kernels::cpu::NativeFmt f;std::string err;
    check(moe_moe_blob_layout(g,f,err),err);
    Blobs src;
    // Q8_0 blocks: finite scale and small signed values, distinct for every expert.
    for(int e=0;e<g.n_experts;++e) {
        std::vector<uint8_t> bytes((size_t)f.bytes);
        for(size_t off=0;off<bytes.size();off+=34) {
            const uint16_t scale=0x1400;std::memcpy(bytes.data()+off,&scale,2);
            for(size_t j=2;j<34;++j)bytes[off+j]=(uint8_t)((j+e)%7-3);
        }
        src.data.push_back(std::move(bytes));
    }
    MoeMoeConfig cfg;cfg.threads=2;cfg.slots=0;cfg.slot_gib=0.125;cfg.cache_capacity_gib=0.150;
    cfg.pf_b=0;cfg.pcie_frac=0;cfg.vram_lru=true;cfg.arena_adapt=true;cfg.ranked_residency=true;
    cfg.arena_skip_resident=true;cfg.arena_gib=cfg.max_arena_gib=0.05;cfg.mem_floor_gib=0;cfg.chunk_prefetch=false;
    IllamaMoeTier tier;check(tier.init(g,&src,cfg,err),err);
    std::vector<std::pair<int32_t,int32_t>> rank;for(int e=0;e<g.n_experts;++e)rank.push_back({0,e});
    check(tier.seed_from_ranked(rank,err),err);check(tier.cache_resizable(),"fixture needs CUDA VMM");
    std::vector<float> x(g.n_embd),original(g.n_embd),out(g.n_embd);for(int i=0;i<g.n_embd;++i)x[i]=(i%5-2)*0.1f;
    const int32_t id=0;const float weight=1;
    check(tier.run(0,&id,&weight,x.data(),original.data()),"initial GPU output");
#if defined(_WIN32)
    {
        StageActivity activity;
        activity.open("viewer_test",0,1,tier);
        const auto name="Local\\illama_stage_activity_"+std::to_string(GetCurrentProcessId())+"_viewer_test";
        HANDLE mapping=OpenFileMappingA(FILE_MAP_WRITE,FALSE,name.c_str());
        check(mapping!=nullptr,"stage activity mapping");
        auto* header=static_cast<volatile DWORD*>(MapViewOfFile(mapping,FILE_MAP_WRITE,0,0,32));
        check(header!=nullptr,"stage header");
        const DWORD sequence=header[6];
        activity.sample(tier);
        check(header[6]==sequence,"unobserved stage collected telemetry");
        header[7]=GetTickCount();
        activity.sample(tier);
        check(header[6]==sequence+2,"viewer did not receive stage snapshot");
        Sleep(65);
        header[7]=GetTickCount()-1000;
        activity.sample(tier);
        check(header[6]==sequence+2,"expired viewer kept sampling");
        header[7]=GetTickCount();
        activity.sample(tier);
        check(header[6]==sequence+4,"viewer did not resume");
        UnmapViewOfFile(const_cast<DWORD*>(header));
        CloseHandle(mapping);
    }
#endif
    auto file_count=[&] {
        int64_t expected=0;
        for(int e=0;e<g.n_experts;++e)if(!tier.resident(0,e)&&!tier.in_arena(0,e))++expected;
        check(tier.file_tier()==expected,"file expert count differs from actual residency");
    };
    auto output=[&] {
        check(tier.run(0,&id,&weight,x.data(),out.data()),"retained GPU output");
        check(std::memcmp(original.data(),out.data(),out.size()*sizeof(float))==0,"resident bytes changed across resize");
        file_count();
    };
    const auto count=tier.resident();const int reads=src.reads.load();
    check(tier.resize_cache(0.0625,err),err);
    check(tier.resident()<count && tier.resident(0,0),"shrink did not retain head");
    check(src.reads.load()==reads,"shrink read source weights");output();
    const auto kept=tier.resident();
    check(tier.resize_cache(0.150,err),err);output();
    check(tier.resident()>kept,"grow did not add experts");
    check(src.reads.load()-reads<=tier.resident()-kept,"grow reread retained experts");
    for(int e=0;e<g.n_experts;++e)check(!(tier.resident(0,e)&&tier.in_arena(0,e)),"GPU/RAM duplicate after grow");
    const int before_empty_trim=src.reads.load();
    const auto freed=tier.shrink_arena((uint64_t)(tier.arena_gib()*1073741824.0)-1,err);
    check(freed>0,"empty RAM tail was not released");check(src.reads.load()==before_empty_trim,"RAM trim read files");
    for(int i=0;i<3;++i){check(tier.resize_cache(0.0625,err),err);output();check(tier.resize_cache(0.150,err),err);output();}
    check(tier.resize_cache(0,err),err);check(tier.resident()==0,"zero resize leaves resident slots");file_count();
    check(tier.resize_cache(0.150,err),err);output();
    check(tier.resize_cache(0.0625,err),err);
    int32_t file_expert = -1;
    std::vector<bool> was_gpu, was_ram;
    for(int32_t e=0;e<g.n_experts;++e) {
        was_gpu.push_back(tier.resident(0,e));
        was_ram.push_back(tier.in_arena(0,e));
        if(!was_gpu.back() && !was_ram.back()) file_expert=e;
    }
    check(file_expert >= 0,"fixture needs a file-only expert");
    src.fail_move_read = true;
    check(!tier.move_experts(0,{file_expert},0,err) && err.find("injected expert file read failure") != std::string::npos,
          "a file read error must reject the move without unloading the model");
    for(int32_t e=0;e<g.n_experts;++e) {
        check(tier.resident(0,e)==was_gpu[e] && tier.in_arena(0,e)==was_ram[e],"failed move changed residency");
    }
    output();
    src.fail_move_read = false;
    check(tier.move_experts(0,{file_expert},0,err) && tier.resident(0,file_expert),"retry did not reach VRAM");
    check(tier.move_experts(0,{file_expert},1,err) && tier.in_arena(0,file_expert) && !tier.resident(0,file_expert),
          "VRAM to RAM move did not update residency");
    check(tier.move_experts(0,{file_expert},2,err) && !tier.in_arena(0,file_expert) && !tier.resident(0,file_expert),
          "RAM to file move did not update residency");
    check(tier.run(0,&id,&weight,x.data(),out.data()),"inference after successful moves");
    check(std::memcmp(original.data(),out.data(),out.size()*sizeof(float))==0,"expert output changed after moves");
    auto count_tiers=[&] {
        std::array<int32_t,3> counts{};
        for(int32_t e=0;e<g.n_experts;++e) ++counts[tier.resident(0,e)?0:tier.in_arena(0,e)?1:2];
        return counts;
    };
    const auto previous=count_tiers();
    check(previous[0]>0 && previous[1]>0,"test needs VRAM and RAM residents");
    const std::array<int32_t,3> tight={previous[0]-1,previous[1],previous[2]+1};
    check(tier.set_layer_slot_limits(0,tight,err),err);
    check(count_tiers()==tight,"reducing the VRAM limit must release a live slot");
    int32_t ram_expert=-1;
    for(int32_t e=0;e<g.n_experts;++e)if(tier.in_arena(0,e)&&!tier.resident(0,e)){ram_expert=e;break;}
    check(!tier.move_experts(0,{ram_expert},2,err) && count_tiers()==tight,"a move must respect the configured SSD limit");
    check(!tier.set_layer_slot_limits(0,{0,0,0},err) && count_tiers()==tight,"impossible limits must not change placement");
    check(tier.set_layer_slot_limits(0,{-1,-1,-1},err),"clear layer limits");
    check(tier.run(0,&id,&weight,x.data(),out.data()),"inference after changing limits");
    // Force a manual RAM extension, reuse its slots, then trim while the
    // original arena is still live. The GPU table must follow each move.
    std::vector<int32_t> batch;
    for(int32_t e=0;e<g.n_experts;++e)if(tier.resident(0,e))batch.push_back(e);
    check(batch.size()>=2,"fixture needs multiple VRAM residents");
    const auto start_bytes=(uint64_t)(tier.arena_gib()*1073741824.0);
    for(int pass=0;pass<3;++pass) {
        check(tier.move_experts(0,batch,1,err),err);
        for(auto e:batch)check(tier.in_arena(0,e)&&!tier.resident(0,e),"manual RAM ownership");
        check(tier.move_experts(0,batch,0,err),err);
        for(auto e:batch)check(!tier.in_arena(0,e)&&tier.resident(0,e),"manual GPU ownership");
    }
    if(tier.arena_gib()*1073741824.0>start_bytes)
        check(tier.shrink_arena(start_bytes,err)>0,"manual tail trim");
    output();
    std::printf("PASS %d cache resize checks; source reads=%d\n",checks,src.reads.load());return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL after %d checks: %s\n",checks,e.what());return 1;}
