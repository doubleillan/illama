#include "moe_residency.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
using namespace illama::moe::residency;
int main() {
    int checks = 0;
    auto check = [&](bool ok) { ++checks; if (!ok) { std::fprintf(stderr, "FAIL check %d\n", checks); std::exit(1); } };
    const std::vector<Candidate> rank{{-1,256},{0,257},{0,257},{1,256},{2,1024},{3,256}};
    auto h = gpu_head(rank, 0, 768);
    check(h.size()==2 && h[0].id==0 && h[1].id==1); // regression: GiB-only slots=0 used to exclude nothing
    check(gpu_head(rank, 1, 768).size()==1);
    check(gpu_head(rank, 0, 767).size()==1); // includes 256-byte GPU slot padding
    check(gpu_head(rank, 0, 0).empty());
    check(gpu_head(rank, 2, 0).size()==2);
    check(gpu_head({{0,1024},{1,256}},0,512).empty()); // the cache stops at the first non-fitting expert
    check(gpu_head({{0,UINT64_MAX}},0,UINT64_MAX).empty());
    constexpr uint64_t G=1ull<<30;
    check(fits(8*G,4*G,4*G));
    check(!fits(8*G-1,4*G,4*G));
    check(!fits(0,0,4*G));
    check(!fits(4*G-1,0,4*G));
    check(!fits(UINT64_MAX,UINT64_MAX,1));
    check(fits(4*G+(512ull<<20),512ull<<20,4*G));
    uint64_t free=4*G+(256ull<<20);int recoveries=0;
    auto available=[&] { return free; };
    check(ensure_available(available,512ull<<20,4*G,[&](uint64_t need) {
        ++recoveries;check(need==(512ull<<20));free+=G;return true;
    }));
    check(recoveries==1);
    check(ensure_available(available,512ull<<20,4*G,[&](uint64_t) { ++recoveries;return false; }));
    check(recoveries==1); // no needless shrinking when there is enough room
    free=4*G;
    check(!ensure_available(available,512ull<<20,4*G,[&](uint64_t) { return false; }));
    check(!ensure_available(available,512ull<<20,4*G,[&](uint64_t) { return true; })); // must measure again
    check(ensure_available(available,512ull<<20,4*G,[&](uint64_t) { free+=512ull<<20;return true; }));
    // Simulate GPU shrink/growth and RAM pressure with different expert sizes.
    // Check both the selected rank prefix and every preserved/reloaded byte.
    std::mt19937 rng(6188);
    std::vector<Candidate> full;
    for(int i=0;i<180;++i)full.push_back({i,17+(rng()%71)});
    std::shuffle(full.begin(),full.end(),rng);
    std::vector<uint8_t> arena(5000,0);
    std::vector<ArenaSpan> existing;
    for(int pass=0;pass<300;++pass) {
        std::unordered_set<int64_t> gpu;
        const int ng=(int)(rng()%120);
        for(int i=0;i<ng;++i)gpu.insert(full[i].id);
        const uint64_t cap=pass%29==0?0:100+(rng()%4900);
        auto wanted=ram_prefix(full,gpu,cap);
        uint64_t expected=0;size_t wi=0;
        for(const auto& c:full)if(!gpu.count(c.id)) {
            if(c.bytes>cap-expected)break;
            check(wi<wanted.size() && wanted[wi].id==c.id);++wi;expected+=c.bytes;
        }
        check(wi==wanted.size());
        const auto plan=compact_plan(wanted,existing);
        for(const auto& m:plan)if(m.source!=from_file) {
            check(m.target<=m.source);
            std::memmove(arena.data()+m.target,arena.data()+m.source,(size_t)m.bytes);
        }
        for(const auto& m:plan)if(m.source==from_file)
            std::memset(arena.data()+m.target,(int)m.id+1,(size_t)m.bytes);
        existing.clear();std::unordered_set<int64_t> ram;
        for(const auto& m:plan) {
            check(!gpu.count(m.id));check(ram.insert(m.id).second);
            for(uint64_t j=0;j<m.bytes;++j)check(arena[m.target+j]==(uint8_t)(m.id+1));
            existing.push_back({m.id,m.target,m.bytes});
        }
        check(ram.size()==wanted.size());
    }
    check(ram_prefix({{1,900},{2,100}}, {}, 500).empty());
    check(ram_prefix({{1,900},{2,100}}, {1}, 500).size()==1);
    check(ram_prefix({{1,50},{1,50},{2,50}}, {}, 100).size()==2);
    std::printf("PASS %d residency policy and byte preservation checks\n",checks);
}
