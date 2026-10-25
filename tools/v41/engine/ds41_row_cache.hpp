#pragma once
// Bounded four-way Engram cache. Frequency admission + ageing, inspired by
// NVIDIA/flare-local-inference cache.rs (Apache-2.0); independent C++ implementation.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#include <stdexcept>
namespace strata::v41 {
class Ds41RowCache {
    struct Entry { uint64_t key = UINT64_MAX, touched = 0; };
    std::vector<Entry> entries_;
    std::vector<uint8_t> bytes_, counts_;
    size_t row_ = 0, samples_ = 0;
    uint64_t clock_ = 0;
    static uint64_t hash(uint64_t x) {
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL; return x ^ (x >> 31);
    }
    size_t first(uint64_t k) const { return hash(k) % (entries_.size()/4) * 4; }
    unsigned frequency(uint64_t k) const {
        unsigned n=255; size_t width=counts_.size()/4;
        for (unsigned i=0;i<4;++i) n=std::min(n,(unsigned)counts_[i*width+hash(k+i*0x9e3779b97f4a7c15ULL)%width]);
        return n;
    }
    void observe(uint64_t k) {
        if (++samples_ >= counts_.size()*10) { for(auto & c:counts_) c/=2; samples_=0; }
        const size_t width=counts_.size()/4;
        for (unsigned i=0;i<4;++i) { auto & c=counts_[i*width+hash(k+i*0x9e3779b97f4a7c15ULL)%width]; if(c<255) ++c; }
    }
public:
    uint64_t hits=0, misses=0, evictions=0, admissions=0;
    Ds41RowCache(size_t budget,size_t row):row_(row) {
        const size_t counters=std::clamp<size_t>(budget/64,16,1<<20)/4*4;
        if (!row || budget<=counters || (budget-counters)/(4*(row+sizeof(Entry)))==0)
            throw std::runtime_error("Engram cache budget too small");
        const size_t rows=(budget-counters)/(4*(row+sizeof(Entry)))*4;
        entries_.resize(rows); bytes_.resize(rows*row); counts_.resize(counters);
    }
    size_t capacity() const { return entries_.size(); }
    size_t bytes() const { return entries_.capacity()*sizeof(Entry)+bytes_.capacity()+counts_.capacity(); }
    // Copies to caller-owned memory: eviction cannot invalidate an async gather.
    bool get(uint64_t k,uint8_t * out) {
        observe(k); ++clock_;
        for(size_t i=first(k),end=i+4;i<end;++i) if(entries_[i].key==k) {
            entries_[i].touched=clock_; std::memcpy(out,&bytes_[i*row_],row_); ++hits; return true;
        }
        ++misses; return false;
    }
    void insert(uint64_t k,const uint8_t * w,size_t nw,const uint8_t * s,size_t ns) {
        if(nw+ns!=row_) throw std::runtime_error("Engram cache row size mismatch");
        size_t victim=first(k);
        for(size_t i=victim,end=i+4;i<end;++i) {
            if(entries_[i].key==k || entries_[i].key==UINT64_MAX) { victim=i; break; }
            const auto a=frequency(entries_[i].key), b=frequency(entries_[victim].key);
            if(a<b || (a==b && entries_[i].touched<entries_[victim].touched)) victim=i;
        }
        auto & e=entries_[victim];
        if(e.key!=UINT64_MAX && e.key!=k && frequency(k)<frequency(e.key)) return;
        if(e.key!=k) { ++admissions; if(e.key!=UINT64_MAX) ++evictions; }
        e={k,++clock_}; std::memcpy(&bytes_[victim*row_],w,nw); if(ns)std::memcpy(&bytes_[victim*row_+nw],s,ns);
    }
};
}
