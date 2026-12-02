#pragma once
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <limits>
#include <unordered_set>
#include <vector>

namespace illama::moe::residency {
struct Candidate { int64_t id; uint64_t bytes; };
inline uint64_t slot_bytes(uint64_t bytes) {
    return bytes > std::numeric_limits<uint64_t>::max() - 255 ? 0 : (bytes + 255) / 256 * 256;
}
// slots <= 0 means no count cap when a byte budget exists (the distributed stage's auto GPU budget).
inline std::vector<Candidate> gpu_head(const std::vector<Candidate>& ranked, int64_t slots, uint64_t budget) {
    std::vector<Candidate> result;
    if (slots <= 0 && budget == 0) return result;
    const uint64_t limit = budget ? budget : std::numeric_limits<uint64_t>::max();
    uint64_t used = 0;
    std::unordered_set<int64_t> seen;
    for (const auto& c : ranked) {
        if (slots > 0 && result.size() >= (uint64_t) slots) break;
        if (c.id < 0 || !c.bytes || !seen.insert(c.id).second) continue;
        const uint64_t padded = slot_bytes(c.bytes);
        if (!padded || padded > limit - used) break;
        used += padded; result.push_back(c);
    }
    return result;
}
// Strict rank prefix after excluding the experts ACTUALLY held on a GPU.
inline std::vector<Candidate> ram_prefix(const std::vector<Candidate>& ranked,
                                       const std::unordered_set<int64_t>& gpu, uint64_t budget) {
    std::vector<Candidate> out; std::unordered_set<int64_t> seen;
    uint64_t used=0;
    for(const auto& c:ranked) {
        if(c.id<0 || !c.bytes || !seen.insert(c.id).second || gpu.count(c.id))continue;
        if(c.bytes>budget-used)break;
        used+=c.bytes;out.push_back(c);
    }
    return out;
}
struct ArenaSpan { int64_t id; uint64_t offset, bytes; };
struct ArenaMove { int64_t id; uint64_t source, target, bytes; };
constexpr uint64_t from_file=std::numeric_limits<uint64_t>::max();
// Retained spans compact to the left in physical order. Every memmove destination
// is <= its source, so no later retained source is destroyed. Missing experts are
// read only AFTER all retained copies finish. No second full arena is allocated.
inline std::vector<ArenaMove> compact_plan(const std::vector<Candidate>& wanted,
                                         std::vector<ArenaSpan> existing) {
    std::unordered_map<int64_t,uint64_t> sizes;
    for(const auto& c:wanted)sizes.emplace(c.id,c.bytes);
    std::sort(existing.begin(),existing.end(),[](auto a,auto b){return a.offset<b.offset;});
    std::vector<ArenaMove> out;std::unordered_set<int64_t> kept;uint64_t at=0;
    for(const auto& s:existing) {
        auto i=sizes.find(s.id);
        if(i==sizes.end() || s.bytes<i->second || !kept.insert(s.id).second)continue;
        out.push_back({s.id,s.offset,at,i->second});at+=i->second;
    }
    for(const auto& c:wanted)if(!kept.count(c.id)) {
        out.push_back({c.id,from_file,at,c.bytes});at+=c.bytes;
    }
    return out;
}
inline bool fits(uint64_t available, uint64_t allocation, uint64_t reserve) {
    return available >= reserve && allocation <= available - reserve;
}
// Called only at a quiescent allocation boundary, before any arena pointers are collected.
// Reclaiming is not permission to exceed the reserve: the measured availability must pass again.
template<class Available, class Reclaim>
inline bool ensure_available(Available available, uint64_t allocation, uint64_t reserve, Reclaim reclaim) {
    if (fits(available(), allocation, reserve)) return true;
    return reclaim(allocation) && fits(available(), allocation, reserve);
}
}  // namespace illama::moe::residency
