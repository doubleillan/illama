#pragma once
#include "illama_net.hpp"
#include <string>
#include <vector>
namespace illama::stage {
inline const std::string memory_cache_probe="illama_memory_cache_capability_v2_"+std::string(81,'x');
struct MemoryCacheRequest {
    std::string action,name,stamp,storage="ram";
    uint64_t limit=INT64_MAX,floor=0;
    int context=0,predicted=0;
};
struct MemoryCachePart {
    std::string occurrence;
    int lo=0,hi=0,tokens=0,context=0;
    uint64_t ram=0,vram=0;
    bool exists=false;
};
using MemoryCacheReply=std::vector<MemoryCachePart>;
inline net::Bytes memory_cache_pack(const MemoryCacheRequest & q) {
    net::Bytes b;net::put(b,1);for(auto * s:{&q.action,&q.name,&q.stamp,&q.storage})net::put_string(b,*s);
    net::put(b,q.limit);net::put(b,q.floor);net::put(b,q.context);net::put(b,uint64_t(int64_t(q.predicted)));return b;
}
inline MemoryCacheRequest memory_cache_unpack(const net::Bytes& b) {
    size_t at=0;if(net::get(b,at)!=1)throw net::RequestError("Snapshot protocol version mismatch");MemoryCacheRequest q;
    q.action=net::get_string(b,at);q.name=net::get_string(b,at);q.stamp=net::get_string(b,at);q.storage=net::get_string(b,at);
    q.limit=net::get(b,at);q.floor=net::get(b,at);const auto context=net::get(b,at);const auto predicted=at<b.size()?net::get(b,at):0;net::end(b,at);
    if(predicted>INT32_MAX&&predicted!=UINT64_MAX)throw net::RequestError("Invalid snapshot prediction");q.predicted=(int)(int64_t)predicted;
    if(q.name.empty()||q.name.size()>100||q.name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=std::string::npos||
       q.stamp.size()>32||(q.storage!="ram"&&q.storage!="vram"&&q.storage!="disk"&&q.storage!="disk")||context>INT32_MAX||q.limit>uint64_t(INT64_MAX))throw net::RequestError("Invalid memory snapshot request");
    q.context=(int)context;return q;
}
inline net::Bytes memory_cache_pack(const MemoryCacheReply & rows) {
    net::Bytes b;net::put(b,1);net::put(b,rows.size());
    for(const auto & r:rows){net::put_string(b,r.occurrence);net::put(b,r.lo);net::put(b,r.hi);net::put(b,r.tokens);net::put(b,r.context);net::put(b,r.ram);net::put(b,r.vram);net::put(b,r.exists);}
    return b;
}
inline MemoryCacheReply memory_cache_reply(const net::Bytes& b) {
    size_t at=0;if(net::get(b,at)!=1)throw net::RequestError("Snapshot reply version mismatch");const auto count=net::get(b,at);
    if(count>4096)throw net::RequestError("Too many snapshot stage rows");MemoryCacheReply rows;
    for(uint64_t i=0;i<count;++i){MemoryCachePart r;r.occurrence=net::get_string(b,at);r.lo=(int)net::get(b,at);r.hi=(int)net::get(b,at);r.tokens=(int)net::get(b,at);r.context=(int)net::get(b,at);r.ram=net::get(b,at);r.vram=net::get(b,at);r.exists=net::get(b,at)!=0;rows.push_back(std::move(r));}
    net::end(b,at);return rows;
}
// The sampler's own source link. An empty reply means there are no earlier stage rows.
bool memory_cache_linked();
MemoryCacheReply memory_cache_remote(const MemoryCacheRequest& request);
} // namespace illama::stage
