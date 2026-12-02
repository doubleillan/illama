#pragma once
#include "illama_net.hpp"
#include <cstring>
namespace moe_lossless {
// All original bits are restored; unused/noncanonical mask entries take the legacy path.
inline bool pack(const uint8_t * ids,const uint8_t * masks,size_t bytes,illama::net::Bytes & out) {
    if(bytes%4)return false;
    out.resize(bytes);
    for(size_t p=0;p<bytes;p+=4) {
        uint32_t i,m;std::memcpy(&i,ids+p,4);std::memcpy(&m,masks+p,4);
        if(i>=0x80000000u || (m!=0 && m!=0xff800000u)) {out.clear();return false;}
        i|=m&0x80000000u;std::memcpy(out.data()+p,&i,4);
    }
    return true;
}
inline void unpack(const uint8_t * src,size_t bytes,illama::net::Bytes & ids,illama::net::Bytes & masks) {
    if(bytes%4)throw std::runtime_error("invalid packed selection");
    ids.resize(bytes);masks.resize(bytes);
    for(size_t p=0;p<bytes;p+=4) {uint32_t i;std::memcpy(&i,src+p,4);const uint32_t m=(i&0x80000000u)?0xff800000u:0;i&=0x7fffffffu;std::memcpy(ids.data()+p,&i,4);std::memcpy(masks.data()+p,&m,4);}
}
}
