#pragma once
#include "illama_net.hpp"
#include "moe_checksum.hpp"
#ifdef _WIN32
#include <compressapi.h>
#endif

namespace illama::net::kv_codec {
inline std::array<uint8_t,32> checksum(const Bytes & data) {
    illama::moe::ClusterSHA256 hash;hash.update(data.data(),data.size());return hash.finish();
}
#ifdef _WIN32
struct Native {
    decltype(&CreateCompressor) create=nullptr;
    decltype(&Compress) compress=nullptr;
    decltype(&CloseCompressor) close=nullptr;
    decltype(&CreateDecompressor) create_decoder=nullptr;
    decltype(&Decompress) decompress=nullptr;
    decltype(&CloseDecompressor) close_decoder=nullptr;
    Native() {
        auto module=LoadLibraryExW(L"cabinet.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!module) return;
        create=reinterpret_cast<decltype(create)>(GetProcAddress(module,"CreateCompressor"));
        compress=reinterpret_cast<decltype(compress)>(GetProcAddress(module,"Compress"));
        close=reinterpret_cast<decltype(close)>(GetProcAddress(module,"CloseCompressor"));
        create_decoder=reinterpret_cast<decltype(create_decoder)>(GetProcAddress(module,"CreateDecompressor"));
        decompress=reinterpret_cast<decltype(decompress)>(GetProcAddress(module,"Decompress"));
        close_decoder=reinterpret_cast<decltype(close_decoder)>(GetProcAddress(module,"CloseDecompressor"));
    }
    bool ready() const {return create&&compress&&close&&create_decoder&&decompress&&close_decoder;}
};
inline Native & native() {static Native value;return value;}
#endif
inline uint64_t supported() {
#ifdef _WIN32
    return native().ready()?3:1;
#else
    return 1;
#endif
}
inline Bytes rle_encode(const Bytes & data) {
    Bytes out;out.reserve(data.size());size_t at=0;
    while (at<data.size()) {
        size_t run=1;
        while (at+run<data.size() && run<130 && data[at+run]==data[at]) ++run;
        if (run>=3) {out.push_back(uint8_t(128+run-3));out.push_back(data[at]);at+=run;}
        else {
            const size_t begin=at;at+=run;
            while (at<data.size() && at-begin<128) {
                if (at+2<data.size() && data[at]==data[at+1] && data[at]==data[at+2]) break;
                ++at;
            }
            out.push_back(uint8_t(at-begin-1));out.insert(out.end(),data.begin()+begin,data.begin()+at);
        }
        if (out.size()+64>=data.size()) return {};
    }
    return out;
}
inline bool encode(const Bytes & raw,uint64_t peer,Bytes & out) {
    if (raw.size()<(256u<<10) || raw.size()>max_frame-16) return false;
    Bytes packed;uint64_t codec=0;
#ifdef _WIN32
    if ((peer&2) && native().ready()) {
        COMPRESSOR_HANDLE handle=nullptr;
        if (native().create(COMPRESS_ALGORITHM_XPRESS_HUFF,nullptr,&handle)) {
            packed.resize(raw.size()-64);SIZE_T size=0;
            const bool ok=native().compress(handle,const_cast<uint8_t*>(raw.data()),raw.size(),packed.data(),packed.size(),&size)!=FALSE;
            native().close(handle);
            if (ok) {packed.resize(size);codec=2;}else packed.clear();
        }
    }
#endif
    if (!codec && (peer&1)) {packed=rle_encode(raw);if(!packed.empty())codec=1;}
    if (!codec || packed.size()+64>=raw.size()) return false;
    out.clear();put(out,codec);put(out,raw.size());const auto sum=checksum(raw);
    out.insert(out.end(),sum.begin(),sum.end());out.insert(out.end(),packed.begin(),packed.end());return true;
}
inline Bytes decode(const Bytes & frame,uint64_t negotiated) {
    size_t at=0;const auto codec=get(frame,at),size=get(frame,at);
    if (size<(256u<<10) || size>max_frame-16 || at>frame.size() || frame.size()-at<32 || !(codec&negotiated) || (codec!=1&&codec!=2)) throw std::runtime_error("invalid compressed KV header");
    std::array<uint8_t,32> expected;std::memcpy(expected.data(),frame.data()+at,32);at+=32;
    Bytes out;
    if (codec==1) {
        out.reserve((size_t)size);
        while (at<frame.size()) {
            const uint8_t tag=frame[at++];const size_t count=tag<128?size_t(tag)+1:size_t(tag-128)+3;
            if (count>size-out.size()) throw std::runtime_error("compressed KV expands past its bound");
            if (tag<128) {
                if (count>frame.size()-at) throw std::runtime_error("truncated compressed KV literal");
                out.insert(out.end(),frame.begin()+at,frame.begin()+at+count);at+=count;
            } else {
                if (at==frame.size()) throw std::runtime_error("truncated compressed KV run");
                out.insert(out.end(),count,frame[at++]);
            }
        }
    } else {
#ifdef _WIN32
        if (!native().ready()) throw std::runtime_error("native KV decoder unavailable");
        DECOMPRESSOR_HANDLE handle=nullptr;
        if (!native().create_decoder(COMPRESS_ALGORITHM_XPRESS_HUFF,nullptr,&handle)) throw std::runtime_error("KV decoder creation failed");
        out.resize((size_t)size);SIZE_T actual=0;
        const bool ok=native().decompress(handle,const_cast<uint8_t*>(frame.data()+at),frame.size()-at,out.data(),out.size(),&actual)!=FALSE;
        native().close_decoder(handle);
        if (!ok || actual!=size) throw std::runtime_error("invalid native compressed KV payload");
#else
        throw std::runtime_error("native KV decoder unavailable");
#endif
    }
    if (out.size()!=size || checksum(out)!=expected) throw std::runtime_error("compressed KV size/checksum mismatch");
    return out;
}
}
