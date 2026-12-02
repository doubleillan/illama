#pragma once
#include "illama_stage.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
namespace illama::stage {
inline void image_require(bool ok,const char * why) { if(!ok)throw net::RequestError(why); }
inline void image_check(const Step & s) {
    const size_t n=s.image_positions.size();
    image_require(n>0&&n<=(size_t)s.n&&s.image_dim>0&&s.image_dim<=32768,"invalid image dimensions");
    image_require(s.image_rows.size()==n*(size_t)s.image_dim,"invalid image row count");
    int64_t last=-1;
    for(auto p:s.image_positions) { image_require(p>last&&p>=s.pos0&&p<(int64_t)s.pos0+s.n,"invalid image positions");last=p; }
    for(float f:s.image_rows)image_require(std::isfinite(f),"nonfinite image embedding");
}
inline void image_wire_write(net::Bytes & b,const Step & s) {
    image_check(s);net::put(b,s.image_dim);net::put(b,s.image_positions.size());
    for(auto p:s.image_positions)net::put(b,p);
    const auto * p=reinterpret_cast<const uint8_t*>(s.image_rows.data());b.insert(b.end(),p,p+s.image_rows.size()*4);
}
inline void image_wire_read(const net::Bytes & b,size_t & at,Step & s) {
    const auto d=net::get(b,at),n=net::get(b,at);
    image_require(d>0&&d<=32768&&n>0&&n<=(uint64_t)s.n,"invalid image packet shape");
    image_require(n*d*4<=256ull*1024*1024&&at<=b.size()&&n*8+n*d*4<=b.size()-at,"short image packet");
    s.image_dim=(int)d;s.image_positions.resize(n);for(auto & p:s.image_positions)p=(int64_t)net::get(b,at);
    s.image_rows.resize(n*d);std::memcpy(s.image_rows.data(),b.data()+at,n*d*4);at+=n*d*4;image_check(s);
}
struct ImageRAM {
    int dim=0;std::vector<int64_t> positions;std::vector<float> rows;
    void clear(){dim=0;std::vector<int64_t>().swap(positions);std::vector<float>().swap(rows);}
    void load(const std::string & name,uint64_t bytes,int limit) {
        image_require(name.rfind("illama-vision-",0)==0&&name.size()<=96&&name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-")==std::string::npos,"invalid image memory name");
        image_require(bytes>=24&&bytes<=256ull*1024*1024,"image mapping size rejected");
        net::Bytes b(bytes);
#ifdef _WIN32
        HANDLE h=OpenFileMappingA(FILE_MAP_READ,FALSE,name.c_str());image_require(h!=nullptr,"image mapping not found");
        void * p=MapViewOfFile(h,FILE_MAP_READ,0,0,(SIZE_T)bytes);
        if(!p){CloseHandle(h);throw net::RequestError("image mapping too small");}
        std::memcpy(b.data(),p,bytes);UnmapViewOfFile(p);CloseHandle(h);
#else
        const std::string path="/"+name;int fd=shm_open(path.c_str(),O_RDONLY,0);image_require(fd>=0,"image mapping not found");
        struct stat st{};if(fstat(fd,&st)||st.st_size<(int64_t)bytes){close(fd);throw net::RequestError("image mapping too small");}
        void * p=mmap(nullptr,bytes,PROT_READ,MAP_SHARED,fd,0);close(fd);
        image_require(p!=MAP_FAILED,"image mapping failed");std::memcpy(b.data(),p,bytes);munmap(p,bytes);
#endif
        size_t at=0;image_require(net::get(b,at)==0x314d4953,"invalid image memory format");
        Step s;s.n=limit;image_wire_read(b,at,s);net::end(b,at);
        dim=s.image_dim;positions=std::move(s.image_positions);rows=std::move(s.image_rows);
    }
    void slice(Step & s) const {
        if(positions.empty())return;
        auto a=std::lower_bound(positions.begin(),positions.end(),s.pos0),z=std::lower_bound(a,positions.end(),(int64_t)s.pos0+s.n);
        if(a==z)return;
        s.image_dim=dim;s.image_positions.assign(a,z);
        s.image_rows.assign(rows.begin()+(a-positions.begin())*dim,rows.begin()+(z-positions.begin())*dim);
    }
};
}
