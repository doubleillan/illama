#pragma once
#include "illama_shared_ram.hpp"
#include <cstdio>
#include <algorithm>
struct illama_ram_file {
    std::FILE * file=nullptr;std::vector<char> data;size_t pos=0;
    explicit illama_ram_file(const std::string & path) {
        if(path.rfind("ram:",0)==0) {auto k=path.rfind(':');if(k<=4)throw std::runtime_error("invalid RAM input");size_t used=0;auto n=std::stoull(path.substr(k+1),&used);if(used!=path.size()-k-1)throw std::runtime_error("invalid RAM input size");data=illama_read_ram(path.substr(4,k-4),n);}
        else file=std::fopen(path.c_str(),"rb");
    }
    explicit operator bool()const{return file||!data.empty();}
    size_t read(void * out,size_t size,size_t count) {if(file)return std::fread(out,size,count,file);if(!size)return 0;size_t n=std::min(count,(data.size()-pos)/size);std::memcpy(out,data.data()+pos,n*size);pos+=n*size;return n;}
    ~illama_ram_file(){if(file)std::fclose(file);}
};
