#pragma once
#include <string>
#include <vector>
#include <stdexcept>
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
inline std::vector<char> illama_read_ram(const std::string & name,size_t size) {
    if(name.rfind("illama-vision-",0)!=0||name.size()>96||name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-")!=std::string::npos||!size||size>256ull*1024*1024)throw std::runtime_error("invalid vision memory handle");
    std::vector<char> out(size);
#ifdef _WIN32
    HANDLE h=OpenFileMappingA(FILE_MAP_READ,FALSE,name.c_str());if(!h)throw std::runtime_error("vision memory not found");
    auto p=MapViewOfFile(h,FILE_MAP_READ,0,0,size);if(!p){CloseHandle(h);throw std::runtime_error("vision memory too small");}
    std::memcpy(out.data(),p,size);UnmapViewOfFile(p);CloseHandle(h);
#else
    int fd=shm_open(("/"+name).c_str(),O_RDONLY,0);if(fd<0)throw std::runtime_error("vision memory not found");
    struct stat s{};if(fstat(fd,&s)||s.st_size<(int64_t)size){close(fd);throw std::runtime_error("vision memory too small");}
    auto p=mmap(nullptr,size,PROT_READ,MAP_SHARED,fd,0);close(fd);if(p==MAP_FAILED)throw std::runtime_error("vision memory mapping failed");
    std::memcpy(out.data(),p,size);munmap(p,size);
#endif
    return out;
}
