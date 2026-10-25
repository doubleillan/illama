#pragma once
// Windows 11 I/O Ring, dynamically resolved. Fixed submission window; no global
// configuration changes. Unsupported systems retain the existing pread path.
#include "ds41_sys.hpp"
#include <array>
#include <cstdio>
#include <exception>
#include <vector>
#if defined(_WIN32) && __has_include(<ioringapi.h>)
#include <ioringapi.h>
#if defined(NTDDI_WIN10_CO) && NTDDI_VERSION >= NTDDI_WIN10_CO
#define DS41_HAS_IORING 1
#endif
#endif
namespace strata::v41 {
struct Ds41ReadRequest { int fd; void * data; uint32_t size; uint64_t offset; };
class Ds41ReadRing {
#ifdef DS41_HAS_IORING
    HMODULE library_=nullptr;
    HIORING ring_=nullptr;
    decltype(&CreateIoRing) create_=nullptr;
    decltype(&BuildIoRingReadFile) read_=nullptr;
    decltype(&SubmitIoRing) submit_=nullptr;
    decltype(&PopIoRingCompletion) pop_=nullptr;
    decltype(&CloseIoRing) close_=nullptr;
#endif
public:
    Ds41ReadRing() {
#ifdef DS41_HAS_IORING
        library_=LoadLibraryExW(L"api-ms-win-core-ioring-l1-1-0.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!library_) return;
        create_=(decltype(create_))GetProcAddress(library_,"CreateIoRing");
        read_=(decltype(read_))GetProcAddress(library_,"BuildIoRingReadFile");
        submit_=(decltype(submit_))GetProcAddress(library_,"SubmitIoRing");
        pop_=(decltype(pop_))GetProcAddress(library_,"PopIoRingCompletion");
        close_=(decltype(close_))GetProcAddress(library_,"CloseIoRing");
        if(!create_||!read_||!submit_||!pop_||!close_) return;
        IORING_CREATE_FLAGS flags{};
        if(FAILED(create_(IORING_VERSION_1,flags,64,128,&ring_))) ring_=nullptr;
#endif
    }
    ~Ds41ReadRing() {
#ifdef DS41_HAS_IORING
        if(ring_) close_(ring_);
        if(library_) FreeLibrary(library_);
#endif
    }
    Ds41ReadRing(const Ds41ReadRing&)=delete;
    bool available() const {
#ifdef DS41_HAS_IORING
        return ring_!=nullptr;
#else
        return false;
#endif
    }
    // Every submitted operation is drained before caller storage may be reused,
    // including short reads and submission errors. No retry reads mutable output.
    bool read(const std::vector<Ds41ReadRequest> & jobs) {
#ifdef DS41_HAS_IORING
        if(!ring_ || jobs.size()>64) return false;
        unsigned built=0; bool ok=true;
        for(size_t i=0;i<jobs.size();++i) {
            const auto & j=jobs[i];
            const HRESULT hr=read_(ring_,IoRingHandleRefFromHandle(ds41_sys::handle_of(j.fd)),
                IoRingBufferRefFromPointer(j.data),j.size,j.offset,i,IOSQE_FLAGS_NONE);
            if(FAILED(hr)) {ok=false;break;} ++built;
        }
        if(!built) return jobs.empty();
        UINT32 submitted=0;
        HRESULT hr=submit_(ring_,0,0,&submitted);
        if(FAILED(hr)) {
            // A failed initial submission leaves all entries unsubmitted (MS API).
            close_(ring_); ring_=nullptr; return false;
        }
        std::array<bool,64> seen{};
        unsigned done=0;
        while(done<built) {
            IORING_CQE c{}; hr=pop_(ring_,&c);
            // Losing the completion queue with in-flight reads is not recoverable:
            // CloseIoRing does NOT drain. Never return and release their buffers.  Say why before ending.
            auto fatal=[](const char* what, HRESULT h) {
                std::fprintf(stderr,"ds41_ioring: %s failed (HRESULT 0x%08lx) with reads in flight\n",what,(unsigned long)h);
                std::fflush(stderr); std::terminate(); };
            if(hr==S_FALSE) { UINT32 n=0; const HRESULT s=submit_(ring_,1,INFINITE,&n); if(FAILED(s)) fatal("SubmitIoRing",s); continue; }
            if(FAILED(hr)) fatal("PopIoRingCompletion",hr);
            ++done;
            if(c.UserData>=jobs.size() || seen[(size_t)c.UserData]) {ok=false;continue;}
            seen[(size_t)c.UserData]=true;
            if(FAILED(c.ResultCode) || c.Information!=jobs[(size_t)c.UserData].size) ok=false;
        }
        return ok && built==jobs.size();
#else
        (void)jobs; return false;
#endif
    }
};
}
