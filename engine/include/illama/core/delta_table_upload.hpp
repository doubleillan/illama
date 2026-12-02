// Asynchronous change-only upload of arbitrary GPU control tables (CUDA/HIP).
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <vector>
#include "illama/core/read_pipeline.hpp"
#include "illama/core/table_changes.hpp"

namespace illama::core {
class DeltaTableUpload {
    struct Target {
        int device = 0;
        cudaStream_t copy = nullptr;
        cudaEvent_t done[3] = {};
        void* pinned[3] = {};
        size_t bytes = 0, cursor = 0;
        bool valid = false;
        std::vector<unsigned char> shadow;
        ~Target() {
            int old = 0; cudaGetDevice(&old); cudaSetDevice(device);
            if (copy) cudaStreamSynchronize(copy);
            for (int i=0;i<3;++i) { if (done[i]) cudaEventDestroy(done[i]); if (pinned[i]) cudaFreeHost(pinned[i]); }
            if (copy) cudaStreamDestroy(copy);
            cudaSetDevice(old);
        }
    };
    std::map<std::pair<int,void*>,std::unique_ptr<Target>> targets_;
public:
    // Consumers are all streams which can read dst. New consumers join the last
    // upload even when the host table has not changed. Weight-ready ordering is
    // established by the caller before publishing the host table.
    cudaError_t put(void* dst, const void* src, size_t bytes, const std::vector<cudaStream_t>& consumers) {
        if (!bytes) return cudaSuccess;
        if (!schedule_enabled("ILLAMA_DELTA_TABLES")) {
            auto e=cudaMemcpy(dst,src,bytes,cudaMemcpyHostToDevice);
            return e==cudaSuccess ? cudaStreamSynchronize(nullptr) : e;
        }
        int dev=0; auto e=cudaGetDevice(&dev); if(e!=cudaSuccess)return e;
        auto& ptr=targets_[{dev,dst}];
        if(!ptr || ptr->bytes!=bytes) {
            ptr=std::make_unique<Target>(); auto& t=*ptr; t.device=dev;t.bytes=bytes;t.shadow.resize(bytes);
            e=cudaStreamCreateWithFlags(&t.copy,cudaStreamNonBlocking);
            for(int i=0;i<3 && e==cudaSuccess;++i) {
                e=cudaEventCreateWithFlags(&t.done[i],cudaEventDisableTiming);
                if(e==cudaSuccess)e=cudaHostAlloc(&t.pinned[i],bytes,cudaHostAllocDefault);
            }
            if(e!=cudaSuccess) {
                ptr.reset(); cudaGetLastError();
                e=cudaMemcpy(dst,src,bytes,cudaMemcpyHostToDevice);
                return e==cudaSuccess ? cudaStreamSynchronize(nullptr) : e;
            }
        }
        auto& t=*ptr;
        const auto* now=static_cast<const unsigned char*>(src);
        const auto span=changed_bytes(t.shadow.data(),now,bytes,t.valid);
        const size_t a=span.first,b=span.end;
        if(a<b) {
            const size_t slot=t.cursor%3;
            e=cudaEventSynchronize(t.done[slot]); if(e!=cudaSuccess)return e;
            std::memcpy(static_cast<unsigned char*>(t.pinned[slot])+a,now+a,b-a);
            for(size_t o=a;o<b;o+=16384) {
                e=cudaMemcpyAsync(static_cast<unsigned char*>(dst)+o,static_cast<unsigned char*>(t.pinned[slot])+o,
                                  std::min<size_t>(16384,b-o),cudaMemcpyHostToDevice,t.copy);
                if(e!=cudaSuccess){t.valid=false;cudaStreamSynchronize(t.copy);return e;}
            }
            e=cudaEventRecord(t.done[slot],t.copy);if(e!=cudaSuccess){t.valid=false;return e;}
            std::memcpy(t.shadow.data()+a,now+a,b-a);t.valid=true;++t.cursor;
        }
        if(t.cursor) for(auto stream:consumers) {
            e=cudaStreamWaitEvent(stream,t.done[(t.cursor-1)%3],0);if(e!=cudaSuccess)return e;
        }
        return cudaSuccess;
    }
};
} // namespace illama::core
