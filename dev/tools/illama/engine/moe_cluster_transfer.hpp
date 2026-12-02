#pragma once
#include "moe_dense.hpp"
#include "illama_net.hpp"
#ifdef ILLAMA_ENABLE_CUDA
#include "ggml-cuda.h"
#include <cuda_runtime.h>
#endif
#include <array>
#include <memory>
namespace illama::moe {
namespace net = ::illama::net;
class ClusterTransfers {
    ggml_backend_t source_;
#ifdef ILLAMA_ENABLE_CUDA
    struct Slot {
        void * data=nullptr;
        ggml_backend_event_t ready=nullptr, done=nullptr;
        bool busy=false;
    };
    struct Pool {
        std::mutex mu;
        std::condition_variable cv;
        std::array<Slot,8> slots;
        ggml_backend_t copy=nullptr;
        int device;
        explicit Pool(int d):device(d) {
            cudaSetDevice(device); copy=ggml_backend_cuda_init(device);
            if(!copy) throw std::runtime_error("CUDA copy backend initialization failed");
        }
        ~Pool() {
            cudaSetDevice(device);
            ggml_backend_synchronize(copy);
            for(auto & s:slots) {
                if(s.ready) ggml_backend_event_free(s.ready);
                if(s.done) ggml_backend_event_free(s.done);
                if(s.data) cudaFreeHost(s.data);
            }
            ggml_backend_free(copy);
        }
    };
    struct Lease {
        std::shared_ptr<Pool> pool; size_t index;
        ~Lease() {
            auto & s=pool->slots[index];
            // Even a failed socket/abandoned queue must finish the DMA first.
            cudaSetDevice(pool->device);
            if(s.done) ggml_backend_event_synchronize(s.done);
            {std::lock_guard<std::mutex> lock(pool->mu);s.busy=false;}
            pool->cv.notify_one();
        }
    };
    std::shared_ptr<Pool> pool_;
#endif
public:
    ClusterTransfers(ggml_backend_t source,bool enabled,int device):source_(source) {
#ifdef ILLAMA_ENABLE_CUDA
        if(enabled) pool_=std::make_shared<Pool>(device);
#else
        (void)enabled; (void)device;
#endif
    }
    void protect_source() {
#ifdef ILLAMA_ENABLE_CUDA
        if(pool_) {
            std::lock_guard<std::mutex> lock(pool_->mu);
            for(auto & s:pool_->slots)if(s.busy && s.done)ggml_backend_event_wait(source_,s.done);
        }
#endif
    }
    void enqueue(const MoeDense::WireRegion & r,net::Sender & sender) {
        net::Bytes header; net::put(header,r.layer);net::put(header,r.field);net::put(header,r.offset);net::put(header,r.bytes);
#ifdef ILLAMA_ENABLE_CUDA
        if(pool_) {
            auto pool=pool_;
            size_t index=0;
            {std::unique_lock<std::mutex> l(pool->mu);
             pool->cv.wait(l,[&]{for(size_t i=0;i<pool->slots.size();++i) if(!pool->slots[i].busy) {index=i;return true;}return false;});
             pool->slots[index].busy=true;}
            auto lease=std::make_shared<Lease>(); lease->pool=pool;lease->index=index;
            auto & s=pool->slots[index];
            cudaSetDevice(pool->device);
            if(!s.data) {
                if(cudaHostAlloc(&s.data,4<<20,cudaHostAllocPortable)!=cudaSuccess) throw std::runtime_error("pinned copy buffer allocation failed");
                s.ready=ggml_backend_event_new(ggml_backend_get_device(source_));
                s.done=ggml_backend_event_new(ggml_backend_get_device(source_));
                if(!s.ready||!s.done) throw std::runtime_error("CUDA copy events unavailable");
            }
            ggml_backend_event_record(s.ready,source_);
            ggml_backend_event_wait(pool->copy,s.ready);
            ggml_backend_tensor_get_async(pool->copy,r.tensor,s.data,r.offset,r.bytes);
            ggml_backend_event_record(s.done,pool->copy);
            // Selection/candidate scratch may be reused by later layers. Order
            // their writers on-device; independent KV copies need no host wait.
            if(r.field>=5) ggml_backend_event_wait(source_,s.done);
            const size_t bytes=r.bytes;
            sender.send_deferred(net::Kind::Patch,header.size()+bytes,[lease,header=std::move(header),bytes]() mutable {
                auto & pool=*lease->pool; auto & s=pool.slots[lease->index]; cudaSetDevice(pool.device);
                ggml_backend_event_synchronize(s.done);
                const auto n=header.size();header.resize(n+bytes);std::memcpy(header.data()+n,s.data,bytes);
                return std::move(header);
            });
            return;
        }
#endif
        ggml_backend_synchronize(source_);
        const auto n=header.size();header.resize(n+r.bytes);
        ggml_backend_tensor_get(r.tensor,header.data()+n,r.offset,r.bytes);
        sender.send(net::Kind::Patch,std::move(header));
    }
};
}
