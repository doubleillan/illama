// Optional table-only projection on a separate GGML backend stream. The caller
// supplies dependency-free table rows and waits before their first consumer.
#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <map>
#include <memory>
#include <vector>

namespace illama::core {
class AheadMatmul {
    struct Graph {
        std::vector<unsigned char> meta;
        ggml_context* ctx=nullptr;
        ggml_cgraph* graph=nullptr;
        ggml_gallocr_t alloc=nullptr;
        ~Graph(){if(alloc)ggml_gallocr_free(alloc);if(ctx)ggml_free(ctx);}
    };
    ggml_backend_t backend_=nullptr;
    ggml_backend_event_t ready_=nullptr;
    ggml_context* ctx_=nullptr;
    ggml_backend_buffer_t buf_=nullptr;
    ggml_tensor *weight_=nullptr,*input_=nullptr,*output_=nullptr;
    std::map<int,std::unique_ptr<Graph>> graphs_;
    int queued_=0;
public:
    ~AheadMatmul(){drain();graphs_.clear();if(buf_)ggml_backend_buffer_free(buf_);if(ctx_)ggml_free(ctx_);
        if(ready_)ggml_backend_event_free(ready_);if(backend_)ggml_backend_free(backend_);}
    bool init(ggml_backend_t main,ggml_tensor* weight,ggml_tensor* input,int rows){
        auto dev=ggml_backend_get_device(main);
        if(!dev || ggml_backend_dev_type(dev)!=GGML_BACKEND_DEVICE_TYPE_GPU || rows<1)return false;
        size_t free=0,total=0;ggml_backend_dev_memory(dev,&free,&total);
        const size_t bytes=(size_t)weight->ne[1]*rows*sizeof(float);
        if(bytes>16*1024*1024 || bytes>free/4)return false;
        ready_=ggml_backend_event_new(dev);if(!ready_)return false;
        backend_=ggml_backend_dev_init(dev,nullptr);if(!backend_)return false;
        ctx_=ggml_init({ggml_tensor_overhead()*4,nullptr,true});if(!ctx_)return false;
        output_=ggml_new_tensor_2d(ctx_,GGML_TYPE_F32,weight->ne[1],rows);
        buf_=ggml_backend_alloc_ctx_tensors(ctx_,backend_);if(!buf_)return false;
        weight_=weight;input_=input;return true;
    }
    ggml_tensor* output()const{return buf_?output_:nullptr;}
    void drain(){if(backend_)ggml_backend_synchronize(backend_);queued_=0;}
    bool enqueue(int rows){
        if(queued_==rows)return true;
        if(!output() || rows<1 || rows>output_->ne[1])return false;
        auto& p=graphs_[rows];
        if(!p){
            // At most four width-specific scratch allocations per projection.
            // The stable output tensor (held by the attention graphs) stays put.
            if(graphs_.size()>4){ggml_backend_synchronize(backend_);graphs_.clear();return enqueue(rows);}
            p=std::make_unique<Graph>();p->meta.resize(ggml_tensor_overhead()*32+ggml_graph_overhead_custom(32,false));
            p->ctx=ggml_init({p->meta.size(),p->meta.data(),true});
            if(!p->ctx)return false;
            auto in=ggml_view_2d(p->ctx,input_,input_->ne[0],rows,input_->nb[1],0);
            auto out=ggml_view_2d(p->ctx,output_,output_->ne[0],rows,output_->nb[1],0);
            p->graph=ggml_new_graph_custom(p->ctx,32,false);
            ggml_build_forward_expand(p->graph,ggml_cpy(p->ctx,ggml_mul_mat(p->ctx,weight_,in),out));
            p->alloc=ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
            if(!ggml_gallocr_alloc_graph(p->alloc,p->graph)){p.reset();return false;}
        }
        if(ggml_backend_graph_compute_async(backend_,p->graph)!=GGML_STATUS_SUCCESS)return false;
        ggml_backend_event_record(ready_,backend_);queued_=rows;return true;
    }
    bool wait(ggml_backend_t consumer,int rows){
        if(!enqueue(rows))return false;
        ggml_backend_event_wait(consumer,ready_);return true;
    }
};
} // namespace illama::core
