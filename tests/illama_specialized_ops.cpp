#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc,char** argv) {
    if(argc!=2)return 2;
    FILE* out=std::fopen(argv[1],"wb");if(!out)return 2;
    ggml_backend_t gpu=ggml_backend_cuda_init(0);if(!gpu)return 3;
    int count=0;
    for(int mode=0;mode<4;++mode)for(int extent:{1,3,4,5,8,15,16,17,32,128,512,1024,2048,4096}) {
        if(mode<3&&extent>17)continue;
        if(mode==3&&extent<32)continue;
        const int tokens=extent==17?3:extent==2048?128:extent==4096?512:extent;
        const int K=extent==17?513:extent>=2048?17408:512,N=extent>=2048?5120:mode==3?288:1025;
        const ggml_type wt=mode==0?GGML_TYPE_F32:mode==1?GGML_TYPE_F16:mode==2?GGML_TYPE_BF16:GGML_TYPE_NVFP4;
        ggml_context* ctx=ggml_init({64*1024*1024,nullptr,true});
        ggml_tensor* w=ggml_new_tensor_2d(ctx,wt,K,N);
        ggml_tensor* x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,K,tokens);
        ggml_tensor* residual=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,N,tokens);
        ggml_tensor* mm=ggml_mul_mat(ctx,w,x);ggml_set_name(mm,"result_output");
        ggml_tensor* result=mode==3?ggml_add(ctx,mm,residual):mm;
        ggml_set_output(result);
        ggml_cgraph* graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,result);
        auto buffer=ggml_backend_alloc_ctx_tensors(ctx,gpu);if(!buffer)return 4;
        std::vector<float> weights(K*N),input(K*tokens),add(N*tokens);
        for(size_t i=0;i<weights.size();++i)weights[i]=0.07f*std::sin(float(i*11+3)*0.012f);
        for(size_t i=0;i<input.size();++i)input[i]=0.1f*std::cos(float(i*7+5)*0.013f);
        for(size_t i=0;i<add.size();++i)add[i]=0.3f*std::sin(float(i*5+1)*0.009f);
        std::vector<unsigned char> packed(ggml_nbytes(w));
        ggml_quantize_init(wt);
        ggml_quantize_chunk(wt,weights.data(),packed.data(),0,N,K,nullptr);
        ggml_backend_tensor_set(w,packed.data(),0,packed.size());
        ggml_backend_tensor_set(x,input.data(),0,input.size()*4);
        ggml_backend_tensor_set(residual,add.data(),0,add.size()*4);
        if(ggml_backend_graph_compute(gpu,graph)!=GGML_STATUS_SUCCESS)return 5;
        std::vector<float> values(N*tokens);ggml_backend_tensor_get(result,values.data(),0,values.size()*4);
        int header[]={mode,K,N,tokens};std::fwrite(header,4,4,out);std::fwrite(values.data(),4,values.size(),out);
        if(mode<3) {
            if(wt==GGML_TYPE_F16)ggml_fp16_to_fp32_row((const ggml_fp16_t*)packed.data(),weights.data(),weights.size());
            if(wt==GGML_TYPE_BF16)ggml_bf16_to_fp32_row((const ggml_bf16_t*)packed.data(),weights.data(),weights.size());
            std::vector<float> reference(N*tokens);
            for(int t=0;t<tokens;++t)for(int row=0;row<N;++row) {
                double sum=0;
                for(int k=0;k<K;++k)sum+=double(weights[row*K+k])*input[t*K+k];
                reference[t*N+row]=float(sum);
            }
            std::fwrite(reference.data(),4,reference.size(),out);
        }
        ++count;ggml_backend_buffer_free(buffer);ggml_free(ctx);
    }
    std::fclose(out);ggml_backend_free(gpu);std::printf("Specialized operations: %d cases exported\n",count);
}
