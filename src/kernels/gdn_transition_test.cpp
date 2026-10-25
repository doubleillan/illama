#include "strata/kernels/verify_kernels.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(cudaError_t status) { if (status != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(status)); std::exit(2); } }
template<class T> static T* device(size_t n) { T* p; check(cudaMalloc((void**)&p, n*sizeof(T))); return p; }
static std::vector<float> values(size_t n, float scale, int salt) {
    std::vector<float> r(n);
    for (size_t i=0; i<n; ++i) r[i]=scale*std::sin(float(i*17+salt)*0.013f);
    return r;
}
static void upload(float* p, const std::vector<float>& x) { check(cudaMemcpy(p,x.data(),x.size()*4,cudaMemcpyHostToDevice)); }
static bool equal(float* a,float* b,size_t n) {
    std::vector<float> x(n),y(n);check(cudaMemcpy(x.data(),a,n*4,cudaMemcpyDeviceToHost));check(cudaMemcpy(y.data(),b,n*4,cudaMemcpyDeviceToHost));
    return std::memcmp(x.data(),y.data(),n*4)==0;
}
int main() {
    using namespace strata::kernels;
    constexpr int S=128,HK=2,HV=4,MT=8,L=3,C=(2*HK+HV)*S,V=HV*S;
    constexpr size_t STATE=size_t(S)*S*HV, STRIDE=STATE+C*3;
    auto initial=values(L*STRIDE,0.03f,1);
    float* ref=device<float>(L*STRIDE);float* recorded=device<float>(L*STRIDE);
    float* untouched=device<float>(L*STRIDE);upload(untouched,initial);
    float* h=device<float>(L*MT*C);auto hh=values(L*MT*C,0.07f,2);upload(h,hh);
    float* g=device<float>(L*MT*HV);auto hg=values(L*MT*HV,0.4f,3);for(float& x:hg)x=-std::fabs(x)-0.01f;upload(g,hg);
    float* beta=device<float>(L*MT*HV);auto hb=values(L*MT*HV,0.2f,4);for(float& x:hb)x+=0.5f;upload(beta,hb);
    float* z=device<float>(MT*V);upload(z,values(MT*V,0.2f,5));
    float* gamma=device<float>(S);upload(gamma,std::vector<float>(S,1.0f));
    float* yref=device<float>(L*MT*V);float* yrecord=device<float>(L*MT*V);float* delta=device<float>(L*MT*V);
    int32_t* keep=device<int32_t>(1);cudaStream_t stream;check(cudaStreamCreate(&stream));
    int checks=0;
    for(int T=1;T<=MT;++T) {
        upload(ref,initial);upload(recorded,initial);
        for(int layer=0;layer<L;++layer) {
            const size_t off=size_t(layer)*MT;
            gdn_step_norm_multi(ref+layer*STRIDE,h+off*C,C,g+off*HV,beta+off*HV,z,gamma,1e-6f,yref+off*V,HK,HV,T,nullptr,stream);
            gdn_step_norm_record(recorded+layer*STRIDE,h+off*C,C,g+off*HV,beta+off*HV,z,gamma,1e-6f,yrecord+off*V,HK,HV,T,stream,0,nullptr,delta+off*V);
        }
        check(cudaStreamSynchronize(stream));
        if(!equal(ref,untouched,L*STRIDE)||!equal(recorded,untouched,L*STRIDE))return 3;
        for(int layer=0;layer<L;++layer)if(!equal(yref+layer*MT*V,yrecord+layer*MT*V,T*V))return 4;
        ++checks;
        for(int n=0;n<=T;++n) {
            upload(ref,initial);upload(recorded,initial);check(cudaMemcpy(keep,&n,4,cudaMemcpyHostToDevice));
            for(int layer=0;layer<L;++layer) {
                size_t off=size_t(layer)*MT;
                gdn_conv_commit(ref+layer*STRIDE+STATE,h+off*C,C,keep,stream);
                gdn_step_norm_multi(ref+layer*STRIDE,h+off*C,C,g+off*HV,beta+off*HV,z,gamma,1e-6f,yref,HK,HV,T,keep,stream,T);
            }
            gdn_transition_commit(recorded,STRIDE,h,MT*C,g,MT*HV,delta,MT*V,C,HK,HV,T,L,keep,stream,h,MT*C,STATE);
            check(cudaStreamSynchronize(stream));
            if(!equal(ref,recorded,L*STRIDE)) {std::fprintf(stderr,"mismatch T=%d keep=%d\n",T,n);return 5;}
            ++checks;
        }
    }
    // Capture the same device-selected acceptance boundary as the serving verifier.
    upload(ref,initial);upload(recorded,initial);int n=3;check(cudaMemcpy(keep,&n,4,cudaMemcpyHostToDevice));
    cudaGraph_t graph;cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    gdn_step_norm_record(recorded,h,C,g,beta,z,gamma,1e-6f,yrecord,HK,HV,MT,stream,0,nullptr,delta);
    gdn_transition_commit(recorded,STRIDE,h,MT*C,g,MT*HV,delta,MT*V,C,HK,HV,MT,1,keep,stream,h,MT*C,STATE);
    check(cudaStreamEndCapture(stream,&graph));check(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    check(cudaGraphLaunch(exec,stream));check(cudaStreamSynchronize(stream));
    gdn_conv_commit(ref+STATE,h,C,keep,stream);
    gdn_step_norm_multi(ref,h,C,g,beta,z,gamma,1e-6f,yref,HK,HV,MT,keep,stream,MT);check(cudaStreamSynchronize(stream));
    if(!equal(ref,recorded,STRIDE))return 6;
    ++checks;
    // The accepted count is a device input, not a capture-time constant.
    upload(ref,initial);upload(recorded,initial);n=6;check(cudaMemcpy(keep,&n,4,cudaMemcpyHostToDevice));
    check(cudaGraphLaunch(exec,stream));check(cudaStreamSynchronize(stream));
    gdn_conv_commit(ref+STATE,h,C,keep,stream);
    gdn_step_norm_multi(ref,h,C,g,beta,z,gamma,1e-6f,yref,HK,HV,MT,keep,stream,MT);check(cudaStreamSynchronize(stream));
    if(!equal(ref,recorded,STRIDE))return 7;
    ++checks;
    // Rejected rows may contain arbitrary values and must not influence the committed prefix.
    upload(ref,initial);upload(recorded,initial);n=3;check(cudaMemcpy(keep,&n,4,cudaMemcpyHostToDevice));
    auto poison=std::vector<float>((MT-n)*V,NAN);
    check(cudaMemcpy(delta+n*V,poison.data(),poison.size()*4,cudaMemcpyHostToDevice));
    gdn_transition_commit(recorded,STRIDE,h,MT*C,g,MT*HV,delta,MT*V,C,HK,HV,MT,1,keep,stream,h,MT*C,STATE);
    gdn_conv_commit(ref+STATE,h,C,keep,stream);
    gdn_step_norm_multi(ref,h,C,g,beta,z,gamma,1e-6f,yref,HK,HV,MT,keep,stream,MT);check(cudaStreamSynchronize(stream));
    if(!equal(ref,recorded,STRIDE))return 8;
    ++checks;
    auto sentinel=initial;sentinel[5]=NAN;sentinel[STATE+4]=INFINITY;upload(ref,sentinel);upload(recorded,sentinel);
    n=0;check(cudaMemcpy(keep,&n,4,cudaMemcpyHostToDevice));
    gdn_transition_commit(recorded,STRIDE,h,MT*C,g,MT*HV,delta,MT*V,C,HK,HV,MT,L,keep,stream,h,MT*C,STATE);
    check(cudaStreamSynchronize(stream));if(!equal(ref,recorded,L*STRIDE))return 9;
    ++checks;
    cudaGraphExecDestroy(exec);cudaGraphDestroy(graph);cudaStreamDestroy(stream);
    for(float* p:{ref,recorded,untouched,h,g,beta,z,gamma,yref,yrecord,delta})cudaFree(p);cudaFree(keep);
    std::printf("GDN records: %d checks passed (bitwise outputs, accepted states, zero acceptance, CUDA graph)\n",checks);
}
