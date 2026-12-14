#include <cuda_runtime.h>
#include "dsp.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#define CUDA(call) do { auto e=(call); if(e!=cudaSuccess) {std::fprintf(stderr,"%s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));std::exit(1);} } while(0)
using namespace flash::dsp;
// Threads own channels; adjacent lanes access adjacent samples at every time step.
// Persistent state is loaded once and stored once per chunk. No atomics or block barriers.
__global__ void fused_frontend(const float* __restrict__ x, Sample* __restrict__ y,
                               State* __restrict__ states, int channels, int frames, Config cfg) {
    const int ch=blockIdx.x*blockDim.x+threadIdx.x;
    if(ch>=channels) return;
    State s=states[ch];
    for(int t=0;t<frames;++t) {
        const int i=t*channels+ch;
        y[i]=step(x[i],cfg,s);
    }
    states[ch]=s;
}
// Graph includes H2D, fused stateful kernel and D2H. Fixed host/device buffers.
int main() {
    constexpr int ch=1024, frames=32, count=ch*frames, repeats=2000;
    float *h_x=nullptr,*d_x=nullptr; Sample *h_y=nullptr,*d_y=nullptr; State* d_state=nullptr;
    CUDA(cudaMallocHost(&h_x,count*sizeof(float))); CUDA(cudaMallocHost(&h_y,count*sizeof(Sample)));
    CUDA(cudaMalloc(&d_x,count*sizeof(float))); CUDA(cudaMalloc(&d_y,count*sizeof(Sample)));
    CUDA(cudaMalloc(&d_state,ch*sizeof(State))); CUDA(cudaMemset(d_state,0,ch*sizeof(State)));
    cudaStream_t stream; CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    CUDA(cudaDeviceSynchronize());
    std::mt19937 rng(42); std::normal_distribution<float> noise(0,.1f);
    for(int i=0;i<count;++i) h_x[i]=noise(rng)+(i%4093==0?-2.f:0.f);
    const auto cfg=config();
    cudaGraph_t graph; cudaGraphExec_t exec;
    CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
    CUDA(cudaMemcpyAsync(d_x,h_x,count*sizeof(float),cudaMemcpyHostToDevice,stream));
    fused_frontend<<<(ch+127)/128,128,0,stream>>>(d_x,d_y,d_state,ch,frames,cfg);
    CUDA(cudaGetLastError());
    CUDA(cudaMemcpyAsync(h_y,d_y,count*sizeof(Sample),cudaMemcpyDeviceToHost,stream));
    CUDA(cudaStreamEndCapture(stream,&graph)); CUDA(cudaGraphInstantiate(&exec,graph,0));
    Frontend ref(ch,cfg); std::vector<Sample> expected(count);
    for(int batch=0;batch<8;++batch) {
        CUDA(cudaGraphLaunch(exec,stream)); CUDA(cudaStreamSynchronize(stream));
        ref.process(h_x,expected.data(),frames);
        for(int i=0;i<count;++i) {
            if(std::fabs(h_y[i].signal-expected[i].signal)>1e-4f ||
               std::fabs(h_y[i].power-expected[i].power)>1e-4f || h_y[i].spike!=expected[i].spike) {
                std::fprintf(stderr,"CPU/GPU mismatch at batch %d index %d\n",batch,i); return 1;
            }
        }
    }
    for(int i=0;i<100;++i) { CUDA(cudaGraphLaunch(exec,stream)); CUDA(cudaStreamSynchronize(stream)); }
    std::vector<double> times; times.reserve(repeats);
    for(int i=0;i<repeats;++i) {
        auto t=std::chrono::steady_clock::now();
        CUDA(cudaGraphLaunch(exec,stream)); CUDA(cudaStreamSynchronize(stream));
        times.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count());
    }
    std::sort(times.begin(),times.end());
    std::printf("CPU/GPU parity passed\nmetric,value\n");
    for(double p:{.5,.99,.999}) std::printf("graph_roundtrip_p%.1f_us,%.3f\n",p*100,times[std::ceil(p*repeats)-1]);
    CUDA(cudaGraphExecDestroy(exec)); CUDA(cudaGraphDestroy(graph)); CUDA(cudaStreamDestroy(stream));
    CUDA(cudaFree(d_state)); CUDA(cudaFree(d_x)); CUDA(cudaFree(d_y)); CUDA(cudaFreeHost(h_x)); CUDA(cudaFreeHost(h_y));
}
