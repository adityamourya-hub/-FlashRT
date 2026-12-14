#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#define CUDA(call) do { auto err = (call); if (err != cudaSuccess) { \
    std::fprintf(stderr, "%s\n", cudaGetErrorString(err)); std::exit(1); } } while(0)
// One block per frame, fixed 256-thread reduction. FP32 reference, not FlashAttention.
__global__ void sparse_projection(const int* offsets, const int* indices,
                                  const float* values, const float* weights, float* out) {
    __shared__ float sum[256];
    int t=threadIdx.x, frame=blockIdx.x;
    float acc=0;
    for (int i=offsets[frame]+t; i<offsets[frame+1]; i+=blockDim.x)
        acc += values[i]*weights[indices[i]];
    sum[t]=acc; __syncthreads();
    for (int stride=128; stride; stride/=2) {
        if(t<stride) sum[t]+=sum[t+stride];
        __syncthreads();
    }
    if(t==0) out[frame]=sum[0];
}
template<typename T> T* upload(const T* host, std::size_t n) {
    T* d=nullptr; CUDA(cudaMalloc(&d,n*sizeof(T)));
    CUDA(cudaMemcpy(d,host,n*sizeof(T),cudaMemcpyHostToDevice)); return d;
}
int main() {
    int offsets[]={0,2,3}, indices[]={1,3,2};
    float values[]={2,4,3}, weights[]={0,1,2,3}, result[2];
    auto o=upload(offsets,3), i=upload(indices,3);
    auto v=upload(values,3), w=upload(weights,4);
    float* y=nullptr; CUDA(cudaMalloc(&y,sizeof(result)));
    sparse_projection<<<2,256>>>(o,i,v,w,y); CUDA(cudaGetLastError());
    CUDA(cudaMemcpy(result,y,sizeof(result),cudaMemcpyDeviceToHost));
    CUDA(cudaFree(o)); CUDA(cudaFree(i)); CUDA(cudaFree(v)); CUDA(cudaFree(w)); CUDA(cudaFree(y));
    std::printf("%f %f\n",result[0],result[1]);
    return !(std::fabs(result[0]-14)<1e-5 && std::fabs(result[1]-6)<1e-5);
}
