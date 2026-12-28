// Standalone packed BF16 arithmetic observations. No library or model dependency.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
using word = uint32_t;
static_assert(sizeof(word)==4);
static constexpr word one=0x3f803f80u, half_pair=0x3f003f00u;
#define CHECK(expr) do { cudaError_t rc=(expr); if(rc!=cudaSuccess) { \
    std::fprintf(stderr,"CUDA line %d %s\n",__LINE__,cudaGetErrorString(rc)); std::exit(1); } } while(0)

// Independent taps are stored so no operation is inferred from just the final word.
extern "C" __global__ void runtime_ops(const word *input, word *out, int n,
                                      word scale, word factor, word add) {
    const int i=int(blockIdx.x*blockDim.x+threadIdx.x);
    if(i>=n)return;
    const word x=input[i];
    word m,t,f,dt,df;
    asm volatile("mul.rn.bf16x2 %0,%1,%2;" : "=r"(m):"r"(x),"r"(scale));
    asm volatile("tanh.approx.bf16x2 %0,%1;" : "=r"(t):"r"(m));
    asm volatile("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(f):"r"(t),"r"(factor),"r"(add));
    asm volatile("tanh.approx.bf16x2 %0,%1;" : "=r"(dt):"r"(x));
    asm volatile("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(df):"r"(x),"r"(factor),"r"(add));
    out[i]=m;
    out[n+i]=t;
    out[2*n+i]=f;
    out[3*n+i]=dt;
    out[4*n+i]=df;
}

extern "C" __global__ void literal_ops(const word *input, word *out, int n) {
    const int i=int(blockIdx.x*blockDim.x+threadIdx.x);
    if(i>=n)return;
    const word x=input[i];
    word m,t,f;
    asm volatile("mul.rn.bf16x2 %0,%1,%2;" : "=r"(m):"r"(x),"r"(one));
    asm volatile("tanh.approx.bf16x2 %0,%1;" : "=r"(t):"r"(m));
    asm volatile("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(f):"r"(t),"r"(half_pair),"r"(half_pair));
    out[i]=m;
    out[n+i]=t;
    out[2*n+i]=f;
}

int main(){
    int devices=0; CHECK(cudaGetDeviceCount(&devices));
    if(devices!=1)return 2;
    cudaDeviceProp prop{}; CHECK(cudaGetDeviceProperties(&prop,0));
    if(prop.major!=9 || prop.minor!=0)return 3;
    std::printf("device %s cc %d.%d sms %d\n",prop.name,prop.major,prop.minor,prop.multiProcessorCount);
    std::vector<word> src={
        0x7fff7fff,0x7ffe7ffe,0xfffefffe,0xffffffff,0x7fff7ffe,0xfffeffff,
        0x7fc07fc0,0x7f807f80,one,0,0x80008000,0xff80ff80};
    for(word w=0;w<65536;++w) if((w&0x7f80u)==0x7f80u && (w&127u)){
        src.push_back(0x3f800000u | w);
        src.push_back((w<<16) | 0x3f80u);
    }
    if(src.size()!=520)return 4;
    int n=int(src.size());
    word *x=nullptr,*dest=nullptr;
    const size_t bytes=src.size()*sizeof(word);
    CHECK(cudaMalloc(&x,bytes));
    CHECK(cudaMalloc(&dest,8*bytes));
    const word control[]={0x3fc03f00u,0x3f7e3f7eu};
    CHECK(cudaMemcpy(x,control,sizeof(control),cudaMemcpyHostToDevice));
    CHECK(cudaMemset(dest,0x55,8*bytes));
    // (127/128 * 129/128) - 1 = -2^-14 in one RN operation. Rounded product first gives zero.
    runtime_ops<<<1,32>>>(x,dest,2,control[0],0x3f813f81u,0xbf80bf80u);
    CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
    word c[10]; CHECK(cudaMemcpy(c,dest,sizeof(c),cudaMemcpyDeviceToHost));
    std::printf("controls mul %08x fma %08x\n",c[0],c[9]);
    if(c[0]!=0x40103e80u || c[9]!=0xb880b880u)return 5;
    CHECK(cudaMemcpy(x,src.data(),bytes,cudaMemcpyHostToDevice));
    std::vector<word> got(n*8),repeat(n*8);
    for(int k=0;k<2;++k){
        CHECK(cudaMemset(dest,k?0x55:0xaa,8*bytes));
        const int threads=k?32:128, blocks=(n+threads-1)/threads;
        runtime_ops<<<blocks,threads>>>(x,dest,n,one,half_pair,half_pair);
        CHECK(cudaGetLastError());
        literal_ops<<<blocks,threads>>>(x,dest+5*n,n);
        CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy((k?repeat:got).data(),dest,8*bytes,cudaMemcpyDeviceToHost));
    }
    CHECK(cudaFree(x)); CHECK(cudaFree(dest));
    if(repeat!=got)return 6;
    for(int i=0;i<n;i++) {
        std::printf("{\"i\":%d,\"x\":\"%08x\",\"mul\":\"%08x\",\"tanh\":\"%08x\",\"fma\":\"%08x\","
                    "\"direct_tanh\":\"%08x\",\"direct_fma\":\"%08x\","
                    "\"literal_mul\":\"%08x\",\"literal_tanh\":\"%08x\",\"literal_fma\":\"%08x\"}\n",
                    i,src[i],got[i],got[n+i],got[2*n+i],got[3*n+i],got[4*n+i],got[5*n+i],got[6*n+i],got[7*n+i]);
    }
    std::printf("repeat %d words agree\n",n*8);
    return 0;
}
