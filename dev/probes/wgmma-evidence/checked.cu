// sol.cu - this card's speed of light, MEASURED: what bounds a kernel here.
//   1. the tensor cores' rate with nothing else in the way (operands resident in shared memory): f16 and e4m3, MAC/s
//   2. global memory: read and write bandwidth over a buffer far past L2
//   3. L2 -> shared memory by TMA, a block an SM: bytes/s an SM and summed
//   4. a launch: an empty kernel after another, us
// nvcc -O2 -std=c++17 -arch=sm_90a dev/probes/sol.cu -o sol -lcuda && ./sol
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#define DEVI __device__ __forceinline__
#define CK(x) do { auto e_ = (x); if (e_ != 0) { fprintf(stderr, "error %d at line %d\n", (int)e_, __LINE__); exit(1); } } while (0)
DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI uint64_t desc(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEVI void wgWait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
DEVI void mma_f16(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db));
}

DEVI void mma_e8(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db));
}

template <int Mode>
DEVI uint8_t probeByte(int i, int pattern) {
  if (pattern == 0) return 0;
  // f16 +/-1.0 is 0x3c00/0xbc00, e4m3 +/-1.0 is 0x38/0xb8.
  if constexpr (Mode == 0) if ((i & 1) == 0) return 0;
  constexpr unsigned unit = Mode == 0 ? 0x3cu : 0x38u;
  if (pattern == 1) return unit;
  const bool a = i < (Mode == 2 ? 65536 : 16384);
  const int j = (Mode == 0 ? i / 2 : i) & 3;
  // A = (+1,-1,+1,0), B = (+1,+1,+1,-1) in the inner dimension.
  // For walked operands negate A in WG 1 and zero B in the last slab.
  if ((a && j == 3) || (Mode == 2 && i >= 65536 + 3 * 16384)) return 0;
  const bool negate = (a ? j == 1 : j == 3) != (Mode == 2 && a && i >= 32768);
  return static_cast<uint8_t>(unit | (negate ? 0x80u : 0u));
}

template <int Mode>
static constexpr float probeExpected(int iters, int pattern, int wg) {
  if (pattern == 0) return 0.f;
  const int k = Mode == 0 ? 16 : 32;
  if (pattern == 1) return float(iters * 16 * k);
  const int activeProducts = Mode == 2 ? 12 : 16;
  const int sign = Mode == 2 && wg == 1 ? -1 : 1;
  return float(sign * iters * activeProducts * (k / 4));
}
template <int KIND, int WGS>   // KIND 0: f16 m64n128k16, 1: e4m3 m64n128k32; WGS warpgroups a block
__global__ void __launch_bounds__(WGS * 128, 1) originalK(int iters, float* sink, int pattern) {
  extern __shared__ __align__(1024) uint8_t sm[];
  for (int i = threadIdx.x; i < 32768; i += blockDim.x) sm[i] = probeByte<KIND>(i,pattern);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.f;
  const uint64_t da = desc(su(sm)), db = desc(su(sm) + 16384);
  for (int it = 0; it < iters; ++it) {
    wgFence();
#pragma unroll
    for (int k = 0; k < 16; ++k) { if constexpr (KIND == 0) mma_f16(acc, da, db); else mma_e8(acc, da, db); }
    wgCommit(); wgWait0();
  }
  for (int j=0;j<64;++j) sink[((size_t)blockIdx.x * blockDim.x + threadIdx.x)*64+j]=acc[j];
}
// the same e4m3 products with the operands WALKED as a kernel walks them: a 64 x 512 tile (32 KB) against a 128 x 512 weight
// tile (64 KB), sixteen k-steps over four slabs - does reading both operands out of shared memory hold the original pipe back?
template <int WGS>
__global__ void __launch_bounds__(WGS * 128, 1) originalWalkK(int iters, float* sink, int pattern) {
  extern __shared__ __align__(1024) uint8_t sm[];
  for (int i = threadIdx.x; i < 2 * 32768 + 65536; i += blockDim.x) sm[i] = probeByte<2>(i,pattern);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.f;
  const uint32_t aU = su(sm) + (threadIdx.x >> 7) * 32768, wU = su(sm) + 65536;
  for (int it = 0; it < iters; ++it) {
    wgFence();
#pragma unroll
    for (int sl = 0; sl < 4; ++sl)
#pragma unroll
      for (int k = 0; k < 4; ++k) mma_e8(acc, desc(aU + sl * 8192 + k * 32), desc(wU + sl * 16384 + k * 32));
    wgCommit(); wgWait0();
  }
  for (int j=0;j<64;++j) sink[((size_t)blockIdx.x * blockDim.x + threadIdx.x)*64+j]=acc[j];
}
template <int KIND, int WGS>   // KIND 0: f16 m64n128k16, 1: e4m3 m64n128k32; WGS warpgroups a block
__global__ void __launch_bounds__(WGS * 128, 1) changedK(int iters, float* sink, int pattern) {
  extern __shared__ __align__(1024) uint8_t sm[];
  for (int i = threadIdx.x; i < 32768; i += blockDim.x) sm[i] = probeByte<KIND>(i,pattern);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.f;
  const uint64_t da = desc(su(sm)), db = desc(su(sm) + 16384);
  if constexpr (WGS == 1) wgFence();
  for (int it = 0; it < iters; ++it) {
    if constexpr (WGS != 1) wgFence();
#pragma unroll
    for (int k = 0; k < 16; ++k) { if constexpr (KIND == 0) mma_f16(acc, da, db); else mma_e8(acc, da, db); }
    wgCommit();
    if constexpr (WGS == 1) wgWait1(); else wgWait0();
  }
  if constexpr (WGS == 1) wgWait0();
  for (int j=0;j<64;++j) sink[((size_t)blockIdx.x * blockDim.x + threadIdx.x)*64+j]=acc[j];
}
// the same e4m3 products with the operands WALKED as a kernel walks them: a 64 x 512 tile (32 KB) against a 128 x 512 weight
// tile (64 KB), sixteen k-steps over four slabs - does reading both operands out of shared memory hold the changed pipe back?
template <int WGS>
__global__ void __launch_bounds__(WGS * 128, 1) changedWalkK(int iters, float* sink, int pattern) {
  extern __shared__ __align__(1024) uint8_t sm[];
  for (int i = threadIdx.x; i < 2 * 32768 + 65536; i += blockDim.x) sm[i] = probeByte<2>(i,pattern);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.f;
  const uint32_t aU = su(sm) + (threadIdx.x >> 7) * 32768, wU = su(sm) + 65536;
  if constexpr (WGS == 1) wgFence();
  for (int it = 0; it < iters; ++it) {
    if constexpr (WGS != 1) wgFence();
#pragma unroll
    for (int sl = 0; sl < 4; ++sl)
#pragma unroll
      for (int k = 0; k < 4; ++k) mma_e8(acc, desc(aU + sl * 8192 + k * 32), desc(wU + sl * 16384 + k * 32));
    wgCommit();
    if constexpr (WGS == 1) wgWait1(); else wgWait0();
  }
  if constexpr (WGS == 1) wgWait0();
  for (int j=0;j<64;++j) sink[((size_t)blockIdx.x * blockDim.x + threadIdx.x)*64+j]=acc[j];
}

#include <cstring>
#include <cmath>
using Kernel = void (*)(int, float*, int);
struct Pair { int mode,wgs,bytes; Kernel original,changed; };
template<int M,int G> Pair fixed() {return {M,G,65536,originalK<M,G>,changedK<M,G>};}
template<int G> Pair walk() {return {2,G,140000,originalWalkK<G>,changedWalkK<G>};}
int main() {
  int dev;
  CK(cudaGetDevice(&dev));
  cudaDeviceProp gpu;
  CK(cudaGetDeviceProperties(&gpu, dev));
  if(gpu.multiProcessorCount!=132 || gpu.major!=9 || gpu.minor!=0) return 8;
  Pair set[]={fixed<0,1>(),fixed<0,2>(),fixed<0,4>(),fixed<1,1>(),fixed<1,2>(),fixed<1,4>(),walk<1>(),walk<2>()};
  std::vector<float> x(132*512*64), y(x.size());
  float* out;
  CK(cudaMalloc(&out,x.size()*sizeof(float)));
  for (auto c : set) {
    for(auto k : {c.original,c.changed}) CK(cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,c.bytes));
    size_t checked=0;
    for (int p : {1,2}) for (int n : {1,2,3,16,30,31,32,33,34,40,48,64,128,512,2048,20000}) {
      const int grid=(n==20000)?132:2, threads=128*c.wgs;
      const int count=grid*threads*64;
      auto run=[&](Kernel k, float* host){
        CK(cudaMemset(out,0xff,count*4));
        k<<<grid,threads,c.bytes>>>(n,out,p);
        CK(cudaGetLastError());
        CK(cudaMemcpy(host,out,count*4,cudaMemcpyDeviceToHost));
      };
      run(c.original,x.data()); run(c.changed,y.data());
      if (std::memcmp(x.data(),y.data(),count*4)) {
        fprintf(stderr,"disagreement %d %d n=%d pattern=%d\n",c.mode,c.wgs,n,p);
        return 4;
      }
      for(int wg=0;wg<grid*c.wgs;++wg) {
        auto expect=[&](int depth) {
          int local=wg%c.wgs;
          if (c.mode==0) return probeExpected<0>(depth,p,local);
          if (c.mode==1) return probeExpected<1>(depth,p,local);
          return probeExpected<2>(depth,p,local);
        };
        float want=expect(n), lower=std::fabs(expect(16));
        for(int j=0;j<8192;++j) {
          float v=x[wg*8192+j];
          if ((c.mode==0 || n<=16) ? v!=want :
              !(std::isfinite(v) && v*want>0 && std::fabs(v)>=lower && std::fabs(v)<=std::fabs(want)
                && v==x[(wg%c.wgs)*8192])) {
            fprintf(stderr,"invalid result %.9g, mode %d, wgs %d, n %d, p %d, wg %d, lane value %d\n",
                    v,c.mode,c.wgs,n,p,wg,j);
            return 5;
          }
        }
      }
      checked+=count;
      printf("drain,%d,%d,%d,%d,%.9g,%.9g\n",c.mode,c.wgs,p,n,x[0],x[8192]);
    }
    printf("checked,%d,%d,%zu\n",c.mode,c.wgs,checked);
  }
  CK(cudaFree(out)); CK(cudaDeviceSynchronize());
}

