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
DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
DEVI void barExpect(uint64_t* b, uint32_t bytes) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory"); }
DEVI void barWait(uint64_t* b, uint32_t phase) { uint32_t ok = 0; while (!ok) asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory"); }
extern "C" __global__ void __launch_bounds__(128, 1) copyA(const __grid_constant__ CUtensorMap m, int iters, int rowsTotal) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + 131072);
  if (threadIdx.x == 0) { barInit(bar, 1); asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int it = 0; it < iters; ++it) {
      barExpect(bar, 131072);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int row = (int)(((size_t)blockIdx.x * 64 + (size_t)it * 64 * gridDim.x + s * 128) % (size_t)(rowsTotal - 128));
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
                     :: "r"(su(sm) + s * 16384), "l"(&m), "r"(su(bar)), "r"(0), "r"(row & ~127) : "memory");
      }
      barWait(bar, it & 1);
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 1) copyB(const __grid_constant__ CUtensorMap m, int iters, int rowsTotal) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + 131072);
  if (threadIdx.x == 0) { barInit(bar, 1); asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
  __syncthreads();
  if (threadIdx.x == 0) {
    // Each iteration advances gridDim.x half-tiles. Both the stride and the
    // eight-tile window fit in the wrap period for all three grids below.
    const int period = (rowsTotal - 128) / 64;
    int phase = blockIdx.x;
    for (int it = 0; it < iters; ++it) {
      barExpect(bar, 131072);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        int tile = (phase >> 1) + s;
        if (tile >= period / 2) tile -= period / 2;
        const int row = tile * 128;
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
                     :: "r"(su(sm) + s * 16384), "l"(&m), "r"(su(bar)), "r"(0), "r"(row) : "memory");
      }
      phase += gridDim.x;
      if (phase >= period) phase -= period;
      barWait(bar, it & 1);
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 1) copyC(const __grid_constant__ CUtensorMap m, int iters, int rowsTotal) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + 131072);
  if (threadIdx.x == 0) { barInit(bar, 1); asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int it = 0; it < iters; ++it) {
      barExpect(bar, 131072);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int row = (int)(((size_t)blockIdx.x * 64 + (size_t)it * 64 * gridDim.x + s * 128) % (size_t)(131072 - 128));
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
                     :: "r"(su(sm) + s * 16384), "l"(&m), "r"(su(bar)), "r"(0), "r"(row & ~127) : "memory");
      }
      barWait(bar, it & 1);
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 1) copyACheck(const __grid_constant__ CUtensorMap m, int iters, int rowsTotal, unsigned *dst) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + 131072);
  if (threadIdx.x == 0) { barInit(bar, 1); asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int it = 0; it < iters; ++it) {
      barExpect(bar, 131072);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int row = (int)(((size_t)blockIdx.x * 64 + (size_t)it * 64 * gridDim.x + s * 128) % (size_t)(rowsTotal - 128));
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
                     :: "r"(su(sm) + s * 16384), "l"(&m), "r"(su(bar)), "r"(0), "r"(row & ~127) : "memory");
      }
      barWait(bar, it & 1);
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 32768; i += blockDim.x)
    dst[blockIdx.x * 32768 + i] = reinterpret_cast<const unsigned*>(sm)[i];
}

extern "C" __global__ void __launch_bounds__(128, 1) copyBCheck(const __grid_constant__ CUtensorMap m, int iters, int rowsTotal, unsigned *dst) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + 131072);
  if (threadIdx.x == 0) { barInit(bar, 1); asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
  __syncthreads();
  if (threadIdx.x == 0) {
    // Each iteration advances gridDim.x half-tiles. Both the stride and the
    // eight-tile window fit in the wrap period for all three grids below.
    const int period = (rowsTotal - 128) / 64;
    int phase = blockIdx.x;
    for (int it = 0; it < iters; ++it) {
      barExpect(bar, 131072);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        int tile = (phase >> 1) + s;
        if (tile >= period / 2) tile -= period / 2;
        const int row = tile * 128;
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
                     :: "r"(su(sm) + s * 16384), "l"(&m), "r"(su(bar)), "r"(0), "r"(row) : "memory");
      }
      phase += gridDim.x;
      if (phase >= period) phase -= period;
      barWait(bar, it & 1);
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 32768; i += blockDim.x)
    dst[blockIdx.x * 32768 + i] = reinterpret_cast<const unsigned*>(sm)[i];
}

extern "C" __global__ void __launch_bounds__(128, 1) copyCCheck(const __grid_constant__ CUtensorMap m, int iters, int rowsTotal, unsigned *dst) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + 131072);
  if (threadIdx.x == 0) { barInit(bar, 1); asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int it = 0; it < iters; ++it) {
      barExpect(bar, 131072);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int row = (int)(((size_t)blockIdx.x * 64 + (size_t)it * 64 * gridDim.x + s * 128) % (size_t)(131072 - 128));
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
                     :: "r"(su(sm) + s * 16384), "l"(&m), "r"(su(bar)), "r"(0), "r"(row & ~127) : "memory");
      }
      barWait(bar, it & 1);
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 32768; i += blockDim.x)
    dst[blockIdx.x * 32768 + i] = reinterpret_cast<const unsigned*>(sm)[i];
}

static constexpr int rows = 131072;
static constexpr int bytes = 131072;
static constexpr int smem = bytes + 64;
static constexpr int iters = 4000;
static constexpr int nrep = 16;

unsigned tag(unsigned row, unsigned col) {
  // Repeat a different 16-byte pattern on each row. The 128B swizzle
  // permutes 16-byte groups within that row.
  return (row * 4 + (col & 3) + 1) * 2654435761u;
}
int main() {
  int dev;
  CK(cudaGetDevice(&dev));
  cudaDeviceProp pr{};
  CK(cudaGetDeviceProperties(&pr, dev));
  const int sms = pr.multiProcessorCount;
  printf("gpu,%s,%d,%d,%d,%d\n",pr.name,sms,pr.major,pr.minor,pr.l2CacheSize);
  if (pr.major != 9 || pr.minor != 0 || sms != 132) return 3;
  const int grids[3] = {1,sms/4,sms};
  unsigned *buf = nullptr, *dst = nullptr;
  std::vector<unsigned> x(rows * 32), y(sms * bytes/4);
  for (unsigned i=0; i<x.size(); ++i) x[i]=tag(i/32,i%32);
  CK(cudaMalloc(&buf, x.size()*4));
  CK(cudaMalloc(&dst, y.size()*4));
  CK(cudaMemcpy(buf,x.data(),x.size()*4,cudaMemcpyHostToDevice));
  CUtensorMap m;
  const cuuint64_t dims[2] = {128, rows}, strides[1] = {128};
  const cuuint32_t box[2] = {128, 128}, es[2] = {1, 1};
  CK(cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, buf, dims, strides, box, es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                           CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  for (auto k : {copyA,copyB,copyC})
    CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  for (auto k : {copyACheck,copyBCheck,copyCCheck})
    CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));

  for (int g:grids) {
    for (int n : {1,2,3,10,31,32,62,63,1023,2045,2046,2047,4000}) {
      const size_t words = (size_t)g * bytes/4;
      for (int k=0; k<3; ++k) {
        CK(cudaMemset(dst,0,words*4));
        if (k==0) copyACheck<<<g,128,smem>>>(m,n,rows,dst);
        if (k==1) copyBCheck<<<g,128,smem>>>(m,n,rows,dst);
        if (k==2) copyCCheck<<<g,128,smem>>>(m,n,rows,dst);
        CK(cudaGetLastError());
        CK(cudaMemcpy(y.data(),dst,words*4,cudaMemcpyDeviceToHost));
        for (int b=0; b<g; ++b) for (int s=0; s<8; ++s) {
          size_t first = (((size_t)b*64+(size_t)(n-1)*64*g+s*128)%(rows-128)) & ~size_t(127);
          for (unsigned i=0; i<4096; ++i) {
            unsigned got=y[b*32768 + s*4096+i], want=x[first*32+i];
            if (got!=want) {
              fprintf(stderr, "mismatch,grid=%d,n=%d,k=%d,block=%d,slot=%d,i=%u,want=%u,got=%u\n",g,n,k,b,s,i,want,got);
              return 4;
            }
          }
        }
      }
      printf("match,%d,%d,%zu\n",g,n,words*4);
    }
  }
  CK(cudaFree(dst));
  cudaEvent_t start,end;
  CK(cudaEventCreate(&start)); CK(cudaEventCreate(&end));
  auto launch=[&](int g,int k) {
    if (k==0) copyA<<<g,128,smem>>>(m,iters,rows);
    if (k==1) copyB<<<g,128,smem>>>(m,iters,rows);
    if (k==2) copyC<<<g,128,smem>>>(m,iters,rows);
    CK(cudaGetLastError());
  };
  auto measure=[&](int g,int k) {
    CK(cudaEventRecord(start));
    launch(g,k);
    CK(cudaEventRecord(end)); CK(cudaEventSynchronize(end));
    float ms=0;
    CK(cudaEventElapsedTime(&ms,start,end));
    if (!(ms>0 && ms<1000)) exit(6);
    return ms;
  };
  // Condition all three kernels before timing. Every measurement uses the same stream.
  for (int repeat=0; repeat<12; ++repeat) for (int g:grids) for (int k=0; k<3; ++k) launch(g,k);
  CK(cudaDeviceSynchronize());
  for (int r=0; r<nrep; ++r) {
    for (int j=0; j<3; ++j) {
      int g=grids[(j+r)%3];
      for (int h=0; h<3; ++h) {
        int k=(h+j+r)%3;
        bool flip=((r+k)&1)!=0;
        float ms[4];
        for (int q=0; q<4; ++q)
          ms[q]=measure(g, ((q==1 || q==2) != flip) ? k : 0);
        printf("trial,%d,%d,%c,%s,%.9g,%.9g,%.9g,%.9g\n",r,g,'A'+k,
               flip ? "BAAB" : "ABBA",ms[0],ms[1],ms[2],ms[3]);
      }
    }
  }
  CK(cudaEventDestroy(start)); CK(cudaEventDestroy(end));
  CK(cudaFree(buf)); CK(cudaDeviceSynchronize());
  printf("done,%d\n",nrep);
}
