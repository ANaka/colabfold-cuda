// Synthetic declarations for a host-side name-resolution test only.
// No CUDA installation needed. No definitions of host runtime functions.
#pragma once
#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __forceinline__ inline
#define __align__(x) alignas(x)
#define __grid_constant__
#define __launch_bounds__(...)
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <cstdio>

struct __half { unsigned short v; };
struct __nv_bfloat16 { unsigned short v; };
struct alignas(4) __half2 { __half x,y; };
struct alignas(4) __nv_bfloat162 { __nv_bfloat16 x,y; };
struct alignas(8) float2 { float x,y; };
struct alignas(8) uint2 { unsigned x,y; };
struct alignas(16) float4 { float x,y,z,w; };
struct alignas(16) uint4 { unsigned x,y,z,w; };
struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x=1,unsigned y=1,unsigned z=1) : x(x), y(y), z(z) {}
};
template<class T> __device__ T __ldg(const T*);
#define HD __host__ __device__
HD __half __float2half_rn(float);
HD __half2 __float2half2_rn(float);
HD __half2 __floats2half2_rn(float,float);
HD __nv_bfloat16 __float2bfloat16(float);
HD __nv_bfloat16 __float2bfloat16_rn(float);
HD __nv_bfloat162 __floats2bfloat162_rn(float,float);
HD __half __ushort_as_half(unsigned short);
HD unsigned short __half_as_ushort(__half);
HD float __uint_as_float(unsigned);
HD float __half2float(__half);
HD float2 __half22float2(__half2);
HD float __bfloat162float(__nv_bfloat16);
HD float2 __bfloat1622float2(__nv_bfloat162);
#undef HD

enum CUresult { CUDA_SUCCESS };
enum CUtensorMapDataType { CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
                           CU_TENSOR_MAP_DATA_TYPE_UINT32, CU_TENSOR_MAP_DATA_TYPE_UINT8 };
enum CUtensorMapInterleave { CU_TENSOR_MAP_INTERLEAVE_NONE };
enum CUtensorMapSwizzle { CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_SWIZZLE_32B,
                          CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_SWIZZLE_128B };
enum CUtensorMapL2promotion {};
enum CUtensorMapFloatOOBfill { CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE };
enum cudaDataType { CUDA_R_16BF, CUDA_R_16F };
struct alignas(128) CUtensorMap { unsigned long long words[16]; };
struct CUstream_st;
using cudaStream_t = CUstream_st*;
enum cudaError_t { cudaSuccess };
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone };
enum { cudaDevAttrMultiProcessorCount, cudaFuncAttributeMaxDynamicSharedMemorySize,
       cudaFuncAttributePreferredSharedMemoryCarveout, cudaLaunchAttributeClusterDimension,
       cudaLaunchAttributeProgrammaticStreamSerialization, cudaMemcpyDeviceToDevice, cudaMemcpyDeviceToHost,
       cudaMemcpyHostToDevice };
struct cudaFuncAttributes { int maxDynamicSharedSizeBytes; };
struct cudaLaunchAttribute {
    int id;
    struct { int programmaticStreamSerializationAllowed; dim3 clusterDim; } val;
};
struct cudaLaunchConfig_t {
    dim3 gridDim, blockDim;
    size_t dynamicSmemBytes;
    cudaStream_t stream;
    cudaLaunchAttribute* attrs;
    unsigned numAttrs;
};

cudaError_t cudaConfigureCall(dim3, dim3, size_t=0, cudaStream_t=nullptr);
const char* cudaGetErrorString(cudaError_t);
cudaError_t cudaDeviceGetAttribute(int*,int,int);
cudaError_t cudaFreeAsync(void*,cudaStream_t);
template<class F> cudaError_t cudaFuncGetAttributes(cudaFuncAttributes*,F);
template<class F> cudaError_t cudaFuncSetAttribute(F,int,int);
cudaError_t cudaGetDevice(int*);
template<class F,class... A> cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t*,F,A&&...);
template<class T> cudaError_t cudaMalloc(T**, size_t);
cudaError_t cudaMemcpy(void*,const void*,size_t,int);
cudaError_t cudaMemcpyAsync(void*,const void*,size_t,int,cudaStream_t=nullptr);
cudaError_t cudaMemsetAsync(void*,int,size_t,cudaStream_t=nullptr);
cudaError_t cudaStreamCreate(cudaStream_t*);
cudaError_t cudaStreamIsCapturing(cudaStream_t,cudaStreamCaptureStatus*);
cudaError_t cudaStreamSynchronize(cudaStream_t);
namespace cuda {
struct access_property {
    struct persisting {};
    struct streaming {};
    access_property() = default;
    access_property(persisting);
    access_property(streaming);
    explicit operator uint64_t() const;
};
}
using cuuint32_t = uint32_t;
using cuuint64_t = uint64_t;
using half = __half;
using half2 = __half2;
