// zstream.cuh - (fable #875) the storage format of the pair stream z, in ONE place.
//
// The pair stream is the residual tensor z [n][n][128] that every trunk block adds into (five updates a block, 48 blocks a pass,
// eleven passes). Stored in bf16 (7 fraction bits) each update's rounding is a 2^-8 relative step and the walk of ~240 of them a
// pass loses folds that float32 keeps (Claude #872: a job without an MSA, 15 of 32 exports below pLDDT 65 against 0 in --exact;
// f32 pair 1; f16 pair 2). The same 16 bits as IEEE half (10 fraction bits) cure it: z never is a tensor operand itself - every
// use goes through a LayerNorm into a fresh operand plane - so only the LOADS and the STORES of z change. Operand planes, product
// planes, weights and the wgmma types keep their own formats and their own names (bflo / bfhi / packB ... stay for those).
//
// Rule: no site spells bf16 or f16 for the STREAM; it uses zs:: . A build with -DAF3_Z_F16=0 is the bf16 stream again and must
// be byte-equal to the code before #875 (the control, and the A/B partner: the format is a compile-time choice, so no kernel
// gains a template dimension).
//
// Range: the largest finite half is 65,504 and round-to-nearest gives inf from 65,520 (largest |z| seen on the benchmark jobs
// ~10.8 k). No satfinite here on purpose: an overflow must reach a non-finite check (zs::nonfinite2), not be clamped.
#pragma once
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdint>
#include <type_traits>

// The default is the bf16 stream: AlphaFold 2, BioEmu and the tests share these headers and keep their pair in bf16. A port opts in by
// defining AF3_Z_F16 1 at the top of EVERY one of its units (AF3: af3.cu and fp8pair.cu), before any include.
#ifndef AF3_Z_F16
#define AF3_Z_F16 0
#endif

namespace zs {

constexpr bool F16 = (AF3_Z_F16) != 0;

// the element type, for the kernels that are templated on the pair's element (pairLd<PT>, pairSt<PT>, layerNormK<PT> ...)
// (a type of its own on f16: a half OPERAND is not a stream element, so is_same_v<T, half> branches and overloads cannot mix them)
#if AF3_Z_F16
struct T { __half v; __host__ __device__ operator float() const { return __half2float(v); } };
struct __align__(4) T2 { __half2 v; };
__host__ __device__ __forceinline__ float toF(T a) { return __half2float(a.v); }
__host__ __device__ __forceinline__ T fromF(float a) { return T{ __float2half_rn(a) }; }
__device__ __forceinline__ T ldg(const T* p) { return T{ __ldg(&p->v) }; }
__device__ __forceinline__ float2 up2(T2 a) { return __half22float2(a.v); }
__device__ __forceinline__ T2 pk2(float x, float y) { return T2{ __floats2half2_rn(x, y) }; }
#else
using T = __nv_bfloat16;
using T2 = __nv_bfloat162;
__host__ __device__ __forceinline__ float toF(T a) { return __bfloat162float(a); }
__host__ __device__ __forceinline__ T fromF(float a) { return __float2bfloat16(a); }
__device__ __forceinline__ T ldg(const T* p) { return __ldg(p); }
__device__ __forceinline__ float2 up2(T2 a) { return __bfloat1622float2(a); }
__device__ __forceinline__ T2 pk2(float x, float y) { return __floats2bfloat162_rn(x, y); }
#endif
static_assert(sizeof(T) == 2 && sizeof(T2) == 4, "zs::T is a 16-bit float");
// ---- the kernels templated on the pair's element take BOTH 16-bit formats: an f16 build still holds a pair in bf16 where its kernels are bf16
// (the wide tracks, whose GEMMs add into the pair; cards other than Hopper): BF16_PAIR, set for the fold's pair by its driver
// (a pair element's zero: PT(0.f) as every type but the f16 struct spells it, so the other ports' code stays as it was)
template <class PT> __device__ __forceinline__ PT zero() { if constexpr (F16 && std::is_same_v<PT, T>) return PT{}; else return PT(0.f); }
template <class PT> struct Pk { using T2 = zs::T2; };
template <> struct Pk<__nv_bfloat16> { using T2 = __nv_bfloat162; };
template <class PT> __device__ __forceinline__ float2 unpack(const void* p) {
  if constexpr (std::is_same_v<PT, __nv_bfloat16>) return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
  else { static_assert(std::is_same_v<PT, T>, "a 16-bit pair element"); return up2(*reinterpret_cast<const T2*>(p)); }
}
template <class PT> __device__ __forceinline__ typename Pk<PT>::T2 pack(float x, float y) {
  if constexpr (std::is_same_v<PT, __nv_bfloat16>) return __floats2bfloat162_rn(x, y);
  else { static_assert(std::is_same_v<PT, T>, "a 16-bit pair element"); return pk2(x, y); }
}
inline constexpr cudaDataType CUDA_TYPE = F16 ? CUDA_R_16F : CUDA_R_16BF;     // (cuBLAS)

inline constexpr const char* NAME = F16 ? "f16" : "bf16";
// tensor maps onto z (the bytes do not depend on it; kept right for tools that read the descriptor)
inline constexpr CUtensorMapDataType TMA_TYPE = F16 ? CU_TENSOR_MAP_DATA_TYPE_FLOAT16 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;

#define ZS_DEVI __device__ __forceinline__

// ---- one element ----
ZS_DEVI float ld(uint16_t r) {
  if constexpr (F16) { return __half2float(__ushort_as_half(r)); }
  else { return __uint_as_float((uint32_t)r << 16); }
}
ZS_DEVI uint16_t st(float v) {
  if constexpr (F16) { return __half_as_ushort(__float2half_rn(v)); }
  else { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(0.f), "f"(v)); return (uint16_t)r; }
}

// ---- a packed pair as the kernels hold it: low 16 bits = element 0, high 16 bits = element 1 ----
ZS_DEVI float lo(uint32_t v) {
  if constexpr (F16) { return __half2float(__ushort_as_half((uint16_t)v)); }
  else { return __uint_as_float(v << 16); }
}
ZS_DEVI float hi(uint32_t v) {
  if constexpr (F16) { return __half2float(__ushort_as_half((uint16_t)(v >> 16))); }
  else { return __uint_as_float(v & 0xffff0000u); }
}
ZS_DEVI void ld2(uint32_t v, float& l, float& h) { l = lo(v); h = hi(v); }
// round to nearest even, element 0 = lo (the argument order of packB / packH in trans90.cuh)
ZS_DEVI uint32_t pk(float l, float h) {
  uint32_t r;
  if constexpr (F16) { asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(h), "f"(l)); }
  else { asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(h), "f"(l)); }
  return r;
}
ZS_DEVI uint32_t st2(float l, float h) { return pk(l, h); }
// the stored form of zOld + u with ONE rounding (the residual epilogues)
ZS_DEVI uint32_t add2(uint32_t zOld, float l, float h) { return pk(lo(zOld) + l, hi(zOld) + h); }

// the sign bits (0x80008000) are set where a stored element is Inf or NaN: OR these together, test the two bits at the end
ZS_DEVI uint32_t nonfinite2(uint32_t v) {
  if constexpr (F16) { return (v & 0x7c007c00u) + 0x04000400u; }
  else { return (v & 0x7f807f80u) + 0x00800080u; }
}

// ---- packed min / max of two stored pairs (range scans over z) ----
ZS_DEVI uint32_t min2(uint32_t a, uint32_t b) {
  uint32_t r;
  if constexpr (F16) { asm("min.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); }
  else { asm("min.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); }
  return r;
}
ZS_DEVI uint32_t max2(uint32_t a, uint32_t b) {
  uint32_t r;
  if constexpr (F16) { asm("max.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); }
  else { asm("max.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); }
  return r;
}

// ---- packed arithmetic on stored pairs: the PTX type suffix and constants of the stream's format, for the kernels that keep
//      the gate, the update and the residual add as packed instructions ("fma.rn." ZS_X2 " %0, %1, %2, %3;")
#if AF3_Z_F16
#define ZS_X2 "f16x2"
#else
#define ZS_X2 "bf16x2"
#endif
inline constexpr uint32_t HALF2 = F16 ? 0x38003800u : 0x3F003F00u;     // (0.5, 0.5)
// a packed f16 pair into the stream's packed format (the identity on an f16 stream)
ZS_DEVI uint32_t fromH2(uint32_t h2) {
  if constexpr (F16) { return h2; }
  else { const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2)); return pk(f.x, f.y); }
}
// host: (v, v) packed, for a power of two or any value that the format holds exactly
inline uint32_t pow2x2(float v);

// ---- host side (readers, tests, tools) ----
inline float toF32(uint16_t r) {
  if constexpr (F16) { return __half2float(__ushort_as_half(r)); }
  else { uint32_t u = (uint32_t)r << 16; float f; __builtin_memcpy(&f, &u, 4); return f; }
}
inline uint16_t fromF32(float v) {
  if constexpr (F16) { return __half_as_ushort(__float2half_rn(v)); }
  else { __nv_bfloat16 b = __float2bfloat16_rn(v); uint16_t r; __builtin_memcpy(&r, &b, 2); return r; }
}

inline uint32_t pow2x2(float v) { const uint32_t b = fromF32(v); return b | (b << 16); }

}  // namespace zs
