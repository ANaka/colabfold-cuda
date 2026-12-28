#pragma once
// Native 64-channel Hopper TMA+WGMMA template-stack kernels for 8a2 (#656-8b)
// Separate header from tmpl64.cuh so shipped 16a2 kernels stay 100% byte-identical.
//
// Five persistent sm_90a kernels:
//   1. tin64K8<SW>       : BF16 pair[n*n, 64] -> E4M3 a, b [64, Lp, Lp] (for 64-ch tc8::contract)
//   2. toutgTin64K8      : BF16 prodT[64, Lp, Lp] + BF16 pair -> BF16 pair + E4M3 a', b' [64, Lp, Lp]
//   3. toutGin64K8       : BF16 prod[64, Lp, Lp] + BF16 pair -> BF16 pair + Row Q8(D32-pad), KV8P(K8T+V8T), bias
//   4. goutgGin64K8<OUT8>: ungated gathered[n,n,128] (E4M3 out8 or half) + BF16 pair -> gate in regs -> Wout ->
//                          BF16 pair + Col Q8(D32-pad), KV8P(K8T+V8T), bias (transposed)
//   5. goutTrans64K8<OUT8>: ungated gathered[n,n,128] (E4M3 out8 or half) + BF16 pair -> gate in regs -> Wout ->
//                          BF16 pair + SwiGLU transition (64->128->64, BF16 W2 FP32 accum -> real-template safe!)
//
// Standalone compile: nvcc -O3 -gencode arch=compute_90a,code=sm_90a ...
// Host integration:   #define TMPL64_8B_AF3_HOST before #include "tmpl64_8b.cuh" (after tmpl64.cuh).

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_TMPL64_8B 1
#else
#define LF_TMPL64_8B 0
#endif

#ifndef TMPL64_8B_DEVI
#define TMPL64_8B_DEVI __device__ __forceinline__
#endif

#ifdef TMPL64_8B_AF3_HOST
#define TMPL64_8B_PDL_WAIT()    PDL_WAIT()
#define TMPL64_8B_PDL_TRIGGER() PDL_TRIGGER()
#else
#define TMPL64_8B_PDL_WAIT()    ((void)0)
#define TMPL64_8B_PDL_TRIGGER() ((void)0)
#endif

namespace tmpl64_8b {

constexpr int C = 64;
constexpr int KS = 4;
constexpr float LOG2E_F = 1.4426950408889634f;
constexpr float SQRT2_F = 1.4142135623730951f;

TMPL64_8B_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
TMPL64_8B_DEVI float bflo(uint32_t w) { return __bfloat162float(__ushort_as_bfloat16((uint16_t)(w & 0xffffu))); }
TMPL64_8B_DEVI float bfhi(uint32_t w) { return __bfloat162float(__ushort_as_bfloat16((uint16_t)(w >> 16))); }
TMPL64_8B_DEVI uint32_t packH2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b); return *reinterpret_cast<uint32_t*>(&h);
}
TMPL64_8B_DEVI uint32_t packB2(float a, float b) {
  __nv_bfloat162 x = __floats2bfloat162_rn(a, b); return *reinterpret_cast<uint32_t*>(&x);
}
TMPL64_8B_DEVI uint16_t packE8x2(float a, float b) {
  uint16_t e;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e) : "f"(a), "f"(b));
  return e;
}
TMPL64_8B_DEVI uint32_t cvtE8Pair(uint32_t w, int hi) {
  uint32_t r;
  if (hi) asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, b;\n}\n" : "=r"(r) : "r"(w));
  else    asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n}\n" : "=r"(r) : "r"(w));
  return r;
}
TMPL64_8B_DEVI float sigmF(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
TMPL64_8B_DEVI float siluF(float x) { return x * sigmF(x); }

TMPL64_8B_DEVI uint32_t swz128(uint32_t row, uint32_t byteOff) {
  return row * 128u + (byteOff ^ ((row & 7u) << 4));
}
TMPL64_8B_DEVI uint32_t swz64(uint32_t row, uint32_t byteOff) {
  return row * 64u + (byteOff ^ (((row >> 1) & 3u) << 4));
}

#if LF_TMPL64_8B
TMPL64_8B_DEVI void barInit(uint64_t* b, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(cnt) : "memory");
}
TMPL64_8B_DEVI void barExpect(uint64_t* b, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(su(b)), "r"(tx) : "memory");
}
TMPL64_8B_DEVI void barWait(uint64_t* b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nL_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra L_%=;\n}\n"
               :: "r"(su(b)), "r"(ph) : "memory");
}
TMPL64_8B_DEVI void barSync(int id) { __syncwarp(); asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(id) : "memory"); }
TMPL64_8B_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* b, int c0, int c1, int c2 = 0) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(b)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
TMPL64_8B_DEVI void tma3Store(const CUtensorMap* m, uint32_t src, int c0, int c1, int c2 = 0) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
TMPL64_8B_DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
TMPL64_8B_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
TMPL64_8B_DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
TMPL64_8B_DEVI void wgWait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }

TMPL64_8B_DEVI void fenceR4(uint32_t (&a)[4]) {
  asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]));
}
TMPL64_8B_DEVI void fenceF4(float (&d)[4]) {
  asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]));
}
TMPL64_8B_DEVI void fenceF32(float (&d)[32]) {
  asm volatile("" :
    "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
    "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
    "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
    "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]));
}

TMPL64_8B_DEVI uint64_t desc128(uint32_t sAddr) {
  return (uint64_t)((sAddr >> 4) & 0x3fffu) | (64ull << 32) | (1ull << 62);
}

template <int OFF, int SD>
TMPL64_8B_DEVI void mma64F(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  uint64_t desc = ((uint64_t)hi << 32) | (uint64_t)(lo + (OFF >> 4));
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
      "{%32,%33,%34,%35}, %36, 0, 1, 1, 0;\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
      "{%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
}

template <int OFF, int SD>
TMPL64_8B_DEVI void mma64BF(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  uint64_t desc = ((uint64_t)hi << 32) | (uint64_t)(lo + (OFF >> 4));
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
      "{%32,%33,%34,%35}, %36, 0, 1, 1, 0;\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
      "{%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
}

template <int OFF, int SD>
TMPL64_8B_DEVI void mma8F(float (&d)[4], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  uint64_t desc = ((uint64_t)hi << 32) | (uint64_t)(lo + (OFF >> 4));
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 0, 1, 1, 0;\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
}

template <int BLK>
TMPL64_8B_DEVI void chain64F(float (&d)[32], const uint32_t (&fa)[KS][4], uint32_t lo, uint32_t hi) {
  constexpr int B = BLK * 8192;
  mma64F<B + 0,  0>(d, fa[0], lo, hi);
  mma64F<B + 32, 1>(d, fa[1], lo, hi);
  mma64F<B + 64, 1>(d, fa[2], lo, hi);
  mma64F<B + 96, 1>(d, fa[3], lo, hi);
}

TMPL64_8B_DEVI void chain64BF_128(float (&d)[32], const uint32_t (&fa)[8][4], uint32_t lo, uint32_t hi) {
  mma64BF<0,         0>(d, fa[0], lo, hi);
  mma64BF<32,        1>(d, fa[1], lo, hi);
  mma64BF<64,        1>(d, fa[2], lo, hi);
  mma64BF<96,        1>(d, fa[3], lo, hi);
  mma64BF<8192 + 0,  1>(d, fa[4], lo, hi);
  mma64BF<8192 + 32, 1>(d, fa[5], lo, hi);
  mma64BF<8192 + 64, 1>(d, fa[6], lo, hi);
  mma64BF<8192 + 96, 1>(d, fa[7], lo, hi);
}

TMPL64_8B_DEVI void chain8F(float (&d)[4], const uint32_t (&fa)[KS][4], uint32_t lo, uint32_t hi) {
  mma8F<0,  0>(d, fa[0], lo, hi);
  mma8F<32, 1>(d, fa[1], lo, hi);
  mma8F<64, 1>(d, fa[2], lo, hi);
  mma8F<96, 1>(d, fa[3], lo, hi);
}

TMPL64_8B_DEVI void lnFragsInPlace(uint32_t (&fa)[KS][4], const float* sG, const float* sB, int q) {
  float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const float a0 = bflo(fa[ks][0]), a1 = bfhi(fa[ks][0]), a2 = bflo(fa[ks][2]), a3 = bfhi(fa[ks][2]);
    const float b0 = bflo(fa[ks][1]), b1 = bfhi(fa[ks][1]), b2 = bflo(fa[ks][3]), b3 = bfhi(fa[ks][3]);
    sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
    sb += (b0 + b1) + (b2 + b3); vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
  }
  sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
  sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
  va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
  vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
  const float mA = sa * (1.f / 64.f), mB = sb * (1.f / 64.f);
  const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / 64.f)), 0.f) + 1e-5f);
  const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / 64.f)), 0.f) + 1e-5f);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int c0 = 16 * ks + 2 * q, c2 = c0 + 8;
    const float g0 = sG[c0], g1 = sG[c0 + 1], b0 = sB[c0], b1 = sB[c0 + 1];
    const float g2 = sG[c2], g3 = sG[c2 + 1], b2 = sB[c2], b3 = sB[c2 + 1];
    fa[ks][0] = packH2(fmaf((bflo(fa[ks][0]) - mA) * rA, g0, b0), fmaf((bfhi(fa[ks][0]) - mA) * rA, g1, b1));
    fa[ks][1] = packH2(fmaf((bflo(fa[ks][1]) - mB) * rB, g0, b0), fmaf((bfhi(fa[ks][1]) - mB) * rB, g1, b1));
    fa[ks][2] = packH2(fmaf((bflo(fa[ks][2]) - mA) * rA, g2, b2), fmaf((bfhi(fa[ks][2]) - mA) * rA, g3, b3));
    fa[ks][3] = packH2(fmaf((bflo(fa[ks][3]) - mB) * rB, g2, b2), fmaf((bfhi(fa[ks][3]) - mB) * rB, g3, b3));
  }
}

// Load 64x64 BF16 tile (128B-swizzled) -> FP32 LayerNorm -> FP16 WGMMA fragments fa[4][4]
TMPL64_8B_DEVI void loadLn64(uint32_t (&fa)[KS][4], uint32_t sP, const float* sG, const float* sB,
                             int wiw, int lane, int q) {
  const int m = lane >> 3, r8 = lane & 7;
  const int row = 16 * wiw + 8 * (m & 1) + r8;
  const uint32_t swzRow = (uint32_t)(row & 7);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const uint32_t ch = (uint32_t)(2 * ks + (m >> 1));
    const uint32_t addr = sP + (uint32_t)row * 128u + ((ch ^ swzRow) << 4);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                 : "r"(addr) : "memory");
  }
  lnFragsInPlace(fa, sG, sB, q);
}

// Load transposed 64x64 BF16 plane [ch][pos] (128B-swizzled) -> FP32 LN -> FP16 WGMMA fragments
TMPL64_8B_DEVI void loadProdLn64(uint32_t (&fa)[KS][4], uint32_t sProd, const float* sG, const float* sB,
                                 int wiw, int lane, int q) {
  const int m = lane >> 3, r8 = lane & 7;
  const uint32_t chunk = (uint32_t)(2 * wiw + (m & 1));
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const uint32_t ch = (uint32_t)(16 * ks + 8 * (m >> 1) + r8);
    const uint32_t addr = sProd + ch * 128u + ((chunk ^ (ch & 7u)) << 4);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                 : "r"(addr) : "memory");
  }
  lnFragsInPlace(fa, sG, sB, q);
}

// Load ungated D=32 gathered tile [64, 128] (E4M3 out8 private LDSM order, OR half) ->
// extract 4 heads x 16 live lanes into FP16 fragments and multiply by sigmoid(gateA[32]) in registers!
// OUT8=true : sX is 8192 B (64 x 128 E4M3, 128B swizzled), head h live dims 0..15 in bytes h*32..h*32+15
//             with private order [0,1,8,9,2,3,10,11,4,5,12,13,6,7,14,15] -> ldmatrix.x2 at ch=2*h!
// OUT8=false: sX is 16384 B (64 x 128 half, two 8192 B halves [0..63] and [64..127], 128B swizzled),
//             head h live dims 0..15 at half-cols h*32..h*32+15 -> ldmatrix.x4 at half-block h/2, ch=(h&1)*4+hi16!
template <bool OUT8>
TMPL64_8B_DEVI void loadGateGathered64(uint32_t (&fg)[KS][4], uint32_t sX, const float (&gateA)[32],
                                       int wiw, int lane) {
  const uint32_t row = (uint32_t)(16 * wiw + (lane & 15));
  const uint32_t rsw = row & 7u, rb = sX + row * 128u;
  if constexpr (OUT8) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      uint32_t e0, e1;
      const uint32_t ch = (uint32_t)(2 * h);
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                   : "=r"(e0), "=r"(e1) : "r"(rb + ((ch ^ rsw) << 4)) : "memory");
      // e0 has [row rl: d0,d1,d8,d9], e1 has [row rl+8: d0,d1,d8,d9]
      const uint32_t h0 = cvtE8Pair(e0, 0), h1 = cvtE8Pair(e1, 0);
      const uint32_t h2 = cvtE8Pair(e0, 1), h3 = cvtE8Pair(e1, 1);
      const int nb0 = 2 * h, nb1 = 2 * h + 1;
      const uint32_t g0 = packH2(sigmF(gateA[4 * nb0 + 0]), sigmF(gateA[4 * nb0 + 1]));
      const uint32_t g1 = packH2(sigmF(gateA[4 * nb0 + 2]), sigmF(gateA[4 * nb0 + 3]));
      const uint32_t g2 = packH2(sigmF(gateA[4 * nb1 + 0]), sigmF(gateA[4 * nb1 + 1]));
      const uint32_t g3 = packH2(sigmF(gateA[4 * nb1 + 2]), sigmF(gateA[4 * nb1 + 3]));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(fg[h][0]) : "r"(h0), "r"(g0));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(fg[h][1]) : "r"(h1), "r"(g1));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(fg[h][2]) : "r"(h2), "r"(g2));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(fg[h][3]) : "r"(h3), "r"(g3));
    }
  } else {
    const uint32_t hi16 = (uint32_t)(lane >> 4);
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      uint32_t h0, h1, h2, h3;
      const uint32_t baseH = rb + (uint32_t)(h >> 1) * 8192u;
      const uint32_t ch = (uint32_t)((h & 1) * 4) + hi16;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(baseH + ((ch ^ rsw) << 4)) : "memory");
      const int nb0 = 2 * h, nb1 = 2 * h + 1;
      const uint32_t g0 = packH2(sigmF(gateA[4 * nb0 + 0]), sigmF(gateA[4 * nb0 + 1]));
      const uint32_t g1 = packH2(sigmF(gateA[4 * nb0 + 2]), sigmF(gateA[4 * nb0 + 3]));
      const uint32_t g2 = packH2(sigmF(gateA[4 * nb1 + 0]), sigmF(gateA[4 * nb1 + 1]));
      const uint32_t g3 = packH2(sigmF(gateA[4 * nb1 + 2]), sigmF(gateA[4 * nb1 + 3]));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(fg[h][0]) : "r"(h0), "r"(g0));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(fg[h][1]) : "r"(h1), "r"(g1));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(fg[h][2]) : "r"(h2), "r"(g2));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(fg[h][3]) : "r"(h3), "r"(g3));
    }
  }
}

// Store 64x64 gated E4M3 transposed plane [ch=0..63][pos=0..63] into 64B-swizzled 4096 B buffer!
// Zero bank conflicts via 1 warp shuffle (xor 4 -> 2 consecutive pos bytes per uint16_t store).
TMPL64_8B_DEVI void storeTransPlaneE8(uint8_t* dst, const float (&pAcc)[32], const float (&gAcc)[32],
                                      int pos0, int n, int wiw, int g, int q) {
  const int posA = pos0 + 16 * wiw + g;
  const int posB = posA + 8;
  const bool okA = (posA < n), okB = (posB < n);
  const int gOdd = g & 1;
  const int posLocalA = g & ~1;        // 0, 2, 4, 6
  const int posLocalB = posLocalA + 8; // 8, 10, 12, 14
#pragma unroll
  for (int nb = 0; nb < 8; ++nb) {
    uint16_t eA = 0u, eB = 0u;
    if (okA) eA = packE8x2(pAcc[4 * nb + 0] * sigmF(gAcc[4 * nb + 0]), pAcc[4 * nb + 1] * sigmF(gAcc[4 * nb + 1]));
    if (okB) eB = packE8x2(pAcc[4 * nb + 2] * sigmF(gAcc[4 * nb + 2]), pAcc[4 * nb + 3] * sigmF(gAcc[4 * nb + 3]));
    // eA has (ch0, ch1) at posA; exchange with neighbor (g ^ 1) so g even holds (g, g+1) of ch0 and g odd holds (g-1, g) of ch1
    const uint32_t myA   = gOdd ? (uint32_t)(eA >> 8) : (uint32_t)(eA & 0xffu);
    const uint32_t sendA = gOdd ? (uint32_t)(eA & 0xffu) : (uint32_t)(eA >> 8);
    const uint32_t nbrA  = __shfl_xor_sync(~0u, sendA, 4);
    const uint16_t pairA = (uint16_t)(gOdd ? (nbrA | (myA << 8)) : (myA | (nbrA << 8)));

    const uint32_t myB   = gOdd ? (uint32_t)(eB >> 8) : (uint32_t)(eB & 0xffu);
    const uint32_t sendB = gOdd ? (uint32_t)(eB & 0xffu) : (uint32_t)(eB >> 8);
    const uint32_t nbrB  = __shfl_xor_sync(~0u, sendB, 4);
    const uint16_t pairB = (uint16_t)(gOdd ? (nbrB | (myB << 8)) : (myB | (nbrB << 8)));

    const uint32_t ch = (uint32_t)(8 * nb + 2 * q + gOdd);
    const uint32_t rowBase = ch * 64u + (((uint32_t)wiw ^ ((ch >> 1) & 3u)) << 4);
    *reinterpret_cast<uint16_t*>(dst + rowBase + (uint32_t)posLocalA) = pairA;
    *reinterpret_cast<uint16_t*>(dst + rowBase + (uint32_t)posLocalB) = pairB;
  }
}

template <bool TR, bool SWAP>
TMPL64_8B_DEVI void storeBias4(half* bias, const float (&ab)[4], int row, int pos0, int n, int stride, int wiw, int g, int q) {
  if (q < 2) {
    const int jA = pos0 + 16 * wiw + g, jB = jA + 8;
    if constexpr (!TR || SWAP) {
      if (jA < stride) {
        bias[((size_t)(2 * q)     * n + row) * stride + jA] = __float2half_rn((jA < n) ? (LOG2E_F * ab[0]) : 0.f);
        bias[((size_t)(2 * q + 1) * n + row) * stride + jA] = __float2half_rn((jA < n) ? (LOG2E_F * ab[1]) : 0.f);
      }
      if (jB < stride) {
        bias[((size_t)(2 * q)     * n + row) * stride + jB] = __float2half_rn((jB < n) ? (LOG2E_F * ab[2]) : 0.f);
        bias[((size_t)(2 * q + 1) * n + row) * stride + jB] = __float2half_rn((jB < n) ? (LOG2E_F * ab[3]) : 0.f);
      }
    } else {
      if (jA < n) {
        bias[((size_t)(2 * q)     * n + jA) * stride + row] = __float2half_rn(LOG2E_F * ab[0]);
        bias[((size_t)(2 * q + 1) * n + jA) * stride + row] = __float2half_rn(LOG2E_F * ab[1]);
        if (row == n - 1) {
          for (int jp = n; jp < stride; ++jp) {
            bias[((size_t)(2 * q)     * n + jA) * stride + jp] = __float2half_rn(0.f);
            bias[((size_t)(2 * q + 1) * n + jA) * stride + jp] = __float2half_rn(0.f);
          }
        }
      }
      if (jB < n) {
        bias[((size_t)(2 * q)     * n + jB) * stride + row] = __float2half_rn(LOG2E_F * ab[2]);
        bias[((size_t)(2 * q + 1) * n + jB) * stride + row] = __float2half_rn(LOG2E_F * ab[3]);
        if (row == n - 1) {
          for (int jp = n; jp < stride; ++jp) {
            bias[((size_t)(2 * q)     * n + jB) * stride + jp] = __float2half_rn(0.f);
            bias[((size_t)(2 * q + 1) * n + jB) * stride + jp] = __float2half_rn(0.f);
          }
        }
      }
    }
  }
}

// Stage & TMA-store Q8 (dense [n, n, 128] E4M3, 128B swizzle), K8T (KV8P 32B swizzle), V8T (KV8P 64B swizzle)
// Each 64-ch projection has 4 heads x 16 live channels; lanes 16..31 of every D=32 head are zero-padded!
// Matches tout90.cuh:1452-1555 byte-for-byte for fl90::streamRows8_4x4K (qCompact + KV8P + V8T_ONLY).
template <bool TR, bool SWAP, class OnSpFree>
TMPL64_8B_DEVI void runQkv8Bias(const uint32_t (&fa)[KS][4], uint8_t* sY0, uint8_t* sY1, uint32_t sY0u, uint32_t sY1u,
                                const CUtensorMap* mq8, const CUtensorMap* mk8t, const CUtensorMap* mv8t,
                                half* bias, float q8s, int row, int pos0, int n, int stride, int k8tT,
                                uint32_t wlo, uint32_t whi, uint32_t blo, uint32_t bhi,
                                uint32_t rl, int wiw, int lane, int g, int q, int wg, bool issuer, OnSpFree onSpFree) {
  float accA[32], accB[32], ab[4];
  wgFence();
  chain64F<0>(accA, fa, wlo, whi); wgCommit(); // Q
  wgFence();
  chain64F<1>(accB, fa, wlo, whi); wgCommit(); // K
  wgWait1(); // Q done
  fenceF32(accA);
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
  barSync(1 + wg);

  // 1) Q8 -> dense [n, n, 128] E4M3 (128B swizzle)
  const float qsEff = q8s * SQRT2_F;
  const uint32_t sw128 = rl & 7u;
#pragma unroll
  for (int h = 0; h < 4; ++h) {
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int nb64 = 2 * h + sub;
      const int nb128 = 4 * h + sub;
      const int nbZero = 4 * h + 2 + sub;
      const uint32_t offLive = (((uint32_t)(nb128 >> 1) ^ sw128) << 4) + ((uint32_t)(nb128 & 1) << 3) + 2u * q;
      const uint32_t offZero = (((uint32_t)(nbZero >> 1) ^ sw128) << 4) + ((uint32_t)(nbZero & 1) << 3) + 2u * q;
      *reinterpret_cast<uint16_t*>(sY0 + rl * 128 + offLive)       = packE8x2(accA[4 * nb64 + 0] * qsEff, accA[4 * nb64 + 1] * qsEff);
      *reinterpret_cast<uint16_t*>(sY0 + (rl + 8) * 128 + offLive) = packE8x2(accA[4 * nb64 + 2] * qsEff, accA[4 * nb64 + 3] * qsEff);
      *reinterpret_cast<uint16_t*>(sY0 + rl * 128 + offZero)       = 0u;
      *reinterpret_cast<uint16_t*>(sY0 + (rl + 8) * 128 + offZero) = 0u;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  barSync(1 + wg);
  if (issuer) {
    tma3Store(mq8, sY0u, 0, pos0, row);
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
  }

  // Launch V + bias while K finishes
  wgFence();
  chain64F<2>(accA, fa, wlo, whi); wgCommit(); // V
  wgFence();
  chain8F(ab, fa, blo, bhi); wgCommit();       // bias
  asm volatile("wgmma.wait_group.sync.aligned 2;\n" ::: "memory"); // K done
  fenceF32(accB);
  if (issuer) {
    asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
    onSpFree();
  }
  barSync(1 + wg);

  // 2) K8T -> KV8P [4 heads][64 keys][32 B] 32B-swizzled (8192 B), scaled by 4.f, lanes 16..31 = 0
  //    Clamp pos >= n to 0 so invalid tail keys in KV8P can never feed NaN into 64-wide PV8 k32 WGMMA!
  const bool okA = (pos0 + (int)rl < n), okB = (pos0 + (int)rl + 8 < n);
  const uint32_t sw32 = ((rl >> 2) & 1u) << 4;
#pragma unroll
  for (int h = 0; h < 4; ++h) {
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int nb64 = 2 * h + sub;
      const uint32_t offLive = ((uint32_t)h * 2048u + ((uint32_t)sub << 3) + 2u * q) ^ sw32;
      const uint32_t offZero = ((uint32_t)h * 2048u + ((uint32_t)(sub + 2) << 3) + 2u * q) ^ sw32;
      *reinterpret_cast<uint16_t*>(sY1 + rl * 32 + offLive)       = okA ? packE8x2(accB[4 * nb64 + 0] * 4.f, accB[4 * nb64 + 1] * 4.f) : 0u;
      *reinterpret_cast<uint16_t*>(sY1 + (rl + 8) * 32 + offLive) = okB ? packE8x2(accB[4 * nb64 + 2] * 4.f, accB[4 * nb64 + 3] * 4.f) : 0u;
      *reinterpret_cast<uint16_t*>(sY1 + rl * 32 + offZero)       = 0u;
      *reinterpret_cast<uint16_t*>(sY1 + (rl + 8) * 32 + offZero) = 0u;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  barSync(1 + wg);
  if (issuer) {
    const int z = (row >> 2) * k8tT + (pos0 >> 6), r = row & 3;
    tma3Store(mk8t, sY1u, 0, 32 * z + 4 * r, 0);
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
  }

  wgWait1(); // V done
  fenceF32(accA);
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
  barSync(1 + wg);

  // 3) V8T -> KV8P [4 heads][32 dims][64 keys permuted] 64B-swizzled (8192 B), scaled by 1/16, lanes 16..31 = 0
  //    Exact tout90.cuh:1522-1540 1-PRMT 0x5140 + stmatrix.m8n8.x4.trans!
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    uint32_t rg[4];
#pragma unroll
    for (int ii = 0; ii < 2; ++ii) {
      const int nb64 = 2 * h + ii;
      const uint16_t eA = okA ? packE8x2(accA[4 * nb64 + 0] * (1.f / 16.f), accA[4 * nb64 + 1] * (1.f / 16.f)) : 0u;
      const uint16_t eB = okB ? packE8x2(accA[4 * nb64 + 2] * (1.f / 16.f), accA[4 * nb64 + 3] * (1.f / 16.f)) : 0u;
      rg[ii] = __byte_perm((uint32_t)eA, (uint32_t)eB, 0x5140u);
    }
    rg[2] = 0u;
    rg[3] = 0u;
    const uint32_t c = (uint32_t)(32 * h + lane);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(sY0u + c * 64u + ((uint32_t)(16 * wiw) ^ (((c >> 1) & 3u) << 4))),
                    "r"(rg[0]), "r"(rg[1]), "r"(rg[2]), "r"(rg[3]) : "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  barSync(1 + wg);
  if (issuer) {
    const int z = (row >> 2) * k8tT + (pos0 >> 6), r = row & 3;
    tma3Store(mv8t, sY0u, 128 * r, 8 * z + 4, 0);
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
  }

  wgWait0(); // bias done
  fenceF4(ab);
  storeBias4<TR, SWAP>(bias, ab, row, pos0, n, stride, wiw, g, q);
}
#endif // LF_TMPL64_8B

// ============================================================================
// Kernel #1: tin64K8<SW> — BF16 pair[n*n, 64] -> E4M3 a, b [64, Lp, Lp]
// ============================================================================
struct Tin64_8Params {
  CUtensorMap mp, mw, ma, mb;
  const float *lnG, *lnB;
  int n, np, tilesRow, tiles;
};

template <int R = 3, int NST = 2>
struct Tin64_8Lay {
  static constexpr int NTHR = R * 128;
  static constexpr int W_B = 4 * 8192;          // 32768 (aP, aG, bP, bG)
  static constexpr int P_STG = 8192;
  static constexpr int AB_STG = 4096;           // 64x64 E4M3 = HALF BF16!
  static constexpr int W_O = 0;
  static constexpr int P_O = W_O + W_B;
  static constexpr int AB_O = P_O + R * NST * P_STG;
  static constexpr int LN_O = AB_O + R * 2 * AB_STG;
  static constexpr int BAR_O = (LN_O + 512 + 63) & ~63;
  static constexpr int SMEM = BAR_O + (1 + R * NST) * 8;
};

template <bool SW = false, int R = 3, int NST = 2>
__global__ void __launch_bounds__(R * 128, 1)
tin64K8(const __grid_constant__ Tin64_8Params p) {
#if LF_TMPL64_8B
  using L = Tin64_8Lay<R, NST>;
  static_assert(L::SMEM <= 232448, "tin64K8 smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, q = lane & 3;
  const bool issuer = (tid & 127) == 0;

  uint8_t* sW = smem + L::W_O;
  float* sG = reinterpret_cast<float*>(smem + L::LN_O);
  float* sB = sG + 64;
  uint64_t* wBar = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* full = wBar + 1;

  if (tid < 64) { sG[tid] = p.lnG[tid]; sB[tid] = p.lnB[tid]; }
  if (tid == 0) {
    barInit(wBar, 1);
    for (int i = 0; i < R * NST; ++i) barInit(full + i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, L::W_B);
    for (int b = 0; b < 4; ++b) tma3(su(sW) + b * 8192u, &p.mw, wBar, 0, b * 64);
  }
  __syncthreads();

  const int strideG = (int)gridDim.x * R;
  const int first = (int)blockIdx.x * R + wg;
  const int nIter = (first < p.tiles) ? ((p.tiles - 1 - first) / strideG + 1) : 0;

  auto issueP = [&](int k) {
    const int t = first + k * strideG, s = wg * NST + (k % NST);
    const int row = t / p.tilesRow, pos0 = (t % p.tilesRow) * 64;
    if (row >= p.n) {
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(su(full + s)) : "memory");
      return;
    }
    barExpect(full + s, L::P_STG);
    if constexpr (SW) tma3(su(smem) + L::P_O + (uint32_t)s * L::P_STG, &p.mp, full + s, 0, row, pos0);
    else              tma3(su(smem) + L::P_O + (uint32_t)s * L::P_STG, &p.mp, full + s, 0, pos0, row);
  };
  barWait(wBar, 0);
  TMPL64_8B_PDL_WAIT();
  TMPL64_8B_PDL_TRIGGER();
  if (issuer) for (int k = 0; k < NST && k < nIter; ++k) issueP(k);

  const uint64_t dw = desc128(su(sW));
  const uint32_t wlo = (uint32_t)dw, whi = (uint32_t)(dw >> 32);
  uint8_t* sA = smem + L::AB_O + (wg * 2) * L::AB_STG;
  uint8_t* sB_ab = sA + L::AB_STG;
  const uint32_t sAu = su(sA), sBu = su(sB_ab);

  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * strideG, s = wg * NST + (k % NST);
    const int row = t / p.tilesRow, pos0 = (t % p.tilesRow) * 64;
    barWait(full + s, (uint32_t)((k / NST) & 1));

    if (row >= p.n) {
      if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      barSync(1 + wg);
      // (#757, CZ's review: only once all four warps are past barWait. A padded row's slot is refilled by an arrival alone, so the
      //  barrier could run a full phase ahead of a late warp, whose parity test then waits forever)
      if (issuer && k + NST < nIter) issueP(k + NST);
      uint4* zA = reinterpret_cast<uint4*>(sA);
      for (int i = (tid & 127); i < 256; i += 128) zA[i] = make_uint4(0u, 0u, 0u, 0u);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
        tma3Store(&p.ma, sAu, pos0, row, 0);
        tma3Store(&p.mb, sAu, pos0, row, 0);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      continue;
    }

    uint32_t fa[KS][4];
    loadLn64(fa, su(smem) + L::P_O + (uint32_t)s * L::P_STG, sG, sB, wiw, lane, q);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // (#757b: the slot's reads before its TMA refill)
    barSync(1 + wg);
    if (issuer && k + NST < nIter) issueP(k + NST);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);

    float pA[32], gA[32];
    wgFence();
    chain64F<0>(pA, fa, wlo, whi); chain64F<1>(gA, fa, wlo, whi); wgCommit();
    wgWait0();
    fenceF32(pA); fenceF32(gA);
    if (issuer) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
    barSync(1 + wg);
    storeTransPlaneE8(sA, pA, gA, pos0, p.n, wiw, g, q);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      tma3Store(&p.ma, sAu, pos0, row, 0);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }

    wgFence();
    chain64F<2>(pA, fa, wlo, whi); chain64F<3>(gA, fa, wlo, whi); wgCommit();
    wgWait0();
    fenceF32(pA); fenceF32(gA);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    if (issuer) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
    barSync(1 + wg);
    storeTransPlaneE8(sB_ab, pA, gA, pos0, p.n, wiw, g, q);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      tma3Store(&p.mb, sBu, pos0, row, 0);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

// ============================================================================
// Kernel #2: toutgTin64K8 — TriOut + residual + TriIn transposed E4M3 a', b'
// ============================================================================
struct ToutgTin64_8Params {
  CUtensorMap mprod, mp, mwo, mwg, mwin, ma, mb;
  const float *cG, *cB, *lG, *lB, *nG, *nB;
  int n, np, tilesRow, tiles;
};

template <int R = 3, int NST = 2>
struct ToutgTin64_8Lay {
  static constexpr int NTHR = R * 128;
  static constexpr int W_B = 6 * 8192;          // 49152 (Wo, Wg, aP', aG', bP', bG')
  static constexpr int STG = 16384;             // 8192 prodT(BF16) + 8192 pair(BF16)
  static constexpr int AB_STG = 4096;           // 64x64 E4M3!
  static constexpr int W_O = 0;
  static constexpr int S_O = W_O + W_B;
  static constexpr int AB_O = S_O + R * NST * STG;
  static constexpr int LN_O = AB_O + R * 2 * AB_STG;
  static constexpr int BAR_O = (LN_O + 1536 + 63) & ~63;
  static constexpr int SMEM = BAR_O + (1 + R * NST) * 8;
};

template <int R = 3, int NST = 2>
__global__ void __launch_bounds__(R * 128, 1)
toutgTin64K8(const __grid_constant__ ToutgTin64_8Params p) {
#if LF_TMPL64_8B
  using L = ToutgTin64_8Lay<R, NST>;
  static_assert(L::SMEM <= 232448, "toutgTin64K8 smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, q = lane & 3;
  const bool issuer = (tid & 127) == 0;

  uint8_t* sWo = smem + L::W_O;
  uint8_t* sWg = sWo + 8192;
  uint8_t* sWin = sWg + 8192;
  float* sCG = reinterpret_cast<float*>(smem + L::LN_O);
  float* sCB = sCG + 64;
  float* sLG = sCB + 64;
  float* sLB = sLG + 64;
  float* sNG = sLB + 64;
  float* sNB = sNG + 64;
  uint64_t* wBar = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* full = wBar + 1;

  if (tid < 64) {
    sCG[tid] = p.cG[tid]; sCB[tid] = p.cB[tid];
    sLG[tid] = p.lG[tid]; sLB[tid] = p.lB[tid];
    sNG[tid] = p.nG[tid]; sNB[tid] = p.nB[tid];
  }
  if (tid == 0) {
    barInit(wBar, 1);
    for (int i = 0; i < R * NST; ++i) barInit(full + i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, L::W_B);
    tma3(su(sWo), &p.mwo, wBar, 0, 0);
    tma3(su(sWg), &p.mwg, wBar, 0, 0);
    for (int b = 0; b < 4; ++b) tma3(su(sWin) + b * 8192u, &p.mwin, wBar, 0, b * 64);
  }
  __syncthreads();

  const int strideG = (int)gridDim.x * R;
  const int first = (int)blockIdx.x * R + wg;
  const int nIter = (first < p.tiles) ? ((p.tiles - 1 - first) / strideG + 1) : 0;

  auto issueTile = [&](int k) {
    const int t = first + k * strideG, s = wg * NST + (k % NST);
    const int j = t / p.tilesRow, i0 = (t % p.tilesRow) * 64;
    if (j >= p.n) {
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(su(full + s)) : "memory");
      return;
    }
    const uint32_t st = su(smem) + L::S_O + (uint32_t)s * L::STG;
    barExpect(full + s, L::STG);
    tma3(st,        &p.mprod, full + s, i0, j, 0);
    tma3(st + 8192, &p.mp,    full + s, 0,  j, i0);
  };
  barWait(wBar, 0);
  TMPL64_8B_PDL_WAIT();
  TMPL64_8B_PDL_TRIGGER();
  if (issuer) for (int k = 0; k < NST && k < nIter; ++k) issueTile(k);

  const uint64_t dwo = desc128(su(sWo)), dwg = desc128(su(sWg)), dwi = desc128(su(sWin));
  const uint32_t olo = (uint32_t)dwo, ohi = (uint32_t)(dwo >> 32);
  const uint32_t glo = (uint32_t)dwg, ghi = (uint32_t)(dwg >> 32);
  const uint32_t wlo = (uint32_t)dwi, whi = (uint32_t)(dwi >> 32);
  uint8_t* sA = smem + L::AB_O + (wg * 2) * L::AB_STG;
  uint8_t* sB_ab = sA + L::AB_STG;
  const uint32_t sAu = su(sA), sBu = su(sB_ab);
  const uint32_t rl = (uint32_t)(16 * wiw + g);

  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * strideG, s = wg * NST + (k % NST);
    const int j = t / p.tilesRow, i0 = (t % p.tilesRow) * 64;
    barWait(full + s, (uint32_t)((k / NST) & 1));

    if (j >= p.n) {
      if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      barSync(1 + wg);
      // (#757, CZ's review: only once all four warps are past barWait. A padded row's slot is refilled by an arrival alone, so the
      //  barrier could run a full phase ahead of a late warp, whose parity test then waits forever)
      if (issuer && k + NST < nIter) issueTile(k + NST);
      uint4* zA = reinterpret_cast<uint4*>(sA);
      for (int idx = (tid & 127); idx < 256; idx += 128) zA[idx] = make_uint4(0u, 0u, 0u, 0u);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
        tma3Store(&p.ma, sAu, i0, j, 0);
        tma3Store(&p.mb, sAu, i0, j, 0);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      continue;
    }

    const uint32_t st = su(smem) + L::S_O + (uint32_t)s * L::STG;
    uint8_t* sP = smem + L::S_O + s * L::STG + 8192;

    uint32_t fp[KS][4], fl[KS][4];
    loadProdLn64(fp, st, sCG, sCB, wiw, lane, q);
    loadLn64(fl, st + 8192, sLG, sLB, wiw, lane, q);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) { fenceR4(fp[ks]); fenceR4(fl[ks]); }

    float outA[32], gateA[32];
    wgFence();
    chain64F<0>(outA, fp, olo, ohi);
    chain64F<0>(gateA, fl, glo, ghi);
    wgCommit();
    wgWait0();
    fenceF32(outA); fenceF32(gateA);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) { fenceR4(fp[ks]); fenceR4(fl[ks]); }

#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const uint32_t off = swz128(rl, (uint32_t)(nb * 16)) + 4u * q;
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + off);
      uint32_t* r1 = reinterpret_cast<uint32_t*>(sP + off + 1024);
      const uint32_t x0 = *r0, x1 = *r1;
      const uint32_t y0 = packB2(bflo(x0) + outA[4 * nb + 0] * sigmF(gateA[4 * nb + 0]),
                                 bfhi(x0) + outA[4 * nb + 1] * sigmF(gateA[4 * nb + 1]));
      const uint32_t y1 = packB2(bflo(x1) + outA[4 * nb + 2] * sigmF(gateA[4 * nb + 2]),
                                 bfhi(x1) + outA[4 * nb + 3] * sigmF(gateA[4 * nb + 3]));
      *r0 = y0; *r1 = y1;
      const int ks = nb >> 1, hi2 = (nb & 1) << 1;
      fp[ks][hi2 + 0] = y0;
      fp[ks][hi2 + 1] = y1;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      tma3Store(&p.mp, st + 8192, 0, j, i0);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }

    lnFragsInPlace(fp, sNG, sNB, q);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fp[ks]);

    float pA[32], gA[32];
    wgFence();
    chain64F<0>(pA, fp, wlo, whi); chain64F<1>(gA, fp, wlo, whi); wgCommit();
    wgWait0();
    fenceF32(pA); fenceF32(gA);
    if (issuer) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
    barSync(1 + wg);
    storeTransPlaneE8(sA, pA, gA, i0, p.n, wiw, g, q);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      tma3Store(&p.ma, sAu, i0, j, 0);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }

    wgFence();
    chain64F<2>(pA, fp, wlo, whi); chain64F<3>(gA, fp, wlo, whi); wgCommit();
    wgWait0();
    fenceF32(pA); fenceF32(gA);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fp[ks]);
    if (issuer) {
      asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
      if (k + NST < nIter) issueTile(k + NST);
    }
    barSync(1 + wg);
    storeTransPlaneE8(sB_ab, pA, gA, i0, p.n, wiw, g, q);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      tma3Store(&p.mb, sBu, i0, j, 0);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

// ============================================================================
// Kernel #3: toutGin64K8 — TriOut + residual + Row Q8(D32-pad) + KV8P + bias
// ============================================================================
struct ToutGin64_8Params {
  CUtensorMap mprod, mp, mwo, mwg, mwqkv, mwb, mq8, mk8t, mv8t;
  const float *cG, *cB, *lG, *lB, *aG, *aB;
  half* bias;
  float q8s;
  int n, stride, tilesRow, tiles, k8tT;
};

template <int R = 3, int NST = 2>
struct ToutGin64_8Lay {
  static constexpr int NTHR = R * 128;
  static constexpr int W_B = 5 * 8192 + 1024;   // 41984 (Wo, Wg, Wq, Wk, Wv, Wb — NO Wg_attn!)
  static constexpr int STG = 16384;             // 8192 prod + 8192 pair
  static constexpr int Y_STG = 8192;            // 8192 B (Q8, K8T, or V8T)
  static constexpr int S_O = 0;
  static constexpr int Y_O = S_O + R * NST * STG;
  static constexpr int W_O = Y_O + R * 2 * Y_STG;
  static constexpr int LN_O = W_O + W_B;
  static constexpr int BAR_O = (LN_O + 1536 + 63) & ~63;
  static constexpr int SMEM = BAR_O + (1 + R * NST) * 8;
};

template <int R = 3, int NST = 2>
__global__ void __launch_bounds__(R * 128, 1)
toutGin64K8(const __grid_constant__ ToutGin64_8Params p) {
#if LF_TMPL64_8B
  using L = ToutGin64_8Lay<R, NST>;
  static_assert(L::SMEM <= 232448, "toutGin64K8 smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, q = lane & 3;
  const bool issuer = (tid & 127) == 0;

  uint8_t* sWo = smem + L::W_O;
  uint8_t* sWg = sWo + 8192;
  uint8_t* sWq = sWg + 8192;
  uint8_t* sWb = sWq + 3 * 8192;
  float* sCG = reinterpret_cast<float*>(smem + L::LN_O);
  float* sCB = sCG + 64;
  float* sLG = sCB + 64;
  float* sLB = sLG + 64;
  float* sAG = sLB + 64;
  float* sAB = sAG + 64;
  uint64_t* wBar = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* full = wBar + 1;

  if (tid < 64) {
    sCG[tid] = p.cG[tid]; sCB[tid] = p.cB[tid];
    sLG[tid] = p.lG[tid]; sLB[tid] = p.lB[tid];
    sAG[tid] = p.aG[tid]; sAB[tid] = p.aB[tid];
  }
  if (tid == 0) {
    barInit(wBar, 1);
    for (int i = 0; i < R * NST; ++i) barInit(full + i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, L::W_B);
    tma3(su(sWo), &p.mwo, wBar, 0, 0);
    tma3(su(sWg), &p.mwg, wBar, 0, 0);
    for (int b = 0; b < 3; ++b) tma3(su(sWq) + b * 8192u, &p.mwqkv, wBar, 0, b * 64);
    tma3(su(sWb), &p.mwb, wBar, 0, 0);
  }
  __syncthreads();

  const int strideG = (int)gridDim.x * R;
  const int first = (int)blockIdx.x * R + wg;
  const int nIter = (first < p.tiles) ? ((p.tiles - 1 - first) / strideG + 1) : 0;

  auto issueTile = [&](int k) {
    const int t = first + k * strideG, s = wg * NST + (k % NST);
    const int row = t / p.tilesRow, pos0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + L::S_O + (uint32_t)s * L::STG;
    barExpect(full + s, L::STG);
    tma3(st,        &p.mprod, full + s, pos0, row, 0);
    tma3(st + 8192, &p.mp,    full + s, 0,    pos0, row);
  };
  barWait(wBar, 0);
  TMPL64_8B_PDL_WAIT();
  TMPL64_8B_PDL_TRIGGER();
  if (issuer) for (int k = 0; k < NST && k < nIter; ++k) issueTile(k);

  const uint64_t dwo = desc128(su(sWo)), dwg = desc128(su(sWg));
  const uint64_t dwq = desc128(su(sWq)), dwb = desc128(su(sWb));
  const uint32_t olo = (uint32_t)dwo, ohi = (uint32_t)(dwo >> 32);
  const uint32_t glo = (uint32_t)dwg, ghi = (uint32_t)(dwg >> 32);
  const uint32_t wlo = (uint32_t)dwq, whi = (uint32_t)(dwq >> 32);
  const uint32_t blo = (uint32_t)dwb, bhi = (uint32_t)(dwb >> 32);
  uint8_t* sY0 = smem + L::Y_O + (wg * 2) * L::Y_STG;
  uint8_t* sY1 = sY0 + L::Y_STG;
  const uint32_t sY0u = su(sY0), sY1u = su(sY1), rl = (uint32_t)(16 * wiw + g);

  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * strideG, s = wg * NST + (k % NST);
    const int row = t / p.tilesRow, pos0 = (t % p.tilesRow) * 64;
    barWait(full + s, (uint32_t)((k / NST) & 1));

    const uint32_t st = su(smem) + L::S_O + (uint32_t)s * L::STG;
    uint8_t* sP = smem + L::S_O + s * L::STG + 8192;

    uint32_t fp[KS][4], fl[KS][4];
    loadProdLn64(fp, st, sCG, sCB, wiw, lane, q);
    loadLn64(fl, st + 8192, sLG, sLB, wiw, lane, q);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) { fenceR4(fp[ks]); fenceR4(fl[ks]); }

    float outA[32], gateA[32];
    wgFence();
    chain64F<0>(outA, fp, olo, ohi);
    chain64F<0>(gateA, fl, glo, ghi);
    wgCommit();
    wgWait0();
    fenceF32(outA); fenceF32(gateA);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) { fenceR4(fp[ks]); fenceR4(fl[ks]); }

#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const uint32_t off = swz128(rl, (uint32_t)(nb * 16)) + 4u * q;
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + off);
      uint32_t* r1 = reinterpret_cast<uint32_t*>(sP + off + 1024);
      const uint32_t x0 = *r0, x1 = *r1;
      const uint32_t y0 = packB2(bflo(x0) + outA[4 * nb + 0] * sigmF(gateA[4 * nb + 0]),
                                 bfhi(x0) + outA[4 * nb + 1] * sigmF(gateA[4 * nb + 1]));
      const uint32_t y1 = packB2(bflo(x1) + outA[4 * nb + 2] * sigmF(gateA[4 * nb + 2]),
                                 bfhi(x1) + outA[4 * nb + 3] * sigmF(gateA[4 * nb + 3]));
      *r0 = y0; *r1 = y1;
      const int ks = nb >> 1, hi2 = (nb & 1) << 1;
      fp[ks][hi2 + 0] = y0;
      fp[ks][hi2 + 1] = y1;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      tma3Store(&p.mp, st + 8192, 0, pos0, row);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }

    lnFragsInPlace(fp, sAG, sAB, q);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fp[ks]);

    runQkv8Bias<false, false>(fp, sY0, sY1, sY0u, sY1u, &p.mq8, &p.mk8t, &p.mv8t, p.bias, p.q8s,
                              row, pos0, p.n, p.stride, p.k8tT, wlo, whi, blo, bhi, rl, wiw, lane, g, q, wg, issuer,
                              [&] { if (k + NST < nIter) issueTile(k + NST); });
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fp[ks]);
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

// ============================================================================
// Kernel #4: goutgGin64K8<OUT8, SWAP> — Row attn1 gate+Wout + residual + Col Q8/KV8P/bias
//   Reads ungated gathered1 [r0..r0+63, c, 128] (E4M3 out8 or half) + pair [r0..r0+63, c, 64]
//   Computes gate1 = sigmoid(LN1(pair) @ Wg1) in regs, gates gathered1, projects Wout1 -> updates pair,
//   then projects Col Q8(D32-pad), KV8P(K8T+V8T), bias!
//   Note: Wg1 (8 KiB) takes the slot freed by dropping G2 from Wqkv (3*8 KiB) -> EXACT SAME SMEM!
// ============================================================================
struct GoutgGin64_8Params {
  CUtensorMap mgath, mp, mwg1, mwo1, mwqkv2, mwb2, mq8, mk8t, mv8t;
  const float *a1G, *a1B, *a2G, *a2B;
  half* bias;
  float q8s;
  int n, stride, tilesRow, tiles, k8tT;
};

template <bool OUT8, int R = (OUT8 ? 3 : 2), int NST = 2>
struct GoutgGin64_8Lay {
  static constexpr int NTHR = R * 128;
  static constexpr int W_B = 5 * 8192 + 1024;   // 41984 (Wg1, Wo1, Wq2, Wk2, Wv2, Wb2)
  static constexpr int G_B = OUT8 ? 8192 : 16384;
  static constexpr int STG = G_B + 8192;        // 16384 (OUT8) or 24576 (half)
  static constexpr int Y_STG = 8192;
  static constexpr int S_O = 0;
  static constexpr int Y_O = S_O + R * NST * STG;
  static constexpr int W_O = Y_O + R * 2 * Y_STG;
  static constexpr int LN_O = W_O + W_B;
  static constexpr int BAR_O = (LN_O + 1024 + 63) & ~63;
  static constexpr int SMEM = BAR_O + (1 + R * NST) * 8;
};

template <bool OUT8, bool SWAP = false, int R = (OUT8 ? 3 : 2), int NST = 2>
__global__ void __launch_bounds__(R * 128, 1)
goutgGin64K8(const __grid_constant__ GoutgGin64_8Params p) {
#if LF_TMPL64_8B
  using L = GoutgGin64_8Lay<OUT8, R, NST>;
  static_assert(L::SMEM <= 232448, "goutgGin64K8 smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, q = lane & 3;
  const bool issuer = (tid & 127) == 0;

  uint8_t* sWg1 = smem + L::W_O;
  uint8_t* sWo1 = sWg1 + 8192;
  uint8_t* sWq2 = sWo1 + 8192;
  uint8_t* sWb2 = sWq2 + 3 * 8192;
  float* sA1G = reinterpret_cast<float*>(smem + L::LN_O);
  float* sA1B = sA1G + 64;
  float* sA2G = sA1B + 64;
  float* sA2B = sA2G + 64;
  uint64_t* wBar = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* full = wBar + 1;

  if (tid < 64) {
    sA1G[tid] = p.a1G[tid]; sA1B[tid] = p.a1B[tid];
    sA2G[tid] = p.a2G[tid]; sA2B[tid] = p.a2B[tid];
  }
  if (tid == 0) {
    barInit(wBar, 1);
    for (int i = 0; i < R * NST; ++i) barInit(full + i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, L::W_B);
    tma3(su(sWg1), &p.mwg1, wBar, 0, 0);
    tma3(su(sWo1), &p.mwo1, wBar, 0, 0);
    for (int b = 0; b < 3; ++b) tma3(su(sWq2) + b * 8192u, &p.mwqkv2, wBar, 0, b * 64);
    tma3(su(sWb2), &p.mwb2, wBar, 0, 0);
  }
  __syncthreads();

  const int strideG = (int)gridDim.x * R;
  const int first = (int)blockIdx.x * R + wg;
  const int nIter = (first < p.tiles) ? ((p.tiles - 1 - first) / strideG + 1) : 0;

  auto issueTile = [&](int k) {
    const int t = first + k * strideG, s = wg * NST + (k % NST);
    const int col = t / p.tilesRow, r0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + L::S_O + (uint32_t)s * L::STG;
    barExpect(full + s, L::STG);
    if constexpr (OUT8) {
      tma3(st, &p.mgath, full + s, 0, col, r0);
    } else {
      tma3(st,        &p.mgath, full + s, 0,  col, r0);
      tma3(st + 8192, &p.mgath, full + s, 64, col, r0);
    }
    tma3(st + L::G_B, &p.mp, full + s, 0, col, r0);
  };
  barWait(wBar, 0);
  TMPL64_8B_PDL_WAIT();
  TMPL64_8B_PDL_TRIGGER();
  if (issuer) for (int k = 0; k < NST && k < nIter; ++k) issueTile(k);

  const uint64_t dwg1 = desc128(su(sWg1)), dwo1 = desc128(su(sWo1));
  const uint64_t dwq2 = desc128(su(sWq2)), dwb2 = desc128(su(sWb2));
  const uint32_t glo = (uint32_t)dwg1, ghi = (uint32_t)(dwg1 >> 32);
  const uint32_t olo = (uint32_t)dwo1, ohi = (uint32_t)(dwo1 >> 32);
  const uint32_t wlo = (uint32_t)dwq2, whi = (uint32_t)(dwq2 >> 32);
  const uint32_t blo = (uint32_t)dwb2, bhi = (uint32_t)(dwb2 >> 32);
  uint8_t* sY0 = smem + L::Y_O + (wg * 2) * L::Y_STG;
  uint8_t* sY1 = sY0 + L::Y_STG;
  const uint32_t sY0u = su(sY0), sY1u = su(sY1), rl = (uint32_t)(16 * wiw + g);

  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * strideG, s = wg * NST + (k % NST);
    const int col = t / p.tilesRow, r0 = (t % p.tilesRow) * 64;
    barWait(full + s, (uint32_t)((k / NST) & 1));

    const uint32_t st = su(smem) + L::S_O + (uint32_t)s * L::STG;
    uint8_t* sP = smem + L::S_O + s * L::STG + L::G_B;

    // 1) LN1(pair) -> gate1 = LN1(pair) @ Wg1
    uint32_t fl[KS][4];
    loadLn64(fl, st + L::G_B, sA1G, sA1B, wiw, lane, q);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fl[ks]);
    float gateA[32];
    wgFence();
    chain64F<0>(gateA, fl, glo, ghi); wgCommit();
    wgWait0();
    fenceF32(gateA);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fl[ks]);

    // 2) Load gathered1 (4 heads x 16 live lanes), gate in regs -> Wout1
    uint32_t fg[KS][4];
    loadGateGathered64<OUT8>(fg, st, gateA, wiw, lane);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fg[ks]);
    float outA[32];
    wgFence();
    chain64F<0>(outA, fg, olo, ohi); wgCommit();
    wgWait0();
    fenceF32(outA);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fg[ks]);

    // 3) Residual into sP + TMA store pair
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const uint32_t off = swz128(rl, (uint32_t)(nb * 16)) + 4u * q;
      uint32_t* p0 = reinterpret_cast<uint32_t*>(sP + off);
      uint32_t* p1 = reinterpret_cast<uint32_t*>(sP + off + 1024);
      const uint32_t x0 = *p0, x1 = *p1;
      const uint32_t y0 = packB2(bflo(x0) + outA[4 * nb + 0], bfhi(x0) + outA[4 * nb + 1]);
      const uint32_t y1 = packB2(bflo(x1) + outA[4 * nb + 2], bfhi(x1) + outA[4 * nb + 3]);
      *p0 = y0; *p1 = y1;
      const int ks = nb >> 1, hi2 = (nb & 1) << 1;
      fg[ks][hi2 + 0] = y0;
      fg[ks][hi2 + 1] = y1;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      tma3Store(&p.mp, st + L::G_B, 0, col, r0);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }

    // 4) LN2(pair_new) -> Col Q8(D32-pad) + KV8P + bias!
    lnFragsInPlace(fg, sA2G, sA2B, q);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fg[ks]);

    runQkv8Bias<true, SWAP>(fg, sY0, sY1, sY0u, sY1u, &p.mq8, &p.mk8t, &p.mv8t, p.bias, p.q8s,
                            col, r0, p.n, p.stride, p.k8tT, wlo, whi, blo, bhi, rl, wiw, lane, g, q, wg, issuer,
                            [&] { if (k + NST < nIter) issueTile(k + NST); });
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fg[ks]);
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

// ============================================================================
// Kernel #5: goutTrans64K8<OUT8> — Col attn2 gate+Wout + residual + BF16 Transition
//   Contiguous pair[row, c0..c0+63] ({64, 64, 1} at (0, c0, row)), strided gathered2[c0..c0+63, row]
//   ({128, 1, 64} out8 or {64, 1, 64} half at (0, row, c0))!
//   W1 uses tmpl64::packTransW1_64K order: [0]=a[0..63], [1]=b[0..63], [2]=a[64..127], [3]=b[64..127].
//   W2 uses tmpl64::packTransW2_64K order: two BF16 [64 out, 64 k] slabs -> FP32 accum (real-template safe!).
// ============================================================================
struct GoutTrans64_8Params {
  CUtensorMap mgath, mp, mwg2, mwo2, mw1, mw2;
  const float *a2G, *a2B, *tG, *tB;
  int n, tilesRow, tiles;
};

template <bool OUT8, int R = (OUT8 ? 3 : 2), int NST = 2>
struct GoutTrans64_8Lay {
  static constexpr int NTHR = R * 128;
  static constexpr int W_B = 8 * 8192;          // 65536 (Wg2 8K + Wo2 8K + W1 32K + W2 16K)
  static constexpr int G_B = OUT8 ? 8192 : 16384;
  static constexpr int STG = G_B + 8192;        // 16384 (OUT8) or 24576 (half)
  static constexpr int OUT_STG = 8192;          // Dedicated output staging buffer per WG -> 100% race-free overlap!
  static constexpr int W_O = 0;
  static constexpr int S_O = W_O + W_B;
  static constexpr int OUT_O = S_O + R * NST * STG;
  static constexpr int LN_O = OUT_O + R * OUT_STG;
  static constexpr int BAR_O = (LN_O + 1024 + 63) & ~63;
  static constexpr int SMEM = BAR_O + (1 + R * NST) * 8;
};

template <bool OUT8, int R = (OUT8 ? 3 : 2), int NST = 2>
__global__ void __launch_bounds__(R * 128, 1)
goutTrans64K8(const __grid_constant__ GoutTrans64_8Params p) {
#if LF_TMPL64_8B
  using L = GoutTrans64_8Lay<OUT8, R, NST>;
  static_assert(L::SMEM <= 232448, "goutTrans64K8 smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, q = lane & 3;
  const bool issuer = (tid & 127) == 0;

  uint8_t* sWg2 = smem + L::W_O;
  uint8_t* sWo2 = sWg2 + 8192;
  uint8_t* sW1  = sWo2 + 8192;
  uint8_t* sW2  = sW1 + 4 * 8192;
  float* sA2G = reinterpret_cast<float*>(smem + L::LN_O);
  float* sA2B = sA2G + 64;
  float* sTG  = sA2B + 64;
  float* sTB  = sTG + 64;
  uint64_t* wBar = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* full = wBar + 1;

  if (tid < 64) {
    sA2G[tid] = p.a2G[tid]; sA2B[tid] = p.a2B[tid];
    sTG[tid]  = p.tG[tid];  sTB[tid]  = p.tB[tid];
  }
  if (tid == 0) {
    barInit(wBar, 1);
    for (int i = 0; i < R * NST; ++i) barInit(full + i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, L::W_B);
    tma3(su(sWg2), &p.mwg2, wBar, 0, 0);
    tma3(su(sWo2), &p.mwo2, wBar, 0, 0);
    for (int b = 0; b < 4; ++b) tma3(su(sW1) + b * 8192u, &p.mw1, wBar, 0, b * 64);
    for (int b = 0; b < 2; ++b) tma3(su(sW2) + b * 8192u, &p.mw2, wBar, 0, b * 64);
  }
  __syncthreads();

  const int strideG = (int)gridDim.x * R;
  const int first = (int)blockIdx.x * R + wg;
  const int nIter = (first < p.tiles) ? ((p.tiles - 1 - first) / strideG + 1) : 0;

  auto issueTile = [&](int k) {
    const int t = first + k * strideG, s = wg * NST + (k % NST);
    const int row = t / p.tilesRow, c0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + L::S_O + (uint32_t)s * L::STG;
    barExpect(full + s, L::STG);
    if constexpr (OUT8) {
      tma3(st, &p.mgath, full + s, 0, row, c0);
    } else {
      tma3(st,        &p.mgath, full + s, 0,  row, c0);
      tma3(st + 8192, &p.mgath, full + s, 64, row, c0);
    }
    tma3(st + L::G_B, &p.mp, full + s, 0, c0, row);
  };
  barWait(wBar, 0);
  TMPL64_8B_PDL_WAIT();
  TMPL64_8B_PDL_TRIGGER();
  if (issuer) for (int k = 0; k < NST && k < nIter; ++k) issueTile(k);

  const uint64_t dwg2 = desc128(su(sWg2)), dwo2 = desc128(su(sWo2));
  const uint64_t dw1 = desc128(su(sW1)), dw2 = desc128(su(sW2));
  const uint32_t glo = (uint32_t)dwg2, ghi = (uint32_t)(dwg2 >> 32);
  const uint32_t olo = (uint32_t)dwo2, ohi = (uint32_t)(dwo2 >> 32);
  const uint32_t w1lo = (uint32_t)dw1, w1hi = (uint32_t)(dw1 >> 32);
  const uint32_t w2lo = (uint32_t)dw2, w2hi = (uint32_t)(dw2 >> 32);
  const uint32_t rl = (uint32_t)(16 * wiw + g);
  uint8_t* sOutP = smem + L::OUT_O + wg * L::OUT_STG;
  const uint32_t sOutPu = su(sOutP);

  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * strideG, s = wg * NST + (k % NST);
    const int row = t / p.tilesRow, c0 = (t % p.tilesRow) * 64;
    barWait(full + s, (uint32_t)((k / NST) & 1));

    const uint32_t st = su(smem) + L::S_O + (uint32_t)s * L::STG;
    uint8_t* sP = smem + L::S_O + s * L::STG + L::G_B;

    // 1) LN2(pair) -> gate2 = LN2(pair) @ Wg2
    uint32_t fl[KS][4];
    loadLn64(fl, st + L::G_B, sA2G, sA2B, wiw, lane, q);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fl[ks]);
    float gateA[32];
    wgFence();
    chain64F<0>(gateA, fl, glo, ghi); wgCommit();
    wgWait0();
    fenceF32(gateA);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fl[ks]);

    // 2) Load gathered2 (4 heads x 16 live lanes), gate in regs -> Wout2
    uint32_t fg[KS][4];
    loadGateGathered64<OUT8>(fg, st, gateA, wiw, lane);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fg[ks]);
    float outA[32];
    wgFence();
    chain64F<0>(outA, fg, olo, ohi); wgCommit();
    wgWait0();
    fenceF32(outA);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fg[ks]);

    // 3) Residual1 -> write pair_mid into sOutP (wait prior TMA store first), keep in fg[KS][4] for LN;
    //    frees xMid[16] registers (0 spills!) while freeing input slot `s` for overlapped next-tile TMA!
    if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    barSync(1 + wg);
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const uint32_t off = swz128(rl, (uint32_t)(nb * 16)) + 4u * q;
      const uint32_t* p0 = reinterpret_cast<const uint32_t*>(sP + off);
      const uint32_t* p1 = reinterpret_cast<const uint32_t*>(sP + off + 1024);
      const uint32_t y0 = packB2(bflo(*p0) + outA[4 * nb + 0], bfhi(*p0) + outA[4 * nb + 1]);
      const uint32_t y1 = packB2(bflo(*p1) + outA[4 * nb + 2], bfhi(*p1) + outA[4 * nb + 3]);
      *reinterpret_cast<uint32_t*>(sOutP + off)        = y0;
      *reinterpret_cast<uint32_t*>(sOutP + off + 1024) = y1;
      const int ks = nb >> 1, hi2 = (nb & 1) << 1;
      fg[ks][hi2 + 0] = y0;
      fg[ks][hi2 + 1] = y1;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // (#757b: the slot's reads before its TMA refill)
    barSync(1 + wg);
    if (issuer && k + NST < nIter) issueTile(k + NST);

    // 4) LN_trans(pair_mid) -> W1 ([0]=a0..63, [1]=b0..63, [2]=a64..127, [3]=b64..127) -> SwiGLU -> BF16 W2
    lnFragsInPlace(fg, sTG, sTB, q);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fg[ks]);

    float g0[32], u0[32];
    wgFence();
    chain64F<0>(g0, fg, w1lo, w1hi);
    chain64F<1>(u0, fg, w1lo, w1hi);
    wgCommit();
    wgWait0();
    fenceF32(g0); fenceF32(u0);

    uint32_t fh[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int nb0 = 2 * ks, nb1 = 2 * ks + 1;
      fh[ks][0] = packB2(siluF(g0[4 * nb0 + 0]) * u0[4 * nb0 + 0], siluF(g0[4 * nb0 + 1]) * u0[4 * nb0 + 1]);
      fh[ks][1] = packB2(siluF(g0[4 * nb0 + 2]) * u0[4 * nb0 + 2], siluF(g0[4 * nb0 + 3]) * u0[4 * nb0 + 3]);
      fh[ks][2] = packB2(siluF(g0[4 * nb1 + 0]) * u0[4 * nb1 + 0], siluF(g0[4 * nb1 + 1]) * u0[4 * nb1 + 1]);
      fh[ks][3] = packB2(siluF(g0[4 * nb1 + 2]) * u0[4 * nb1 + 2], siluF(g0[4 * nb1 + 3]) * u0[4 * nb1 + 3]);
      fenceR4(fh[ks]);
    }

    float d2[32];
    wgFence();
    // Overlap W2 slab 0 with W1 second half!
    mma64BF<0,  0>(d2, fh[0], w2lo, w2hi);
    mma64BF<32, 1>(d2, fh[1], w2lo, w2hi);
    mma64BF<64, 1>(d2, fh[2], w2lo, w2hi);
    mma64BF<96, 1>(d2, fh[3], w2lo, w2hi);
    chain64F<2>(g0, fg, w1lo, w1hi);
    chain64F<3>(u0, fg, w1lo, w1hi);
    wgCommit();
    wgWait0();
    fenceF32(d2); fenceF32(g0); fenceF32(u0);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) { fenceR4(fg[ks]); fenceR4(fh[ks]); }

#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int nb0 = 2 * ks, nb1 = 2 * ks + 1;
      fh[ks][0] = packB2(siluF(g0[4 * nb0 + 0]) * u0[4 * nb0 + 0], siluF(g0[4 * nb0 + 1]) * u0[4 * nb0 + 1]);
      fh[ks][1] = packB2(siluF(g0[4 * nb0 + 2]) * u0[4 * nb0 + 2], siluF(g0[4 * nb0 + 3]) * u0[4 * nb0 + 3]);
      fh[ks][2] = packB2(siluF(g0[4 * nb1 + 0]) * u0[4 * nb1 + 0], siluF(g0[4 * nb1 + 1]) * u0[4 * nb1 + 1]);
      fh[ks][3] = packB2(siluF(g0[4 * nb1 + 2]) * u0[4 * nb1 + 2], siluF(g0[4 * nb1 + 3]) * u0[4 * nb1 + 3]);
      fenceR4(fh[ks]);
    }

    wgFence();
    mma64BF<8192 + 0,  1>(d2, fh[0], w2lo, w2hi);
    mma64BF<8192 + 32, 1>(d2, fh[1], w2lo, w2hi);
    mma64BF<8192 + 64, 1>(d2, fh[2], w2lo, w2hi);
    mma64BF<8192 + 96, 1>(d2, fh[3], w2lo, w2hi);
    wgCommit();
    wgWait0();
    fenceF32(d2);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fh[ks]);

#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const uint32_t off = swz128(rl, (uint32_t)(nb * 16)) + 4u * q;
      uint32_t* o0 = reinterpret_cast<uint32_t*>(sOutP + off);
      uint32_t* o1 = reinterpret_cast<uint32_t*>(sOutP + off + 1024);
      const uint32_t m0 = *o0, m1 = *o1;
      *o0 = packB2(bflo(m0) + d2[4 * nb + 0], bfhi(m0) + d2[4 * nb + 1]);
      *o1 = packB2(bflo(m1) + d2[4 * nb + 2], bfhi(m1) + d2[4 * nb + 3]);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      tma3Store(&p.mp, sOutPu, 0, c0, row);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

#ifdef TMPL64_8B_AF3_HOST
// ============================================================================
// Host launchers (included inside af3/src after tmpl64.cuh; reuses tmpl64 capture-safe weight caches!
// Note: tmpl64::cachedQkvg64(Wq, Wk, Wv, Wgq)'s first 192 rows are byte-identical [Wq; Wk; Wv^T]!)
// ============================================================================

inline void launchTin64_8(const __nv_bfloat16* pair, const half* Wp, const half* Wgate,
                          const float* lG, const float* lB, uint8_t* a, uint8_t* b,
                          int n, int Lp, size_t planeStride, bool transpose = false) {
  constexpr int R = 3, NST = 2;
  Tin64_8Params p{};
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { 64, (uint64_t)n, (uint64_t)n },
                    { 128, (uint64_t)n * 128 },
                    transpose ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 },
                    CU_TENSOR_MAP_SWIZZLE_128B);
  p.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, a, { (uint64_t)Lp, (uint64_t)Lp, 64 },
                    { (uint64_t)Lp, (uint64_t)planeStride }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
  p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, b, { (uint64_t)Lp, (uint64_t)Lp, 64 },
                    { (uint64_t)Lp, (uint64_t)planeStride }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tmpl64::cachedTriPg64(Wp, Wgate), { 64, 256, 1 },
                    { 128, 32768 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.lnG = lG; p.lnB = lB;
  p.n = n; p.np = Lp; p.tilesRow = (Lp + 63) / 64; p.tiles = Lp * p.tilesRow;
  constexpr size_t SM = Tin64_8Lay<R, NST>::SMEM;
  const dim3 gr((unsigned)std::min((p.tiles + R - 1) / R, tmpl64::smCount64()));
  if (!transpose) {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed(tin64K8<false, R, NST>, SM, "tmpl64_8b::tin64K8<false>"); attr = true; }
    trunkPdlLaunch<1>(tin64K8<false, R, NST>, gr, dim3(R * 128), SM, p);
  } else {
    static LF_TLS bool attrT = false;
    if (!attrT) { smemAttrNamed(tin64K8<true, R, NST>, SM, "tmpl64_8b::tin64K8<true>"); attrT = true; }
    trunkPdlLaunch<1>(tin64K8<true, R, NST>, gr, dim3(R * 128), SM, p);
  }
}

inline void launchToutgTin64_8(const __nv_bfloat16* prodT, __nv_bfloat16* pair,
                               const float* cG, const float* cB, const half* Wout,
                               const float* lG, const float* lB, const half* Wg,
                               const half* inWp, const half* inWgate, const float* inG, const float* inB,
                               uint8_t* aNext, uint8_t* bNext, int n, int Lp, size_t planeStride) {
  constexpr int R = 3, NST = 2;
  ToutgTin64_8Params p{};
  p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prodT, { (uint64_t)n, (uint64_t)n, 64 },
                       { (uint64_t)Lp * 2, (uint64_t)planeStride * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { 64, (uint64_t)n, (uint64_t)n },
                       { 128, (uint64_t)n * 128 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ma    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, aNext, { (uint64_t)Lp, (uint64_t)Lp, 64 },
                       { (uint64_t)Lp, (uint64_t)planeStride }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
  p.mb    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, bNext, { (uint64_t)Lp, (uint64_t)Lp, 64 },
                       { (uint64_t)Lp, (uint64_t)planeStride }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
  p.mwo   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tmpl64::cachedKMajor64(Wout), { 64, 64, 1 },
                       { 128, 8192 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tmpl64::cachedKMajor64(Wg), { 64, 64, 1 },
                       { 128, 8192 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwin  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tmpl64::cachedTriPg64(inWp, inWgate), { 64, 256, 1 },
                       { 128, 32768 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.cG = cG; p.cB = cB; p.lG = lG; p.lB = lB; p.nG = inG; p.nB = inB;
  p.n = n; p.np = Lp; p.tilesRow = (Lp + 63) / 64; p.tiles = Lp * p.tilesRow;
  constexpr size_t SM = ToutgTin64_8Lay<R, NST>::SMEM;
  const dim3 gr((unsigned)std::min((p.tiles + R - 1) / R, tmpl64::smCount64()));
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(toutgTin64K8<R, NST>, SM, "tmpl64_8b::toutgTin64K8"); attr = true; }
  trunkPdlLaunch<1>(toutgTin64K8<R, NST>, gr, dim3(R * 128), SM, p);
}

// Requires (n % 4 == 0) for KV8P! Writes compact Q8 [n, n, 128], KV8P [4h][RT][16384], bias [4, n, stride].
// Pass raw Wgq1 (gatingQuery1) to reuse tmpl64::cachedQkvg64's capture-safe 192-row prefix (Wgq1 is NOT loaded by TMA here).
inline void launchToutGin64_8(const __nv_bfloat16* prod, __nv_bfloat16* pair,
                              const float* cG, const float* cB, const half* Wout,
                              const float* lG, const float* lB, const half* Wg,
                              const float* aG, const float* aB,
                              const half* Wq, const half* Wk, const half* Wv, const half* Wgq, const half* Wb,
                              uint8_t* q8Out, uint8_t* kv8pOut, half* biasOut,
                              float q8s, int n, int Lp, size_t planeStride, int stride) {
  constexpr int R = 3, NST = 2;
  const int T = (n + 63) / 64;
  const uint64_t RT = (uint64_t)(fl90::kv8pRows(n) >> 2) * (uint64_t)T;   // (#722b: a partial last group has its box)
  fl90::kv8pPadFill(kv8pOut, n, T);
  ToutGin64_8Params p{};
  p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)n, (uint64_t)n, 64 },
                       { (uint64_t)Lp * 2, (uint64_t)planeStride * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { 64, (uint64_t)n, (uint64_t)n },
                       { 128, (uint64_t)n * 128 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwo   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tmpl64::cachedKMajor64(Wout), { 64, 64, 1 },
                       { 128, 8192 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tmpl64::cachedKMajor64(Wg), { 64, 64, 1 },
                       { 128, 8192 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tmpl64::cachedQkvg64(Wq, Wk, Wv, Wgq), { 64, 192, 1 },
                       { 128, 24576 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwb   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tmpl64::cachedBias64(Wb), { 64, 8, 1 },
                       { 128, 1024 }, { 64, 8, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mq8   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, q8Out, { 128, (uint64_t)n, (uint64_t)n },
                       { 128, (uint64_t)n * 128 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mk8t  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, kv8pOut, { 128, 32 * RT, 4 },
                       { 512, 16384 * RT }, { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mv8t  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, kv8pOut, { 512, 8 * RT, 4 },
                       { 2048, 16384 * RT }, { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.cG = cG; p.cB = cB; p.lG = lG; p.lB = lB; p.aG = aG; p.aB = aB;
  p.bias = biasOut; p.q8s = q8s; p.n = n; p.stride = stride; p.tilesRow = T; p.tiles = n * T; p.k8tT = T;
  constexpr size_t SM = ToutGin64_8Lay<R, NST>::SMEM;
  const dim3 gr((unsigned)std::min((p.tiles + R - 1) / R, tmpl64::smCount64()));
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(toutGin64K8<R, NST>, SM, "tmpl64_8b::toutGin64K8"); attr = true; }
  trunkPdlLaunch<1>(toutGin64K8<R, NST>, gr, dim3(R * 128), SM, p);
}

// Wg1 = raw gatingQuery1 [64 out, 64 in] (already K-major!); Wout1 = [64 in, 64 out] (transposed via cachedKMajor64).
// Pass raw Wgq2 (gatingQuery2) to reuse tmpl64::cachedQkvg64's capture-safe 192-row prefix (Wgq2 is NOT loaded by TMA here).
inline void launchGoutgGin64_8(const void* gathered, bool isOut8, __nv_bfloat16* pair,
                               const float* a1G, const float* a1B, const half* Wg1, const half* Wout1,
                               const float* a2G, const float* a2B,
                               const half* Wq2, const half* Wk2, const half* Wv2, const half* Wgq2, const half* Wb2,
                               uint8_t* q8Out2, uint8_t* kv8pOut2, half* biasOut2,
                               float q8s, int n, int stride, bool swapBias) {
  const int T = (n + 63) / 64;
  const uint64_t RT = (uint64_t)(fl90::kv8pRows(n) >> 2) * (uint64_t)T;   // (#722b)
  fl90::kv8pPadFill(kv8pOut2, n, T);
  GoutgGin64_8Params p{};
  if (isOut8) {
    p.mgath = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { 128, (uint64_t)n, (uint64_t)n },
                         { 128, (uint64_t)n * 128 }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  } else {
    p.mgath = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { 128, (uint64_t)n, (uint64_t)n },
                         { 256, (uint64_t)n * 256 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  p.mp     = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { 64, (uint64_t)n, (uint64_t)n },
                        { 128, (uint64_t)n * 128 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg1   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, Wg1, { 64, 64, 1 },
                        { 128, 8192 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwo1   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tmpl64::cachedKMajor64(Wout1), { 64, 64, 1 },
                        { 128, 8192 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwqkv2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tmpl64::cachedQkvg64(Wq2, Wk2, Wv2, Wgq2), { 64, 192, 1 },
                        { 128, 24576 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwb2   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tmpl64::cachedBias64(Wb2), { 64, 8, 1 },
                        { 128, 1024 }, { 64, 8, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mq8    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, q8Out2, { 128, (uint64_t)n, (uint64_t)n },
                        { 128, (uint64_t)n * 128 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mk8t   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, kv8pOut2, { 128, 32 * RT, 4 },
                        { 512, 16384 * RT }, { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mv8t   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, kv8pOut2, { 512, 8 * RT, 4 },
                        { 2048, 16384 * RT }, { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.a1G = a1G; p.a1B = a1B; p.a2G = a2G; p.a2B = a2B;
  p.bias = biasOut2; p.q8s = q8s; p.n = n; p.stride = stride; p.tilesRow = T; p.tiles = n * T; p.k8tT = T;
  auto go = [&](auto o8Tag, auto swTag) {
    constexpr bool O8 = decltype(o8Tag)::value, SW = decltype(swTag)::value;
    constexpr int R = O8 ? 3 : 2;
    constexpr size_t SM = GoutgGin64_8Lay<O8, R, 2>::SMEM;
    const dim3 gr((unsigned)std::min((p.tiles + R - 1) / R, tmpl64::smCount64()));
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed((goutgGin64K8<O8, SW, R, 2>), SM, "tmpl64_8b::goutgGin64K8"); attr = true; }
    trunkPdlLaunch<1>((goutgGin64K8<O8, SW, R, 2>), gr, dim3(R * 128), SM, p);
  };
  if (isOut8) {
    if (swapBias) go(std::true_type{}, std::true_type{});
    else          go(std::true_type{}, std::false_type{});
  } else {
    if (swapBias) go(std::false_type{}, std::true_type{});
    else          go(std::false_type{}, std::false_type{});
  }
}

// Wg2 = raw gatingQuery [64 out, 64 in] (already K-major!); Wout2 = [64 in, 64 out] (transposed via cachedKMajor64).
inline void launchGoutTrans64_8(const void* gathered, bool isOut8, __nv_bfloat16* pair,
                                const float* a2G, const float* a2B, const half* Wg2, const half* Wout2,
                                const float* tG, const float* tB, const half* W1, const half* W2, int n) {
  const int T = (n + 63) / 64;
  GoutTrans64_8Params p{};
  if (isOut8) {
    p.mgath = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { 128, (uint64_t)n, (uint64_t)n },
                         { 128, (uint64_t)n * 128 }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  } else {
    p.mgath = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { 128, (uint64_t)n, (uint64_t)n },
                         { 256, (uint64_t)n * 256 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  p.mp   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { 64, (uint64_t)n, (uint64_t)n },
                      { 128, (uint64_t)n * 128 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, Wg2, { 64, 64, 1 },
                      { 128, 8192 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwo2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tmpl64::cachedKMajor64(Wout2), { 64, 64, 1 },
                      { 128, 8192 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw1  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tmpl64::cachedTransW1_64(W1), { 64, 256, 1 },
                      { 128, 32768 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw2  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, tmpl64::cachedTransW2_64(W2), { 64, 128, 1 },
                      { 128, 16384 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.a2G = a2G; p.a2B = a2B; p.tG = tG; p.tB = tB;
  p.n = n; p.tilesRow = T; p.tiles = n * T;
  if (isOut8) {
    constexpr int R = 3;
    constexpr size_t SM = GoutTrans64_8Lay<true, R, 2>::SMEM;
    const dim3 gr((unsigned)std::min((p.tiles + R - 1) / R, tmpl64::smCount64()));
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed((goutTrans64K8<true, R, 2>), SM, "tmpl64_8b::goutTrans64K8<true>"); attr = true; }
    trunkPdlLaunch<1>((goutTrans64K8<true, R, 2>), gr, dim3(R * 128), SM, p);
  } else {
    constexpr int R = 2;
    constexpr size_t SM = GoutTrans64_8Lay<false, R, 2>::SMEM;
    const dim3 gr((unsigned)std::min((p.tiles + R - 1) / R, tmpl64::smCount64()));
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed((goutTrans64K8<false, R, 2>), SM, "tmpl64_8b::goutTrans64K8<false>"); attr = true; }
    trunkPdlLaunch<1>((goutTrans64K8<false, R, 2>), gr, dim3(R * 128), SM, p);
  }
}
#endif // TMPL64_8B_AF3_HOST

} // namespace tmpl64_8b
