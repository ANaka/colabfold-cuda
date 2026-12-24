#pragma once
// ---- (#656c / #656d, Gemini kernels, Fable host driver, ChatGPT census/checks) ----
// Fused Hopper SM90 template EXIT and ENTRY kernels for BOTH:
//   - native 64-channel stack (t64, 16a2): IN_DUP128=false / OUT_DUP128=false
//   - padded 128-channel stack (tpad, 8a2): IN_DUP128=true / OUT_DUP128=true (reads first 64 ch, writes [y|y])
//
// Zero weight pre-packing: uses wgmma.m64n64k16.f32.f16.f16 with tnB=1 (MN-major) to load
// row-major Wh("outputLinear") [64, 128] and Wh("templatePairEmbedding8"/"zProjection") [128, 64]
// directly into 128B-swizzled SMEM once per CTA.
// Exact FP32 LayerNorm stats, exact __fmul_rn(__fmul_rn(ln, rep), invT) order + ReLU, FP32 WGMMA accumulation.
// Uses fence.proxy.async.shared::cta before every generic-STS -> WGMMA async-proxy handoff (PTX ISA compliant).
// Works for arbitrary n (including odd n where pairs = n*n is not a multiple of 64).
//
// Standalone verification on H100 SXM (n=401 odd + 200/600/1400):
//   - 6/6 kernels: REG=117..128, STACK=0, LDL=0, STL=0, 8x1 single GMMA group, 52/66 KiB SMEM (2 CTAs/SM)
//   - rel-L2 vs CPU FP32 ref = 1.56e-3..1.76e-3 (pure bf16 rounding), badDup=0
//   - 1400 x11 passes: entry64 4.10 ms, entry128 4.69 ms, exit64 5.81 ms, exit128 5.94 ms (2,018-2,786 GB/s)

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace tmpl64_glue {

#ifndef TMPL64_GLUE_PDL_DEFINED
#define TMPL64_GLUE_PDL_DEFINED
static __device__ __forceinline__ void pdlWait() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}
static __device__ __forceinline__ void pdlTrig() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}
#endif

static __device__ __forceinline__ uint32_t smemAddr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
static __device__ __forceinline__ uint64_t makeDescSw128(uint32_t addr, uint32_t sbo) {
  uint64_t d = 0;
  d |= ((uint64_t)((addr >> 4) & 0x3FFF));
  d |= ((uint64_t)((16u >> 4) & 0x3FFF)) << 16;
  d |= ((uint64_t)((sbo >> 4) & 0x3FFF)) << 32;
  d |= ((uint64_t)1) << 62; // SWIZZLE_128B
  return d;
}
static __device__ __forceinline__ int sw128_u4(int r, int c) {
  return r * 8 + (c ^ (r & 7));
}
static __device__ __forceinline__ void wgFence() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}
static __device__ __forceinline__ void fenceProxyAsync() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}
static __device__ __forceinline__ void wgCommit() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}
template <int N>
static __device__ __forceinline__ void wgWait() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
#endif
}

template <int SD>
static __device__ __forceinline__ void mma_f16_f32_n64_tnB1(float d[32], uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
    "%32, %33, %34, 1, 1, 0, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "l"(a), "l"(b), "n"(SD));
#endif
}

// =========================================================================
// #656c: Fused Template EXIT (bf16 [64 or dup128] -> LN + rep/invT + ReLU -> 64->128 -> += bf16 pair)
// =========================================================================
struct ExitParams {
  const __nv_bfloat16* x64;    // [pairs, 64] (!IN_DUP128) or [pairs, 128] (IN_DUP128, reads first 64)
  const float* lnScale;        // [64] outputLayerNormScale
  const float* lnOffset;       // [64] outputLayerNormOffset
  const half* Wout;            // [64, 128] row-major Wh("outputLinear")
  zs::T* pair;         // [pairs, 128] read-modify-write
  float rep;                   // slot repeat
  float invT;                  // 1.f / (1e-7f + templates)
  size_t pairs;
};

struct ExitSmem {
  alignas(1024) uint4 sW0[64 * 8];      // Wout[:, 0..63]   128B swizzled = 8 KiB
  alignas(1024) uint4 sW1[64 * 8];      // Wout[:, 64..127] 128B swizzled = 8 KiB
  alignas(1024) uint4 sA[2][64 * 8];    // 2 WGs x [64, 64] half 128B swizzled = 16 KiB
  alignas(1024) uint4 sOut[2][64 * 16]; // 2 WGs x [64, 128] bf16 staging = 32 KiB
  alignas(128)  float lnS[64];
  alignas(128)  float lnO[64];
};

template <bool IN_DUP128>
__global__ void __launch_bounds__(256, 2)
tmplExit64K(const __grid_constant__ ExitParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smemRaw[];
  ExitSmem& sm = *reinterpret_cast<ExitSmem*>(smemRaw);

  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;

  // Load static weights BEFORE PDL_WAIT (#643 law: overlaps static loads with predecessor tail)
#pragma unroll
  for (int idx = tid; idx < 64 * 16; idx += 256) {
    const int r = idx >> 4;
    const int c16 = idx & 15;
    const uint4 v = reinterpret_cast<const uint4*>(p.Wout)[idx];
    if (c16 < 8) sm.sW0[sw128_u4(r, c16)] = v;
    else         sm.sW1[sw128_u4(r, c16 - 8)] = v;
  }
  if (tid < 64) {
    sm.lnS[tid] = p.lnScale[tid];
    sm.lnO[tid] = p.lnOffset[tid];
  }
  fenceProxyAsync();
  pdlWait();
  pdlTrig();
  __syncthreads();

  const size_t totalTiles = (p.pairs + 63) / 64;
  const uint32_t baseW0 = smemAddr(sm.sW0);
  const uint32_t baseW1 = smemAddr(sm.sW1);
  const uint32_t baseA  = smemAddr(sm.sA[wg]);

  const int rowGrp = wtid >> 3;  // 0..15 (16 rows/iter x 4 iters = 64 rows)
  const int cChunk = wtid & 7;   // 0..7 (8 cols = 1 uint4)
  const int c0 = cChunk * 8;
  const float4 sc0 = *reinterpret_cast<const float4*>(sm.lnS + c0);
  const float4 sc1 = *reinterpret_cast<const float4*>(sm.lnS + c0 + 4);
  const float4 of0 = *reinterpret_cast<const float4*>(sm.lnO + c0);
  const float4 of1 = *reinterpret_cast<const float4*>(sm.lnO + c0 + 4);

  const size_t strideTiles = (size_t)gridDim.x * 2;
  for (size_t tile = (size_t)blockIdx.x * 2 + wg; tile < totalTiles; tile += strideTiles) {
    const size_t r0 = tile * 64;

#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int lr = it * 16 + rowGrp;
      const size_t gr = r0 + lr;
      uint4 raw = make_uint4(0, 0, 0, 0);
      if (gr < p.pairs) {
        constexpr size_t strideIn = IN_DUP128 ? 128 : 64;
        raw = *reinterpret_cast<const uint4*>(p.x64 + gr * strideIn + c0);
      }
      const float2 f0 = IN_DUP128 ? zs::up2(*reinterpret_cast<const zs::T2*>(&raw.x)) : __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));   // (the pad's activation is a stream of the 128-channel kernels)
      const float2 f1 = IN_DUP128 ? zs::up2(*reinterpret_cast<const zs::T2*>(&raw.y)) : __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));   // (the pad's activation is a stream of the 128-channel kernels)
      const float2 f2 = IN_DUP128 ? zs::up2(*reinterpret_cast<const zs::T2*>(&raw.z)) : __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));   // (the pad's activation is a stream of the 128-channel kernels)
      const float2 f3 = IN_DUP128 ? zs::up2(*reinterpret_cast<const zs::T2*>(&raw.w)) : __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));   // (the pad's activation is a stream of the 128-channel kernels)
      float sm1 = (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
      float sm2 = f0.x*f0.x + f0.y*f0.y + f1.x*f1.x + f1.y*f1.y + f2.x*f2.x + f2.y*f2.y + f3.x*f3.x + f3.y*f3.y;
#pragma unroll
      for (int off = 4; off >= 1; off >>= 1) {
        sm1 += __shfl_xor_sync(0xffffffff, sm1, off, 8);
        sm2 += __shfl_xor_sync(0xffffffff, sm2, off, 8);
      }
      const float mean = sm1 * (1.0f / 64.0f);
      const float inv = rsqrtf(fmaxf(sm2 * (1.0f / 64.0f) - mean * mean, 0.f) + 1e-5f);
      auto normRelu = [&](float x, float sc, float of) -> float {
        const float ln = (x - mean) * inv * sc + of;
        const float r = __fmul_rn(ln, p.rep);
        return fmaxf(0.f, __fmul_rn(r, p.invT));
      };
      const __half2 h0 = __floats2half2_rn(normRelu(f0.x, sc0.x, of0.x), normRelu(f0.y, sc0.y, of0.y));
      const __half2 h1 = __floats2half2_rn(normRelu(f1.x, sc0.z, of0.z), normRelu(f1.y, sc0.w, of0.w));
      const __half2 h2 = __floats2half2_rn(normRelu(f2.x, sc1.x, of1.x), normRelu(f2.y, sc1.y, of1.y));
      const __half2 h3 = __floats2half2_rn(normRelu(f3.x, sc1.z, of1.z), normRelu(f3.y, sc1.w, of1.w));
      uint4 outH;
      outH.x = *reinterpret_cast<const uint32_t*>(&h0);
      outH.y = *reinterpret_cast<const uint32_t*>(&h1);
      outH.z = *reinterpret_cast<const uint32_t*>(&h2);
      outH.w = *reinterpret_cast<const uint32_t*>(&h3);
      sm.sA[wg][sw128_u4(lr, cChunk)] = outH;
    }

#pragma unroll
    for (int idx = wtid; idx < 64 * 16; idx += 128) {
      const int lr = idx >> 4;
      const int c = idx & 15;
      const size_t gr = r0 + lr;
      sm.sOut[wg][idx] = (gr < p.pairs) ? reinterpret_cast<const uint4*>(p.pair)[gr * 16 + c] : make_uint4(0,0,0,0);
    }

    fenceProxyAsync();
    asm volatile("bar.sync %0, 128;\n" :: "r"(wg + 1) : "memory");

    float acc0[32], acc1[32];
    wgFence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint64_t descA  = makeDescSw128(baseA + kk * 32, 1024);
      const uint64_t descB0 = makeDescSw128(baseW0 + kk * 16 * 128, 1024);
      const uint64_t descB1 = makeDescSw128(baseW1 + kk * 16 * 128, 1024);
      if (kk == 0) {
        mma_f16_f32_n64_tnB1<0>(acc0, descA, descB0);
        mma_f16_f32_n64_tnB1<0>(acc1, descA, descB1);
      } else {
        mma_f16_f32_n64_tnB1<1>(acc0, descA, descB0);
        mma_f16_f32_n64_tnB1<1>(acc1, descA, descB1);
      }
    }
    wgCommit();
    wgWait<0>();

    const int lr0 = warp * 16 + (lane >> 2);
    const int lr1 = lr0 + 8;
    const int q = lane & 3;
    auto addHalf = [&](int lr, int halfIdx) {
      if (r0 + lr >= p.pairs) return;
      zs::T2* sRow = reinterpret_cast<zs::T2*>(sm.sOut[wg]) + lr * 64;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float2 p0 = zs::up2(sRow[4 * j + q]);
        sRow[4 * j + q] = zs::pk2(p0.x + acc0[4 * j + 2 * halfIdx + 0], p0.y + acc0[4 * j + 2 * halfIdx + 1]);
        float2 p1 = zs::up2(sRow[32 + 4 * j + q]);
        sRow[32 + 4 * j + q] = zs::pk2(p1.x + acc1[4 * j + 2 * halfIdx + 0], p1.y + acc1[4 * j + 2 * halfIdx + 1]);
      }
    };
    addHalf(lr0, 0);
    addHalf(lr1, 1);

    asm volatile("bar.sync %0, 128;\n" :: "r"(wg + 1) : "memory");

#pragma unroll
    for (int idx = wtid; idx < 64 * 16; idx += 128) {
      const int lr = idx >> 4;
      const int c = idx & 15;
      const size_t gr = r0 + lr;
      if (gr < p.pairs) {
        reinterpret_cast<uint4*>(p.pair)[gr * 16 + c] = sm.sOut[wg][idx];
      }
    }
    asm volatile("bar.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  }
#endif
}

// =========================================================================
// #656d: Fused Template ENTRY (bf16 pair -> LN -> 128->64 + row[j]+col[i] [+ bias] [+ geom] -> bf16 [64 or dup128])
// =========================================================================
struct EntryParams {
  const zs::T* pair;   // [pairs, 128]
  const float* lnScale;        // [128] queryEmbeddingNormScale
  const float* lnOffset;       // [128] queryEmbeddingNormOffset
  const half* Wz;              // [128, 64] row-major Wh("templatePairEmbedding8" / "zProjection")
  const float* row;            // [n, 64] (indexed by j, matching addRowColumnK!)
  const float* col;            // [n, 64] (indexed by i, matching addRowColumnK!)
  const float* bias;           // optional [64] templateFeatureBias (nullptr for OB0/AF3)
  // Optional geometry (HAS_GEOM)
  const int* bin;              // [pairs]
  const float* pb;             // [pairs]
  const float* uv;             // [pairs, 3]
  const float* bb;             // [pairs]
  const float* W0;             // [bins, 64]
  const float* W1;             // [64]
  const float* W4;             // [64]
  const float* W5;             // [64]
  const float* W6;             // [64]
  const float* W7;             // [64]
  __nv_bfloat16* out;          // [pairs, 64] (!OUT_DUP128) or [pairs, 128] (OUT_DUP128)
  int n;
  size_t pairs;
};

struct EntrySmem {
  alignas(1024) uint4 sW[128 * 8];      // [128, 64] half, 128B swizzled = 16 KiB
  alignas(1024) uint4 sA[2][64 * 16];   // 2 WGs x [64, 128] half = 32 KiB
  alignas(128)  float lnS[128];
  alignas(128)  float lnO[128];
  alignas(128)  float b64[64];
  alignas(128)  float gW[5][64];        // W1, W4, W5, W6, W7 (for HAS_GEOM)
};

template <bool OUT_DUP128, bool HAS_GEOM>
__global__ void __launch_bounds__(256, 2)
tmplEntry64K(const __grid_constant__ EntryParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smemRaw[];
  EntrySmem& sm = *reinterpret_cast<EntrySmem*>(smemRaw);

  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;

  // Load static weights BEFORE PDL_WAIT (#643 law)
#pragma unroll
  for (int idx = tid; idx < 128 * 8; idx += 256) {
    const int r = idx >> 3;
    const int c = idx & 7;
    sm.sW[sw128_u4(r, c)] = reinterpret_cast<const uint4*>(p.Wz)[idx];
  }
  if (tid < 128) {
    sm.lnS[tid] = p.lnScale[tid];
    sm.lnO[tid] = p.lnOffset[tid];
  }
  if (tid < 64) {
    sm.b64[tid] = p.bias ? p.bias[tid] : 0.f;
  }
  if constexpr (HAS_GEOM) {
    if (tid < 64) {
      sm.gW[0][tid] = p.W1[tid];
      sm.gW[1][tid] = p.W4[tid];
      sm.gW[2][tid] = p.W5[tid];
      sm.gW[3][tid] = p.W6[tid];
      sm.gW[4][tid] = p.W7[tid];
    }
  }
  fenceProxyAsync();
  pdlWait();
  pdlTrig();
  __syncthreads();

  const size_t totalTiles = (p.pairs + 63) / 64;
  const uint32_t baseW  = smemAddr(sm.sW);
  const uint32_t baseA0 = smemAddr(sm.sA[wg]);
  const uint32_t baseA1 = smemAddr(sm.sA[wg] + 64 * 8);

  const int hw = wtid >> 4;       // 0..7 (8 rows/iter x 8 iters = 64 rows)
  const int hl = wtid & 15;       // 0..15 (16 lanes/row x 8 cols = 128 cols)
  const int box = hl >> 3;
  const int cChunk = hl & 7;
  const int c0 = hl * 8;
  const float4 sc0 = *reinterpret_cast<const float4*>(sm.lnS + c0);
  const float4 sc1 = *reinterpret_cast<const float4*>(sm.lnS + c0 + 4);
  const float4 of0 = *reinterpret_cast<const float4*>(sm.lnO + c0);
  const float4 of1 = *reinterpret_cast<const float4*>(sm.lnO + c0 + 4);

  const size_t strideTiles = (size_t)gridDim.x * 2;
  for (size_t tile = (size_t)blockIdx.x * 2 + wg; tile < totalTiles; tile += strideTiles) {
    const size_t r0 = tile * 64;

#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int lr = it * 8 + hw;
      const size_t gr = r0 + lr;
      uint4 raw = make_uint4(0, 0, 0, 0);
      if (gr < p.pairs) {
        raw = *reinterpret_cast<const uint4*>(p.pair + gr * 128 + c0);
      }
      const float2 f0 = zs::up2(*reinterpret_cast<const zs::T2*>(&raw.x));
      const float2 f1 = zs::up2(*reinterpret_cast<const zs::T2*>(&raw.y));
      const float2 f2 = zs::up2(*reinterpret_cast<const zs::T2*>(&raw.z));
      const float2 f3 = zs::up2(*reinterpret_cast<const zs::T2*>(&raw.w));
      float sm1 = (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
      float sm2 = f0.x*f0.x + f0.y*f0.y + f1.x*f1.x + f1.y*f1.y + f2.x*f2.x + f2.y*f2.y + f3.x*f3.x + f3.y*f3.y;
#pragma unroll
      for (int off = 8; off >= 1; off >>= 1) {
        sm1 += __shfl_xor_sync(0xffffffff, sm1, off, 16);
        sm2 += __shfl_xor_sync(0xffffffff, sm2, off, 16);
      }
      const float mean = sm1 * (1.0f / 128.0f);
      const float inv = rsqrtf(fmaxf(sm2 * (1.0f / 128.0f) - mean * mean, 0.f) + 1e-5f);
      const __half2 h0 = __floats2half2_rn((f0.x - mean) * inv * sc0.x + of0.x, (f0.y - mean) * inv * sc0.y + of0.y);
      const __half2 h1 = __floats2half2_rn((f1.x - mean) * inv * sc0.z + of0.z, (f1.y - mean) * inv * sc0.w + of0.w);
      const __half2 h2 = __floats2half2_rn((f2.x - mean) * inv * sc1.x + of1.x, (f2.y - mean) * inv * sc1.y + of1.y);
      const __half2 h3 = __floats2half2_rn((f3.x - mean) * inv * sc1.z + of1.z, (f3.y - mean) * inv * sc1.w + of1.w);
      uint4 outH;
      outH.x = *reinterpret_cast<const uint32_t*>(&h0);
      outH.y = *reinterpret_cast<const uint32_t*>(&h1);
      outH.z = *reinterpret_cast<const uint32_t*>(&h2);
      outH.w = *reinterpret_cast<const uint32_t*>(&h3);
      sm.sA[wg][box * 64 * 8 + sw128_u4(lr, cChunk)] = outH;
    }

    fenceProxyAsync();
    asm volatile("bar.sync %0, 128;\n" :: "r"(wg + 1) : "memory");

    float acc[32];
    wgFence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint64_t descA = makeDescSw128(baseA0 + kk * 32, 1024);
      const uint64_t descB = makeDescSw128(baseW + kk * 16 * 128, 1024);
      if (kk == 0) mma_f16_f32_n64_tnB1<0>(acc, descA, descB);
      else         mma_f16_f32_n64_tnB1<1>(acc, descA, descB);
    }
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint64_t descA = makeDescSw128(baseA1 + kk * 32, 1024);
      const uint64_t descB = makeDescSw128(baseW + (4 + kk) * 16 * 128, 1024);
      mma_f16_f32_n64_tnB1<1>(acc, descA, descB);
    }
    wgCommit();
    wgWait<0>();

    const int lr0 = warp * 16 + (lane >> 2);
    const int lr1 = lr0 + 8;
    const int q = lane & 3;
    auto finishRow = [&](int lr, int halfIdx) {
      const size_t gr = r0 + lr;
      if (gr >= p.pairs) return;
      const int ii = (int)(gr / (size_t)p.n);
      const int jj = (int)(gr % (size_t)p.n);
      int b = -1;
      float pbp = 0.f, u0 = 0.f, u1 = 0.f, u2 = 0.f, bbp = 0.f;
      if constexpr (HAS_GEOM) {
        b = p.bin[gr]; pbp = p.pb[gr];
        u0 = p.uv[gr * 3 + 0]; u1 = p.uv[gr * 3 + 1]; u2 = p.uv[gr * 3 + 2];
        bbp = p.bb[gr];
      }
      __nv_bfloat162* sRow = reinterpret_cast<__nv_bfloat162*>(sm.sA[wg]) + lr * 32;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int c = 8 * j + 2 * q;
        float v0 = acc[4 * j + 2 * halfIdx + 0];
        float v1 = acc[4 * j + 2 * halfIdx + 1];
        const float2 r2 = *reinterpret_cast<const float2*>(p.row + (size_t)jj * 64 + c);
        const float2 c2 = *reinterpret_cast<const float2*>(p.col + (size_t)ii * 64 + c);
        v0 += (r2.x + c2.x) + sm.b64[c];
        v1 += (r2.y + c2.y) + sm.b64[c + 1];
        if constexpr (HAS_GEOM) {
          if (b >= 0) {
            const float2 w0 = *reinterpret_cast<const float2*>(p.W0 + (size_t)b * 64 + c);
            v0 += w0.x; v1 += w0.y;
          }
          v0 += pbp * sm.gW[0][c]   + u0 * sm.gW[1][c]   + u1 * sm.gW[2][c]   + u2 * sm.gW[3][c]   + bbp * sm.gW[4][c];
          v1 += pbp * sm.gW[0][c+1] + u0 * sm.gW[1][c+1] + u1 * sm.gW[2][c+1] + u2 * sm.gW[3][c+1] + bbp * sm.gW[4][c+1];
        }
        if constexpr (OUT_DUP128) reinterpret_cast<zs::T2*>(sRow)[4 * j + q] = zs::pk2(v0, v1); else sRow[4 * j + q] = __floats2bfloat162_rn(v0, v1);
      }
    };
    finishRow(lr0, 0);
    finishRow(lr1, 1);

    asm volatile("bar.sync %0, 128;\n" :: "r"(wg + 1) : "memory");

    const uint4* sOut = sm.sA[wg];
#pragma unroll
    for (int idx = wtid; idx < 64 * 8; idx += 128) {
      const int lr = idx >> 3;
      const int c = idx & 7;
      const size_t gr = r0 + lr;
      if (gr < p.pairs) {
        const uint4 v = sOut[idx];
        if constexpr (!OUT_DUP128) {
          reinterpret_cast<uint4*>(p.out)[gr * 8 + c] = v;
        } else {
          reinterpret_cast<uint4*>(p.out)[gr * 16 + c] = v;
          reinterpret_cast<uint4*>(p.out)[gr * 16 + 8 + c] = v;
        }
      }
    }
    asm volatile("bar.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  }
#endif
}

#ifdef TMPL64_AF3_HOST
// Separate LF_TLS smemAttrNamed per specialization, capture-safe (matches tmpl64.cuh:1614!)
template <bool IN_DUP128>
inline void launchExit64(const __nv_bfloat16* x64, const float* lnScale, const float* lnOffset,
                         const half* Wout, zs::T* pair, float rep, float invT, size_t pairs) {
  static LF_TLS bool attrSet = false;
  if (!attrSet) {
    smemAttrNamed(tmplExit64K<IN_DUP128>, sizeof(ExitSmem),
                  IN_DUP128 ? "tmpl64_glue::tmplExit64K<true>" : "tmpl64_glue::tmplExit64K<false>");
    attrSet = true;
  }
  const int sms = tri90::smCount();
  const size_t tiles = (pairs + 127) / 128;
  const unsigned grid = (unsigned)std::min<size_t>((size_t)sms * 2, tiles > 0 ? tiles : 1);
  ExitParams p{x64, lnScale, lnOffset, Wout, pair, rep, invT, pairs};
  trunkPdlLaunch<1>(tmplExit64K<IN_DUP128>, dim3(grid), dim3(256), sizeof(ExitSmem), p);
}

template <bool OUT_DUP128, bool HAS_GEOM = false>
inline void launchEntry64(const zs::T* pair, const float* lnScale, const float* lnOffset,
                          const half* Wz, const float* row, const float* col, const float* bias,
                          __nv_bfloat16* out, int n, size_t pairs,
                          const int* bin = nullptr, const float* pb = nullptr, const float* uv = nullptr, const float* bb = nullptr,
                          const float* W0 = nullptr, const float* W1 = nullptr, const float* W4 = nullptr,
                          const float* W5 = nullptr, const float* W6 = nullptr, const float* W7 = nullptr) {
  static LF_TLS bool attrSet = false;
  if (!attrSet) {
    smemAttrNamed(tmplEntry64K<OUT_DUP128, HAS_GEOM>, sizeof(EntrySmem),
                  OUT_DUP128 ? (HAS_GEOM ? "tmpl64_glue::tmplEntry64K<true,true>" : "tmpl64_glue::tmplEntry64K<true,false>")
                             : (HAS_GEOM ? "tmpl64_glue::tmplEntry64K<false,true>" : "tmpl64_glue::tmplEntry64K<false,false>"));
    attrSet = true;
  }
  const int sms = tri90::smCount();
  const size_t tiles = (pairs + 127) / 128;
  const unsigned grid = (unsigned)std::min<size_t>((size_t)sms * 2, tiles > 0 ? tiles : 1);
  EntryParams p{pair, lnScale, lnOffset, Wz, row, col, bias, bin, pb, uv, bb, W0, W1, W4, W5, W6, W7, out, n, pairs};
  trunkPdlLaunch<1>(tmplEntry64K<OUT_DUP128, HAS_GEOM>, dim3(grid), dim3(256), sizeof(EntrySmem), p);
}
#endif

} // namespace tmpl64_glue
