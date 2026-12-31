// Standalone TU for BioEmu-2 dual-stream denoiser exact-partition sparse+coarse tokenAttention48.
// Default-OFF (LF_BE2_TOKEN_SP=0); compiles as an empty TU when disabled.
#include "toksp.h"

#if LF_BE2_TOKEN_SP
#include <atomic>
#include <mutex>

namespace be2_toksp {

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_BE2_TOKSP_SM90 1
#else
#define LF_BE2_TOKSP_SM90 0
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
#define LF_BE2_TOKSP_SM80 1
#else
#define LF_BE2_TOKSP_SM80 0
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define LF_BE2_TOKSP_AMP_PLUS 1
#else
#define LF_BE2_TOKSP_AMP_PLUS 0
#endif

constexpr float LOG2E = 1.44269504088896340736f;

#if LF_BE2_TOKSP_AMP_PLUS
__device__ __forceinline__ float nanMaxf(float a, float b) {
  return (a != a || b != b) ? (a + b) : fmaxf(a, b);
}

__device__ __forceinline__ float clProp(float v) {
  return isfinite(v) ? fminf(fmaxf(v, -65504.f), 65504.f) : v;
}

__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  __half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float fastSigm(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return 0.5f * t + 0.5f;
}

__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool live) {
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(d), "l"(src), "r"(live ? 16 : 0) : "memory");
}

__device__ __forceinline__ void cpCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}

__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}

__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

#if LF_BE2_TOKSP_SM90
__device__ __forceinline__ uint32_t su(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ uint64_t desc64(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) |
         ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ uint64_t desc32(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) |
         ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
}
__device__ __forceinline__ void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void fenceProxyAsync() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void fenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
template <int N>
__device__ __forceinline__ void fenceR(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
__device__ __forceinline__ void mmaS32_F(float (&d)[16], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
    "{%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(db));
}
__device__ __forceinline__ void mmaO32_F(float (&d)[16], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
    "{%16,%17,%18,%19}, %20, 1, 1, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(db));
}
__device__ __forceinline__ void mmaO16_F(float (&d)[8], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(db));
}
#endif

// ============================================================================
// 1. Static Per-Fold KeyMask & Bias Summary Precompute
// ============================================================================
__global__ void __launch_bounds__(128)
prepKeyMaskK(const int* __restrict__ keyMask, uint32_t* __restrict__ kValidBits,
             uint8_t* __restrict__ kLiveCnt, int* __restrict__ totalLiveOut, int T, int nk) {
  const int tid = (int)threadIdx.x;
  int cnt = 0;
  if (tid < nk) {
    uint32_t bits = 0u;
    const int k0 = tid * BN;
    const int lim = min(BN, T - k0);
    for (int r = 0; r < lim; ++r) {
      if (__ldg(keyMask + k0 + r) != 0) {
        bits |= (1u << r);
        ++cnt;
      }
    }
    kValidBits[tid] = bits;
    kLiveCnt[tid] = (uint8_t)cnt;
  }
  for (int o = 16; o > 0; o >>= 1) cnt += __shfl_xor_sync(0xffffffffu, cnt, o);
  __shared__ int sm[4];
  if ((tid & 31) == 0) sm[tid >> 5] = cnt;
  __syncthreads();
  if (tid == 0) {
    *totalLiveOut = sm[0] + sm[1] + sm[2] + sm[3];
  }
}

__global__ void __launch_bounds__(128)
prepBiasStatsK(const float* __restrict__ bias, const uint32_t* __restrict__ kValidBits,
               const uint8_t* __restrict__ kLiveCnt,
               float* __restrict__ bMax, float* __restrict__ bRowMean,
               int T, int heads, int nq, int nk) {
#if LF_BE2_TOKSP_AMP_PLUS
  const int kb = (int)blockIdx.x;
  const int hq = (int)blockIdx.y;
  const int h = hq / nq;
  const int qt = hq - h * nq;
  const int l = (int)blockIdx.z;
  const int tid = (int)threadIdx.x;

  const uint32_t vmask = kValidBits[kb];
  const int liveCnt = (int)kLiveCnt[kb];
  const int q0 = qt * BQ;
  const int qLim = min(q0 + BQ, T);
  const size_t lh = (size_t)l * (size_t)heads + (size_t)h;
  const size_t maxIdx = (lh * (size_t)nq + (size_t)qt) * (size_t)nk + (size_t)kb;
  float* mHead = bRowMean + lh * (size_t)T * (size_t)nk;

  if (liveCnt == 0) {
    for (int q = q0 + tid; q < qLim; q += 128) {
      mHead[(size_t)q * (size_t)nk + (size_t)kb] = 0.f;
    }
    if (tid == 0) bMax[maxIdx] = -INFINITY;
    return;
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const bool kLive = ((vmask >> lane) & 1u) != 0;
  const int k = kb * BN + lane;
  const float* bHead = bias + lh * (size_t)T * (size_t)T;
  float tileMax = -INFINITY;

  for (int qr = warp; qr < BQ; qr += 4) {
    const int q = q0 + qr;
    if (q < qLim) {
      const float v = kLive ? __ldg(bHead + (size_t)q * (size_t)T + (size_t)k) : 0.f;
      const bool bad = kLive && !isfinite(v);
      const bool anyBad = (__any_sync(0xffffffffu, bad) != 0);
      float rsum = kLive ? v : 0.f;
      float rmax = kLive ? v : -INFINITY;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        rsum += __shfl_xor_sync(0xffffffffu, rsum, o);
        rmax = nanMaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, o));
      }
      if (lane == 0) {
        mHead[(size_t)q * (size_t)nk + (size_t)kb] = anyBad ? nanf("") : (rsum / (float)liveCnt);
      }
      tileMax = nanMaxf(tileMax, anyBad ? nanf("") : rmax);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    tileMax = nanMaxf(tileMax, __shfl_xor_sync(0xffffffffu, tileMax, o));
  }
  __shared__ float sm[4];
  if (lane == 0) sm[warp] = tileMax;
  __syncthreads();
  if (tid == 0) {
    bMax[maxIdx] = nanMaxf(nanMaxf(sm[0], sm[1]), nanMaxf(sm[2], sm[3]));
  }
#else
  (void)bias; (void)kValidBits; (void)kLiveCnt; (void)bMax; (void)bRowMean;
  (void)T; (void)heads; (void)nq; (void)nk;
  __trap();
#endif
}

__global__ void __launch_bounds__(32)
centerBMaxK(float* __restrict__ bMax, const uint8_t* __restrict__ kLiveCnt, int heads, int nq, int nk) {
#if LF_BE2_TOKSP_AMP_PLUS
  const int qt = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int l = (int)blockIdx.z;
  const int lane = (int)threadIdx.x;
  float* row = bMax + (((size_t)l * (size_t)heads + (size_t)h) * (size_t)nq + (size_t)qt) * (size_t)nk;

  float ref = -INFINITY;
  bool hasBad = false;
  for (int kb = lane; kb < nk; kb += 32) {
    if (kLiveCnt[kb] == 0) continue;
    const float v = row[kb];
    if (!isfinite(v)) hasBad = true;
    else ref = fmaxf(ref, v);
  }
  hasBad = (__any_sync(0xffffffffu, hasBad) != 0);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ref = fmaxf(ref, __shfl_xor_sync(0xffffffffu, ref, o));
  if (!hasBad && isfinite(ref)) {
    for (int kb = lane; kb < nk; kb += 32) {
      if (kLiveCnt[kb] != 0) row[kb] -= ref;
    }
  }
#else
  (void)bMax; (void)kLiveCnt; (void)heads; (void)nq; (void)nk;
  __trap();
#endif
}

// ============================================================================
// 2. Per-Step Fresh Pooler (Q: BQ=64 -> float q96; K,V: BN=32 -> float k96 + half kMeanH, vMeanH)
// ============================================================================
__global__ void __launch_bounds__(64)
poolQKVSpK(const half* __restrict__ qkvg, const float* __restrict__ qBias,
           const uint32_t* __restrict__ kValidBits, const uint8_t* __restrict__ kLiveCnt,
           float* __restrict__ q96, float* __restrict__ k96,
           half* __restrict__ kMeanH, half* __restrict__ vMeanH,
           int T, int heads, int nq, int nk) {
#if LF_BE2_TOKSP_AMP_PLUS
  const int tile = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int s = (int)blockIdx.z;
  const int d = (int)threadIdx.x;
  const size_t sh = (size_t)s * (size_t)heads + (size_t)h;
  const size_t Wd = (size_t)heads * (size_t)D_HEAD;
  const size_t W4 = 4u * Wd;
  const half* base = qkvg + (size_t)s * (size_t)T * W4 + (size_t)h * (size_t)D_HEAD;
  const float qs = rsqrtf((float)D_HEAD);

  __shared__ int sBadQ;
  __shared__ int sBadK;
  if (d == 0) {
    sBadQ = 0;
    sBadK = 0;
  }
  __syncthreads();

  if (tile < nq) {
    const int q0 = tile * BQ;
    const int cnt = min(BQ, T - q0);
    float mu = 0.f, var = 0.f;
    if (d < D_HEAD) {
      const float qb = __ldg(qBias + h * D_HEAD + d);
      float s1 = 0.f, s2 = 0.f;
      bool bad = false;
      for (int t = 0; t < cnt; ++t) {
        const float x = (__half2float(__ldg(base + (size_t)(q0 + t) * W4 + d)) + qb) * qs;
        if (!isfinite(x)) bad = true;
        s1 += x;
        s2 = fmaf(x, x, s2);
      }
      if (bad) atomicOr(&sBadQ, 1);
      const float inv = cnt > 0 ? (1.f / (float)cnt) : 0.f;
      mu = s1 * inv;
      var = fmaxf(s2 * inv - mu * mu, 0.f);
    }
    __syncthreads();
    if (d < D_HEAD) {
      float* dst = q96 + (sh * (size_t)nq + (size_t)tile) * (2 * D_HEAD);
      dst[d] = (d == 0 && sBadQ != 0) ? nanf("") : mu;
      dst[d + D_HEAD] = sqrtf(var);
    }
  }

  if (tile < nk) {
    const uint32_t vmask = kValidBits[tile];
    const int liveCnt = (int)kLiveCnt[tile];
    float kmu = 0.f, kvar = 0.f, vmu = 0.f;
    if (liveCnt > 0 && d < D_HEAD) {
      const int k0 = tile * BN;
      const int lim = min(BN, T - k0);
      float ks1 = 0.f, ks2 = 0.f, vs1 = 0.f;
      bool bad = false;
      for (int t = 0; t < lim; ++t) {
        if ((vmask >> t) & 1u) {
          const float xk = __half2float(__ldg(base + (size_t)(k0 + t) * W4 + Wd + d));
          const float xv = __half2float(__ldg(base + (size_t)(k0 + t) * W4 + 2 * Wd + d));
          if (!isfinite(xk) || !isfinite(xv)) bad = true;
          ks1 += xk;
          ks2 = fmaf(xk, xk, ks2);
          vs1 += xv;
        }
      }
      if (bad) atomicOr(&sBadK, 1);
      const float inv = 1.f / (float)liveCnt;
      kmu = ks1 * inv;
      kvar = fmaxf(ks2 * inv - kmu * kmu, 0.f);
      vmu = vs1 * inv;
    }
    __syncthreads();
    if (d < D_HEAD) {
      float* kd = k96 + (sh * (size_t)nk + (size_t)tile) * (2 * D_HEAD);
      half* kmh = kMeanH + (sh * (size_t)nk + (size_t)tile) * D_HEAD;
      half* vmh = vMeanH + (sh * (size_t)nk + (size_t)tile) * D_HEAD;
      if (liveCnt == 0) {
        kd[d] = 0.f;
        kd[d + D_HEAD] = 0.f;
        kmh[d] = __float2half(0.f);
        vmh[d] = __float2half(0.f);
      } else {
        kd[d] = (d == 0 && sBadK != 0) ? nanf("") : kmu;
        kd[d + D_HEAD] = sqrtf(kvar);
        kmh[d] = __float2half(clProp(kmu));
        vmh[d] = __float2half(clProp(vmu));
      }
    }
  }
#else
  (void)qkvg; (void)qBias; (void)kValidBits; (void)kLiveCnt;
  (void)q96; (void)k96; (void)kMeanH; (void)vMeanH;
  (void)T; (void)heads; (void)nq; (void)nk;
  __trap();
#endif
}

// ============================================================================
// 3. Per-(s, h) FP64 Gram Frobenius ms_exact Bypass (Zero cross-sample sharing)
// ============================================================================
__global__ void __launch_bounds__(192, 4)
gramMsSplitK(const half* __restrict__ qkvg, const float* __restrict__ qBias,
             const half* __restrict__ kMeanH, const uint32_t* __restrict__ kValidBits,
             float* __restrict__ partGH, int T, int heads, int nk, float tauMs) {
#if LF_BE2_TOKSP_AMP_PLUS
  if (tauMs <= 0.f) return;
  const int h = (int)blockIdx.x;
  const size_t s = (size_t)blockIdx.y;
  const int sk = (int)blockIdx.z;
  const int tid = (int)threadIdx.x;

  constexpr int CHUNK = 64;
  constexpr int LD = CHUNK + 8;
  const size_t Wd = (size_t)heads * (size_t)D_HEAD;
  const size_t W4 = 4u * Wd;

  __shared__ __align__(16) half sQ[D_HEAD][LD];
  __shared__ __align__(16) half sDK[D_HEAD][LD];
  __shared__ float sQb[D_HEAD];

  if (tid < D_HEAD) sQb[tid] = __ldg(qBias + h * D_HEAD + tid);
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const bool isH = (warp >= 3);
  const int wm = isH ? (warp - 3) : warp;
  const int wn1 = (wm + 1 == 3) ? 0 : (wm + 1);
  half (*myMat)[LD] = isH ? sDK : sQ;

  float acc[4][4] = {};
  const half* base = qkvg + s * (size_t)T * W4 + (size_t)h * (size_t)D_HEAD;
  const half* kcHead = kMeanH + (s * (size_t)heads + (size_t)h) * (size_t)nk * (size_t)D_HEAD;

  const int rLane = tid / 6;
  const int d0 = (tid - rLane * 6) * 8;
  float qb[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) qb[i] = sQb[d0 + i];

  const int nChunks = (T + CHUNK - 1) / CHUNK;
  const int cStart = (sk * nChunks) / GRAM_SPLIT_K;
  const int cEnd = ((sk + 1) * nChunks) / GRAM_SPLIT_K;

  for (int ch = cStart; ch < cEnd; ++ch) {
    const int j0 = ch * CHUNK;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int r = it * 32 + rLane;
      const int j = j0 + r;
      const bool live = (j < T) && (((kValidBits[j >> 5] >> (j & 31)) & 1u) != 0);
      if (live) {
        const int blk = j >> 5;
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(base + (size_t)j * W4 + d0));
        const uint4 kv = __ldg(reinterpret_cast<const uint4*>(base + (size_t)j * W4 + Wd + d0));
        const uint4 kcv = __ldg(reinterpret_cast<const uint4*>(kcHead + (size_t)blk * (size_t)D_HEAD + d0));
        const __half2* qp = reinterpret_cast<const __half2*>(&qv);
        const __half2* kp = reinterpret_cast<const __half2*>(&kv);
        const __half2* kcp = reinterpret_cast<const __half2*>(&kcv);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 qf = __half22float2(qp[p]);
          const float2 kf = __half22float2(kp[p]);
          const float2 kcf = __half22float2(kcp[p]);
          sQ[d0 + 2 * p][r]     = __float2half_rn(clProp(qf.x + qb[2 * p]));
          sQ[d0 + 2 * p + 1][r] = __float2half_rn(clProp(qf.y + qb[2 * p + 1]));
          sDK[d0 + 2 * p][r]     = __float2half_rn(clProp(kf.x - kcf.x));
          sDK[d0 + 2 * p + 1][r] = __float2half_rn(clProp(kf.y - kcf.y));
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          sQ[d0 + i][r] = __float2half_rn(0.f);
          sDK[d0 + i][r] = __float2half_rn(0.f);
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int kOff = ks * 16;
      uint32_t a[4], b0[4], b1[4];
      ldsm4(a,  &myMat[wm  * 16 + (lane & 15)][kOff + (lane >> 4) * 8]);
      ldsm4(b0, &myMat[wm  * 16 + ((lane >> 4) * 8) + (lane & 7)][kOff + ((lane >> 3) & 1) * 8]);
      ldsm4(b1, &myMat[wn1 * 16 + ((lane >> 4) * 8) + (lane & 7)][kOff + ((lane >> 3) & 1) * 8]);
      mma16816(acc[0], a, b0[0], b0[1]);
      mma16816(acc[1], a, b0[2], b0[3]);
      mma16816(acc[2], a, b1[0], b1[1]);
      mma16816(acc[3], a, b1[2], b1[3]);
    }
    __syncthreads();
  }

  float* dstBase = partGH + (((s * (size_t)heads + (size_t)h) * (size_t)GRAM_SPLIT_K + (size_t)sk) * 3072u)
                          + (isH ? 1536u : 0u) + (size_t)wm * 512u;
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    float* dt = dstBase + (size_t)t * 256u;
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int r0 = g, c0 = nb * 8 + tig * 2;
      *reinterpret_cast<float2*>(&dt[r0 * 16 + c0])       = make_float2(acc[t * 2 + nb][0], acc[t * 2 + nb][1]);
      *reinterpret_cast<float2*>(&dt[(r0 + 8) * 16 + c0]) = make_float2(acc[t * 2 + nb][2], acc[t * 2 + nb][3]);
    }
  }
#else
  (void)qkvg; (void)qBias; (void)kMeanH; (void)kValidBits; (void)partGH;
  (void)T; (void)heads; (void)nk; (void)tauMs;
  __trap();
#endif
}

__global__ void __launch_bounds__(128)
gramMsReduceK(const float* __restrict__ partGH, const int* __restrict__ totalLivePtr,
              float tauMs, uint8_t* __restrict__ headBypass, int heads) {
#if LF_BE2_TOKSP_AMP_PLUS
  const int h = (int)blockIdx.x;
  const size_t s = (size_t)blockIdx.y;
  const int tid = (int)threadIdx.x;
  const int liveTot = *totalLivePtr;
  if (liveTot <= 0) {
    if (tid == 0) headBypass[s * (size_t)heads + (size_t)h] = 1u;
    return;
  }
  if (tauMs <= 0.f) {
    if (tid == 0) headBypass[s * (size_t)heads + (size_t)h] = 0u;
    return;
  }

  const float* base = partGH + (s * (size_t)heads + (size_t)h) * (size_t)GRAM_SPLIT_K * 3072u;
  double sum = 0.0;
  double absSum = 0.0;
  for (int idx2 = tid; idx2 < 768; idx2 += 128) {
    const int idx = idx2 * 2;
    const double w = ((idx & 511) < 256) ? 1.0 : 2.0;
    double gx = 0.0, gy = 0.0, hx = 0.0, hy = 0.0;
    double gAbsX = 0.0, gAbsY = 0.0, hAbsX = 0.0, hAbsY = 0.0;
#pragma unroll
    for (int sk = 0; sk < GRAM_SPLIT_K; ++sk) {
      const float* p = base + (size_t)sk * 3072u;
      const float2 gv = *reinterpret_cast<const float2*>(&p[idx]);
      const float2 hv = *reinterpret_cast<const float2*>(&p[1536 + idx]);
      const double gdx = (double)gv.x, gdy = (double)gv.y;
      const double hdx = (double)hv.x, hdy = (double)hv.y;
      gx += gdx; gy += gdy;
      hx += hdx; hy += hdy;
      gAbsX += fabs(gdx); gAbsY += fabs(gdy);
      hAbsX += fabs(hdx); hAbsY += fabs(hdy);
    }
    sum = fma(w * gx, hx, sum);
    sum = fma(w * gy, hy, sum);
    absSum = fma(w * gAbsX, hAbsX, absSum);
    absSum = fma(w * gAbsY, hAbsY, absSum);
  }
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
    absSum += __shfl_xor_sync(0xffffffffu, absSum, off);
  }
  __shared__ double sRed[4], sAbsRed[4];
  const int warp = tid >> 5, lane = tid & 31;
  if (lane == 0) {
    sRed[warp] = sum;
    sAbsRed[warp] = absSum;
  }
  __syncthreads();
  if (tid == 0) {
    const double tot = (sRed[0] + sRed[1]) + (sRed[2] + sRed[3]);
    const double totAbs = (sAbsRed[0] + sAbsRed[1]) + (sAbsRed[2] + sAbsRed[3]);
    const double denom = (double)liveTot * (double)liveTot * (double)D_HEAD;
    const double msExact = tot / denom;
    const double msErr = (totAbs / denom) * 1e-4;
    const bool pass = isfinite(msExact) && isfinite(msErr) &&
                      ((msExact + msErr) <= (double)tauMs) && (msErr <= (double)tauMs);
    headBypass[s * (size_t)heads + (size_t)h] = pass ? 0u : 1u;
  }
#else
  (void)partGH; (void)totalLivePtr; (void)tauMs; (void)headBypass; (void)heads;
  __trap();
#endif
}

// ============================================================================
// 4. Exact-Partition Tile Selector (Up to 128 BN=32 blocks -> T <= 4096)
// ============================================================================
__global__ void __launch_bounds__(128)
selectTilesSpK(const float* __restrict__ q96, const float* __restrict__ k96,
               const float* __restrict__ bMax, const uint8_t* __restrict__ kLiveCnt,
               const uint8_t* __restrict__ headBypass,
               uint64_t* __restrict__ fineMask, uint16_t* __restrict__ fineCntOut,
               uint8_t* __restrict__ fineList, uint16_t* __restrict__ coarseCntOut,
               uint8_t* __restrict__ coarseList,
               int heads, int nq, int nk, int minK, int diag) {
#if LF_BE2_TOKSP_AMP_PLUS
  const int h = (int)blockIdx.y;
  const int s = (int)blockIdx.z;
  const size_t sh = (size_t)s * (size_t)heads + (size_t)h;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qb0 = (int)blockIdx.x * 4;
  const int nqValid = min(4, nq - qb0);
  const int qb = qb0 + warp;

  __shared__ float sQ[4][2 * D_HEAD];
  __shared__ float sSc[4][MAX_NK];
  __shared__ uint32_t sMw[4][4];
  __shared__ int sQBad[4];

  if (tid < 4) sQBad[tid] = 0;
  __syncthreads();

  if (warp < nqValid) {
    const float* qp = q96 + (sh * (size_t)nq + (size_t)qb) * (2 * D_HEAD);
    for (int d = lane; d < 2 * D_HEAD; d += 32) {
      const float v = __ldg(qp + d);
      sQ[warp][d] = v;
      if (!isfinite(v)) atomicOr(&sQBad[warp], 1);
    }
  }
  __syncthreads();

  const float* kHead = k96 + sh * (size_t)nk * (2 * D_HEAD);
  for (int kb = tid; kb < nk; kb += 128) {
    if (kLiveCnt[kb] == 0) {
      for (int q = 0; q < nqValid; ++q) sSc[q][kb] = -INFINITY;
      continue;
    }
    const float* kp = kHead + (size_t)kb * (2 * D_HEAD);
    float dMean[4] = {0.f, 0.f, 0.f, 0.f};
    float dStd[4] = {0.f, 0.f, 0.f, 0.f};
    bool kBad = false;
    for (int d = 0; d < D_HEAD; ++d) {
      const float km = __ldg(kp + d);
      const float ks = __ldg(kp + D_HEAD + d);
      if (!isfinite(km) || !isfinite(ks)) kBad = true;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        if (q < nqValid) {
          dMean[q] = fmaf(sQ[q][d], km, dMean[q]);
          dStd[q] = fmaf(sQ[q][D_HEAD + d], ks, dStd[q]);
        }
      }
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if (q < nqValid) {
        const float bmx = __ldg(bMax + ((size_t)h * (size_t)nq + (size_t)(qb0 + q)) * (size_t)nk + (size_t)kb);
        sSc[q][kb] = kBad ? nanf("") : (dMean[q] + 1.5f * dStd[q] + bmx);
      }
    }
  }
  __syncthreads();

  if (warp >= nqValid) return;

  const bool bypass = (headBypass[sh] != 0) || (sQBad[warp] != 0);
  float* mySc = sSc[warp];
  float sumSel = 0.f;
  float maxSel = -INFINITY;
  int nLiveBlks = 0;
  bool anyNonFinite = bypass;

  for (int kb = lane; kb < nk; kb += 32) {
    if (kLiveCnt[kb] == 0) continue;
    ++nLiveBlks;
    const float sc = mySc[kb];
    if (!isfinite(sc)) anyNonFinite = true;
    else {
      sumSel += sc;
      maxSel = fmaxf(maxSel, sc);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    sumSel += __shfl_xor_sync(0xffffffffu, sumSel, o);
    maxSel = fmaxf(maxSel, __shfl_xor_sync(0xffffffffu, maxSel, o));
    nLiveBlks += __shfl_xor_sync(0xffffffffu, nLiveBlks, o);
  }
  anyNonFinite = (__any_sync(0xffffffffu, anyNonFinite) != 0);

  const size_t rowId = sh * (size_t)nq + (size_t)qb;
  if (nLiveBlks == 0) {
    if (lane == 0) {
      fineMask[rowId * 2 + 0] = 0ull;
      fineMask[rowId * 2 + 1] = 0ull;
      fineCntOut[rowId] = 0;
      coarseCntOut[rowId] = 0;
    }
    return;
  }

  const float meanSel = sumSel / (float)nLiveBlks;
  const float thr = meanSel + log1pf(fmaxf(maxSel - meanSel, 0.f));
  const bool readAll = anyNonFinite || !isfinite(thr);

  const int nWords = (nk + 31) >> 5;
  uint32_t* myMw = sMw[warp];
  int fineCnt = 0;
  for (int w = 0; w < 4; ++w) {
    if (w < nWords) {
      const int kb = w * 32 + lane;
      const bool live = (kb < nk) && (kLiveCnt[kb] > 0);
      const bool isDiag = (diag > 0) && (kb == 2 * qb || kb == 2 * qb + 1);
      const bool pick = live && (readAll || isDiag || mySc[kb] >= thr);
      const uint32_t bits = __ballot_sync(0xffffffffu, pick);
      if (lane == 0) myMw[w] = bits;
      fineCnt += __popc(bits);
    } else if (lane == 0) {
      myMw[w] = 0u;
    }
  }
  __syncwarp();

  const int targetMin = min(minK, nLiveBlks);
  while (fineCnt < targetMin) {
    float bestV = -INFINITY;
    int bestKb = -1;
    for (int w = 0; w < nWords; ++w) {
      const int kb = w * 32 + lane;
      if (kb < nk && kLiveCnt[kb] > 0 && (((myMw[w] >> lane) & 1u) == 0u)) {
        const float v = mySc[kb];
        if (v > bestV || bestKb < 0) {
          bestV = v;
          bestKb = kb;
        }
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bestV, o);
      const int okb = __shfl_xor_sync(0xffffffffu, bestKb, o);
      if (okb >= 0 && (bestKb < 0 || ov > bestV || (ov == bestV && okb < bestKb))) {
        bestV = ov;
        bestKb = okb;
      }
    }
    if (bestKb < 0) break;
    if (lane == 0) myMw[bestKb >> 5] |= (1u << (bestKb & 31));
    __syncwarp();
    ++fineCnt;
  }

  // Promote all remaining live blocks if coarse remainder is <= 2 blocks (avoid coarse pass overhead).
  if (fineCnt >= nLiveBlks - 2) {
    for (int w = 0; w < nWords; ++w) {
      const int kb = w * 32 + lane;
      const uint32_t bits = __ballot_sync(0xffffffffu, (kb < nk) && (kLiveCnt[kb] > 0));
      if (lane == 0) myMw[w] = bits;
    }
    __syncwarp();
    fineCnt = nLiveBlks;
  }

  if (lane == 0) {
    fineMask[rowId * 2 + 0] = (uint64_t)myMw[0] | ((uint64_t)myMw[1] << 32);
    fineMask[rowId * 2 + 1] = (uint64_t)myMw[2] | ((uint64_t)myMw[3] << 32);
    uint8_t* fDst = fineList + rowId * (size_t)nk;
    uint8_t* cDst = coarseList + rowId * (size_t)nk;
    int fPos = 0, cPos = 0;
    for (int kb = 0; kb < nk; ++kb) {
      if (kLiveCnt[kb] == 0) continue;
      if ((myMw[kb >> 5] >> (kb & 31)) & 1u) fDst[fPos++] = (uint8_t)kb;
      else cDst[cPos++] = (uint8_t)kb;
    }
    fineCntOut[rowId] = (uint16_t)fPos;
    coarseCntOut[rowId] = (uint16_t)cPos;
  }
#else
  (void)q96; (void)k96; (void)bMax; (void)kLiveCnt; (void)headBypass;
  (void)fineMask; (void)fineCntOut; (void)fineList; (void)coarseCntOut; (void)coarseList;
  (void)heads; (void)nq; (void)nk; (void)minK; (void)diag;
  __trap();
#endif
}

// ============================================================================
// 5a. Hopper sm_90a Exact-Partition Sparse+Coarse Attention (WGMMA m64n32k16/m64n16k16)
// ============================================================================
__global__ void __launch_bounds__(128, 4)
tokSpAttn48Sm90K(const half* __restrict__ qkvg, const float* __restrict__ qBias,
                 const float* __restrict__ bias, const float* __restrict__ bRowMean,
                 const half* __restrict__ kMeanH, const half* __restrict__ vMeanH,
                 const uint32_t* __restrict__ kValidBits, const uint8_t* __restrict__ kLiveCnt,
                 const uint16_t* __restrict__ fineCntArr, const uint8_t* __restrict__ fineListArr,
                 const uint16_t* __restrict__ coarseCntArr, const uint8_t* __restrict__ coarseListArr,
                 half* __restrict__ out, int T, int heads, int nq, int nk) {
#if LF_BE2_TOKSP_SM90
  // Stage SMEM layout (14,336 B per stage = 14 x 1024 B):
  //   [0..2047]      K32: 32 x 32 halves (SW64)
  //   [2048..3071]   K16: 32 x 16 halves (SW32)
  //   [3072..5119]   V32: 32 x 32 halves (SW64)
  //   [5120..6143]   V16: 32 x 16 halves (SW32)
  //   [6144..14335]  Bs:  64 x 32 floats (8,192 B, XOR-swizzled)
  constexpr size_t OFF_K32 = 0;
  constexpr size_t OFF_K16 = 2048;
  constexpr size_t OFF_V32 = 3072;
  constexpr size_t OFF_V16 = 5120;
  constexpr size_t OFF_BS  = 6144;
  constexpr size_t STAGE_BYTES = 14336;

  extern __shared__ __align__(1024) unsigned char smemRaw[];
  uint8_t* smAll = smemRaw + 2 * STAGE_BYTES;

  const int qt = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int s = (int)blockIdx.z;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int qBase = qt * BQ;
  const int r0 = warp * 16 + g, r1 = r0 + 8;
  const int gr0 = qBase + r0, gr1 = qBase + r1;
  const size_t D = (size_t)heads * (size_t)D_HEAD;
  const size_t W4 = 4u * D;
  const size_t sh = (size_t)s * (size_t)heads + (size_t)h;
  const size_t rowId = sh * (size_t)nq + (size_t)qt;

  const int nFine = (int)fineCntArr[rowId];
  const int nCoarse = (int)coarseCntArr[rowId];
  const int nCoarseSteps = (nCoarse + BN - 1) >> 5;
  const int totalSteps = nFine + nCoarseSteps;
  const uint8_t* fList = fineListArr + rowId * (size_t)nk;
  const uint8_t* cList = coarseListArr + rowId * (size_t)nk;

  const half* base = qkvg + (size_t)s * (size_t)T * W4 + (size_t)h * (size_t)D_HEAD;
  const float* biasHead = bias + (size_t)h * (size_t)T * (size_t)T;
  const float* bMeanHead = bRowMean + (size_t)h * (size_t)T * (size_t)nk;
  const half* kMeanHead = kMeanH + sh * (size_t)nk * (size_t)D_HEAD;
  const half* vMeanHead = vMeanH + sh * (size_t)nk * (size_t)D_HEAD;

  // Load Q directly into WGMMA A-operand registers.
  const float qs = rsqrtf((float)D_HEAD) * LOG2E;
  auto packCl2 = [&](float a, float b) -> uint32_t { return pack2(clProp(a), clProp(b)); };
  uint32_t qa[3][4];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    const int e = ks * 16 + tig * 2;
    const float2 qb0 = __ldg(reinterpret_cast<const float2*>(qBias + h * D_HEAD + e));
    const float2 qb1 = __ldg(reinterpret_cast<const float2*>(qBias + h * D_HEAD + e + 8));
    if (gr0 < T) {
      const half* qp0 = base + (size_t)gr0 * W4 + e;
      const float2 q00 = __half22float2(__ldg(reinterpret_cast<const half2*>(qp0)));
      const float2 q01 = __half22float2(__ldg(reinterpret_cast<const half2*>(qp0 + 8)));
      qa[ks][0] = packCl2((q00.x + qb0.x) * qs, (q00.y + qb0.y) * qs);
      qa[ks][2] = packCl2((q01.x + qb1.x) * qs, (q01.y + qb1.y) * qs);
    } else {
      qa[ks][0] = 0u; qa[ks][2] = 0u;
    }
    if (gr1 < T) {
      const half* qp1 = base + (size_t)gr1 * W4 + e;
      const float2 q10 = __half22float2(__ldg(reinterpret_cast<const half2*>(qp1)));
      const float2 q11 = __half22float2(__ldg(reinterpret_cast<const half2*>(qp1 + 8)));
      qa[ks][1] = packCl2((q10.x + qb0.x) * qs, (q10.y + qb0.y) * qs);
      qa[ks][3] = packCl2((q11.x + qb1.x) * qs, (q11.y + qb1.y) * qs);
    } else {
      qa[ks][1] = 0u; qa[ks][3] = 0u;
    }
  }

  const bool biasAligned4 = ((T & 3) == 0) && ((((uintptr_t)bias) & 15u) == 0u);

  auto issueStage = [&](int st, int step) {
    uint8_t* stPtr = smemRaw + st * STAGE_BYTES;
    half* K32 = reinterpret_cast<half*>(stPtr + OFF_K32);
    half* K16 = reinterpret_cast<half*>(stPtr + OFF_K16);
    half* V32 = reinterpret_cast<half*>(stPtr + OFF_V32);
    half* V16 = reinterpret_cast<half*>(stPtr + OFF_V16);
    float* Bs = reinterpret_cast<float*>(stPtr + OFF_BS);
    uint8_t* sm = smAll + st * BN;

    const bool isFine = (step < nFine);
    if (isFine) {
      const int kb = (int)fList[step];
      const int k0 = kb * BN;
      const uint32_t vmask = kValidBits[kb];
      {
        const int key = tid >> 2;
        const int c16 = tid & 3;
        const int c = c16 * 8;
        const bool live = ((vmask >> key) & 1u) != 0;
        if (c16 == 0) sm[key] = live ? 1u : 0u;
        const half* kv = base + (size_t)(live ? (k0 + key) : 0) * W4 + c;
        const int swOff32 = key * 32 + ((c16 ^ ((key >> 1) & 3)) * 8);
        cpAsync16(K32 + swOff32, kv + D, live);
        cpAsync16(V32 + swOff32, kv + 2 * D, live);
      }
      {
        const int t2 = tid & 63;
        const int key = t2 >> 1;
        const int c16 = t2 & 1;
        const int c = 32 + c16 * 8;
        const bool live = ((vmask >> key) & 1u) != 0;
        const half* kv = base + (size_t)(live ? (k0 + key) : 0) * W4 + c;
        const int swOff16 = key * 16 + ((c16 ^ ((key >> 2) & 1)) * 8);
        if (tid < 64) cpAsync16(K16 + swOff16, kv + D, live);
        else          cpAsync16(V16 + swOff16, kv + 2 * D, live);
      }
      if (biasAligned4) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const int p = m * 128 + tid;
          const int row = p >> 3;
          const int col = (p & 7) * 4;
          const int colSwz = col ^ ((row & 3) * 8);
          const int gr = qBase + row;
          const bool live4 = (gr < T) && (k0 + col < T);
          const float* src = biasHead + (size_t)(live4 ? gr : 0) * (size_t)T + (size_t)(live4 ? (k0 + col) : 0);
          cpAsync16(Bs + row * BN + colSwz, src, live4);
        }
      } else {
#pragma unroll
        for (int m = 0; m < 16; ++m) {
          const int p = m * 128 + tid;
          const int row = p >> 5;
          const int col = p & 31;
          const int colSwz = col ^ ((row & 3) * 8);
          const int gr = qBase + row;
          const bool live1 = (gr < T) && (k0 + col < T);
          Bs[row * BN + colSwz] = live1 ? __ldg(biasHead + (size_t)gr * (size_t)T + (size_t)(k0 + col)) : 0.f;
        }
      }
    } else {
      const int c0 = (step - nFine) * BN;
      {
        const int key = tid >> 2;
        const int c16 = tid & 3;
        const int c = c16 * 8;
        const int cIdx = c0 + key;
        const bool live = (cIdx < nCoarse);
        if (c16 == 0) sm[key] = live ? 1u : 0u;
        const int kb = live ? (int)cList[cIdx] : 0;
        const int swOff32 = key * 32 + ((c16 ^ ((key >> 1) & 3)) * 8);
        cpAsync16(K32 + swOff32, kMeanHead + (size_t)kb * (size_t)D_HEAD + c, live);
        cpAsync16(V32 + swOff32, vMeanHead + (size_t)kb * (size_t)D_HEAD + c, live);
      }
      {
        const int t2 = tid & 63;
        const int key = t2 >> 1;
        const int c16 = t2 & 1;
        const int c = 32 + c16 * 8;
        const int cIdx = c0 + key;
        const bool live = (cIdx < nCoarse);
        const int kb = live ? (int)cList[cIdx] : 0;
        const int swOff16 = key * 16 + ((c16 ^ ((key >> 2) & 1)) * 8);
        if (tid < 64) cpAsync16(K16 + swOff16, kMeanHead + (size_t)kb * (size_t)D_HEAD + c, live);
        else          cpAsync16(V16 + swOff16, vMeanHead + (size_t)kb * (size_t)D_HEAD + c, live);
      }
#pragma unroll
      for (int m = 0; m < 16; ++m) {
        const int p = m * 128 + tid;
        const int row = p >> 5;
        const int col = p & 31;
        const int colSwz = col ^ ((row & 3) * 8);
        const int gr = qBase + row;
        const int cIdx = c0 + col;
        if (gr < T && cIdx < nCoarse) {
          const int kb = (int)cList[cIdx];
          const int cnt = (int)kLiveCnt[kb];
          const float bm = __ldg(bMeanHead + (size_t)gr * (size_t)nk + (size_t)kb);
          Bs[row * BN + colSwz] = bm * LOG2E + log2f((float)cnt);
        } else {
          Bs[row * BN + colSwz] = 0.f;
        }
      }
    }
    cpCommit();
  };

  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  float o0[16] = {};
  float o1[8] = {};

  if (totalSteps > 0) {
    issueStage(0, 0);
    cpWait<0>();
    fenceProxyAsync();
    __syncthreads();
  }

  const int bXor = (g & 3) * 8;
  const uint32_t suBase = su(smemRaw);

  for (int step = 0; step < totalSteps; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    if (step + 1 < totalSteps) issueStage(nxt, step + 1);

    const uint32_t stRel = (uint32_t)(cur * STAGE_BYTES);
    const uint8_t* sm = smAll + cur * BN;
    const float* Bs = reinterpret_cast<const float*>(smemRaw + stRel + OFF_BS);
    const bool isFine = (step < nFine);

    float sv[16];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int nkey = nt * 8 + tig * 2;
      const uint8_t mLo = sm[nkey], mHi = sm[nkey + 1];
      const int cSwz = nkey ^ bXor;
      const float2 b0 = *reinterpret_cast<const float2*>(Bs + r0 * BN + cSwz);
      const float2 b1 = *reinterpret_cast<const float2*>(Bs + r1 * BN + cSwz);
      const float s0x = isFine ? (b0.x * LOG2E) : b0.x;
      const float s0y = isFine ? (b0.y * LOG2E) : b0.y;
      const float s1x = isFine ? (b1.x * LOG2E) : b1.x;
      const float s1y = isFine ? (b1.y * LOG2E) : b1.y;
      sv[4 * nt + 0] = mLo ? s0x : -INFINITY;
      sv[4 * nt + 1] = mHi ? s0y : -INFINITY;
      sv[4 * nt + 2] = mLo ? s1x : -INFINITY;
      sv[4 * nt + 3] = mHi ? s1y : -INFINITY;
    }

    const uint64_t kDesc0 = desc64(suBase + stRel + (uint32_t)OFF_K32);
    const uint64_t kDesc1 = kDesc0 + 2ull;
    const uint64_t kDesc2 = desc32(suBase + stRel + (uint32_t)OFF_K16);
    fenceF(sv);
    wgFence();
    mmaS32_F(sv, qa[0], kDesc0);
    mmaS32_F(sv, qa[1], kDesc1);
    mmaS32_F(sv, qa[2], kDesc2);
    wgCommit();
    wgWait0();
    fenceF(sv);

    float nm0 = m0, nm1 = m1;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      nm0 = nanMaxf(nm0, nanMaxf(sv[4 * nt + 0], sv[4 * nt + 1]));
      nm1 = nanMaxf(nm1, nanMaxf(sv[4 * nt + 2], sv[4 * nt + 3]));
    }
    nm0 = nanMaxf(nm0, __shfl_xor_sync(0xffffffffu, nm0, 1));
    nm0 = nanMaxf(nm0, __shfl_xor_sync(0xffffffffu, nm0, 2));
    nm1 = nanMaxf(nm1, __shfl_xor_sync(0xffffffffu, nm1, 1));
    nm1 = nanMaxf(nm1, __shfl_xor_sync(0xffffffffu, nm1, 2));

    if (step > 0) {
      const float f0 = (nm0 == -INFINITY || m0 == -INFINITY) ? 0.f : exp2f(m0 - nm0);
      const float f1 = (nm1 == -INFINITY || m1 == -INFINITY) ? 0.f : exp2f(m1 - nm1);
      l0 *= f0;
      l1 *= f1;
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        o0[4 * et + 0] *= f0; o0[4 * et + 1] *= f0;
        o0[4 * et + 2] *= f1; o0[4 * et + 3] *= f1;
      }
#pragma unroll
      for (int et = 0; et < 2; ++et) {
        o1[4 * et + 0] *= f0; o1[4 * et + 1] *= f0;
        o1[4 * et + 2] *= f1; o1[4 * et + 3] *= f1;
      }
    }
    m0 = nm0;
    m1 = nm1;

    float s0 = 0.f, s1 = 0.f;
    uint32_t P0[4], P1[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float p0 = (sv[4 * nt + 0] == -INFINITY) ? 0.f : exp2f(sv[4 * nt + 0] - m0);
      const float p1 = (sv[4 * nt + 1] == -INFINITY) ? 0.f : exp2f(sv[4 * nt + 1] - m0);
      const float p2 = (sv[4 * nt + 2] == -INFINITY) ? 0.f : exp2f(sv[4 * nt + 2] - m1);
      const float p3 = (sv[4 * nt + 3] == -INFINITY) ? 0.f : exp2f(sv[4 * nt + 3] - m1);
      s0 += p0 + p1;
      s1 += p2 + p3;
      const uint32_t u0 = pack2(p0, p1);
      const uint32_t u1 = pack2(p2, p3);
      if (nt < 2) {
        P0[2 * nt + 0] = u0;
        P0[2 * nt + 1] = u1;
      } else {
        P1[2 * (nt - 2) + 0] = u0;
        P1[2 * (nt - 2) + 1] = u1;
      }
    }
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
    l0 += s0;
    l1 += s1;

    const uint64_t vDesc0 = desc64(suBase + stRel + (uint32_t)OFF_V32);
    const uint64_t vDesc1 = desc32(suBase + stRel + (uint32_t)OFF_V16);
    fenceR(P0); fenceR(P1);
    fenceF(o0); fenceF(o1);
    wgFence();
    mmaO32_F(o0, P0, vDesc0);
    mmaO16_F(o1, P0, vDesc1);
    mmaO32_F(o0, P1, vDesc0 + 64ull);
    mmaO16_F(o1, P1, vDesc1 + 32ull);
    wgCommit();
    wgWait0();
    fenceF(o0); fenceF(o1);

    if (step + 1 < totalSteps) {
      cpWait<0>();
      fenceProxyAsync();
      __syncthreads();
    }
  }

  const float inv0 = (l0 == 0.f) ? 0.f : (1.f / l0);
  const float inv1 = (l1 == 0.f) ? 0.f : (1.f / l1);
  if (gr0 < T) {
    const half* gp0 = base + (size_t)gr0 * W4 + 3u * D;
    half* out0 = out + ((size_t)s * (size_t)T + (size_t)gr0) * D + (size_t)h * (size_t)D_HEAD;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float* op = (et < 4) ? (o0 + 4 * et) : (o1 + 4 * (et - 4));
      const float2 g0 = __half22float2(__ldg(reinterpret_cast<const half2*>(gp0 + e)));
      *reinterpret_cast<half2*>(out0 + e) =
          __floats2half2_rn(clProp((op[0] * inv0) * fastSigm(g0.x)),
                            clProp((op[1] * inv0) * fastSigm(g0.y)));
    }
  }
  if (gr1 < T) {
    const half* gp1 = base + (size_t)gr1 * W4 + 3u * D;
    half* out1 = out + ((size_t)s * (size_t)T + (size_t)gr1) * D + (size_t)h * (size_t)D_HEAD;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float* op = (et < 4) ? (o0 + 4 * et) : (o1 + 4 * (et - 4));
      const float2 g1 = __half22float2(__ldg(reinterpret_cast<const half2*>(gp1 + e)));
      *reinterpret_cast<half2*>(out1 + e) =
          __floats2half2_rn(clProp((op[2] * inv1) * fastSigm(g1.x)),
                            clProp((op[3] * inv1) * fastSigm(g1.y)));
    }
  }
#else
  (void)qkvg; (void)qBias; (void)bias; (void)bRowMean; (void)kMeanH; (void)vMeanH;
  (void)kValidBits; (void)kLiveCnt; (void)fineCntArr; (void)fineListArr;
  (void)coarseCntArr; (void)coarseListArr; (void)out;
  (void)T; (void)heads; (void)nq; (void)nk;
  __trap();
#endif
}

// ============================================================================
// 5b. Ampere sm_80 Exact-Partition Sparse+Coarse Attention (mma.sync.m16n8k16 + cp.async)
// ============================================================================
__global__ void __launch_bounds__(128, 2)
tokSpAttn48Sm80K(const half* __restrict__ qkvg, const float* __restrict__ qBias,
                 const float* __restrict__ bias, const float* __restrict__ bRowMean,
                 const half* __restrict__ kMeanH, const half* __restrict__ vMeanH,
                 const uint32_t* __restrict__ kValidBits, const uint8_t* __restrict__ kLiveCnt,
                 const uint16_t* __restrict__ fineCntArr, const uint8_t* __restrict__ fineListArr,
                 const uint16_t* __restrict__ coarseCntArr, const uint8_t* __restrict__ coarseListArr,
                 half* __restrict__ out, int T, int heads, int nq, int nk) {
#if LF_BE2_TOKSP_SM80
  constexpr int LD = 56;

  extern __shared__ __align__(16) unsigned char smemRaw[];
  half* KsAll = reinterpret_cast<half*>(smemRaw);
  half* VsAll = KsAll + 2 * BN * LD;
  float* BsAll = reinterpret_cast<float*>(VsAll + 2 * BN * LD);
  uint8_t* smAll = reinterpret_cast<uint8_t*>(BsAll + 2 * BQ * BN);

  const int qt = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int s = (int)blockIdx.z;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int qBase = qt * BQ;
  const int r0 = warp * 16 + g, r1 = r0 + 8;
  const int gr0 = qBase + r0, gr1 = qBase + r1;
  const size_t D = (size_t)heads * (size_t)D_HEAD;
  const size_t W4 = 4u * D;
  const size_t sh = (size_t)s * (size_t)heads + (size_t)h;
  const size_t rowId = sh * (size_t)nq + (size_t)qt;

  const int nFine = (int)fineCntArr[rowId];
  const int nCoarse = (int)coarseCntArr[rowId];
  const int nCoarseSteps = (nCoarse + BN - 1) >> 5;
  const int totalSteps = nFine + nCoarseSteps;
  const uint8_t* fList = fineListArr + rowId * (size_t)nk;
  const uint8_t* cList = coarseListArr + rowId * (size_t)nk;

  const half* base = qkvg + (size_t)s * (size_t)T * W4 + (size_t)h * (size_t)D_HEAD;
  const float* biasHead = bias + (size_t)h * (size_t)T * (size_t)T;
  const float* bMeanHead = bRowMean + (size_t)h * (size_t)T * (size_t)nk;
  const half* kMeanHead = kMeanH + sh * (size_t)nk * (size_t)D_HEAD;
  const half* vMeanHead = vMeanH + sh * (size_t)nk * (size_t)D_HEAD;

  const float qs = rsqrtf((float)D_HEAD) * LOG2E;
  auto packCl2 = [&](float a, float b) -> uint32_t { return pack2(clProp(a), clProp(b)); };

  uint32_t qa[3][4];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    const int e = ks * 16 + tig * 2;
    const float2 qb0 = __ldg(reinterpret_cast<const float2*>(qBias + h * D_HEAD + e));
    const float2 qb1 = __ldg(reinterpret_cast<const float2*>(qBias + h * D_HEAD + e + 8));
    if (gr0 < T) {
      const half* qp0 = base + (size_t)gr0 * W4 + e;
      const float2 q00 = __half22float2(__ldg(reinterpret_cast<const half2*>(qp0)));
      const float2 q01 = __half22float2(__ldg(reinterpret_cast<const half2*>(qp0 + 8)));
      qa[ks][0] = packCl2((q00.x + qb0.x) * qs, (q00.y + qb0.y) * qs);
      qa[ks][2] = packCl2((q01.x + qb1.x) * qs, (q01.y + qb1.y) * qs);
    } else {
      qa[ks][0] = 0u; qa[ks][2] = 0u;
    }
    if (gr1 < T) {
      const half* qp1 = base + (size_t)gr1 * W4 + e;
      const float2 q10 = __half22float2(__ldg(reinterpret_cast<const half2*>(qp1)));
      const float2 q11 = __half22float2(__ldg(reinterpret_cast<const half2*>(qp1 + 8)));
      qa[ks][1] = packCl2((q10.x + qb0.x) * qs, (q10.y + qb0.y) * qs);
      qa[ks][3] = packCl2((q11.x + qb1.x) * qs, (q11.y + qb1.y) * qs);
    } else {
      qa[ks][1] = 0u; qa[ks][3] = 0u;
    }
  }

  const bool biasAligned4 = ((T & 3) == 0) && ((((uintptr_t)bias) & 15u) == 0u);

  auto issueStage = [&](int st, int step) {
    half* Ks = KsAll + st * BN * LD;
    half* Vs = VsAll + st * BN * LD;
    float* Bs = BsAll + st * BQ * BN;
    uint8_t* sm = smAll + st * BN;

    const bool isFine = (step < nFine);
    if (isFine) {
      const int kb = (int)fList[step];
      const int k0 = kb * BN;
      const uint32_t vmask = kValidBits[kb];
      const int kj = tid >> 2;
      const int c = (tid & 3) * 8;
      const bool live = ((vmask >> kj) & 1u) != 0;
      if (c == 0) sm[kj] = live ? 1u : 0u;
      const half* kv = base + (size_t)(live ? (k0 + kj) : 0) * W4 + c;
      cpAsync16(Ks + kj * LD + c, kv + D, live);
      cpAsync16(Vs + kj * LD + c, kv + 2 * D, live);
      const bool isK = (tig < 2);
      const int off = isK ? 32 : 16;
      cpAsync16((isK ? Ks : Vs) + kj * LD + c + off, kv + (isK ? D : 2 * D) + off, live);

      if (biasAligned4) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const int p = m * 128 + tid;
          const int row = p >> 3;
          const int col = (p & 7) * 4;
          const int colSwz = col ^ ((row & 3) * 8);
          const int gr = qBase + row;
          const bool live4 = (gr < T) && (k0 + col < T);
          const float* src = biasHead + (size_t)(live4 ? gr : 0) * (size_t)T + (size_t)(live4 ? (k0 + col) : 0);
          cpAsync16(Bs + row * BN + colSwz, src, live4);
        }
      } else {
#pragma unroll
        for (int m = 0; m < 16; ++m) {
          const int p = m * 128 + tid;
          const int row = p >> 5;
          const int col = p & 31;
          const int colSwz = col ^ ((row & 3) * 8);
          const int gr = qBase + row;
          const bool live1 = (gr < T) && (k0 + col < T);
          Bs[row * BN + colSwz] = live1 ? __ldg(biasHead + (size_t)gr * (size_t)T + (size_t)(k0 + col)) : 0.f;
        }
      }
    } else {
      const int c0 = (step - nFine) * BN;
      const int kj = tid >> 2;
      const int c = (tid & 3) * 8;
      const int cIdx = c0 + kj;
      const bool live = (cIdx < nCoarse);
      if (c == 0) sm[kj] = live ? 1u : 0u;
      const int kb = live ? (int)cList[cIdx] : 0;
      const half* kmPtr = kMeanHead + (size_t)kb * (size_t)D_HEAD + c;
      const half* vmPtr = vMeanHead + (size_t)kb * (size_t)D_HEAD + c;
      cpAsync16(Ks + kj * LD + c, kmPtr, live);
      cpAsync16(Vs + kj * LD + c, vmPtr, live);
      const bool isK = (tig < 2);
      const int off = isK ? 32 : 16;
      cpAsync16((isK ? Ks : Vs) + kj * LD + c + off, (isK ? kmPtr : vmPtr) + off, live);

#pragma unroll
      for (int m = 0; m < 16; ++m) {
        const int p = m * 128 + tid;
        const int row = p >> 5;
        const int col = p & 31;
        const int colSwz = col ^ ((row & 3) * 8);
        const int gr = qBase + row;
        const int bi = c0 + col;
        if (gr < T && bi < nCoarse) {
          const int kbCol = (int)cList[bi];
          const int cnt = (int)kLiveCnt[kbCol];
          const float bm = __ldg(bMeanHead + (size_t)gr * (size_t)nk + (size_t)kbCol);
          Bs[row * BN + colSwz] = bm * LOG2E + log2f((float)cnt);
        } else {
          Bs[row * BN + colSwz] = 0.f;
        }
      }
    }
    cpCommit();
  };

  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  float o[6][4] = {};

  if (totalSteps > 0) {
    issueStage(0, 0);
    cpWait<0>();
    __syncthreads();
  }

  const int bXor = (g & 3) * 8;
  const int br0 = warp * 16 + g, br1 = br0 + 8;

  for (int step = 0; step < totalSteps; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    if (step + 1 < totalSteps) issueStage(nxt, step + 1);

    const half* Ks = KsAll + cur * BN * LD;
    const half* Vs = VsAll + cur * BN * LD;
    const uint8_t* sm = smAll + cur * BN;
    const float* Bs = BsAll + cur * BQ * BN;
    const bool isFine = (step < nFine);

    float sv[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int nkey = nt * 8 + tig * 2;
      const uint8_t mLo = sm[nkey], mHi = sm[nkey + 1];
      const int cSwz = nkey ^ bXor;
      const float2 b0 = *reinterpret_cast<const float2*>(Bs + br0 * BN + cSwz);
      const float2 b1 = *reinterpret_cast<const float2*>(Bs + br1 * BN + cSwz);
      const float s0x = isFine ? (b0.x * LOG2E) : b0.x;
      const float s0y = isFine ? (b0.y * LOG2E) : b0.y;
      const float s1x = isFine ? (b1.x * LOG2E) : b1.x;
      const float s1y = isFine ? (b1.y * LOG2E) : b1.y;
      sv[nt][0] = mLo ? s0x : -INFINITY;
      sv[nt][1] = mHi ? s0y : -INFINITY;
      sv[nt][2] = mLo ? s1x : -INFINITY;
      sv[nt][3] = mHi ? s1y : -INFINITY;
    }

#pragma unroll
    for (int t = 0; t < 2; ++t) {
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        uint32_t kb[4];
        ldsm4(kb, Ks + (t * 16 + (lane >> 4) * 8 + (lane & 7)) * LD + ks * 16 + ((lane >> 3) & 1) * 8);
        mma16816(sv[2 * t],     qa[ks], kb[0], kb[1]);
        mma16816(sv[2 * t + 1], qa[ks], kb[2], kb[3]);
      }
    }

    float nm0 = m0, nm1 = m1;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      nm0 = nanMaxf(nm0, nanMaxf(sv[nt][0], sv[nt][1]));
      nm1 = nanMaxf(nm1, nanMaxf(sv[nt][2], sv[nt][3]));
    }
    nm0 = nanMaxf(nm0, __shfl_xor_sync(0xffffffffu, nm0, 1));
    nm0 = nanMaxf(nm0, __shfl_xor_sync(0xffffffffu, nm0, 2));
    nm1 = nanMaxf(nm1, __shfl_xor_sync(0xffffffffu, nm1, 1));
    nm1 = nanMaxf(nm1, __shfl_xor_sync(0xffffffffu, nm1, 2));

    if (step > 0) {
      const float f0 = (nm0 == -INFINITY || m0 == -INFINITY) ? 0.f : exp2f(m0 - nm0);
      const float f1 = (nm1 == -INFINITY || m1 == -INFINITY) ? 0.f : exp2f(m1 - nm1);
      l0 *= f0;
      l1 *= f1;
#pragma unroll
      for (int et = 0; et < 6; ++et) {
        o[et][0] *= f0; o[et][1] *= f0;
        o[et][2] *= f1; o[et][3] *= f1;
      }
    }
    m0 = nm0;
    m1 = nm1;

    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
#pragma unroll
      for (int s2 = 0; s2 < 2; ++s2) {
        const int nt = 2 * t + s2;
        sv[nt][0] = sv[nt][0] == -INFINITY ? 0.f : exp2f(sv[nt][0] - m0);
        sv[nt][1] = sv[nt][1] == -INFINITY ? 0.f : exp2f(sv[nt][1] - m0);
        sv[nt][2] = sv[nt][2] == -INFINITY ? 0.f : exp2f(sv[nt][2] - m1);
        sv[nt][3] = sv[nt][3] == -INFINITY ? 0.f : exp2f(sv[nt][3] - m1);
        s0 += sv[nt][0] + sv[nt][1];
        s1 += sv[nt][2] + sv[nt][3];
      }
      const uint32_t p0 = pack2(sv[2 * t][0], sv[2 * t][1]);
      const uint32_t p1 = pack2(sv[2 * t][2], sv[2 * t][3]);
      const uint32_t p2 = pack2(sv[2 * t + 1][0], sv[2 * t + 1][1]);
      const uint32_t p3 = pack2(sv[2 * t + 1][2], sv[2 * t + 1][3]);
      uint32_t* pa = reinterpret_cast<uint32_t*>(sv[t]);
      pa[0] = p0; pa[1] = p1; pa[2] = p2; pa[3] = p3;
    }
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
    l0 += s0;
    l1 += s1;

#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const uint32_t* pa = reinterpret_cast<const uint32_t*>(sv[t]);
#pragma unroll
      for (int eg = 0; eg < 3; ++eg) {
        uint32_t vb[4];
        ldsm4t(vb, Vs + (t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LD + eg * 16 + (lane >> 4) * 8);
        mma16816(o[2 * eg + 0], pa, vb[0], vb[1]);
        mma16816(o[2 * eg + 1], pa, vb[2], vb[3]);
      }
    }

    if (step + 1 < totalSteps) {
      cpWait<0>();
      __syncthreads();
    }
  }

  const float inv0 = (l0 == 0.f) ? 0.f : (1.f / l0);
  const float inv1 = (l1 == 0.f) ? 0.f : (1.f / l1);
  if (gr0 < T) {
    const half* gp0 = base + (size_t)gr0 * W4 + 3u * D;
    half* out0 = out + ((size_t)s * (size_t)T + (size_t)gr0) * D + (size_t)h * (size_t)D_HEAD;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 g0 = __half22float2(__ldg(reinterpret_cast<const half2*>(gp0 + e)));
      *reinterpret_cast<half2*>(out0 + e) =
          __floats2half2_rn(clProp((o[et][0] * inv0) * fastSigm(g0.x)),
                            clProp((o[et][1] * inv0) * fastSigm(g0.y)));
    }
  }
  if (gr1 < T) {
    const half* gp1 = base + (size_t)gr1 * W4 + 3u * D;
    half* out1 = out + ((size_t)s * (size_t)T + (size_t)gr1) * D + (size_t)h * (size_t)D_HEAD;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 g1 = __half22float2(__ldg(reinterpret_cast<const half2*>(gp1 + e)));
      *reinterpret_cast<half2*>(out1 + e) =
          __floats2half2_rn(clProp((o[et][2] * inv1) * fastSigm(g1.x)),
                            clProp((o[et][3] * inv1) * fastSigm(g1.y)));
    }
  }
#else
  (void)qkvg; (void)qBias; (void)bias; (void)bRowMean; (void)kMeanH; (void)vMeanH;
  (void)kValidBits; (void)kLiveCnt; (void)fineCntArr; (void)fineListArr;
  (void)coarseCntArr; (void)coarseListArr; (void)out;
  (void)T; (void)heads; (void)nq; (void)nk;
  __trap();
#endif
}

// ============================================================================
// 6. Host Readiness Probes & Public Entrypoints
// ============================================================================
namespace {

constexpr size_t smemBytes90() {
  return 2u * 14336u + 1024u;  // 29,696 B <= 48 KiB
}

constexpr size_t smemBytes80() {
  constexpr int LD = 56;
  const size_t kv = 2u * 2u * (size_t)BN * (size_t)LD * sizeof(half);
  const size_t bs = 2u * (size_t)BQ * (size_t)BN * sizeof(float);
  const size_t sm = 2u * (size_t)BN;
  return ((kv + bs + sm + 127u) / 128u) * 128u;  // ~30,848 B <= 48 KiB
}

constexpr uint8_t BIT_INIT = 0x80u;
constexpr uint8_t BIT_SM90 = 0x01u;
constexpr uint8_t BIT_SM80 = 0x02u;

struct StreamCaptureRelaxed {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  bool on = false;
  StreamCaptureRelaxed() {
    if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) on = true;
    else (void)cudaGetLastError();
  }
  ~StreamCaptureRelaxed() {
    if (on && cudaThreadExchangeStreamCaptureMode(&mode) != cudaSuccess) (void)cudaGetLastError();
  }
  StreamCaptureRelaxed(const StreamCaptureRelaxed&) = delete;
  StreamCaptureRelaxed& operator=(const StreamCaptureRelaxed&) = delete;
};

template <class K>
bool checkKernel(K fn, int minPtx, int maxPtx, size_t dynSmem, int cc, int optinSmem) {
  if (optinSmem < 0 || (size_t)optinSmem < dynSmem) return false;
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, fn) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (a.numRegs <= 4 || a.ptxVersion < minPtx || a.ptxVersion >= maxPtx ||
      a.binaryVersion < minPtx || a.binaryVersion > cc) {
    return false;
  }
  if ((size_t)optinSmem < dynSmem + a.sharedSizeBytes) return false;
  if ((size_t)a.maxDynamicSharedSizeBytes < dynSmem) {
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dynSmem) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  return true;
}

uint8_t readyMaskForDevice(int cc) {
  if (!(cc == 90 || (cc >= 80 && cc < 89))) return 0u;
  static std::atomic<uint8_t> cache[64]{};
  static std::mutex mu;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0u;
  }
  if (dev < 0 || dev >= 64) return 0u;

  uint8_t m = cache[dev].load(std::memory_order_acquire);
  if (m & BIT_INIT) return m;

  std::lock_guard<std::mutex> lock(mu);
  m = cache[dev].load(std::memory_order_relaxed);
  if (m & BIT_INIT) return m;

  uint8_t bits = BIT_INIT;
  StreamCaptureRelaxed relaxed;
  int optinSmem = 0;
  if (cudaDeviceGetAttribute(&optinSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    optinSmem = 0;
  }

  cudaFuncAttributes ap{}, ag{}, as{};
  const bool auxOk = (cudaFuncGetAttributes(&ap, poolQKVSpK) == cudaSuccess && ap.numRegs > 4 &&
                      cudaFuncGetAttributes(&ag, gramMsSplitK) == cudaSuccess && ag.numRegs > 4 &&
                      cudaFuncGetAttributes(&as, selectTilesSpK) == cudaSuccess && as.numRegs > 4);
  if (!auxOk) {
    (void)cudaGetLastError();
  } else if (cc == 90) {
    if (checkKernel(tokSpAttn48Sm90K, 90, 100, smemBytes90(), cc, optinSmem)) bits |= BIT_SM90;
  } else if (cc >= 80 && cc < 89) {
    if (checkKernel(tokSpAttn48Sm80K, 80, 89, smemBytes80(), cc, optinSmem)) bits |= BIT_SM80;
  }

  cache[dev].store(bits, std::memory_order_release);
  return bits;
}

}  // namespace

void freeFoldCache(FoldCache& fc) noexcept {
  if (fc.devBuf) {
    const cudaError_t err = cudaFree(fc.devBuf);
    if (err != cudaSuccess && cudaPeekAtLastError() == err) (void)cudaGetLastError();
  }
  fc = FoldCache{};
}

bool prepareFoldCache(FoldCache& fc, const float* tbias, const int* keyMask,
                      int T, int layers, int heads, int cc, cudaStream_t stream) {
  freeFoldCache(fc);
  const Policy& pol = policy();
  if (!tbias || !keyMask || layers <= 0 || !eligibleShape(T, heads, D_HEAD, pol)) return false;

  const uint8_t rmask = readyMaskForDevice(cc);
  if ((cc == 90 && !(rmask & BIT_SM90)) ||
      (cc >= 80 && cc < 89 && !(rmask & BIT_SM80)) ||
      !(cc == 90 || (cc >= 80 && cc < 89))) {
    return false;
  }

  const FoldCacheLayout lay = foldCacheLayout(layers, heads, T);
  if (lay.totalBytes == 0) return false;

  void* buf = nullptr;
  const cudaError_t merr = cudaMalloc(&buf, lay.totalBytes);
  if (merr != cudaSuccess) {
    if (cudaPeekAtLastError() == merr) (void)cudaGetLastError();
    return false;
  }

  uint8_t* raw = static_cast<uint8_t*>(buf);
  fc.T = T;
  fc.layers = layers;
  fc.heads = heads;
  fc.nq = numQTiles(T);
  fc.nk = numKTiles(T);
  fc.devBuf = buf;
  fc.devBytes = lay.totalBytes;
  fc.biasSrc = tbias;
  fc.kValidBits = reinterpret_cast<uint32_t*>(raw + lay.offKValidBits);
  fc.kLiveCnt = reinterpret_cast<uint8_t*>(raw + lay.offKLiveCnt);
  fc.totalLive = reinterpret_cast<int*>(raw + lay.offTotalLive);
  fc.bMax = reinterpret_cast<float*>(raw + lay.offBMax);
  fc.bRowMean = reinterpret_cast<float*>(raw + lay.offBRowMean);

  prepKeyMaskK<<<1, 128, 0, stream>>>(keyMask, fc.kValidBits, fc.kLiveCnt, fc.totalLive, T, fc.nk);
  if (cudaGetLastError() != cudaSuccess) {
    (void)cudaStreamSynchronize(stream);
    freeFoldCache(fc);
    return false;
  }
  prepBiasStatsK<<<dim3((unsigned)fc.nk, (unsigned)(heads * fc.nq), (unsigned)layers), 128, 0, stream>>>(
      tbias, fc.kValidBits, fc.kLiveCnt, fc.bMax, fc.bRowMean, T, heads, fc.nq, fc.nk);
  if (cudaGetLastError() != cudaSuccess) {
    (void)cudaStreamSynchronize(stream);
    freeFoldCache(fc);
    return false;
  }
  centerBMaxK<<<dim3((unsigned)fc.nq, (unsigned)heads, (unsigned)layers), 32, 0, stream>>>(
      fc.bMax, fc.kLiveCnt, heads, fc.nq, fc.nk);
  if (cudaGetLastError() != cudaSuccess) {
    (void)cudaStreamSynchronize(stream);
    freeFoldCache(fc);
    return false;
  }
  fc.ready = true;
  return true;
}

bool launchToken48(const FoldCache& fc, int layer, const half* qkvg, const float* qBias,
                   const float* bias, const int* keyMask, half* out,
                   uint8_t* stepScratch, size_t stepScratchBytesVal,
                   int T, int H, int S, int cc, cudaStream_t stream) {
  const Policy& pol = policy();
  if (!fc.ready || !fc.devBuf || layer < 0 || layer >= fc.layers) return false;
  if (!eligibleShape(T, H, D_HEAD, pol) || T != fc.T || H != fc.heads) return false;
  if (S <= 0 || S > 65535) return false;
  if (!qkvg || !qBias || !bias || !keyMask || !out || !stepScratch) return false;
  if ((((uintptr_t)qkvg) & 15u) != 0u || (((uintptr_t)qBias) & 7u) != 0u || (((uintptr_t)out) & 3u) != 0u) {
    return false;
  }
  const float* expectedBias = fc.biasSrc + (size_t)layer * (size_t)H * (size_t)T * (size_t)T;
  if (bias != expectedBias) return false;

  const StepScratchLayout sl = stepScratchLayout(S, T);
  if (sl.totalBytes == 0 || stepScratchBytesVal < sl.totalBytes) return false;

  const uint8_t rmask = readyMaskForDevice(cc);
  const bool useSm90 = (cc == 90) && ((rmask & BIT_SM90) != 0);
  const bool useSm80 = (cc >= 80 && cc < 89) && ((rmask & BIT_SM80) != 0);
  if (!useSm90 && !useSm80) return false;

  const int nq = fc.nq;
  const int nk = fc.nk;
  const size_t lhOff = (size_t)layer * (size_t)H;
  const float* layerBMax = fc.bMax + lhOff * (size_t)nq * (size_t)nk;
  const float* layerBRowMean = fc.bRowMean + lhOff * (size_t)T * (size_t)nk;

  float* q96 = reinterpret_cast<float*>(stepScratch + sl.offQ96);
  float* k96 = reinterpret_cast<float*>(stepScratch + sl.offK96);
  half* kMeanH = reinterpret_cast<half*>(stepScratch + sl.offKMeanH);
  half* vMeanH = reinterpret_cast<half*>(stepScratch + sl.offVMeanH);
  float* partGH = reinterpret_cast<float*>(stepScratch + sl.offPartGH);
  uint8_t* headBypass = stepScratch + sl.offHeadBypass;
  uint64_t* fineMask = reinterpret_cast<uint64_t*>(stepScratch + sl.offFineMask);
  uint16_t* fineCnt = reinterpret_cast<uint16_t*>(stepScratch + sl.offFineCnt);
  uint8_t* fineList = stepScratch + sl.offFineList;
  uint16_t* coarseCnt = reinterpret_cast<uint16_t*>(stepScratch + sl.offCoarseCnt);
  uint8_t* coarseList = stepScratch + sl.offCoarseList;

  poolQKVSpK<<<dim3((unsigned)max(nq, nk), (unsigned)H, (unsigned)S), 64, 0, stream>>>(
      qkvg, qBias, fc.kValidBits, fc.kLiveCnt, q96, k96, kMeanH, vMeanH, T, H, nq, nk);
  if (pol.tauMs > 0.f) {
    gramMsSplitK<<<dim3((unsigned)H, (unsigned)S, (unsigned)GRAM_SPLIT_K), 192, 0, stream>>>(
        qkvg, qBias, kMeanH, fc.kValidBits, partGH, T, H, nk, pol.tauMs);
  }
  gramMsReduceK<<<dim3((unsigned)H, (unsigned)S), 128, 0, stream>>>(
      partGH, fc.totalLive, pol.tauMs, headBypass, H);
  selectTilesSpK<<<dim3((unsigned)((nq + 3) / 4), (unsigned)H, (unsigned)S), 128, 0, stream>>>(
      q96, k96, layerBMax, fc.kLiveCnt, headBypass,
      fineMask, fineCnt, fineList, coarseCnt, coarseList,
      H, nq, nk, pol.minK, pol.diag);

  if (useSm90) {
    tokSpAttn48Sm90K<<<dim3((unsigned)nq, (unsigned)H, (unsigned)S), 128, smemBytes90(), stream>>>(
        qkvg, qBias, bias, layerBRowMean, kMeanH, vMeanH,
        fc.kValidBits, fc.kLiveCnt, fineCnt, fineList, coarseCnt, coarseList,
        out, T, H, nq, nk);
  } else {
    tokSpAttn48Sm80K<<<dim3((unsigned)nq, (unsigned)H, (unsigned)S), 128, smemBytes80(), stream>>>(
        qkvg, qBias, bias, layerBRowMean, kMeanH, vMeanH,
        fc.kValidBits, fc.kLiveCnt, fineCnt, fineList, coarseCnt, coarseList,
        out, T, H, nq, nk);
  }
  return true;
}

}  // namespace be2_toksp
#endif
