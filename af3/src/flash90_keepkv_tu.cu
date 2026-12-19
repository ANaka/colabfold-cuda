// Separate translation unit for Hopper resident-KV (keepKV) PV_HACC + Schraudolph triangle attention kernels.
// Keeps 2 rows' K+V resident in SMEM across all 2Q-tile rounds (1x HBM3 K+V traffic, 2x shared Bias L2 traffic),
// overlapping K+V TMA loads tile-by-tile during round 0 and releasing Bias stages immediately after ldmatrix.
#include <cuda_fp16.h>
#include <cstdint>
static __device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
static __device__ __forceinline__ uint32_t asU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
static __device__ __forceinline__ uint32_t pack2(float a, float b) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a)); return r;
}
static __device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
  uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
#include "flash90_kern.cuh"
#include "flash90_long.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace fl90 {

#if LF_FL90
FL90_DEVI void mmaOL_HK(uint32_t (&l)[2], uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(l[0]), "+r"(l[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void barInitU(uint32_t addr, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(c) : "memory"); }
FL90_DEVI void barArriveU(uint32_t addr) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(addr) : "memory"); }
FL90_DEVI void barExpectU(uint32_t addr, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(addr), "r"(bytes) : "memory");
}
FL90_DEVI void barWaitU(uint32_t addr, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(addr), "r"(phase) : "memory");
}
FL90_DEVI void tma3U(uint32_t dst, const CUtensorMap* m, uint32_t barAddr, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(barAddr), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
FL90_DEVI void tma4U(uint32_t dst, const CUtensorMap* m, uint32_t barAddr, int c0, int c1, int c2, int c3) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(barAddr), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
#endif

FL90_DEVI uint32_t expCarry2K(uint32_t h2) { return (h2 & 0x7c007c00u) + 0x04000400u; }

template <class K>
static void setSmemOnceKV(K kernel, bool& ready, size_t bytes) {
  if (!ready) {
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    if (e != cudaSuccess) { fprintf(stderr, "flash90_keepkv: cudaFuncSetAttribute(%zu) failed: %s\n", bytes, cudaGetErrorString(e)); exit(1); }
    ready = true;
  }
}

template <class K, class... Args>
static void launchPdlKV(K kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool usePdl, Args... args) {
  if (usePdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, args...);
    if (e != cudaSuccess) { fprintf(stderr, "flash90_keepkv: cudaLaunchKernelEx failed: %s\n", cudaGetErrorString(e)); exit(1); }
  } else {
    kernel<<<grid, block, smem, stream>>>(args...);
  }
}

// 2 rows x 2 query tiles per round (4 warpgroups), K+V resident in SMEM across all Q rounds (n <= 448).
// Single 32-bit barBase eliminates 64-bit pointer register pressure (0 spills, 0 C751x).
template <bool E8, int LAST, bool APPROX>
__global__ void __launch_bounds__(640, 1) keepKVHaccK(const __grid_constant__ Params p) {
#if LF_FL90
  constexpr int NQ = 2, NST = 4, D = 32;
  constexpr int K_B = E8 ? 2048 : 4096;
  constexpr int V_B = 4096;
  constexpr int KV_B = K_B + V_B;
  constexpr int Q_B = E8 ? 2048 : 4096;

  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int wr = wg & 1, wq = wg >> 1;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ, qRounds = (qt1 + 1) >> 1;
  const int rowGroups = (p.rows + 1) >> 1;
  const int totalItems = rowGroups * heads;

  const uint32_t kvRowBytes = (uint32_t)tiles * (uint32_t)KV_B;
  const uint32_t oBias = 2u * kvRowBytes;
  const uint32_t oOnes = oBias + (uint32_t)(NST * NQ * BIAS_B);
  const uint32_t oQ    = oOnes + 2048u;
  const uint32_t oBars = oQ + (uint32_t)(4 * Q_B);

  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t smBase = su(smem);
  const uint32_t barBase = __shfl_sync(~0u, smBase + oBars, 0);
  constexpr uint32_t B_EMP = (uint32_t)(NST * 8);
  constexpr uint32_t B_QF  = (uint32_t)(2 * NST * 8);
  constexpr uint32_t B_QE  = (uint32_t)((2 * NST + 1) * 8);
  constexpr uint32_t B_KVE = (uint32_t)((2 * NST + 2) * 8);

  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInitU(barBase + (uint32_t)s * 8u, 1); barInitU(barBase + B_EMP + (uint32_t)s * 8u, 16); }
    barInitU(barBase + B_QF, 1); barInitU(barBase + B_QE, 16); barInitU(barBase + B_KVE, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) {
    const uint32_t k = ((__float_as_uint(p.outSc) >> 23) - 127u) & 0x1fu;
    reinterpret_cast<uint32_t*>(smem + oOnes)[tid] = (0x3c00u - (k << 10)) * 0x00010001u;
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();

  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0, qk = 0;
      for (int item = (int)blockIdx.x, k = 0; item < totalItems; item += (int)gridDim.x, ++k) {
        const int rg = item / heads, h = item - rg * heads;
        const int row0 = rg * 2;
        for (int qr = 0; qr < qRounds; ++qr, ++qk) {
          const int qBase = qr * 2;
          const int nAct = min(2, qt1 - qBase);
          if (qk > 0) barWaitU(barBase + B_QE, (uint32_t)((qk - 1u) & 1u));
          barExpectU(barBase + B_QF, (uint32_t)(nAct * 2 * Q_B));
          for (int w = 0; w < nAct; ++w) {
            for (int r = 0; r < 2; ++r) {
              const int rr = min(row0 + r, p.rows - 1);
              if constexpr (E8) {
                tma3U(smBase + oQ + (uint32_t)(w * 2 + r) * Q_B, &p.mq8, barBase + B_QF, h * D, (qBase + w) * BQ, rr);
              } else {
                tma3U(smBase + oQ + (uint32_t)(w * 2 + r) * Q_B, &p.mq, barBase + B_QF, h * D, (qBase + w) * BQ, rr);
              }
            }
          }
          if (qr == 0 && k > 0) barWaitU(barBase + B_KVE, (uint32_t)((k - 1) & 1));
          const uint32_t kvAdd = (qr == 0) ? (uint32_t)(2 * KV_B) : 0u;
#pragma unroll 1
          for (int t = 0; t < tiles; ++t, ++u) {
            const int s = (int)(u & 3u);
            if (u >= 4u) barWaitU(barBase + B_EMP + (uint32_t)s * 8u, ((u >> 2) - 1u) & 1u);
            const uint32_t bf = barBase + (uint32_t)s * 8u;
            barExpectU(bf, (uint32_t)(nAct * BIAS_B) + kvAdd);
            const uint32_t st = smBase + oBias + (uint32_t)s * (uint32_t)(2 * BIAS_B);
            for (int w = 0; w < nAct; ++w) {
              tma3U(st + (uint32_t)w * BIAS_B, &p.mb, bf, t * BK, (qBase + w) * BQ, h);
            }
            if (qr == 0) {
              for (int r = 0; r < 2; ++r) {
                const int rr = min(row0 + r, p.rows - 1);
                const uint32_t dst = smBase + (uint32_t)r * kvRowBytes + (uint32_t)t * KV_B;
                if constexpr (E8) {
                  tma3U(dst, &p.mk8, bf, 2 * Wd + h * D, t * BK, rr);
                  tma3U(dst + K_B, &p.mq, bf, 2 * Wd + h * D, t * BK, rr);
                } else {
                  tma4U(dst, &p.mk8, bf, h * D, t * BK, 1, rr);
                }
              }
            }
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t bRowOff = smBase + oBias + (uint32_t)wq * BIAS_B + (uint32_t)brow * 128u;
  const uint32_t qAddrBase = __shfl_sync(~0u, smBase + oQ + (uint32_t)wg * Q_B, 0);
  const uint32_t k0Addr = __shfl_sync(~0u, smBase + (uint32_t)wr * kvRowBytes, 0);
  const uint32_t v0Addr = k0Addr + K_B;
  const uint32_t kd0Lo = E8 ? (uint32_t)desc32(k0Addr) : (uint32_t)desc64(k0Addr);
  const uint32_t startBaseV = __shfl_sync(~0u, (v0Addr >> 4) + ((smBase + oOnes - v0Addr) << 12), 0);
  const uint32_t startStepV = ((uint32_t)KV_B >> 4) - ((uint32_t)KV_B << 12);
  constexpr uint64_t KD_HI = E8 ? (((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62))
                                : (((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62));

  uint32_t u = 0, qk = 0;
  for (int item = (int)blockIdx.x; item < totalItems; item += (int)gridDim.x) {
    const int rg = item / heads, h = item - rg * heads;
    const int row = rg * 2 + wr;
    const bool liveRow = (row < p.rows);

    for (int qr = 0; qr < qRounds; ++qr, ++qk) {
      const int qt = qr * 2 + wq;
      const int q0 = qt * BQ;
      const bool activeQ = (qt < qt1);

      barWaitU(barBase + B_QF, (uint32_t)(qk & 1u));
      uint32_t qa[E8 ? 1 : 2][4];
      if (activeQ) {
        const int rr = warp * 16 + (lane & 15);
        if constexpr (E8) {
          const int sw = (rr >> 2) & 1;
          ldsm4x(qa[0], qAddrBase + (uint32_t)(rr * 32 + 16 * ((lane >> 4) ^ sw)));
        } else {
          const int sw = (rr >> 1) & 3;
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            uint32_t v[4];
            ldsm4x(v, qAddrBase + (uint32_t)(rr * 64 + 16 * ((ks * 2 + (lane >> 4)) ^ sw)));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              float2 f = __half22float2(asH2(v[j]));
              if (p.qBias) {
                const int e = ks * 16 + tig * 2 + (j >= 2 ? 8 : 0);
                f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1];
              }
              qa[ks][j] = pack2(f.x * qs, f.y * qs);
            }
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArriveU(barBase + B_QE);

      if (!activeQ) {
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u & 3u);
          barWaitU(barBase + (uint32_t)s * 8u, (uint32_t)((u >> 2) & 1u));
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) barArriveU(barBase + B_EMP + (uint32_t)s * 8u);
        }
        continue;
      }

      uint32_t o[8] = {}, l[2] = {};
      __half2 peaks = __float2half2_rn(-65504.f), threshold = __float2half2_rn(-65504.f);
      uint32_t bFold = 0u, ovfBad = 0u;

      auto loadQK = [&](int t, int s, uint32_t ph, uint32_t (&S)[16], auto nTag, auto lastTag) __attribute__((always_inline)) {
        constexpr int N = decltype(nTag)::value;
        constexpr bool IS_LAST = decltype(lastTag)::value;
        barWaitU(barBase + (uint32_t)s * 8u, ph);
        const uint32_t bStg = bRowOff + (uint32_t)s * (uint32_t)(2 * BIAS_B);
        uint32_t r4[4];
        ldsm4x(r4, bStg + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4)); S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
        if constexpr (N >= 32) { ldsm4x(r4, bStg + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4)); S[4] = r4[0]; S[5] = r4[1]; S[6] = r4[2]; S[7] = r4[3]; }
        if constexpr (N >= 48) { ldsm4x(r4, bStg + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4)); S[8] = r4[0]; S[9] = r4[1]; S[10] = r4[2]; S[11] = r4[3]; }
        if constexpr (N >= 64) { ldsm4x(r4, bStg + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4)); S[12] = r4[0]; S[13] = r4[1]; S[14] = r4[2]; S[15] = r4[3]; }
        if constexpr (IS_LAST) {
          const int baseJ = t * BK + 2 * tig;
#pragma unroll
          for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
            const int j = baseJ + nb * 8;
            if (j + 1 >= n) {
              if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
              else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
            }
          }
        }
        fenceR(S); wgFence();
        const uint32_t kdLo = kd0Lo + (uint32_t)t * (KV_B >> 4);
        const uint64_t kd0 = KD_HI | (uint64_t)kdLo;
        if constexpr (E8) {
          if constexpr (N == 16) mmaS8Tail(reinterpret_cast<uint32_t (&)[4]>(S), qa[0], kd0);
          else if constexpr (N == 32) mmaS8Half(reinterpret_cast<uint32_t (&)[8]>(S), qa[0], kd0);
          else if constexpr (N == 48) mmaS8_48(reinterpret_cast<uint32_t (&)[12]>(S), qa[0], kd0);
          else mmaS8(S, qa[0], kd0);
        } else {
          const uint64_t kd1 = KD_HI | (uint64_t)(kdLo + 2u);
          if constexpr (N == 16) { mmaSTail(reinterpret_cast<uint32_t (&)[4]>(S), qa[0], kd0); mmaSTail(reinterpret_cast<uint32_t (&)[4]>(S), qa[1], kd1); }
          else if constexpr (N == 32) { mmaSHalf(reinterpret_cast<uint32_t (&)[8]>(S), qa[0], kd0); mmaSHalf(reinterpret_cast<uint32_t (&)[8]>(S), qa[1], kd1); }
          else if constexpr (N == 48) { mmaS48(reinterpret_cast<uint32_t (&)[12]>(S), qa[0], kd0); mmaS48(reinterpret_cast<uint32_t (&)[12]>(S), qa[1], kd1); }
          else { mmaS(S, qa[0], kd0); mmaS(S, qa[1], kd1); }
        }
        wgCommit();
      };

      auto softmaxPV = [&](int t, uint32_t (&S)[16], auto nTag, auto firstTag) __attribute__((always_inline)) {
        constexpr int N = decltype(nTag)::value;
        constexpr bool IS_FIRST = decltype(firstTag)::value;
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < N / 8; ++nb) {
          if constexpr (APPROX) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
          else                  { x0 = __hmax2(x0, asH2(S[2 * nb]));     x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
        }
        if constexpr (APPROX) {
          if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
            __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
            if constexpr (!IS_FIRST) both = __hmax2_nan(both, peaks);
            const float2 nf = __half22float2(both);
            const bool emptyX = (nf.x == -INFINITY), emptyY = (nf.y == -INFINITY);
            const bool badX = !emptyX && !(nf.x >= -1024.f && nf.x <= 1024.f);
            const bool badY = !emptyY && !(nf.y >= -1024.f && nf.y <= 1024.f);
            if (badX) ovfBad |= 0x00008000u;
            if (badY) ovfBad |= 0x80000000u;
            const uint32_t rawB = foldB192s(asU32(both));
            const uint32_t newB = ((emptyX || badX) ? 0u : (rawB & 0xffffu))
                                | ((emptyY || badY) ? 0u : (rawB & 0xffff0000u));
            if constexpr (!IS_FIRST) {
              const float2 of = __half22float2(peaks);
              const float2 ob = __half22float2(asH2(bFold));
              const float2 nb = __half22float2(asH2(newB));
              const float scX = (of.x == -INFINITY || emptyX || badX) ? 0.f : exp2f((nb.x - ob.x) * 524288.f);
              const float scY = (of.y == -INFINITY || emptyY || badY) ? 0.f : exp2f((nb.y - ob.y) * 524288.f);
              const __half2 c0h = __float2half2_rn(scX), c1h = __float2half2_rn(scY);
#pragma unroll
              for (int et = 0; et < 4; ++et) {
                o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), c0h));
                o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), c1h));
              }
              l[0] = asU32(__hmul2(asH2(l[0]), c0h));
              l[1] = asU32(__hmul2(asH2(l[1]), c1h));
            }
            threshold = __halves2half2(emptyX ? __float2half_rn(-INFINITY) : __float2half_rd(nf.x + 7.0f),
                                       emptyY ? __float2half_rn(-INFINITY) : __float2half_rd(nf.y + 7.0f));
            peaks = both;
            bFold = newB;
          }
          const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
          const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
          const uint32_t start = startBaseV + (uint32_t)t * startStepV;
          fenceR(o); fenceR(l);
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            S[4 * kk + 0] = ex2h2Fold192s(S[4 * kk + 0], b0);
            S[4 * kk + 2] = ex2h2Fold192s(S[4 * kk + 2], b0);
            S[4 * kk + 1] = ex2h2Fold192s(S[4 * kk + 1], b1);
            S[4 * kk + 3] = ex2h2Fold192s(S[4 * kk + 3], b1);
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          }
          wgFence();
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            mmaOL_HK(l, o, S + 4 * kk, vd);
          }
          wgCommit();
          return;
        }
        const uint32_t over = __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold));
        if (IS_FIRST || __any_sync(~0u, over)) {
          __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
          both = __hmax2(both, peaks);
          const float2 nf = __half22float2(both);
          if constexpr (!IS_FIRST) {
            const float2 of = __half22float2(peaks);
            const __half2 c0h = __float2half2_rn(exp2f(of.x - nf.x)), c1h = __float2half2_rn(exp2f(of.y - nf.y));
#pragma unroll
            for (int et = 0; et < 4; ++et) {
              o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), c0h));
              o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), c1h));
            }
            l[0] = asU32(__hmul2(asH2(l[0]), c0h));
            l[1] = asU32(__hmul2(asH2(l[1]), c1h));
          }
          threshold = __halves2half2(__float2half_rd(nf.x + 8.5f), __float2half_rd(nf.y + 8.5f));
          peaks = both;
        }
        const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
        const uint32_t start = startBaseV + (uint32_t)t * startStepV;
        fenceR(o); fenceR(l);
#pragma unroll
        for (int kk = 0; kk < N / 16; ++kk) {
          S[4 * kk + 0] = evalExpH2<0, 0, 0>(asU32(__hsub2(asH2(S[4 * kk + 0]), p0)));
          S[4 * kk + 2] = evalExpH2<0, 0, 2>(asU32(__hsub2(asH2(S[4 * kk + 2]), p0)));
          S[4 * kk + 1] = evalExpH2<0, 0, 1>(asU32(__hsub2(asH2(S[4 * kk + 1]), p1)));
          S[4 * kk + 3] = evalExpH2<0, 0, 3>(asU32(__hsub2(asH2(S[4 * kk + 3]), p1)));
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          wgFence();
          const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
          mmaOL_HK(l, o, S + 4 * kk, vd);
        }
        wgCommit();
      };

      uint32_t S0[16], S1[16];
      loadQK(0, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S0, std::integral_constant<int, 64>{}, std::false_type{});
      wgWait0(); fenceR(S0); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
      softmaxPV(0, S0, std::integral_constant<int, 64>{}, std::true_type{});
      loadQK(1, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S1, std::integral_constant<int, 64>{}, std::false_type{});
      wgWait0(); fenceR(S0); fenceR(S1); fenceR(o); fenceR(l); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
      int t = 1;
#pragma unroll 1
      for (; t + 2 < tiles; t += 2) {
        softmaxPV(t, S1, std::integral_constant<int, 64>{}, std::false_type{});
        loadQK(t + 1, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S0, std::integral_constant<int, 64>{}, std::false_type{});
        wgWait0(); fenceR(S1); fenceR(S0); fenceR(o); fenceR(l); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
        softmaxPV(t + 1, S0, std::integral_constant<int, 64>{}, std::false_type{});
        if (t + 2 == tiles - 1) loadQK(t + 2, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S1, std::integral_constant<int, LAST>{}, std::true_type{});
        else                    loadQK(t + 2, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S1, std::integral_constant<int, 64>{}, std::false_type{});
        wgWait0(); fenceR(S0); fenceR(S1); fenceR(o); fenceR(l); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
      }
      if (t == tiles - 2) {
        softmaxPV(t, S1, std::integral_constant<int, 64>{}, std::false_type{});
        loadQK(t + 1, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S0, std::integral_constant<int, LAST>{}, std::true_type{});
        wgWait0(); fenceR(S1); fenceR(S0); fenceR(o); fenceR(l); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
        softmaxPV(t + 1, S0, std::integral_constant<int, LAST>{}, std::false_type{});
        wgWait0(); fenceR(S0); fenceR(o); fenceR(l);
      } else {
        softmaxPV(t, S1, std::integral_constant<int, LAST>{}, std::false_type{});
        wgWait0(); fenceR(S1); fenceR(o); fenceR(l);
      }

      const float inv0 = 1.f / __low2float(asH2(l[0]));
      const float inv1 = 1.f / __low2float(asH2(l[1]));
      uint32_t bad = 0u;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = q0 + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const float2 fv = __half22float2(asH2(o[2 * et + side]));
          r[et] = pack2(fv.x * inv, fv.y * inv);
        }
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
        const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
        const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
        if (liveRow && i < n) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)row * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * 32 + tig * 8) = out4;
          const uint32_t ss = h2MaxNanAbs(h2MaxNanAbs(h2MaxNanAbs(r[0], r[1]), h2MaxNanAbs(r[2], r[3])), l[side]);
          bad |= expCarry2K(ss);
          if constexpr (APPROX) {
            if (!isfinite(inv) || (ovfBad & (side ? 0x80000000u : 0x00008000u))) { bad |= 0x80008000u; }
          }
        }
      }
      if ((bad & 0x80008000u) && p.pvOvf) { atomicExch(p.pvOvf, 1u); }
    }
    if (lane == 0) barArriveU(barBase + B_KVE);
  }
#endif
}

// Wave-tail Q-round splitting variant of keepKVHaccK:
// splits the leftover tail items across SMs (e.g. L=400: 800 = 7*114 + 2 -> 32 -> 29 Q-rounds)
// while keeping DEPBAR=7 (0 C7511) on both 8b and 16b LAST=16. Bit-exact vs keepKVHaccK.
template <bool E8, int LAST, bool APPROX = false>
__global__ void __launch_bounds__(640, 1) keepKVHaccSplitK(const __grid_constant__ Params p, int splitTail) {
#if LF_FL90
  constexpr int NQ = 2, NST = 4, D = 32;
  constexpr int K_B = E8 ? 2048 : 4096;
  constexpr int V_B = 4096;
  constexpr int KV_B = K_B + V_B;
  constexpr int Q_B = E8 ? 2048 : 4096;

  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int wr = wg & 1, wq = wg >> 1;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ, qRounds = (qt1 + 1) >> 1;
  const int rowGroups = (p.rows + 1) >> 1;
  const int totalItems = rowGroups * heads;
  const int grid = (int)gridDim.x, bid = (int)blockIdx.x;
  int nFull, nTasks;
  uint32_t tailPack = 0u;
  {
    const int fullItems = (totalItems / grid) * grid;
    const int remItems = totalItems - fullItems;
    const bool doSplit1 = (splitTail != 0) && (remItems > 0) && (remItems * qRounds <= grid);
    const bool doSplit2 = (splitTail != 0) && !doSplit1 && (remItems > 0) && (qRounds >= 2) && (remItems * 2 <= grid);
    nFull = (doSplit1 || doSplit2) ? (fullItems / grid) : ((totalItems - bid + grid - 1) / grid);
    const bool hasTail = doSplit1 ? (bid < remItems * qRounds) : (doSplit2 ? (bid < remItems * 2) : false);
    nTasks = nFull + (hasTail ? 1 : 0);
    if (hasTail) {
      int ti, tq0, tq1;
      if (doSplit1) { ti = fullItems + bid / qRounds; tq0 = bid % qRounds; tq1 = tq0 + 1; }
      else { ti = fullItems + (bid >> 1); const int half = qRounds >> 1; tq0 = (bid & 1) ? half : 0; tq1 = (bid & 1) ? qRounds : half; }
      tailPack = (uint32_t)ti | ((uint32_t)tq0 << 16) | ((uint32_t)tq1 << 24);
    }
  }
  auto taskBounds = [&](int k, int& item, int& qr0, int& qr1) __attribute__((always_inline)) {
    if (k < nFull) {
      item = bid + k * grid; qr0 = 0; qr1 = qRounds;
    } else {
      item = (int)(tailPack & 0xffffu);
      qr0  = (int)((tailPack >> 16) & 0xffu);
      qr1  = (int)((tailPack >> 24) & 0xffu);
    }
  };

  const uint32_t kvRowBytes = (uint32_t)tiles * (uint32_t)KV_B;
  const uint32_t oBias = 2u * kvRowBytes;
  const uint32_t oOnes = oBias + (uint32_t)(NST * NQ * BIAS_B);
  const uint32_t oQ    = oOnes + 2048u;
  const uint32_t oBars = oQ + (uint32_t)(4 * Q_B);

  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t smBase = su(smem);
  const uint32_t barBase = __shfl_sync(~0u, smBase + oBars, 0);
  constexpr uint32_t B_EMP = (uint32_t)(NST * 8);
  constexpr uint32_t B_QF  = (uint32_t)(2 * NST * 8);
  constexpr uint32_t B_QE  = (uint32_t)((2 * NST + 1) * 8);
  constexpr uint32_t B_KVE = (uint32_t)((2 * NST + 2) * 8);

  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInitU(barBase + (uint32_t)s * 8u, 1); barInitU(barBase + B_EMP + (uint32_t)s * 8u, 16); }
    barInitU(barBase + B_QF, 1); barInitU(barBase + B_QE, 16); barInitU(barBase + B_KVE, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) {
    const uint32_t k = ((__float_as_uint(p.outSc) >> 23) - 127u) & 0x1fu;
    reinterpret_cast<uint32_t*>(smem + oOnes)[tid] = (0x3c00u - (k << 10)) * 0x00010001u;
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();

  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0, qk = 0;
      for (int k = 0; k < nTasks; ++k) {
        int item, qr0, qr1;
        taskBounds(k, item, qr0, qr1);
        const int rg = item / heads, h = item - rg * heads;
        const int row0 = rg * 2;
        for (int qr = qr0; qr < qr1; ++qr, ++qk) {
          const int qBase = qr * 2;
          const int nAct = min(2, qt1 - qBase);
          if (qk > 0) barWaitU(barBase + B_QE, (uint32_t)((qk - 1u) & 1u));
          barExpectU(barBase + B_QF, (uint32_t)(nAct * 2 * Q_B));
          for (int w = 0; w < nAct; ++w) {
            for (int r = 0; r < 2; ++r) {
              const int rr = min(row0 + r, p.rows - 1);
              if constexpr (E8) tma3U(smBase + oQ + (uint32_t)(w * 2 + r) * Q_B, &p.mq8, barBase + B_QF, h * D, (qBase + w) * BQ, rr);
              else              tma3U(smBase + oQ + (uint32_t)(w * 2 + r) * Q_B, &p.mq, barBase + B_QF, h * D, (qBase + w) * BQ, rr);
            }
          }
          const bool needKV = (qr == qr0);
          if (needKV && k > 0) barWaitU(barBase + B_KVE, (uint32_t)((k - 1) & 1));
          const uint32_t kvAdd = needKV ? (uint32_t)(2 * KV_B) : 0u;
#pragma unroll 1
          for (int t = 0; t < tiles; ++t, ++u) {
            const int s = (int)(u & 3u);
            if (u >= 4u) barWaitU(barBase + B_EMP + (uint32_t)s * 8u, ((u >> 2) - 1u) & 1u);
            const uint32_t bf = barBase + (uint32_t)s * 8u;
            barExpectU(bf, (uint32_t)(nAct * BIAS_B) + kvAdd);
            const uint32_t st = smBase + oBias + (uint32_t)s * (uint32_t)(2 * BIAS_B);
            for (int w = 0; w < nAct; ++w) tma3U(st + (uint32_t)w * BIAS_B, &p.mb, bf, t * BK, (qBase + w) * BQ, h);
            if (needKV) {
              for (int r = 0; r < 2; ++r) {
                const int rr = min(row0 + r, p.rows - 1);
                const uint32_t dst = smBase + (uint32_t)r * kvRowBytes + (uint32_t)t * KV_B;
                if constexpr (E8) { tma3U(dst, &p.mk8, bf, 2 * Wd + h * D, t * BK, rr); tma3U(dst + K_B, &p.mq, bf, 2 * Wd + h * D, t * BK, rr); }
                else              { tma4U(dst, &p.mk8, bf, h * D, t * BK, 1, rr); }
              }
            }
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t bRowOff = smBase + oBias + (uint32_t)wq * BIAS_B + (uint32_t)brow * 128u;
  const uint32_t qAddrBase = __shfl_sync(~0u, smBase + oQ + (uint32_t)wg * Q_B, 0);
  const uint32_t k0Addr = __shfl_sync(~0u, smBase + (uint32_t)wr * kvRowBytes, 0);
  const uint32_t v0Addr = k0Addr + K_B;
  const uint32_t kd0Lo = E8 ? (uint32_t)desc32(k0Addr) : (uint32_t)desc64(k0Addr);
  const uint32_t startBaseV = __shfl_sync(~0u, (v0Addr >> 4) + ((smBase + oOnes - v0Addr) << 12), 0);
  const uint32_t startStepV = ((uint32_t)KV_B >> 4) - ((uint32_t)KV_B << 12);
  constexpr uint64_t KD_HI = E8 ? (((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62))
                                : (((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62));

  uint32_t u = 0, qk = 0;
  for (int k = 0; k < nTasks; ++k) {
    int item, qr0, qr1;
    taskBounds(k, item, qr0, qr1);
    const int rg = item / heads, h = item - rg * heads;
    const int row = rg * 2 + wr;
    const bool liveRow = (row < p.rows);

    for (int qr = qr0; qr < qr1; ++qr, ++qk) {
      const int qt = qr * 2 + wq;
      const int q0 = qt * BQ;
      const bool activeQ = (qt < qt1);

      barWaitU(barBase + B_QF, (uint32_t)(qk & 1u));
      uint32_t qa[E8 ? 1 : 2][4];
      if (activeQ) {
        const int rr = warp * 16 + (lane & 15);
        if constexpr (E8) {
          const int sw = (rr >> 2) & 1;
          ldsm4x(qa[0], qAddrBase + (uint32_t)(rr * 32 + 16 * ((lane >> 4) ^ sw)));
        } else {
          const int sw = (rr >> 1) & 3;
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            uint32_t v[4];
            ldsm4x(v, qAddrBase + (uint32_t)(rr * 64 + 16 * ((ks * 2 + (lane >> 4)) ^ sw)));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              float2 f = __half22float2(asH2(v[j]));
              if (p.qBias) {
                const int e = ks * 16 + tig * 2 + (j >= 2 ? 8 : 0);
                f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1];
              }
              qa[ks][j] = pack2(f.x * qs, f.y * qs);
            }
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArriveU(barBase + B_QE);

      if (!activeQ) {
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u & 3u);
          barWaitU(barBase + (uint32_t)s * 8u, (uint32_t)((u >> 2) & 1u));
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          __syncwarp();
          if (lane == 0) barArriveU(barBase + B_EMP + (uint32_t)s * 8u);
        }
        continue;
      }

      uint32_t o[8] = {}, l[2] = {};
      __half2 peaks = __float2half2_rn(-65504.f), threshold = __float2half2_rn(-65504.f);
      uint32_t bFold = 0u, ovfBad = 0u;

      auto loadQK = [&](int t, int s, uint32_t ph, uint32_t (&S)[16], auto nTag, auto lastTag) __attribute__((always_inline)) {
        constexpr int N = decltype(nTag)::value;
        constexpr bool IS_LAST = decltype(lastTag)::value;
        barWaitU(barBase + (uint32_t)s * 8u, ph);
        const uint32_t bStg = bRowOff + (uint32_t)s * (uint32_t)(2 * BIAS_B);
        uint32_t r4[4];
        ldsm4x(r4, bStg + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4)); S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
        if constexpr (N >= 32) { ldsm4x(r4, bStg + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4)); S[4] = r4[0]; S[5] = r4[1]; S[6] = r4[2]; S[7] = r4[3]; }
        if constexpr (N >= 48) { ldsm4x(r4, bStg + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4)); S[8] = r4[0]; S[9] = r4[1]; S[10] = r4[2]; S[11] = r4[3]; }
        if constexpr (N >= 64) { ldsm4x(r4, bStg + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4)); S[12] = r4[0]; S[13] = r4[1]; S[14] = r4[2]; S[15] = r4[3]; }
        if constexpr (IS_LAST) {
          const int baseJ = t * BK + 2 * tig;
#pragma unroll
          for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
            const int j = baseJ + nb * 8;
            if (j + 1 >= n) {
              if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
              else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
            }
          }
        }
        fenceR(S); wgFence();
        const uint32_t kdLo = kd0Lo + (uint32_t)t * (KV_B >> 4);
        const uint64_t kd0 = KD_HI | (uint64_t)kdLo;
        if constexpr (E8) {
          if constexpr (N == 16) mmaS8Tail(reinterpret_cast<uint32_t (&)[4]>(S), qa[0], kd0);
          else if constexpr (N == 32) mmaS8Half(reinterpret_cast<uint32_t (&)[8]>(S), qa[0], kd0);
          else if constexpr (N == 48) mmaS8_48(reinterpret_cast<uint32_t (&)[12]>(S), qa[0], kd0);
          else mmaS8(S, qa[0], kd0);
        } else {
          const uint64_t kd1 = KD_HI | (uint64_t)(kdLo + 2u);
          if constexpr (N == 16) { mmaSTail(reinterpret_cast<uint32_t (&)[4]>(S), qa[0], kd0); mmaSTail(reinterpret_cast<uint32_t (&)[4]>(S), qa[1], kd1); }
          else if constexpr (N == 32) { mmaSHalf(reinterpret_cast<uint32_t (&)[8]>(S), qa[0], kd0); mmaSHalf(reinterpret_cast<uint32_t (&)[8]>(S), qa[1], kd1); }
          else if constexpr (N == 48) { mmaS48(reinterpret_cast<uint32_t (&)[12]>(S), qa[0], kd0); mmaS48(reinterpret_cast<uint32_t (&)[12]>(S), qa[1], kd1); }
          else { mmaS(S, qa[0], kd0); mmaS(S, qa[1], kd1); }
        }
        wgCommit();
      };

      auto softmaxPV = [&](int t, uint32_t (&S)[16], auto nTag, auto firstTag) __attribute__((always_inline)) {
        constexpr int N = decltype(nTag)::value;
        constexpr bool IS_FIRST = decltype(firstTag)::value;
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < N / 8; ++nb) {
          if constexpr (APPROX) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
          else                  { x0 = __hmax2(x0, asH2(S[2 * nb]));     x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
        }
        if constexpr (APPROX) {
          if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
            __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
            if constexpr (!IS_FIRST) both = __hmax2_nan(both, peaks);
            const float2 nf = __half22float2(both);
            const bool emptyX = (nf.x == -INFINITY), emptyY = (nf.y == -INFINITY);
            const bool badX = !emptyX && !(nf.x >= -1024.f && nf.x <= 1024.f);
            const bool badY = !emptyY && !(nf.y >= -1024.f && nf.y <= 1024.f);
            if (badX) ovfBad |= 0x00008000u;
            if (badY) ovfBad |= 0x80000000u;
            const uint32_t rawB = foldB192s(asU32(both));
            const uint32_t newB = ((emptyX || badX) ? 0u : (rawB & 0xffffu))
                                | ((emptyY || badY) ? 0u : (rawB & 0xffff0000u));
            if constexpr (!IS_FIRST) {
              const float2 of = __half22float2(peaks);
              const float2 ob = __half22float2(asH2(bFold));
              const float2 nb = __half22float2(asH2(newB));
              const float scX = (of.x == -INFINITY || emptyX || badX) ? 0.f : exp2f((nb.x - ob.x) * 524288.f);
              const float scY = (of.y == -INFINITY || emptyY || badY) ? 0.f : exp2f((nb.y - ob.y) * 524288.f);
              const __half2 c0h = __float2half2_rn(scX), c1h = __float2half2_rn(scY);
#pragma unroll
              for (int et = 0; et < 4; ++et) {
                o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), c0h));
                o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), c1h));
              }
              l[0] = asU32(__hmul2(asH2(l[0]), c0h));
              l[1] = asU32(__hmul2(asH2(l[1]), c1h));
            }
            threshold = __halves2half2(emptyX ? __float2half_rn(-INFINITY) : __float2half_rd(nf.x + 7.0f),
                                       emptyY ? __float2half_rn(-INFINITY) : __float2half_rd(nf.y + 7.0f));
            peaks = both;
            bFold = newB;
          }
          const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
          const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
          const uint32_t start = startBaseV + (uint32_t)t * startStepV;
          fenceR(o); fenceR(l);
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            S[4 * kk + 0] = ex2h2Fold192s(S[4 * kk + 0], b0);
            S[4 * kk + 2] = ex2h2Fold192s(S[4 * kk + 2], b0);
            S[4 * kk + 1] = ex2h2Fold192s(S[4 * kk + 1], b1);
            S[4 * kk + 3] = ex2h2Fold192s(S[4 * kk + 3], b1);
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          }
          wgFence();
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            mmaOL_HK(l, o, S + 4 * kk, vd);
          }
          wgCommit();
          return;
        }
        const uint32_t over = __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold));
        if (IS_FIRST || __any_sync(~0u, over)) {
          __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
          both = __hmax2(both, peaks);
          const float2 nf = __half22float2(both);
          if constexpr (!IS_FIRST) {
            const float2 of = __half22float2(peaks);
            const __half2 c0h = __float2half2_rn(exp2f(of.x - nf.x)), c1h = __float2half2_rn(exp2f(of.y - nf.y));
#pragma unroll
            for (int et = 0; et < 4; ++et) {
              o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), c0h));
              o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), c1h));
            }
            l[0] = asU32(__hmul2(asH2(l[0]), c0h));
            l[1] = asU32(__hmul2(asH2(l[1]), c1h));
          }
          threshold = __halves2half2(__float2half_rd(nf.x + 8.5f), __float2half_rd(nf.y + 8.5f));
          peaks = both;
        }
        const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
        const uint32_t start = startBaseV + (uint32_t)t * startStepV;
        fenceR(o); fenceR(l);
#pragma unroll
        for (int kk = 0; kk < N / 16; ++kk) {
          S[4 * kk + 0] = evalExpH2<0, 0, 0>(asU32(__hsub2(asH2(S[4 * kk + 0]), p0)));
          S[4 * kk + 2] = evalExpH2<0, 0, 2>(asU32(__hsub2(asH2(S[4 * kk + 2]), p0)));
          S[4 * kk + 1] = evalExpH2<0, 0, 1>(asU32(__hsub2(asH2(S[4 * kk + 1]), p1)));
          S[4 * kk + 3] = evalExpH2<0, 0, 3>(asU32(__hsub2(asH2(S[4 * kk + 3]), p1)));
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          wgFence();
          const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
          mmaOL_HK(l, o, S + 4 * kk, vd);
        }
        wgCommit();
      };

      uint32_t S0[16], S1[16];
      loadQK(0, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S0, std::integral_constant<int, 64>{}, std::false_type{});
      wgWait0(); fenceR(S0); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
      softmaxPV(0, S0, std::integral_constant<int, 64>{}, std::true_type{});
      loadQK(1, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S1, std::integral_constant<int, 64>{}, std::false_type{});
      wgWait0(); fenceR(S0); fenceR(S1); fenceR(o); fenceR(l); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
      int t = 1;
#pragma unroll 1
      for (; t + 2 < tiles; t += 2) {
        softmaxPV(t, S1, std::integral_constant<int, 64>{}, std::false_type{});
        loadQK(t + 1, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S0, std::integral_constant<int, 64>{}, std::false_type{});
        wgWait0(); fenceR(S1); fenceR(S0); fenceR(o); fenceR(l); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
        softmaxPV(t + 1, S0, std::integral_constant<int, 64>{}, std::false_type{});
        if (t + 2 == tiles - 1) loadQK(t + 2, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S1, std::integral_constant<int, LAST>{}, std::true_type{});
        else                    loadQK(t + 2, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S1, std::integral_constant<int, 64>{}, std::false_type{});
        wgWait0(); fenceR(S0); fenceR(S1); fenceR(o); fenceR(l); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
      }
      if (t == tiles - 2) {
        softmaxPV(t, S1, std::integral_constant<int, 64>{}, std::false_type{});
        loadQK(t + 1, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S0, std::integral_constant<int, LAST>{}, std::true_type{});
        wgWait0(); fenceR(S1); fenceR(S0); fenceR(o); fenceR(l); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
        softmaxPV(t + 1, S0, std::integral_constant<int, LAST>{}, std::false_type{});
        wgWait0(); fenceR(S0); fenceR(o); fenceR(l);
      } else {
        softmaxPV(t, S1, std::integral_constant<int, LAST>{}, std::false_type{});
        wgWait0(); fenceR(S1); fenceR(o); fenceR(l);
      }

      const float inv0 = 1.f / __low2float(asH2(l[0]));
      const float inv1 = 1.f / __low2float(asH2(l[1]));
      uint32_t bad = 0u;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = q0 + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const float2 fv = __half22float2(asH2(o[2 * et + side]));
          r[et] = pack2(fv.x * inv, fv.y * inv);
        }
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
        const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
        const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
        if (liveRow && i < n) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)row * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * 32 + tig * 8) = out4;
          const uint32_t ss = h2MaxNanAbs(h2MaxNanAbs(h2MaxNanAbs(r[0], r[1]), h2MaxNanAbs(r[2], r[3])), l[side]);
          bad |= expCarry2K(ss);
          if constexpr (APPROX) {
            if (!isfinite(inv) || (ovfBad & (side ? 0x80000000u : 0x00008000u))) { bad |= 0x80008000u; }
          }
        }
      }
      if ((bad & 0x80008000u) && p.pvOvf) { atomicExch(p.pvOvf, 1u); }
    }
    if (lane == 0) barArriveU(barBase + B_KVE);
  }
#endif
}

template <bool E8, int LAST>
static void runKeepKVHaccCfg(const Params& p, int sms, cudaStream_t stream, bool usePdl) {
  constexpr int KV_B = E8 ? 6144 : 8192;
  constexpr int Q_B = E8 ? 2048 : 4096;
  const int tiles = (p.n + BK - 1) / BK;
  const size_t smem = (size_t)2 * tiles * KV_B + (size_t)4 * 2 * BIAS_B + 2048 + 4 * Q_B + 12 * 8;
  const int rowGroups = (p.rows + 1) >> 1;
  const int totalItems = rowGroups * p.heads;
  static const int splitTail = getenv("AF3_KEEPKV_SPLIT") ? atoi(getenv("AF3_KEEPKV_SPLIT")) : 1;
  static const int splitApprox = getenv("AF3_KEEPKV_SPLIT_AP") ? atoi(getenv("AF3_KEEPKV_SPLIT_AP")) : 1;
  static const bool fl192s = !(getenv("AF3_FL_192S") && !atoi(getenv("AF3_FL_192S")));
  if (p.approx && fl192s && p.outSc >= 16.f) {
    if (splitApprox) {
      auto k = keepKVHaccSplitK<E8, LAST, true>;
      static thread_local size_t maxSet = 0;
      if (smem > maxSet) { bool ready = false; setSmemOnceKV(k, ready, smem); maxSet = smem; }
      launchPdlKV(k, dim3((unsigned)std::min(totalItems, sms)), dim3(640), smem, stream, usePdl, p, splitTail);
    } else {
      auto k = keepKVHaccK<E8, LAST, true>;
      static thread_local size_t maxSet = 0;
      if (smem > maxSet) { bool ready = false; setSmemOnceKV(k, ready, smem); maxSet = smem; }
      launchPdlKV(k, dim3((unsigned)std::min(totalItems, sms)), dim3(640), smem, stream, usePdl, p);
    }
  } else {
    auto k = keepKVHaccSplitK<E8, LAST, false>;
    static thread_local size_t maxSet = 0;
    if (smem > maxSet) { bool ready = false; setSmemOnceKV(k, ready, smem); maxSet = smem; }
    launchPdlKV(k, dim3((unsigned)std::min(totalItems, sms)), dim3(640), smem, stream, usePdl, p, splitTail);
  }
}

void launchKeepKVHaccTU(const Params& p, int sms, bool e8, int last, cudaStream_t stream, bool usePdl) {
  if (!e8) {
    if (last <= 16)      runKeepKVHaccCfg<false, 16>(p, sms, stream, usePdl);
    else if (last <= 32) runKeepKVHaccCfg<false, 32>(p, sms, stream, usePdl);
    else if (last <= 48) runKeepKVHaccCfg<false, 48>(p, sms, stream, usePdl);
    else                 runKeepKVHaccCfg<false, 64>(p, sms, stream, usePdl);
  } else {
    if (last <= 16)      runKeepKVHaccCfg<true, 16>(p, sms, stream, usePdl);
    else if (last <= 32) runKeepKVHaccCfg<true, 32>(p, sms, stream, usePdl);
    else if (last <= 48) runKeepKVHaccCfg<true, 48>(p, sms, stream, usePdl);
    else                 runKeepKVHaccCfg<true, 64>(p, sms, stream, usePdl);
  }
}

}  // namespace fl90
