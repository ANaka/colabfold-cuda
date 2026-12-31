// flash90_stream8.cuh - kernel bodies: streamRows8_4x2K, _4x3K, _4x4K (8-bit triangle attention). Read by the units flash90_stream8_*_tu.cu only
// (and by flash90.cuh when the kernels are not compiled apart)
#pragma once
#include "kern_dev.cuh"
#include "trans90_dev.cuh"
#include "flash_tc5_dev.cuh"
#include "flash90_dev.cuh"
// flash90.cuh - the dense 32-wide grid (triangle) attention on Hopper (sm_90a): flashGrid2R's contract and arithmetic - q and the
// gate f16 out of qkvg ([row][pos][4W]: q, k, v, gate), the pair bias f16 (already times log2 e) seeding f16 scores, the speculative
// softmax in f16 pairs, P's row sums by the tensor cores, O in f32 - with the tiles by TMA and the products by wgmma.
//
// A block: one head, 64 queries, R grid rows sharing the bias tile. Warpgroup r (threads 128 r ..) is row r's softmax: Q in registers
// (the A operand of Q K^T), per 64-key tile the scores seeded from the bias tile by ldmatrix (an 8x8 matrix's thread layout is the
// accumulator's), S += Q K^T (wgmma m64n64k16, f16 accumulators, K as TMA laid it: 64-byte rows, 64B swizzle), P = 2^(S - ref) in
// f16 pairs - which ARE the A fragments of O += P V (m64n32k16, V N-major as TMA laid it, the instruction's transposed B) and of the
// row sum (m64n8k16 against ones). One more warp issues the loads through a ring of NST stages (the bias tile, R K tiles, R V tiles).

namespace fl90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_FL90 1
#else
#define LF_FL90 0
#endif
#define FL90_DEVI __device__ __forceinline__
// 8-bit (E4M3 Q/K, FP16 V/Bias) R=4 rows x TQ=2 query tiles (5.0 KiB/unit vs 8.0 KiB/unit streamRows8: -37.5% TMA bytes,
// NST=4, QSLOTS=2, 198,752 B SMEM, zero Q scaling, single m64n{64,48,32,16}k32 SS-WGMMA per query tile, 0 R2UR, REG:96 STACK:0).
template <int LAST, bool ROW_HEADS, int EXP_FMA, bool ODD_SOLO, bool PV_HACC, bool PV8, bool V8T, bool PV8_E5>
__global__ void __launch_bounds__(640, 1) streamRows8_4x2K(const __grid_constant__ Params p) {
#if LF_FL90
  constexpr int D = 32, NST = 4, QSLOTS = 2;
  constexpr int K_BLK = 4 * BK * D;               // 8192 B (4 rows x 64x32 e4m3)
  static_assert(!V8T || PV8, "V8T is a PV8 form");
  constexpr int V_ROW = V8T ? 2560 : 4096;        // (V8T: a row's e4m3 [40][64] V tile, the '|1' rows 32..39 written once)
  constexpr int V_BLK = 4 * V_ROW;                // 16384 B (4 rows x 64x32 half), V8T 10240
  constexpr uint32_t V_TX = V8T ? 4u * 2048u : (uint32_t)V_BLK;
  constexpr int STG = 2 * BIAS_B + K_BLK + V_BLK; // 40960 B/stage (5.0 KiB/unit), V8T 34816
  constexpr int Q_TILE = 4 * BQ * D;              // 8192 B (4 rows x 64x32 e4m3)
  constexpr int Q_PAIR = 2 * Q_TILE;              // 16384 B
  constexpr int O_ONES = NST * STG;               // 163840
  constexpr int O_Q = O_ONES + 2048;              // 165888
  constexpr int O_BARS = O_Q + QSLOTS * Q_PAIR;   // 198656
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8; // 198752 <= 232448
  static_assert(TOTAL_B <= 232448, "streamRows8_4x2K smem");
  constexpr int V8_BUF = 40 * 64;                  // (PV8, as in streamRows8_4x4K)
  constexpr int O_V8 = (TOTAL_B + 1023) / 1024 * 1024;
  static_assert(!PV8 || ((V8T || O_V8 + 8 * V8_BUF <= 232448) && !ODD_SOLO && PV_HACC && EXP_FMA == 24), "streamRows8_4x2K PV8");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = p.nk ? p.nk : ((n + BK - 1) / BK);
  const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2, rg4 = (p.rows + 3) / 4;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = (EXP_FMA == 24) ? (p.use195 ? 0x1c001c00u : 0x2c002c00u) : ((PV_HACC && EXP_FMA == 0 && p.use246) ? 0x2c002c00u : 0x3c003c00u);
  if constexpr (V8T) {   // the '|1' rows of every stage's four V tiles (4 x 4 x 512 B)
    if (tid < 512) {
      if (p.kv8p) {
#pragma unroll
        for (int s = 0; s < NST; ++s)
          reinterpret_cast<uint32_t*>(smem + s * STG + 2 * BIAS_B + K_BLK + 8192)[tid] = 0x18181818u;
      } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int w = tid * 4 + k, slot = w >> 7;
          reinterpret_cast<uint32_t*>(smem + (slot >> 2) * STG + 2 * BIAS_B + K_BLK + (slot & 3) * 2560 + 2048)[w & 127] = 0x18181818u;
        }
      }
    }
  } else if constexpr (PV8) {
    if (tid < 512) {
      uint32_t* o = reinterpret_cast<uint32_t*>(smem + O_V8 + (tid >> 6) * V8_BUF + 2048) + (tid & 63) * 2;
      o[0] = 0x18181818u; o[1] = 0x18181818u;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const int G = (int)gridDim.x;
  const int soloMode = (!ODD_SOLO || gcdInt(G, qtp) == 1) ? 0
                     : (gcdInt(G, qtp) == 2 && ((G & 1) == 0) && ((qtp & 3) == 2)) ? 1
                     : (gcdInt(G + 1, qtp) == 1) ? 2 : 3;
  auto itemAt = [&](int k, int& q0, int& row0, int& h) -> bool {
    const int b = (soloMode == 0) ? (int)blockIdx.x
                : (soloMode == 1) ? ((int)blockIdx.x ^ (k & 1))
                : (((int)blockIdx.x + k * (soloMode == 2 ? 1 : 3)) % G);
    const int item = b + k * G;
    if (item >= p.items) return false;
    if constexpr (ROW_HEADS) {
      const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
      h = rem / qtp;
      q0 = (rem - h * qtp) * (2 * BQ);
      row0 = rg * 4;
    } else {
      const int hq = rg4 * qtp;
      h = item / hq;
      const int rem = item - h * hq, rg = rem / qtp;
      q0 = (rem - rg * qtp) * (2 * BQ);
      row0 = rg * 4;
    }
    return true;
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      auto issueQ = [&](int kk) {
        int q0, row0, h;
        if (!itemAt(kk, q0, row0, h)) return;
        const int qs = kk & 1;
        if (kk >= QSLOTS) barWait(qEmpty + qs, ((uint32_t)(kk >> 1) - 1u) & 1u);
        const uint32_t dst = su(smem) + O_Q + (uint32_t)qs * Q_PAIR;
        if constexpr (ODD_SOLO) {
          const bool soloQ = (q0 + BQ >= n);
          barExpect(qFull + qs, soloQ ? Q_TILE : Q_PAIR);
          tma3(dst, &p.mq8, qFull + qs, h * D, q0, row0);
          if (!soloQ) tma3(dst + Q_TILE, &p.mq8, qFull + qs, h * D, q0 + BQ, row0);
        } else {
          const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
          barExpect(qFull + qs, Q_PAIR);
          tma3(dst,          &p.mq8, qFull + qs, h * D, q0, row0);
          tma3(dst + Q_TILE, &p.mq8, qFull + qs, h * D, q1, row0);
        }
      };
      issueQ(0);
      uint32_t u = 0;
      int q0, row0, h;
      for (int k = 0; itemAt(k, q0, row0, h); ++k) {
        issueQ(k + 1);
        const bool solo = ODD_SOLO && (q0 + BQ >= n);
        const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
        const uint32_t stgBytes = (solo ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG) - (uint32_t)V_BLK + V_TX;
#pragma unroll 1
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u & 3u);
          if (u >= NST) { barWait(empty + s, ((u >> 2) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          tma3(st,                    &p.mb,  full + s, t * BK,        q0,     h);
          if (!solo) tma3(st + BIAS_B, &p.mb, full + s, t * BK,        q1,     h);
          if (V8T && p.kv8p) {
            tma3(st + 2 * BIAS_B, &p.mk8t, full + s, 0, 128 * ((p.kv8pAtRg + (row0 >> 2)) * tiles + t), h);
          } else {
            if (V8T && p.k8t) tma3(st + 2 * BIAS_B, &p.mk8t, full + s, 0, 0, ((row0 >> 2) * 4 + h) * tiles + t);
            else tma3(st + 2 * BIAS_B,       &p.mk8, full + s, 2 * Wd + h*D,  t * BK, row0);
            if constexpr (V8T) {
#pragma unroll
              for (int r = 0; r < 4; ++r) tma3(st + 2 * BIAS_B + K_BLK + r * V_ROW, &p.mv8t, full + s, 0, t * 128 + h * D, row0 + r);
            } else tma3(st + 2 * BIAS_B+K_BLK, &p.mq,  full + s, 2 * Wd + h*D,  t * BK, row0);
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  const uint32_t bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase1 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase2 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase3 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t qBaseAddr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wg * 2048u, 0);
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(2 * BIAS_B + wg * 2048u), 0);
  const uint32_t v0Stage = __shfl_sync(~0u, smBase + (uint32_t)(2 * BIAS_B + K_BLK + wg * ((V8T && p.kv8p) ? 512u : (uint32_t)V_ROW)), 0);
  const uint64_t v8DescHi = ((uint64_t)(16 >> 4) << 16) | (((uint64_t)(((V8T && p.kv8p) ? 2048 : 512) >> 4)) << 32) | ((uint64_t)2 << 62);
  const uint32_t kd0Lo = (uint32_t)desc32(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  const uint32_t v8Base = smBase + (uint32_t)O_V8 + (uint32_t)wg * (2u * V8_BUF);
  // (PV8) this warpgroup's KV-tile V (f16 V/256, 64 keys x 64 B, TMA 64B swizzle) -> e4m3(V/16) at [dim][permuted key], 64B swizzle.
  // Warp w takes dims 8w..8w+7: 2 ldmatrix.x4.trans give (keys 8kb + 2tig, +1; dim 8w + g) for key blocks kb = 0..7.
  auto convV = [&](int s, uint32_t par) __attribute__((always_inline)) {
    if constexpr (PV8 && !V8T) {
      const uint32_t vst = v0Stage + (uint32_t)s * STG;
      uint32_t r[8];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int key = 8 * (4 * j + (lane >> 3)) + (lane & 7);
        const uint32_t addr = vst + (uint32_t)key * 64u + ((uint32_t)(warp ^ ((key >> 1) & 3)) << 4);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[4 * j]), "=r"(r[4 * j + 1]), "=r"(r[4 * j + 2]), "=r"(r[4 * j + 3]) : "r"(addr) : "memory");
      }
      uint32_t e[8];
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const uint32_t h = asU32(__hmul2(asH2(r[kb]), asH2(0x4c004c00u)));
        uint16_t e16;
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e16) : "r"(h));
        e[kb] = e16;
      }
      const int nrow = warp * 8 + g;
      const uint32_t rowA = v8Base + par * (uint32_t)V8_BUF + (uint32_t)nrow * 64u;
      const uint32_t swz = (uint32_t)((nrow >> 1) & 3) << 4;
#pragma unroll
      for (int q = 0; q < 4; ++q) {   // q = 2 ch + hh: logical bytes 32 ch + 16 hh + 4 tig .. +3 = key blocks 2q, 2q + 1
        const uint32_t w = __byte_perm(e[2 * q] | (e[2 * q + 1] << 16), 0u, 0x3120);   // (#411: V^T keys 0 8 1 9 ..; one-input PRMT)
        const uint32_t L0 = (uint32_t)(16 * q + 4 * tig);
        asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(rowA + (L0 ^ swz)), "r"(w) : "memory");
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    }
  };
  uint32_t u = 0;
  int q0, row0, h;
  for (int k = 0; itemAt(k, q0, row0, h); ++k) {
    const int qSlot = k & 1;
    barWait(qFull + qSlot, (uint32_t)(k >> 1) & 1u);
    const uint32_t q0Addr = qBaseAddr + (uint32_t)qSlot * Q_PAIR;
    const uint32_t q1Addr = q0Addr + Q_TILE;
    auto writeOut = [&](int qOff, const PVAcc<PV_HACC>& acc, uint32_t ovfBad = 0u) {
      const bool live = row0 + wg < p.rows;
      const float inv0 = acc.inv(0, PV_HACC ? p.outSc : 1.f), inv1 = acc.inv(1, PV_HACC ? p.outSc : 1.f);
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) r[et] = acc.packOut(et, side, inv, p.vsub);
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
        const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
        const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
        if (live && i < n) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
          if constexpr (PV_HACC) {
            if (acc.overflowed(side) || (EXP_FMA == 24 && (!isfinite(inv) || (ovfBad & (side ? 0x80000000u : 0x00008000u))))) { atomicExch(p.pvOvf, 1u); }
          }
        }
      }
    };
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    if constexpr (ODD_SOLO) {
      if (q0 + BQ >= n) {
        const uint64_t qd0 = desc32(q0Addr);
        PVAcc<PV_HACC> as{};
        __half2 ps = __float2half2_rn(-65504.f), ts = __float2half2_rn(-65504.f);
        uint32_t bFoldS = 0u, ovfBadS = 0u;
        uint32_t c0[16], c1[16];
        auto loadQK0 = [&](int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
          constexpr int N = decltype(widthTag)::value;
          constexpr bool IS_LAST = decltype(lastTag)::value;
          barWait(full + s, ph);
          const uint32_t bStg = (uint32_t)s * STG;
          auto loadB = [&](int off, uint32_t addr) {
            uint32_t r4[4]; ldsm4x(r4, addr);
            S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
          };
          loadB(0, bBase0 + bStg);
          if constexpr (N >= 32) loadB(4, bBase1 + bStg);
          if constexpr (N >= 48) loadB(8, bBase2 + bStg);
          if constexpr (N >= 64) loadB(12, bBase3 + bStg);
          if constexpr (IS_LAST) {
            const int baseJ = t * BK + 2 * tig;
#pragma unroll
            for (int nb = N / 8 - 2; nb < N / 8; ++nb) { // ChatGPT #307: LAST = ceil(last/16)*16
              const int j = baseJ + nb * 8;
              if (j + 1 >= n) {
                if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
                else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
              }
            }
          }
          fenceR(S); wgFence();
          const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
          if constexpr (N == 16) mmaS8Tail_SS(S, qd0, kd);
          else if constexpr (N == 32) mmaS8Half_SS(S, qd0, kd);
          else if constexpr (N == 48) mmaS8_48_SS(S, qd0, kd);
          else mmaS8_SS(S, qd0, kd);
          wgCommit();
        };
        auto softmaxPV0 = [&](int s, uint32_t (&S)[16], auto firstTag, auto widthTag) {
          constexpr bool IS_FIRST = decltype(firstTag)::value;
          constexpr int N = decltype(widthTag)::value;
          if constexpr (EXP_FMA == 24 && PV_HACC) {
            softmaxPV192s<IS_FIRST, N>(s, S, as, ps, ts, bFoldS, ovfBadS, startBaseS, startStepS, p.use195 ? 8.5f : 4.5f);
            return;
          }
          constexpr bool shift6 = (EXP_FMA == 2 || EXP_FMA == 3);
          __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
          for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
          if (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(ts)) | __hgt2_mask(x1, __high2half2(ts)))) {
            __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
            if constexpr (shift6) both = __hsub2(both, __float2half2_rn(6.0f));
            both = __hmax2(both, ps);
            const float2 nf = __half22float2(both);
            if constexpr (!IS_FIRST) {
              const float2 of = __half22float2(ps);
              const float c0s = exp2f(of.x - nf.x), c1s = exp2f(of.y - nf.y);
              as.scale(c0s, c1s);
            }
            const float thOff = PV_HACC ? ((EXP_FMA == 0 && p.use246) ? 8.5f : 4.5f) : (shift6 ? 14.f : 8.f);   // (#246)
            ts = __halves2half2(__float2half_rd(nf.x + thOff), __float2half_rd(nf.y + thOff));
            ps = both;
          }
          const __half2 p0 = __low2half2(ps), p1 = __high2half2(ps);
          const uint32_t start = startBaseS + (uint32_t)s * startStepS;
          as.fence();
          auto doKk = [&](auto kkTag) {
            constexpr int kk = decltype(kkTag)::value;
            const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
            const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
            const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
            const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
            S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
            S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
            S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
            S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
            wgFence();
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            as.mma(S + 4 * kk, vd);
          };
          doKk(std::integral_constant<int, 0>{});
          if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
          if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
          if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
          wgCommit();
        };
        int curS = (int)(u & 3u);
        uint32_t curPh = (u >> 2) & 1u;
        loadQK0(0, curS, curPh, c0, W64, std::false_type{});
        wgWait0();
        fenceR(c0);
        auto runSolo = [&](int t, auto firstTag, auto curW, auto hasNext, auto nxtW, auto nxtLast) {
          if constexpr (!decltype(hasNext)::value) {
            if (lane == 0) barArrive(qEmpty + qSlot);
          }
          softmaxPV0(curS, c0, firstTag, curW);
          if constexpr (decltype(hasNext)::value) {
            const int nxtS = (curS + 1) & 3;
            const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
            loadQK0(t + 1, nxtS, nxtPh, c1, nxtW, nxtLast);
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            fenceR(c0); as.fence();
            if (lane == 0) barArrive(empty + curS);
            wgWait0();
            fenceR(c1);
#pragma unroll
            for (int i = 0; i < 16; ++i) c0[i] = c1[i];
            curS = nxtS; curPh = nxtPh;
          } else {
            wgWait0();
            fenceR(c0); as.fence();
            if (lane == 0) barArrive(empty + curS);
          }
        };
        runSolo(0, std::true_type{}, W64, std::true_type{}, W64, std::false_type{});
        ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u)
          runSolo(t, std::false_type{}, W64, std::true_type{}, W64, std::false_type{});
        runSolo(tiles - 2, std::false_type{}, W64, std::true_type{}, WL, std::true_type{});
        ++u;
        runSolo(tiles - 1, std::false_type{}, WL, std::false_type{}, WL, std::true_type{});
        ++u;
        writeOut(q0, as, ovfBadS);
        continue;
      }
    }
    const uint64_t qd0 = desc32(q0Addr), qd1 = desc32(q1Addr);
    PVAcc<PV_HACC> a0{}, a1{};
    __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
    __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
    uint32_t bFold0 = 0u, bFold1 = 0u, ovfBad0 = 0u, ovfBad1 = 0u;
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) {
        uint32_t r4[4]; ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      loadB(0, bBase0 + bStg);
      if constexpr (N >= 32) loadB(4, bBase1 + bStg);
      if constexpr (N >= 48) loadB(8, bBase2 + bStg);
      if constexpr (N >= 64) loadB(12, bBase3 + bStg);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = N / 8 - 2; nb < N / 8; ++nb) { // ChatGPT #307: LAST = ceil(last/16)*16
          const int j = baseJ + nb * 8;
          if (j + 1 >= n) {
            if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
            else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
          }
        }
      }
      fenceR(S); wgFence();
      const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
      const uint64_t qa = tq == 0 ? qd0 : qd1;
      if constexpr (N == 16) mmaS8Tail_SS(S, qa, kd);
      else if constexpr (N == 32) mmaS8Half_SS(S, qa, kd);
      else if constexpr (N == 48) mmaS8_48_SS(S, qa, kd);
      else mmaS8_SS(S, qa, kd);
      wgCommit();
    };
    auto softmaxPV = [&](int s, uint32_t (&S)[16], PVAcc<PV_HACC>& acc,
                         __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad, auto firstTag, auto widthTag) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      if constexpr (PV8) {
        softmaxPV8<IS_FIRST, N, PV8_E5>(S, acc, threshold, bFold, ovfBad, V8T ? (v0Stage + (uint32_t)s * STG) : (v8Base + (u & 1u) * (uint32_t)V8_BUF), v8DescHi, p.pv8Th);
        return;
      }
      if constexpr (EXP_FMA == 24 && PV_HACC) {
        softmaxPV192s<IS_FIRST, N>(s, S, acc, peaks, threshold, bFold, ovfBad, startBaseS, startStepS, p.use195 ? 8.5f : 4.5f);
        return;
      }
      constexpr bool shift6 = (EXP_FMA == 2 || EXP_FMA == 3);
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      if (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        if constexpr (shift6) both = __hsub2(both, __float2half2_rn(6.0f));
        both = __hmax2(both, peaks);
        const float2 nf = __half22float2(both);
        if constexpr (!IS_FIRST) {
          const float2 of = __half22float2(peaks);
          const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
          acc.scale(c0, c1);
        }
        const float thOff = PV_HACC ? ((EXP_FMA == 0 && p.use246) ? 8.5f : 4.5f) : (shift6 ? 14.f : 8.f);   // (#246)
        threshold = __halves2half2(__float2half_rd(nf.x + thOff), __float2half_rd(nf.y + thOff));
        peaks = both;
      }
      const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      acc.fence();
      auto doKk = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
        const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
        const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
        const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
        S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
        S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
        S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
        S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
        acc.mma(S + 4 * kk, vd);
      };
      doKk(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      wgCommit();
    };
    uint32_t carry[16], next[16];
    int curS = (int)(u & 3u);
    uint32_t curPh = (u >> 2) & 1u;
    loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
    convV(curS, u & 1u);
    wgWait0();
    fenceR(carry);
    auto runStep = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
      softmaxPV(curS, carry, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
      loadQK_Q(1, t, curS, curPh, next, curW, curLast);
      wgWait0();
      fenceR(carry); fenceR(next); a0.fence();
      if constexpr (!decltype(hasNext)::value) {
        if (lane == 0) barArrive(qEmpty + qSlot);
      }
      softmaxPV(curS, next, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
      if constexpr (decltype(hasNext)::value) {
        const int nxtS = (curS + 1) & 3;
        const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
        loadQK_Q(0, t + 1, nxtS, nxtPh, carry, nxtW, nxtLast);
        convV(nxtS, (u + 1u) & 1u);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceR(next); a1.fence();
        if (lane == 0) barArrive(empty + curS);
        wgWait0();
        fenceR(carry);
        curS = nxtS; curPh = nxtPh;
      } else {
        wgWait0();
        fenceR(next); a1.fence();
        if (lane == 0) barArrive(empty + curS);
      }
    };
    runStep(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
    ++u;
#pragma unroll 1
    for (int t = 1; t < tiles - 2; ++t, ++u)
      runStep(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
    runStep(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
    ++u;
    runStep(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
    ++u;
    writeOut(q0,      a0, ovfBad0);
    writeOut(q0 + BQ, a1, ovfBad1);
  }
#endif
}
// 8-bit (E4M3 Q/K, FP16 V/Bias) R=4 rows x TQ=3 query tiles (enabled by PV_HACC):
// NST=4, QSLOTS=1, 223,312 B SMEM; decomposes qt1 = 3*nTrip + 2*nPair (zero dummy tiles, -20%..-30% KV passes).
template <int LAST, bool ROW_HEADS, int EXP_FMA>
__global__ void __launch_bounds__(640, 1) streamRows8_4x3K(const __grid_constant__ Params p) {
#if LF_FL90
  constexpr int D = 32, NST = 4, QSLOTS = 1;
  constexpr int K_BLK = 4 * BK * D;                // 8192 B (4 rows x 64x32 e4m3)
  constexpr int V_BLK = 4 * BK * D * 2;            // 16384 B (4 rows x 64x32 half)
  constexpr int STG = 3 * BIAS_B + K_BLK + V_BLK;  // 49152 B/stage
  constexpr int Q_TILE = 4 * BQ * D;               // 8192 B (4 rows x 64x32 e4m3)
  constexpr int Q_TRIPLE = 3 * Q_TILE;             // 24576 B
  constexpr int O_ONES = NST * STG;                // 196608
  constexpr int O_Q = O_ONES + 2048;               // 198656
  constexpr int O_BARS = O_Q + QSLOTS * Q_TRIPLE;  // 223232
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8; // 223312 <= 232448
  static_assert(TOTAL_B <= 232448, "streamRows8_4x3K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = p.nk ? p.nk : ((n + BK - 1) / BK);
  const int qt1 = (n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const int nPair = (qt1 % 3 == 0) ? 0 : (qt1 % 3 == 2) ? 1 : 2;
  const int nTrip = (qt1 - 2 * nPair) / 3;
  const int qtp = nTrip + nPair;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    barInit(qFull, 1); barInit(qEmpty, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = (EXP_FMA == 24) ? (p.use195 ? 0x1c001c00u : 0x2c002c00u) : ((EXP_FMA == 0 && p.use246) ? 0x2c002c00u : 0x3c003c00u);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const int G = (int)gridDim.x;
  const int rotMode = (nPair == 0 || gcdInt(G, qtp) == 1) ? 0
                    : (gcdInt(G + 1, qtp) == 1) ? 1
                    : (gcdInt(G + 3, qtp) == 1) ? 3 : 5;
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isPair) -> bool {
    const int c = (int)blockIdx.x;
    int item;
    if (k < p.tailP) {
      const int b = (rotMode == 0) ? c : ((c + k * rotMode) % G);
      item = b + k * G;
      if (item >= p.items) return false;
    } else {
      if (c + k * G >= p.items) return false;
      item = tailBalItem(p, k, c, G, qtp, nTrip);
    }
    int qi;
    if constexpr (ROW_HEADS) {
      const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
      h = rem / qtp; qi = rem - h * qtp; row0 = rg * 4;
    } else {
      const int hq = rg4 * qtp;
      h = item / hq; const int rem = item - h * hq, rg = rem / qtp;
      qi = rem - rg * qtp; row0 = rg * 4;
    }
    isPair = (qi >= nTrip);
    q0 = (isPair ? (nTrip * 3 + (qi - nTrip) * 2) : (qi * 3)) * BQ;
    return true;
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0; int kvPre = 0;
      int q0, row0, h; bool isPair;
      const uint32_t qDst = su(smem) + O_Q;
      for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
        if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
        barExpect(qFull, isPair ? (uint32_t)(2 * Q_TILE) : (uint32_t)Q_TRIPLE);
        tma3(qDst,          &p.mq8, qFull, h * D, q0,      row0);
        tma3(qDst + Q_TILE, &p.mq8, qFull, h * D, q0 + BQ, row0);
        if (!isPair) tma3(qDst + 2 * Q_TILE, &p.mq8, qFull, h * D, q0 + 2 * BQ, row0);
        const uint32_t stgBytes = isPair ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG;
#pragma unroll 1
        for (int t = kvPre; t < tiles; ++t, ++u) {
          const int s = (int)(u & 3u);
          if (u >= NST) { barWait(empty + s, ((u >> 2) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          tma3(st,                    &p.mb,  full + s, t * BK,       q0,          h);
          tma3(st + BIAS_B,           &p.mb,  full + s, t * BK,       q0 + BQ,     h);
          if (!isPair) tma3(st + 2 * BIAS_B, &p.mb, full + s, t * BK, q0 + 2 * BQ, h);
          tma3(st + 3 * BIAS_B,       &p.mk8, full + s, 2 * Wd + h*D, t * BK,      row0);
          tma3(st + 3 * BIAS_B+K_BLK, &p.mq,  full + s, 2 * Wd + h*D, t * BK,      row0);
        }
        kvPre = 0;
        {   // KV-first: the next item's first stages, into their ordinary slots, before the wait for the query slot
          int q0n = 0, row0n = 0, hn = 0; bool pairN = false;
          if (p.kvf > 0 && itemAt(k + 1, q0n, row0n, hn, pairN)) {
            const uint32_t stgBytesN = pairN ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG;
            const int lim = p.kvf < NST - 1 ? p.kvf : NST - 1;
#pragma unroll 1
            for (int pre = 0; pre < lim && pre < tiles; ++pre, ++u, ++kvPre) {
              const int s = (int)(u & 3u);
              if (u >= NST) { barWait(empty + s, ((u >> 2) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
              const uint32_t st = su(smem) + (uint32_t)s * STG;
              barExpect(full + s, stgBytesN);
              tma3(st,                    &p.mb,  full + s, pre * BK,       q0n,          hn);
              tma3(st + BIAS_B,           &p.mb,  full + s, pre * BK,       q0n + BQ,     hn);
              if (!pairN) tma3(st + 2 * BIAS_B, &p.mb, full + s, pre * BK, q0n + 2 * BQ, hn);
              tma3(st + 3 * BIAS_B,       &p.mk8, full + s, 2 * Wd + hn*D, pre * BK,      row0n);
              tma3(st + 3 * BIAS_B+K_BLK, &p.mq,  full + s, 2 * Wd + hn*D, pre * BK,      row0n);
            }
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  const uint32_t bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase1 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase2 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase3 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t q0Addr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wg * 2048u, 0);
  const uint32_t q1Addr = q0Addr + Q_TILE, q2Addr = q0Addr + 2u * Q_TILE;
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(3 * BIAS_B + wg * 2048u), 0);
  const uint32_t v0Stage = __shfl_sync(~0u, smBase + (uint32_t)(3 * BIAS_B + K_BLK + wg * 4096u), 0);
  const uint32_t kd0Lo = (uint32_t)desc32(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  const uint64_t qd0 = desc32(q0Addr), qd1 = desc32(q1Addr), qd2 = desc32(q2Addr);
  uint32_t u = 0;
  int q0, row0, h; bool isPair;
  for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
    barWait(qFull, (uint32_t)(k & 1));
    auto writeOut = [&](int qOff, const PVAcc<true>& acc, uint32_t ovfBad = 0u) {
      const bool live = row0 + wg < p.rows;
      const float inv0 = acc.inv(0, p.outSc), inv1 = acc.inv(1, p.outSc);
      uint32_t bad = 0u;     // (the written sides' expCarry2(sideSum): LF_FL_PVOVF)
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) r[et] = acc.packOut(et, side, inv, p.vsub);
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
        const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
        const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
        if (live && i < n) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
          bad |= expCarry2(acc.sideSum(r, side));
          if constexpr (EXP_FMA == 24) if (ovfBad & (side ? 0x80000000u : 0x00008000u)) bad |= 0x80008000u;
        }
      }
      if (bad & 0x80008000u) { atomicExch(p.pvOvf, 1u); }
    };
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) {
        uint32_t r4[4]; ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      loadB(0, bBase0 + bStg);
      if constexpr (N >= 32) loadB(4, bBase1 + bStg);
      if constexpr (N >= 48) loadB(8, bBase2 + bStg);
      if constexpr (N >= 64) loadB(12, bBase3 + bStg);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = N / 8 - 2; nb < N / 8; ++nb) { // ChatGPT #307: LAST = ceil(last/16)*16
          const int j = baseJ + nb * 8;
          if (j + 1 >= n) {
            if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
            else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
          }
        }
      }
      fenceR(S); wgFence();
      const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
      const uint64_t qd = (tq == 0) ? qd0 : ((tq == 1) ? qd1 : qd2);
      if constexpr (N == 16) mmaS8Tail_SS(S, qd, kd);
      else if constexpr (N == 32) mmaS8Half_SS(S, qd, kd);
      else if constexpr (N == 48) mmaS8_48_SS(S, qd, kd);
      else mmaS8_SS(S, qd, kd);
      wgCommit();
    };
    auto softmaxPV = [&](int s, uint32_t (&S)[16], PVAcc<true>& acc,
                         __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad, auto firstTag, auto widthTag) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      if constexpr (EXP_FMA == 24) {
        softmaxPV192s<IS_FIRST, N>(s, S, acc, peaks, threshold, bFold, ovfBad, startBaseS, startStepS, p.use195 ? 8.5f : 4.5f);
        return;
      }
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      if (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        both = __hmax2(both, peaks);
        const float2 nf = __half22float2(both);
        if constexpr (!IS_FIRST) {
          const float2 of = __half22float2(peaks);
          acc.scale(exp2f(of.x - nf.x), exp2f(of.y - nf.y));
        }
        const float th246 = (EXP_FMA == 0 && p.use246) ? 8.5f : 4.5f;   // (#246)
        threshold = __halves2half2(__float2half_rd(nf.x + th246), __float2half_rd(nf.y + th246));
        peaks = both;
      }
      const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      acc.fence();
      auto doKk = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
        const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
        const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
        const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
        S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
        S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
        S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
        S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
        acc.mma(S + 4 * kk, vd);
      };
      doKk(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      wgCommit();
    };
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    if (isPair) {
      PVAcc<true> a0{}, a1{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, ovfBad0 = 0u, ovfBad1 = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u & 3u); uint32_t curPh = (u >> 2) & 1u;
      loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      auto runStep2 = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
        softmaxPV(curS, carry, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
        loadQK_Q(1, t, curS, curPh, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next); a0.fence();
        if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
        softmaxPV(curS, next, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          const int nxtS = (curS + 1) & 3;
          const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
          loadQK_Q(0, t + 1, nxtS, nxtPh, carry, nxtW, nxtLast);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(next); a1.fence();
          if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(carry);
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(next); a1.fence();
          if (lane == 0) barArrive(empty + curS);
        }
      };
      runStep2(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u)
        runStep2(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
      runStep2(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
      runStep2(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      writeOut(q0, a0, ovfBad0); writeOut(q0 + BQ, a1, ovfBad1);
    } else {
      PVAcc<true> a0{}, a1{}, a2{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfBad0 = 0u, ovfBad1 = 0u, ovfBad2 = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u & 3u); uint32_t curPh = (u >> 2) & 1u;
      loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      auto runStep3 = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
        softmaxPV(curS, carry, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
        loadQK_Q(1, t, curS, curPh, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next); a0.fence();
        softmaxPV(curS, next, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
        loadQK_Q(2, t, curS, curPh, carry, curW, curLast);
        wgWait0(); fenceR(next); fenceR(carry); a1.fence();
        if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
        softmaxPV(curS, carry, a2, peaks2, thresh2, bFold2, ovfBad2, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          const int nxtS = (curS + 1) & 3;
          const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
          loadQK_Q(0, t + 1, nxtS, nxtPh, next, nxtW, nxtLast);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(carry); a2.fence();
          if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(next);
#pragma unroll
          for (int i = 0; i < 16; ++i) carry[i] = next[i];
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(carry); a2.fence();
          if (lane == 0) barArrive(empty + curS);
        }
      };
      runStep3(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u)
        runStep3(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
      runStep3(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
      runStep3(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      writeOut(q0, a0, ovfBad0); writeOut(q0 + BQ, a1, ovfBad1); writeOut(q0 + 2 * BQ, a2, ovfBad2);
    }
  }
#endif
}
template <int LAST, bool ROW_HEADS, int EXPF, bool SPLIT, bool PV8, bool V8T, bool BT, int QSL, bool PV8_E5>
__global__ void __launch_bounds__(640, 1) streamRows8_4x4K(const __grid_constant__ Params p) {
  constexpr int EXP_FMA = EXPF % 100; constexpr bool FZ = EXPF >= 100;   // (#756: see flFrozen16 / flFrozen8)
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
  constexpr bool SPARSE64 = (EXPF >= 300 && EXPF < 400);
  constexpr bool SPARSE = (EXPF >= 200 && EXPF < 300) || SPARSE64;
#else
  constexpr bool SPARSE = (EXPF >= 200 && EXPF < 300);
#endif
  static_assert(!SPARSE || V8T, "SPARSE 8-bit requires V8T (convV non-V8T uses per-step u&1)");
  constexpr bool HOIST_U = SPARSE && (!PV8 || V8T);
#if LF_FL90
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
  using SpMaskT = std::conditional_t<SPARSE64, uint64_t, uint32_t>;
#endif
  constexpr int D = 32, NST = 3, QSLOTS = QSL;
  // (fable, ChatGPT #477, mirroring Gemini's 16-bit P8: EXP_FMA == 26 is the EXP_FMA 24 kernel for QT = 4q + 2 with no triples - a group of
  //  EIGHT rows runs q quads on rows 0..3, q quads on rows 4..7 and ONE pair item of 8 rows x 2 query tiles: warpgroup wg takes query
  //  tile wg & 1 and rows 4 (wg >> 1) .. + 3 with the same BS8 quad loop. A pair stage holds bias 0 / 1, the second group's KV8P box in the
  //  place of bias 2 / 3 and that box's '|1' strip in a 2 KiB pad before the first group's box: 52 KiB a stage. Same arithmetic per
  //  (row, query tile, key tile) as the 4x4 + 4x3 mix: byte-identical output.)
  // (#720, reported by @Danialgharaie: QSL == 2 keeps two Q slots, item k in slot k & 1, so an item's Q is requested while the item
  //  before it still runs. V8T forms only: they have the 32 KiB to spare. Same arithmetic, byte-identical.)
  static_assert(QSL == 1 || (QSL == 2 && V8T), "two Q slots need the V8T stage sizes");
  // (claude #791, ANaka's 4q + 1 dispatch: EXP_FMA == 27 is the P8 form for 13 query tiles - a group of eight rows runs quads 0..3 and 4..7
  //  on either half, the 8-row pair 8..9 and a triple 10..12 on either half: 7 items for 8. A triple is told by its q0, isPair stays the pair)
  constexpr bool P8T = (EXP_FMA == 27);
  constexpr bool P8 = (EXP_FMA == 26) || P8T;
  constexpr int EF = (P8 || EXP_FMA == 28) ? 24 : EXP_FMA;   // 128/228: frozen 124/224 with DANIAL's 19-tile item map
  static_assert(!P8 || (PV8 && V8T && !SPLIT), "P8 is a PV8 V8T form");
  constexpr bool P8_KVB_BIAS = P8;   // (the pair item's second K / V box is requested by the BIAS producer warp, which has two requests to spare there: one cold box an issuer - the issuer-queue law)
  constexpr int KV0 = 4 * BIAS_B + (P8 ? 2048 : 0);   // (the stage's K / V block; P8: after the second box's '|1' strip)
  constexpr int K_BLK = 4 * BK * D;                // 8192 B (4 rows x 64x32 e4m3)
  static_assert(!V8T || PV8, "V8T is a PV8 form");
  constexpr int V_ROW = V8T ? 2560 : 4096;         // (V8T: a row's e4m3 [40][64] V tile, the '|1' rows 32..39 written once)
  constexpr int V_BLK = 4 * V_ROW;                 // 16384 B (4 rows x 64x32 half), V8T 10240
  constexpr int STG = KV0 + K_BLK + V_BLK;          // 57344 B/stage (V8T 51200)
  constexpr uint32_t V_TX = V8T ? 4u * 2048u : (uint32_t)V_BLK;   // (bytes the V loads bring a stage)
  constexpr int Q_TILE = 4 * BQ * D;               // 8192 B (4 rows x 64x32 e4m3)
  constexpr int Q_TRIPLE = 4 * Q_TILE;             // 32768 B (4 query tiles; name kept)
  constexpr int O_ONES = NST * STG;                // 172032
  constexpr int O_Q = O_ONES + 2048;               // 174080
  constexpr int O_BARS = O_Q + QSLOTS * Q_TRIPLE;  // 206848
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8; // 206912 <= 232448
  static_assert(TOTAL_B + (SPARSE ? 64 : 0) <= 232448, "streamRows8_4x4K smem");
  constexpr int V8_BUF = 40 * 64;                  // (PV8) a warpgroup's e4m3 [40][64] V tile, 2 per warpgroup
  constexpr int O_V8 = (TOTAL_B + 1023) / 1024 * 1024;
  static_assert(!PV8 || V8T || O_V8 + 8 * V8_BUF <= 232448, "streamRows8_4x4K PV8 smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  uint32_t* spMeta = reinterpret_cast<uint32_t*>(smem + ((TOTAL_B + 15) & ~15));
  auto rdSpMeta = [&](int slot) __attribute__((always_inline)) -> uint32_t {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(su(spMeta + slot)));
    return v;
  };
  auto wrSpMeta = [&](int slot, uint32_t v) __attribute__((always_inline)) {
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(su(spMeta + slot)), "r"(v) : "memory");
  };
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31;   // (warp-uniform for ptxas, Gemini wgU: R2UR 134 -> 109; GH200 R10 8a2 kernel 1400 -13.4, 1000 -8.9, 800 0 ms a fold, bytes equal)
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = p.nk ? p.nk : ((n + BK - 1) / BK);
  const int qt1 = (n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  // (#890: the 4q + 1 form for any q - its triple starts at query tile 4 (q - 1) + 2 = qt1 - 3; 13 tiles: 10)
  const int triQ0 = (qt1 - 3) * BQ;
  auto isTri = [triQ0](bool pr, int q) { return P8T && !pr && q >= triQ0; };
  // (claude, #154) quads, then triples: qt1 = 4 nQuad + 3 nTrip (below: nTrip = the QUAD count, nPair = the TRIPLE
  // count, isPair = a triple item - the 4x3 names kept so the diff stays small)
  const int nPair = (4 - (qt1 % 4)) % 4;
  const int nTrip = (qt1 - 3 * nPair) / 4;
  const int qtp = nTrip + nPair;
  // (Fable dual-warp TMA law + ChatGPT single-mbarrier count=2): 3 producer warps on EXP_FMA==24 && LAST==64 (8a 1400);
  // all other 8a/8b variants stay single-warp byte-identical.
  constexpr bool MULTI_PROD = (EF == 24 && LAST == 64);
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, MULTI_PROD ? 2 : 1); barInit(empty + s, 16); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = (EF == 24) ? ((FZ ? true : p.use195) ? 0x1c001c00u : 0x2c002c00u) : ((EF == 0 && (FZ ? false : p.use246)) ? 0x2c002c00u : 0x3c003c00u);
  if constexpr (V8T) {   // the '|1' rows 32..39 of every stage's four V tiles (3 x 4 x 512 B)
    if (tid < 512) {
      if ((FZ ? true : p.kv8p)) {
#pragma unroll
        for (int s = 0; s < NST; ++s)
        {
          reinterpret_cast<uint32_t*>(smem + s * STG + KV0 + K_BLK + 8192)[tid] = 0x18181818u;
          if constexpr (P8) reinterpret_cast<uint32_t*>(smem + s * STG + 4 * BIAS_B)[tid] = 0x18181818u;   // (the pair item's second box)
        }
      } else {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const int w = tid * 3 + k, slot = w >> 7;
          reinterpret_cast<uint32_t*>(smem + (slot >> 2) * STG + KV0 + K_BLK + (slot & 3) * 2560 + 2048)[w & 127] = 0x18181818u;
        }
      }
    }
  } else if constexpr (PV8) {   // the '|1' rows 32..39 of all 8 e4m3 V tiles: 2^-4 (0x18), any swizzle
    if (tid < 512) {
      uint32_t* o = reinterpret_cast<uint32_t*>(smem + O_V8 + (tid >> 6) * V8_BUF + 2048) + (tid & 63) * 2;
      o[0] = 0x18181818u; o[1] = 0x18181818u;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int G = (int)gridDim.x;
  // (fable #664b / #664c / #670 / #673: the packed dense Q exists only where the last key tile is wider than 32, so the
  //  <16> / <32> bodies carry none of its paths)
  const int qHpK = (LAST > 32) ? p.qHp : 0;
  const bool qOrdK = (LAST > 32) && ((FZ && !SPARSE) ? 1 : p.qOrd);
  const bool qHintK = (LAST > 32) && ((FZ && !SPARSE) ? 1 : p.qHint) >= 1;
  const bool bHintK = (FZ ? 0 : p.bHint) || ((LAST > 32) && (FZ ? 1 : p.qHint) >= 2);
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isPair) -> bool {
    const int c = (int)blockIdx.x;
    if constexpr (EXP_FMA == 28) {
      // DANIAL (@Danialgharaie): 19 query tiles per four rows = four quads and a triple (grid coprime to 5, R2UR=2).
      const int raw = k * G + c;
      if (raw >= p.items) return false;
      int g, qi;
      if (k < p.tailP) {
        g = (int)((unsigned)raw / 5u);
        qi = raw - 5 * g;
      } else {
        const int j = k - p.tailP, x = j * G + c;
        const int u = j * p.tailE + min(c, p.tailE), v = x - u;
        const int quads = min(u, p.tailHA) + min(v, p.tailHB);
        const bool full = c < p.tailE ? u < p.tailHA : v < p.tailHB;
        g = (int)((unsigned)p.tailP / 5u) * G + (full ? quads >> 2 : x - quads);
        qi = full ? (quads & 3) : 4;
      }
      const int hi = (g >= 2 * rg4), r = g - hi * (2 * rg4), lo = (r >= rg4);
      h = 2 * hi + lo; row0 = 4 * (r - lo * rg4);
      isPair = qi == 4;
      q0 = qi * 4 * BQ;
      return true;
    }
    if constexpr (P8T) {
      const int qF = qt1 / 4, nQ = 2 * (qF - 1), per = nQ + 3;
      int grp, kd;
      if (p.tailHA == 0) {
        int item;
        if (k < p.fullWaves) {
          const int rm = (int)p.rotMode;
          const uint32_t t = (uint32_t)(c + k * rm);
          const int b = (rm == 0) ? c : (int)(t - __umulhi(t + 1u, p.invG) * (uint32_t)G);
          item = b + k * G;
        } else { item = c + k * G; if (item >= p.items) return false; }
        grp = (int)__umulhi((uint32_t)item + 1u, p.invQ); kd = item - per * grp;
      }
      else if (k < p.tailP) { const int item = k * G + c; grp = (int)((unsigned)item / 7u); kd = item - 7 * grp; }
      else {
        const int a = p.tailHA, d = p.tailHB, tc = G - a - d, r = k - p.tailP;
        const int cls = c < a ? 0 : (c < a + d ? 1 : 2);
        const int nb = cls == 0 ? 6 : (cls == 1 ? 5 : 3), nt = cls == 0 ? 1 : (cls == 1 ? 2 : 5);
        if (r >= nb + nt) return false;
        if (r < nb) { const int j = (r < 3) ? r * G + c : 3 * G + (r - 3) * (a + d) + c; const int q5 = (int)((unsigned)j / 5u); grp = p.tailG0 + q5; kd = j - 5 * q5; }
        else {
          const int q = r - nb, j = (q == 0) ? c : (q == 1 ? G + c - a : G + d + tc + (q - 2) * tc + c - a - d);
          grp = p.tailG0 + (j >> 1); kd = 5 + (j & 1);
        }
      }
      const int rg8 = (p.rows + 7) / 8;
      int g8;
      if (!ROW_HEADS || (heads == 4 && qOrdK)) {
        if (heads == 4) {
          const int hi = (grp >= 2 * rg8), r = grp - hi * (2 * rg8), lo = (r >= rg8);
          h = 2 * hi + lo; g8 = r - lo * rg8;
        } else { h = (int)__umulhi((uint32_t)grp + 1u, p.invRg); g8 = grp - h * rg8; }
      } else if (heads == 4) { g8 = grp >> 2; h = grp & 3; }
      else { g8 = (int)__umulhi((uint32_t)grp + 1u, p.invH); h = grp - g8 * heads; }
      isPair = (kd == nQ);
      if (kd < nQ) { const int hf = (kd >= qF - 1) ? 1 : 0; row0 = g8 * 8 + hf * 4; q0 = (kd - hf * (qF - 1)) * 4 * BQ; }
      else if (kd == nQ) { row0 = g8 * 8; q0 = 2 * nQ * BQ; }
      else { row0 = g8 * 8 + (kd - nQ - 1) * 4; q0 = triQ0; }
      return true;
    }
    if constexpr (P8) {
      const int p8FullQ = qt1 / 4, p8PerG8 = 2 * p8FullQ + 1, p8Rg8 = (p.rows + 7) / 8;
      int item;
      if (k < p.fullWaves) {
        const int rm = (int)p.rotMode;
        const uint32_t t = (uint32_t)(c + k * rm);
        const int b = (rm == 0) ? c : (int)(t - __umulhi(t + 1u, p.invG) * (uint32_t)G);
        item = b + k * G;
      } else {
        item = c + k * G;
        if (item >= p.items) return false;
      }
      const uint32_t grp = __umulhi((uint32_t)item + 1u, p.invQ);
      const int qi = item - (int)grp * p8PerG8;
      int g8;
      if constexpr (ROW_HEADS) {
        if (heads == 4 && qOrdK) {
          const int g = (int)grp;
          const int hi = (g >= 2 * p8Rg8), r = g - hi * (2 * p8Rg8), lo = (r >= p8Rg8);
          h = 2 * hi + lo; g8 = r - lo * p8Rg8;
        } else if (heads == 4) {
          g8 = (int)(grp >> 2); h = (int)(grp & 3u);
        } else {
          g8 = (int)__umulhi(grp + 1u, p.invH); h = (int)grp - g8 * heads;
        }
      } else {
        if (heads == 4) {
          const int g = (int)grp;
          const int hi = (g >= 2 * p8Rg8), r = g - hi * (2 * p8Rg8), lo = (r >= p8Rg8);
          h = 2 * hi + lo; g8 = r - lo * p8Rg8;
        } else {
          h = (int)__umulhi(grp + 1u, p.invRg); g8 = (int)grp - h * p8Rg8;
        }
      }
      if (qi < p8FullQ) { isPair = false; row0 = g8 * 8; q0 = qi * 4 * BQ; }
      else if (qi < 2 * p8FullQ) { isPair = false; row0 = g8 * 8 + 4; q0 = (qi - p8FullQ) * 4 * BQ; }
      else { isPair = true; row0 = g8 * 8; q0 = p8FullQ * 4 * BQ; }
      return true;
    }
    if constexpr (SPLIT) {
      if (!split16Item(p, k, c, G, heads, q0, row0, h, isPair)) return false;
      if (heads == 4 && qOrdK) {
        const int g = row0 + h;
        const int hi = (g >= 2 * rg4), r = g - hi * (2 * rg4), lo = (r >= rg4);
        h = 2 * hi + lo; row0 = 4 * (r - lo * rg4);
      }
      if constexpr (SPARSE) {
        // (#1256, ChatGPT's deal + fable's test: G is a multiple of 4, so every CTA kept ONE query quarter for all its full quartets; with
        //  sparse masks the quarters cost unequal work. Rotate the full quartets by their row group; lone quads and triples keep their
        //  place. Same items, same bytes, other owners)
        if (!isPair && (k < p.tailP || (k == p.tailP && c < p.tailE)) && (k * G + c) < p.tailHA)
          q0 = (((q0 / (4 * BQ)) - (row0 >> 2)) & 3) * (4 * BQ);
      }
      return true;
    }
    uint32_t grp;
    int qi;
    if (k < p.tailP) {
      const int rm = (int)p.rotMode;
      const uint32_t t = (uint32_t)(c + k * rm);
      const int b = (rm == 0) ? c : (int)(t - __umulhi(t + 1u, p.invG) * (uint32_t)G);
      const int item = b + k * G;
      if (item >= p.items) return false;
      grp = __umulhi((uint32_t)item + 1u, p.invQ);
      qi = item - (int)grp * qtp;
    } else {
      if (c + k * G >= p.items) return false;
      const int j = k - p.tailP, x = j * G + c;
      const int u = j * p.tailE + min(c, p.tailE), v = x - u;
      const int D = min(u, p.tailHA) + min(v, p.tailHB);
      if ((c < p.tailE) ? (u < p.tailHA) : (v < p.tailHB)) {
        const uint32_t loc = __umulhi((uint32_t)D + 1u, p.invF);
        grp = (uint32_t)p.tailG0 + loc;
        qi = D - (int)loc * nTrip;
      } else {
        const int rr = x - D;
        const uint32_t loc = __umulhi((uint32_t)rr + 1u, p.invS);
        grp = (uint32_t)p.tailG0 + loc;
        qi = nTrip + rr - (int)loc * nPair;
      }
    }
    if constexpr (ROW_HEADS) {
      if (heads == 4 && qOrdK) {
        const int g = (int)grp;
        const int hi = (g >= 2 * rg4), r = g - hi * (2 * rg4), lo = (r >= rg4);
        h = 2 * hi + lo; row0 = 4 * (r - lo * rg4);
      } else if (heads == 4) {
        row0 = (int)(grp >> 2) * 4; h = (int)(grp & 3u);
      } else {
        const int rg = (int)__umulhi(grp + 1u, p.invH);
        h = (int)grp - rg * heads; row0 = rg * 4;
      }
    } else {
      h = (int)__umulhi(grp + 1u, p.invRg);
      row0 = ((int)grp - h * rg4) * 4;
    }
    isPair = (qi >= nTrip);
    q0 = (isPair ? (nTrip * 4 + (qi - nTrip) * 3) : (qi * 4)) * BQ;
    return true;
  };
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
  auto getItemMask = [&](int q0, int row0, int h, bool isPair) -> SpMaskT {
    if constexpr (!SPARSE) { return (SpMaskT)0xffffffffu; }
    else if constexpr (SPARSE64) {
      if (row0 >= p.rows) {
        const uint64_t padFull = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
        uint64_t mPad = 7ull;
        if constexpr (LAST < 64) { mPad |= (1ull << (tiles - 1)); }
        return mPad & padFull;
      }
      const uint32_t* buf = reinterpret_cast<const uint32_t*>(p.qBias);
      const bool isRg4 = (buf[0] == 2u);
      const int qt0 = q0 >> 6;
      const int nq = (P8 && isPair) ? 2 : ((P8T ? isTri(isPair, q0) : (!P8 && isPair)) ? 3 : 4);
      const uint64_t* base = reinterpret_cast<const uint64_t*>(buf + 16) + ((size_t)(isRg4 ? ((row0 >> 2) * heads) : 0) + (size_t)h) * 64u + (size_t)qt0;
      uint64_t m = base[0];
      if (qt0 + 1 < qt1) m |= base[1];
      if (nq > 2 && qt0 + 2 < qt1) m |= base[2];
      if (nq > 3 && qt0 + 3 < qt1) m |= base[3];
      if constexpr (P8) {
        if (isRg4 && isPair && row0 + 4 < p.rows) {
          const uint64_t* base2 = base + (size_t)heads * 64u;
          m |= base2[0];
          if (qt0 + 1 < qt1) m |= base2[1];
        }
      }
      const uint32_t spDiag = buf[1];
      if (spDiag & 2u) {
        const int rt = row0 >> 6;
        if (rt < tiles) m |= (1ull << rt);
        if (spDiag & 8u) { if (rt > 0) m |= (1ull << (rt - 1)); if (rt + 1 < tiles) m |= (1ull << (rt + 1)); }
        if (P8 && isPair && row0 + 4 < p.rows) {
          const int rt2 = (row0 + 4) >> 6;
          if (rt2 < tiles) m |= (1ull << rt2);
          if (spDiag & 8u) { if (rt2 > 0) m |= (1ull << (rt2 - 1)); if (rt2 + 1 < tiles) m |= (1ull << (rt2 + 1)); }
        }
      }
      if constexpr (LAST < 64) { m |= (1ull << (tiles - 1)); }
      const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
      m &= fullM;
      if (__popcll(m) < 3) m = (m | 7ull) & fullM;
      return m;
    } else {
      if (row0 >= p.rows) {
        const uint32_t padFull = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
        uint32_t mPad = 7u;
        if constexpr (LAST < 64) { mPad |= (1u << (tiles - 1)); }
        return mPad & padFull;
      }
      const uint32_t* buf = reinterpret_cast<const uint32_t*>(p.qBias);
      const bool isRg4 = (buf[0] == 2u);
      const int qt0 = q0 >> 6;
      const int nq = (P8 && isPair) ? 2 : ((P8T ? isTri(isPair, q0) : (!P8 && isPair)) ? 3 : 4);
      const uint32_t* base = buf + 16 + ((isRg4 ? ((row0 >> 2) * heads) : 0) + h) * 32 + qt0;
      uint32_t m = base[0];
      if (qt0 + 1 < qt1) m |= base[1];
      if (nq > 2 && qt0 + 2 < qt1) m |= base[2];
      if (nq > 3 && qt0 + 3 < qt1) m |= base[3];
      if constexpr (P8) {
        if (isRg4 && isPair && row0 + 4 < p.rows) {
          const uint32_t* base2 = base + heads * 32;
          m |= base2[0];
          if (qt0 + 1 < qt1) m |= base2[1];
        }
      }
      const uint32_t spDiag = buf[1];
      if (spDiag & 2u) {
        const int rt = row0 >> 6;
        if (rt < tiles) m |= (1u << rt);
        if (spDiag & 8u) { if (rt > 0) m |= (1u << (rt - 1)); if (rt + 1 < tiles) m |= (1u << (rt + 1)); }
        if (P8 && isPair && row0 + 4 < p.rows) {
          const int rt2 = (row0 + 4) >> 6;
          if (rt2 < tiles) m |= (1u << rt2);
          if (spDiag & 8u) { if (rt2 > 0) m |= (1u << (rt2 - 1)); if (rt2 + 1 < tiles) m |= (1u << (rt2 + 1)); }
        }
      }
      if constexpr (LAST < 64) { m |= (1u << (tiles - 1)); }
      const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
      m &= fullM;
      const int minPop = (buf[6] != 0u) ? 2 : 3;
      if (__popc(m) < minPop) m = (m | ((minPop == 2) ? 3u : 7u)) & fullM;
      return m;
    }
  };
#else
  auto getItemMask = [&](int q0, int row0, int h, bool isPair) -> uint32_t {
    if constexpr (!SPARSE) { return 0xffffffffu; }
    if (row0 >= p.rows) {
      const uint32_t padFull = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
      uint32_t mPad = 7u;
      if constexpr (LAST < 64) { mPad |= (1u << (tiles - 1)); }
      return mPad & padFull;
    }
    const uint32_t* buf = reinterpret_cast<const uint32_t*>(p.qBias);
    const bool isRg4 = (buf[0] == 2u);
    const int qt0 = q0 >> 6;
    const int nq = (P8 && isPair) ? 2 : ((P8T ? isTri(isPair, q0) : (!P8 && isPair)) ? 3 : 4);
    const uint32_t* base = buf + 16 + ((isRg4 ? ((row0 >> 2) * heads) : 0) + h) * 32 + qt0;
    uint32_t m = base[0];
    if (qt0 + 1 < qt1) m |= base[1];
    if (nq > 2 && qt0 + 2 < qt1) m |= base[2];
    if (nq > 3 && qt0 + 3 < qt1) m |= base[3];
    if constexpr (P8) {
      if (isRg4 && isPair && row0 + 4 < p.rows) {
        const uint32_t* base2 = base + heads * 32;
        m |= base2[0];
        if (qt0 + 1 < qt1) m |= base2[1];
      }
    }
    const uint32_t spDiag = buf[1];
    if (spDiag & 2u) {
      const int rt = row0 >> 6;
      if (rt < tiles) m |= (1u << rt);
      if (spDiag & 8u) { if (rt > 0) m |= (1u << (rt - 1)); if (rt + 1 < tiles) m |= (1u << (rt + 1)); }
      if (P8 && isPair && row0 + 4 < p.rows) {
        const int rt2 = (row0 + 4) >> 6;
        if (rt2 < tiles) m |= (1u << rt2);
        if (spDiag & 8u) { if (rt2 > 0) m |= (1u << (rt2 - 1)); if (rt2 + 1 < tiles) m |= (1u << (rt2 + 1)); }
      }
    }
    // Single-loop LAST < 64 collapse: force short tail tile (tiles - 1) kept so consumer keeps one dense-shaped loop.
    if constexpr (LAST < 64) { m |= (1u << (tiles - 1)); }
    const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
    m &= fullM;
    const int minPop = (buf[6] != 0u) ? 2 : 3;
    if (__popc(m) < minPop) m = (m | ((minPop == 2) ? 3u : 7u)) & fullM;
    return m;
  };
#endif
  if (wg == 4) {
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
    auto spPop = [](SpMaskT m) __attribute__((always_inline)) -> uint32_t {
      if constexpr (SPARSE64) { return (uint32_t)__popcll(m); }
      else { return (uint32_t)__popc(m); }
    };
    auto spFfs = [](SpMaskT m) __attribute__((always_inline)) -> int {
      if constexpr (SPARSE64) { return __ffsll((long long)m) - 1; }
      else { return __ffs((int)m) - 1; }
    };
    const SpMaskT spFullM = [&]() -> SpMaskT {
      if constexpr (SPARSE64) { return (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull); }
      else { return (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u); }
    }();
    const bool spLmCfg = (SPARSE && !SPARSE64) ? (reinterpret_cast<const uint32_t*>(p.qBias)[6] != 0u) : false;
#else
    const uint32_t spFullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
    const bool spLmCfg = SPARSE ? (reinterpret_cast<const uint32_t*>(p.qBias)[6] != 0u) : false;
#endif
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    // (fable #673, 8-bit: the bias plane is re-read by every row group of a head - last out of L2 while Q / K / V stream past.
    //  The policy is made inside the request's asm block: held in a C++ variable it cost a 64-bit register for the whole body)
    auto tma3B = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, auto HT) {
      if constexpr (decltype(HT)::value) {
        asm volatile("{\n .reg .b64 pol;\n createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
                     " cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], pol;\n}\n"
                     :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
      } else {
        tma3(dst, m, bar, c0, c1, c2);
      }
    };
    if constexpr (MULTI_PROD) {
      // (claude: the hint is a constant of the launch - decided once, not at every request)
      auto feed = [&](auto HT) {
      const int pt = tid & 127;
      if (pt == 0) {
        uint32_t u = 0; int kvPre = 0;
        int q0, row0, h; bool isPair;
        for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
          const uint32_t bBytes = isPair ? (uint32_t)((P8 ? 2 : 3) * BIAS_B) + (P8_KVB_BIAS ? (uint32_t)K_BLK + V_TX : 0u) : (uint32_t)(4 * BIAS_B);
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
          SpMaskT spRem0 = SPARSE ? getItemMask(q0, row0, h, isPair) : (SpMaskT)0;
          if constexpr (SPARSE && !SPARSE64) {
#else
          uint32_t spRem0 = SPARSE ? getItemMask(q0, row0, h, isPair) : 0u;
          if constexpr (SPARSE) {
#endif
            if (spLmCfg && spRem0 != spFullM) {
              const int s = (int)(u % NST);
              if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
              const uint32_t st = su(smem) + (uint32_t)s * STG;
              barExpect(full + s, bBytes);
              if constexpr (BT) {
                tma3B(st,              &p.mg, full + s, q0,          0, h, HT);
                tma3B(st + BIAS_B,     &p.mg, full + s, q0 + BQ,     0, h, HT);
                if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mg, full + s, q0 + 2 * BQ, 0, h, HT);
                if (!isPair) tma3B(st + 3 * BIAS_B, &p.mg, full + s, q0 + 3 * BQ, 0, h, HT);
              } else {
                tma3B(st,              &p.mg, full + s, 0, q0,          h, HT);
                tma3B(st + BIAS_B,     &p.mg, full + s, 0, q0 + BQ,     h, HT);
                if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mg, full + s, 0, q0 + 2 * BQ, h, HT);
                if (!isPair) tma3B(st + 3 * BIAS_B, &p.mg, full + s, 0, q0 + 3 * BQ, h, HT);
              }
              if constexpr (P8_KVB_BIAS) if (isPair) tma3(st + 2 * BIAS_B, &p.mv8t, full + s, 0, 128 * (p.kv8pAtRg + (row0 >> 2) + 1), h);
              ++u;
            }
          }
#pragma unroll 1
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
          for (int t = SPARSE ? spFfs(spRem0) : kvPre; SPARSE ? (spRem0 != (SpMaskT)0) : (t < tiles);
               spRem0 &= (spRem0 - (SpMaskT)1), t = SPARSE ? spFfs(spRem0) : (t + 1), ++u) {
#else
          for (int t = SPARSE ? (__ffs(spRem0) - 1) : kvPre; SPARSE ? (spRem0 != 0u) : (t < tiles);
               spRem0 &= (spRem0 - 1u), t = SPARSE ? (__ffs(spRem0) - 1) : (t + 1), ++u) {
#endif
            const int s = (int)(u % NST);
            if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
            const uint32_t st = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, bBytes);
            if constexpr (BT) {
              tma3B(st,              &p.mb, full + s, q0,          t * BK, h, HT);
              tma3B(st + BIAS_B,     &p.mb, full + s, q0 + BQ,     t * BK, h, HT);
              if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mb, full + s, q0 + 2 * BQ, t * BK, h, HT);
              if (!isPair) tma3B(st + 3 * BIAS_B, &p.mb, full + s, q0 + 3 * BQ, t * BK, h, HT);
            } else {
              tma3B(st,              &p.mb, full + s, t * BK, q0,          h, HT);
              tma3B(st + BIAS_B,     &p.mb, full + s, t * BK, q0 + BQ,     h, HT);
              if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mb, full + s, t * BK, q0 + 2 * BQ, h, HT);
              if (!isPair) tma3B(st + 3 * BIAS_B, &p.mb, full + s, t * BK, q0 + 3 * BQ, h, HT);
            }
            if constexpr (P8_KVB_BIAS) if (isPair) tma3(st + 2 * BIAS_B, &p.mk8t, full + s, 0, 128 * ((p.kv8pAtRg + (row0 >> 2) + 1) * tiles + t), h);
          }
          kvPre = 0;
          if constexpr (!SPARSE) {
            int q0n = 0, row0n = 0, hn = 0; bool pairN = false;
            if ((FZ ? (QSLOTS == 2 ? 0 : 1) : p.kvf) > 0 && itemAt(k + 1, q0n, row0n, hn, pairN)) {
              const uint32_t bBytesN = pairN ? (uint32_t)((P8 ? 2 : 3) * BIAS_B) + (P8_KVB_BIAS ? (uint32_t)K_BLK + V_TX : 0u) : (uint32_t)(4 * BIAS_B);
              const int lim = (FZ ? (QSLOTS == 2 ? 0 : 1) : p.kvf) < NST - 1 ? (FZ ? (QSLOTS == 2 ? 0 : 1) : p.kvf) : NST - 1;
#pragma unroll 1
              for (int pre = 0; pre < lim && pre < tiles; ++pre, ++u, ++kvPre) {
                const int s = (int)(u % NST);
                if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
                const uint32_t st = su(smem) + (uint32_t)s * STG;
                barExpect(full + s, bBytesN);
                if constexpr (BT) {
                  tma3B(st,              &p.mb, full + s, q0n,          pre * BK, hn, HT);
                  tma3B(st + BIAS_B,     &p.mb, full + s, q0n + BQ,     pre * BK, hn, HT);
                  if (!P8 || !pairN) tma3B(st + 2 * BIAS_B, &p.mb, full + s, q0n + 2 * BQ, pre * BK, hn, HT);
                  if (!pairN) tma3B(st + 3 * BIAS_B, &p.mb, full + s, q0n + 3 * BQ, pre * BK, hn, HT);
                } else {
                  tma3B(st,              &p.mb, full + s, pre * BK, q0n,          hn, HT);
                  tma3B(st + BIAS_B,     &p.mb, full + s, pre * BK, q0n + BQ,     hn, HT);
                  if (!P8 || !pairN) tma3B(st + 2 * BIAS_B, &p.mb, full + s, pre * BK, q0n + 2 * BQ, hn, HT);
                  if (!pairN) tma3B(st + 3 * BIAS_B, &p.mb, full + s, pre * BK, q0n + 3 * BQ, hn, HT);
                }
                if constexpr (P8_KVB_BIAS) if (pairN) tma3(st + 2 * BIAS_B, &p.mk8t, full + s, 0, 128 * ((p.kv8pAtRg + (row0n >> 2) + 1) * tiles + pre), hn);
              }
            }
          }
        }
      } else if (pt == 32) {
        uint32_t u = 0; int kvPre = 0;
        int q0, row0, h; bool isPair;
        constexpr uint32_t kvBytes = (uint32_t)K_BLK + V_TX;   // (one box; a P8 pair stage brings two)
        for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
          SpMaskT spRem32 = SPARSE ? getItemMask(q0, row0, h, isPair) : (SpMaskT)0;
          if constexpr (SPARSE && !SPARSE64) {
#else
          uint32_t spRem32 = SPARSE ? getItemMask(q0, row0, h, isPair) : 0u;
          if constexpr (SPARSE) {
#endif
            if (spLmCfg && spRem32 != spFullM) {
              const int s = (int)(u % NST);
              if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
              const uint32_t st = su(smem) + (uint32_t)s * STG;
              barExpect(full + s, (P8 && !P8_KVB_BIAS && isPair) ? 2u * kvBytes : kvBytes);
              tma3(st + KV0, &p.mv8t, full + s, 0, 128 * (p.kv8pAtRg + (row0 >> 2)), h);
              if constexpr (P8 && !P8_KVB_BIAS) if (isPair) tma3(st + 2 * BIAS_B, &p.mv8t, full + s, 0, 128 * (p.kv8pAtRg + (row0 >> 2) + 1), h);
              ++u;
            }
          }
#pragma unroll 1
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
          for (int t = SPARSE ? spFfs(spRem32) : kvPre; SPARSE ? (spRem32 != (SpMaskT)0) : (t < tiles);
               spRem32 &= (spRem32 - (SpMaskT)1), t = SPARSE ? spFfs(spRem32) : (t + 1), ++u) {
#else
          for (int t = SPARSE ? (__ffs(spRem32) - 1) : kvPre; SPARSE ? (spRem32 != 0u) : (t < tiles);
               spRem32 &= (spRem32 - 1u), t = SPARSE ? (__ffs(spRem32) - 1) : (t + 1), ++u) {
#endif
            const int s = (int)(u % NST);
            if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
            const uint32_t st = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, (P8 && !P8_KVB_BIAS && isPair) ? 2u * kvBytes : kvBytes);
            if (V8T && (FZ ? true : p.kv8p)) {
              tma3(st + KV0, &p.mk8t, full + s, 0, 128 * ((p.kv8pAtRg + (row0 >> 2)) * tiles + t), h);
              if constexpr (P8 && !P8_KVB_BIAS) if (isPair) tma3(st + 2 * BIAS_B, &p.mk8t, full + s, 0, 128 * ((p.kv8pAtRg + (row0 >> 2) + 1) * tiles + t), h);
            } else {
              if (V8T && (FZ ? true : p.k8t)) tma3(st + KV0, &p.mk8t, full + s, 0, 0, ((row0 >> 2) * 4 + h) * tiles + t);
              else tma3(st + KV0, &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0);
              if constexpr (V8T) {
#pragma unroll
                for (int r = 0; r < 4; ++r) tma3(st + KV0 + K_BLK + r * V_ROW, &p.mv8t, full + s, 0, t * 128 + h * D, row0 + r);
              } else tma3(st + KV0 + K_BLK, &p.mq, full + s, 2 * Wd + h*D, t * BK, row0);
            }
          }
          kvPre = 0;
          if constexpr (!SPARSE) {
            int q0n = 0, row0n = 0, hn = 0; bool pairN = false;
            if ((FZ ? (QSLOTS == 2 ? 0 : 1) : p.kvf) > 0 && itemAt(k + 1, q0n, row0n, hn, pairN)) {
              const int lim = (FZ ? (QSLOTS == 2 ? 0 : 1) : p.kvf) < NST - 1 ? (FZ ? (QSLOTS == 2 ? 0 : 1) : p.kvf) : NST - 1;
#pragma unroll 1
              for (int pre = 0; pre < lim && pre < tiles; ++pre, ++u, ++kvPre) {
                const int s = (int)(u % NST);
                if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
                const uint32_t st = su(smem) + (uint32_t)s * STG;
                barExpect(full + s, (P8 && !P8_KVB_BIAS && pairN) ? 2u * kvBytes : kvBytes);
                if (V8T && (FZ ? true : p.kv8p)) {
                  tma3(st + KV0, &p.mk8t, full + s, 0, 128 * ((p.kv8pAtRg + (row0n >> 2)) * tiles + pre), hn);
              if constexpr (P8 && !P8_KVB_BIAS) if (pairN) tma3(st + 2 * BIAS_B, &p.mk8t, full + s, 0, 128 * ((p.kv8pAtRg + (row0n >> 2) + 1) * tiles + pre), hn);
                } else {
                  if (V8T && (FZ ? true : p.k8t)) tma3(st + KV0, &p.mk8t, full + s, 0, 0, ((row0n >> 2) * 4 + hn) * tiles + pre);
                  else tma3(st + KV0, &p.mk8, full + s, 2 * Wd + hn*D, pre * BK, row0n);
                  if constexpr (V8T) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) tma3(st + KV0 + K_BLK + r * V_ROW, &p.mv8t, full + s, 0, pre * 128 + hn * D, row0n + r);
                  } else tma3(st + KV0 + K_BLK, &p.mq, full + s, 2 * Wd + hn*D, pre * BK, row0n);
                }
              }
            }
          }
        }
      } else if (pt == 64) {
        int q0, row0, h; bool isPair;
        const uint32_t qDst0 = su(smem) + O_Q;
        // (fable #664c: packed Q is read once, by this CTA only - first out of L2, so the re-read planes stay)
        const bool hintQ = qHintK;
        uint64_t polQ = 0; if (hintQ) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(polQ));
        for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
          const int qs = QSLOTS == 2 ? (k & 1) : 0;
          const uint32_t qDst = qDst0 + (uint32_t)qs * (uint32_t)Q_TRIPLE;
          if (k >= QSLOTS) barWait(qEmpty + qs, (uint32_t)((k / QSLOTS - 1) & 1));
          if constexpr (SPARSE) {
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
            const SpMaskT mTmp = getItemMask(q0, row0, h, isPair);
            const bool useLm = spLmCfg && (mTmp != spFullM);
            wrSpMeta(qs, ((spPop(mTmp) + (useLm ? 1u : 0u)) << 1) | (uint32_t)((mTmp >> (tiles - 1)) & (SpMaskT)1));
            if constexpr (!SPARSE64) { wrSpMeta(4 + qs, useLm ? (uint32_t)mTmp : 0u); }
#else
            const uint32_t mTmp = getItemMask(q0, row0, h, isPair);
            const bool useLm = spLmCfg && (mTmp != spFullM);
            wrSpMeta(qs, (((uint32_t)__popc(mTmp) + (useLm ? 1u : 0u)) << 1) | ((mTmp >> (tiles - 1)) & 1u));
            wrSpMeta(4 + qs, useLm ? mTmp : 0u);
#endif
          }
          barExpect(qFull + qs, (!P8 && isPair) ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_TRIPLE);
          tma3H(hintQ, polQ, qDst,              &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0,          row0 + h * qHpK);
          tma3H(hintQ, polQ, qDst + Q_TILE,     &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0 + BQ,     row0 + h * qHpK);
          if (P8 && isPair) {   // (slots [q0 | q0 + 1] of rows 0..3, then of rows 4..7)
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0,      row0 + 4 + h * qHpK);
            tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0 + BQ, row0 + 4 + h * qHpK);
          } else {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0 + 2 * BQ, row0 + h * qHpK);
            if (!isPair) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0 + 3 * BQ, row0 + h * qHpK);
          }
        }
      }
      return;
    };
      if (bHintK) feed(HintTag<true>{}); else feed(HintTag<false>{});
    } else {
    if ((tid & 127) == 0) {
      auto feed = [&](auto HT) {
      uint32_t u = 0; int kvPre = 0;
      int q0, row0, h; bool isPair;
      const uint32_t qDst0 = su(smem) + O_Q;
      const bool hintQ1 = qHintK;   // (fable #664c, as in the multi-producer path)
      uint64_t polQ1 = 0; if (hintQ1) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(polQ1));
      for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
        const int qs = QSLOTS == 2 ? (k & 1) : 0;
        const uint32_t qDst = qDst0 + (uint32_t)qs * (uint32_t)Q_TRIPLE;
        if (k >= QSLOTS) barWait(qEmpty + qs, (uint32_t)((k / QSLOTS - 1) & 1));
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
        SpMaskT spRem1 = (SpMaskT)0;
        if constexpr (SPARSE) {
          spRem1 = getItemMask(q0, row0, h, isPair);
          const bool useLm = spLmCfg && (spRem1 != spFullM);
          wrSpMeta(qs, ((spPop(spRem1) + (useLm ? 1u : 0u)) << 1) | (uint32_t)((spRem1 >> (tiles - 1)) & (SpMaskT)1));
          if constexpr (!SPARSE64) { wrSpMeta(4 + qs, useLm ? (uint32_t)spRem1 : 0u); }
        }
#else
        uint32_t spRem1 = 0u;
        if constexpr (SPARSE) {
          spRem1 = getItemMask(q0, row0, h, isPair);
          const bool useLm = spLmCfg && (spRem1 != spFullM);
          wrSpMeta(qs, (((uint32_t)__popc(spRem1) + (useLm ? 1u : 0u)) << 1) | ((spRem1 >> (tiles - 1)) & 1u));
          wrSpMeta(4 + qs, useLm ? spRem1 : 0u);
        }
#endif
        barExpect(qFull + qs, ((!P8 && isPair) || isTri(isPair, q0)) ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_TRIPLE);
        tma3H(hintQ1, polQ1, qDst,          &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0,      row0 + h * qHpK);
        tma3H(hintQ1, polQ1, qDst + Q_TILE, &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0 + BQ, row0 + h * qHpK);
        if (P8 && isPair) {   // (slots [q0 | q0 + 1] of rows 0..3, then of rows 4..7)
          tma3H(hintQ1, polQ1, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0,      row0 + 4 + h * qHpK);
          tma3H(hintQ1, polQ1, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0 + BQ, row0 + 4 + h * qHpK);
        } else {
          tma3H(hintQ1, polQ1, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0 + 2 * BQ, row0 + h * qHpK);
          if (!isPair && !isTri(isPair, q0)) tma3H(hintQ1, polQ1, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0 + 3 * BQ, row0 + h * qHpK);
        }
        const uint32_t stgBytes = P8 ? (uint32_t)(4 * BIAS_B + K_BLK) + V_TX - (isTri(isPair, q0) ? (uint32_t)BIAS_B : 0u)   // (P8: 4 bias + one box, or 2 bias + two boxes - the same bytes)
                                    : (isPair ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG) - (uint32_t)V_BLK + V_TX;
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
        if constexpr (SPARSE && !SPARSE64) {
#else
        if constexpr (SPARSE) {
#endif
          if (spLmCfg && spRem1 != spFullM) {
            const int s = (int)(u % NST);
            if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
            const uint32_t st = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, stgBytes);
            if constexpr (BT) {
              tma3B(st,              &p.mg, full + s, q0,          0, h, HT);
              tma3B(st + BIAS_B,     &p.mg, full + s, q0 + BQ,     0, h, HT);
              if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mg, full + s, q0 + 2 * BQ, 0, h, HT);
              if (!isPair && !isTri(isPair, q0)) tma3B(st + 3 * BIAS_B, &p.mg, full + s, q0 + 3 * BQ, 0, h, HT);
            } else {
              tma3B(st,              &p.mg, full + s, 0, q0,          h, HT);
              tma3B(st + BIAS_B,     &p.mg, full + s, 0, q0 + BQ,     h, HT);
              if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mg, full + s, 0, q0 + 2 * BQ, h, HT);
              if (!isPair && !isTri(isPair, q0)) tma3B(st + 3 * BIAS_B, &p.mg, full + s, 0, q0 + 3 * BQ, h, HT);
            }
            tma3(st + KV0, &p.mv8t, full + s, 0, 128 * (p.kv8pAtRg + (row0 >> 2)), h);
            if constexpr (P8) if (isPair) tma3(st + 2 * BIAS_B, &p.mv8t, full + s, 0, 128 * (p.kv8pAtRg + (row0 >> 2) + 1), h);
            ++u;
          }
        }
#pragma unroll 1
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
        for (int t = SPARSE ? spFfs(spRem1) : kvPre; SPARSE ? (spRem1 != (SpMaskT)0) : (t < tiles);
             spRem1 &= (spRem1 - (SpMaskT)1), t = SPARSE ? spFfs(spRem1) : (t + 1), ++u) {
#else
        for (int t = SPARSE ? (__ffs(spRem1) - 1) : kvPre; SPARSE ? (spRem1 != 0u) : (t < tiles);
             spRem1 &= (spRem1 - 1u), t = SPARSE ? (__ffs(spRem1) - 1) : (t + 1), ++u) {
#endif
          const int s = (int)(u % NST);
          if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          if constexpr (BT) {   // (#333: the column producer's bias, stored [h][key][query] - tiles fetched transposed)
            tma3B(st,              &p.mb, full + s, q0,          t * BK, h, HT);
            tma3B(st + BIAS_B,     &p.mb, full + s, q0 + BQ,     t * BK, h, HT);
            if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mb, full + s, q0 + 2 * BQ, t * BK, h, HT);
            if (!isPair && !isTri(isPair, q0)) tma3B(st + 3 * BIAS_B, &p.mb, full + s, q0 + 3 * BQ, t * BK, h, HT);
          } else {
          tma3B(st,                    &p.mb,  full + s, t * BK,       q0,          h, HT);
          tma3B(st + BIAS_B,           &p.mb,  full + s, t * BK,       q0 + BQ,     h, HT);
          if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mb, full + s, t * BK, q0 + 2 * BQ, h, HT);
          if (!isPair && !isTri(isPair, q0)) tma3B(st + 3 * BIAS_B, &p.mb, full + s, t * BK, q0 + 3 * BQ, h, HT);
          }
          if (V8T && (FZ ? true : p.kv8p)) {
            tma3(st + KV0, &p.mk8t, full + s, 0, 128 * ((p.kv8pAtRg + (row0 >> 2)) * tiles + t), h);
              if constexpr (P8) if (isPair) tma3(st + 2 * BIAS_B, &p.mk8t, full + s, 0, 128 * ((p.kv8pAtRg + (row0 >> 2) + 1) * tiles + t), h);
          } else {
            if (V8T && (FZ ? true : p.k8t)) tma3(st + KV0, &p.mk8t, full + s, 0, 0, ((row0 >> 2) * 4 + h) * tiles + t);
            else tma3(st + KV0,       &p.mk8, full + s, 2 * Wd + h*D, t * BK,      row0);
            if constexpr (V8T) {
#pragma unroll
              for (int r = 0; r < 4; ++r) tma3(st + KV0 + K_BLK + r * V_ROW, &p.mv8t, full + s, 0, t * 128 + h * D, row0 + r);
            } else tma3(st + KV0+K_BLK, &p.mq,  full + s, 2 * Wd + h*D, t * BK,      row0);
          }
        }
        kvPre = 0;
        if constexpr (!SPARSE) {   // KV-first: the next item's first stages, into their ordinary slots, before the wait for the query slot
          int q0n = 0, row0n = 0, hn = 0; bool pairN = false;
          if ((FZ ? (QSLOTS == 2 ? 0 : 1) : p.kvf) > 0 && itemAt(k + 1, q0n, row0n, hn, pairN)) {
            const uint32_t stgBytesN = P8 ? (uint32_t)(4 * BIAS_B + K_BLK) + V_TX - (isTri(pairN, q0n) ? (uint32_t)BIAS_B : 0u)
                                         : (pairN ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG) - (uint32_t)V_BLK + V_TX;
            const int lim = (FZ ? (QSLOTS == 2 ? 0 : 1) : p.kvf) < NST - 1 ? (FZ ? (QSLOTS == 2 ? 0 : 1) : p.kvf) : NST - 1;
#pragma unroll 1
            for (int pre = 0; pre < lim && pre < tiles; ++pre, ++u, ++kvPre) {
              const int s = (int)(u % NST);
              if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
              const uint32_t st = su(smem) + (uint32_t)s * STG;
              barExpect(full + s, stgBytesN);
              if constexpr (BT) {
                tma3B(st,              &p.mb, full + s, q0n,          pre * BK, hn, HT);
                tma3B(st + BIAS_B,     &p.mb, full + s, q0n + BQ,     pre * BK, hn, HT);
                if (!P8 || !pairN) tma3B(st + 2 * BIAS_B, &p.mb, full + s, q0n + 2 * BQ, pre * BK, hn, HT);
                if (!pairN && !isTri(pairN, q0n)) tma3B(st + 3 * BIAS_B, &p.mb, full + s, q0n + 3 * BQ, pre * BK, hn, HT);
              } else {
              tma3B(st,                    &p.mb,  full + s, pre * BK,       q0n,          hn, HT);
              tma3B(st + BIAS_B,           &p.mb,  full + s, pre * BK,       q0n + BQ,     hn, HT);
              if (!P8 || !pairN) tma3B(st + 2 * BIAS_B, &p.mb, full + s, pre * BK, q0n + 2 * BQ, hn, HT);
              if (!pairN && !isTri(pairN, q0n)) tma3B(st + 3 * BIAS_B, &p.mb, full + s, pre * BK, q0n + 3 * BQ, hn, HT);
              }
              if (V8T && (FZ ? true : p.kv8p)) {
                tma3(st + KV0, &p.mk8t, full + s, 0, 128 * ((p.kv8pAtRg + (row0n >> 2)) * tiles + pre), hn);
              if constexpr (P8) if (pairN) tma3(st + 2 * BIAS_B, &p.mk8t, full + s, 0, 128 * ((p.kv8pAtRg + (row0n >> 2) + 1) * tiles + pre), hn);
              } else {
                if (V8T && (FZ ? true : p.k8t)) tma3(st + KV0, &p.mk8t, full + s, 0, 0, ((row0n >> 2) * 4 + hn) * tiles + pre);
                else tma3(st + KV0,       &p.mk8, full + s, 2 * Wd + hn*D, pre * BK,      row0n);
                if constexpr (V8T) {
#pragma unroll
                  for (int r = 0; r < 4; ++r) tma3(st + KV0 + K_BLK + r * V_ROW, &p.mv8t, full + s, 0, pre * 128 + hn * D, row0n + r);
                } else tma3(st + KV0+K_BLK, &p.mq,  full + s, 2 * Wd + hn*D, pre * BK,      row0n);
              }
            }
          }
        }
      }
    };
      if (bHintK) feed(HintTag<true>{}); else feed(HintTag<false>{});
    }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  // (#333 BT: [key][query] tiles - ldmatrix.trans from key rows 16j + 8 (lane >> 4) + (lane & 7), query chunk 2 warp + ((lane >> 3) & 1))
  const uint32_t btRow = (uint32_t)(8 * (lane >> 4) + (lane & 7)), btCol = (uint32_t)(2 * warp + ((lane >> 3) & 1));
  const uint32_t btBase = smBase + btRow * 128u + ((btCol ^ (uint32_t)(lane & 7)) << 4);
  const uint32_t bBase0 = BT ? btBase : smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase1 = BT ? btBase + 2048u : smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase2 = BT ? btBase + 4096u : smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase3 = BT ? btBase + 6144u : smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t q0Addr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wg * 2048u, 0);
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV0 + wg * 2048u), 0);
  const uint32_t v0Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV0 + K_BLK + wg * ((V8T && p.kv8p) ? 512u : (uint32_t)V_ROW)), 0);
  const uint64_t v8DescHi = ((uint64_t)(16 >> 4) << 16) | (((uint64_t)(((V8T && p.kv8p) ? 2048 : 512) >> 4)) << 32) | ((uint64_t)2 << 62);
  const uint32_t kd0Lo = (uint32_t)desc32(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  const uint64_t qd0s = desc32(q0Addr);   // (tile tq: + tq * Q_TILE / 16 in the address field)
  constexpr bool BS8 = PV8 && V8T && (
#if !defined(AF3_BS8) || AF3_BS8
    true
#else
    false
#endif
  );
  const uint64_t qdBS0s = desc32(__shfl_sync(~0u, smBase + O_Q + (uint32_t)wg * (uint32_t)Q_TILE, 0));   // (BS8: [tq = wg][row])
  const uint32_t kdBS0 = (uint32_t)desc32(__shfl_sync(~0u, smBase + (uint32_t)KV0, 0));
  const uint32_t vBS0 = __shfl_sync(~0u, smBase + (uint32_t)(KV0 + K_BLK), 0);
  uint32_t u = 0;
  const uint32_t v8Base = smBase + (uint32_t)O_V8 + (uint32_t)wg * (2u * V8_BUF);
  // (PV8) this warpgroup's KV-tile V (f16 V/256, 64 keys x 64 B, TMA 64B swizzle) -> e4m3(V/16) at [dim][permuted key], 64B swizzle.
  // Warp w takes dims 8w..8w+7: 2 ldmatrix.x4.trans give (keys 8kb + 2tig, +1; dim 8w + g) for key blocks kb = 0..7.
  auto convV = [&](int s, uint32_t par) __attribute__((always_inline)) {
    if constexpr (PV8 && !V8T) {
      const uint32_t vst = v0Stage + (uint32_t)s * STG;
      uint32_t r[8];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int key = 8 * (4 * j + (lane >> 3)) + (lane & 7);
        const uint32_t addr = vst + (uint32_t)key * 64u + ((uint32_t)(warp ^ ((key >> 1) & 3)) << 4);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[4 * j]), "=r"(r[4 * j + 1]), "=r"(r[4 * j + 2]), "=r"(r[4 * j + 3]) : "r"(addr) : "memory");
      }
      uint32_t e[8];
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const uint32_t h = asU32(__hmul2(asH2(r[kb]), asH2(0x4c004c00u)));
        uint16_t e16;
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e16) : "r"(h));
        e[kb] = e16;
      }
      const int nrow = warp * 8 + g;
      const uint32_t rowA = v8Base + par * (uint32_t)V8_BUF + (uint32_t)nrow * 64u;
      const uint32_t swz = (uint32_t)((nrow >> 1) & 3) << 4;
#pragma unroll
      for (int q = 0; q < 4; ++q) {   // q = 2 ch + hh: logical bytes 32 ch + 16 hh + 4 tig .. +3 = key blocks 2q, 2q + 1
        const uint32_t w = __byte_perm(e[2 * q] | (e[2 * q + 1] << 16), 0u, 0x3120);   // (#411: V^T keys 0 8 1 9 ..; one-input PRMT)
        const uint32_t L0 = (uint32_t)(16 * q + 4 * tig);
        asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(rowA + (L0 ^ swz)), "r"(w) : "memory");
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    }
  };
  int q0, row0, h; bool isPair;
  for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
    const int qs = QSLOTS == 2 ? (k & 1) : 0;
    const uint64_t qSlotOff = QSLOTS == 2 ? (uint64_t)((uint32_t)__shfl_sync(~0u, qs, 0) * ((uint32_t)Q_TRIPLE >> 4)) : 0ull;   // (address field, 16 B units)
    const uint64_t qd0 = qd0s + qSlotOff, qdBS0 = qdBS0s + qSlotOff;
    barWait(qFull + qs, (uint32_t)((k / QSLOTS) & 1));
    auto loadSpCnt = [&]() __attribute__((always_inline)) -> int {
      if constexpr (!SPARSE) return tiles;
      return (int)(__shfl_sync(~0u, rdSpMeta(qs), 0) >> 1);
    };
    auto loadSpLastT = [&]() __attribute__((always_inline)) -> int {
      if constexpr (!SPARSE || LAST < 64) return tiles - 1;
      return (__shfl_sync(~0u, rdSpMeta(qs), 0) & 1u) ? (tiles - 1) : 0;
    };
    auto applyLmMask = [&](uint32_t (&S)[16], auto nb0Tag, auto nb1Tag) __attribute__((always_inline)) {
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
      if constexpr (SPARSE && !SPARSE64) {
#else
      if constexpr (SPARSE) {
#endif
        const uint32_t lmMask = __shfl_sync(~0u, rdSpMeta(4 + qs), 0);
        constexpr int NB0 = decltype(nb0Tag)::value;
        constexpr int NB1 = decltype(nb1Tag)::value;
        if constexpr (LAST >= 64 || (P8 && !P8T)) {
#pragma unroll
          for (int nb = NB0; nb < NB1; ++nb) {
            const uint32_t lmM = 0u - ((lmMask >> (4 * nb + tig)) & 1u);
            S[2 * nb] = (S[2 * nb] & ~lmM) | (0xfc00fc00u & lmM);
            S[2 * nb + 1] = (S[2 * nb + 1] & ~lmM) | (0xfc00fc00u & lmM);
          }
        } else if (lmMask != 0u) {
#pragma unroll
          for (int nb = NB0; nb < NB1; ++nb) {
            if ((lmMask >> (4 * nb + tig)) & 1u) {
              S[2 * nb] = 0xfc00fc00u;
              S[2 * nb + 1] = 0xfc00fc00u;
            }
          }
        }
      }
    };
    // (P8 pair item: bias tile wg & 1, rows + 4 and the second box for warpgroups 2 / 3; packed and made warp-uniform here so isPair is
    //  dead across the key loop - Gemini's register note)
    const int bIdx = P8 ? __shfl_sync(~0u, isPair ? (wg & 1) : wg, 0) : wg;
    const uint32_t outRowQPack = P8 ? __shfl_sync(~0u, (uint32_t)((row0 + ((isPair && wg >= 2) ? 4 : 0)) << 16) | (uint32_t)(q0 + bIdx * BQ), 0) : 0u;
    const uint32_t kvSub = P8 ? __shfl_sync(~0u, (isPair && wg >= 2) ? (uint32_t)(KV0 - 2 * BIAS_B) : 0u, 0) : 0u;
    const int rowW = P8 ? (int)(outRowQPack >> 16) : row0;
    auto writeOut = [&](int qOff, const PVAcc<true>& acc, uint32_t ovfBad = 0u, int rw = -1) __attribute__((always_inline)) {
      const int rr = rw < 0 ? wg : rw;   // (BS8: the row is the loop index r, the warpgroup owns the query tile)
      const bool live = rowW + rr < p.rows;
      const float inv0 = acc.inv(0, p.outSc), inv1 = acc.inv(1, p.outSc);
      uint32_t bad = 0u;     // (the written sides' expCarry2(sideSum): LF_FL_PVOVF)
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) r[et] = acc.packOut(et, side, inv, p.vsub);
        if ((FZ ? true : p.out8)) {
          uint16_t b[4];
#pragma unroll
          for (int et = 0; et < 4; ++et) asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b[et]) : "r"(r[et]));
          const uint32_t A = (uint32_t)b[0] | ((uint32_t)b[1] << 16);
          const uint32_t B = (uint32_t)b[2] | ((uint32_t)b[3] << 16);
          const uint32_t K = (tig & 1) ? B : A;
          const uint32_t S = __shfl_xor_sync(0xffffffffu, (tig & 1) ? A : B, 1);
          if (live && i < n) {
            const uint2 out8 = (tig & 1) ? make_uint2(S, K) : make_uint2(K, S);
            const int off8 = ((tig & 1) * 2 + (tig >> 1)) * 8;
            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)(rowW + rr) * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + off8) = out8;
            bad |= expCarry2(acc.sideSum(r, side));
            if constexpr (EF == 24) if (ovfBad & (side ? 0x80000000u : 0x00008000u)) bad |= 0x80008000u;
          }
        } else {
          const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
          const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
          const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
          const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
          const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
          const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
          if (live && i < n) {
            const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
            *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(rowW + rr) * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
            bad |= expCarry2(acc.sideSum(r, side));
            if constexpr (EF == 24) if (ovfBad & (side ? 0x80000000u : 0x00008000u)) bad |= 0x80008000u;
          }
        }
      }
      if (bad & 0x80008000u) { atomicExch(p.pvOvf, 1u); }
    };
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) __attribute__((always_inline)) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) __attribute__((always_inline)) {
        uint32_t r4[4];
        if constexpr (BT) ldsm4xT(r4, addr); else ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      loadB(0, bBase0 + bStg);
      if constexpr (N >= 32) loadB(4, bBase1 + bStg);
      if constexpr (N >= 48) loadB(8, bBase2 + bStg);
      if constexpr (N >= 64) loadB(12, bBase3 + bStg);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = N / 8 - 2; nb < N / 8; ++nb) { // ChatGPT #307: LAST = ceil(last/16)*16
          const int j = baseJ + nb * 8;
          if constexpr (SPARSE && LAST >= 64) {
            const uint32_t tmM = ((0u - (uint32_t)(j + 1 >= n)) & 0xffff0000u) | ((0u - (uint32_t)(j >= n)) & 0x0000ffffu);
            S[2 * nb] = (S[2 * nb] & ~tmM) | (0xfc00fc00u & tmM);
            S[2 * nb + 1] = (S[2 * nb + 1] & ~tmM) | (0xfc00fc00u & tmM);
          } else {
            if (j + 1 >= n) {
              if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
              else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
            }
          }
        }
      }
      fenceR(S); wgFence();
      const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
      const uint64_t qd = qd0 + (uint64_t)(tq * (Q_TILE >> 4));
      if constexpr (N == 16) mmaS8Tail_SS(S, qd, kd);
      else if constexpr (N == 32) mmaS8Half_SS(S, qd, kd);
      else if constexpr (N == 48) mmaS8_48_SS(S, qd, kd);
      else mmaS8_SS(S, qd, kd);
      wgCommit();
    };
    auto loadBiasOnly = [&](int tq, int t, int s, uint32_t (&S)[16], auto widthTag, auto lastTag) __attribute__((always_inline)) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) __attribute__((always_inline)) {
        uint32_t r4[4];
        if constexpr (BT) ldsm4xT(r4, addr); else ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      loadB(0, bBase0 + bStg);
      if constexpr (N >= 32) loadB(4, bBase1 + bStg);
      if constexpr (N >= 48) loadB(8, bBase2 + bStg);
      if constexpr (N >= 64) loadB(12, bBase3 + bStg);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
          const int j = baseJ + nb * 8;
          if constexpr (SPARSE && LAST >= 64) {
            const uint32_t tmM = ((0u - (uint32_t)(j + 1 >= n)) & 0xffff0000u) | ((0u - (uint32_t)(j >= n)) & 0x0000ffffu);
            S[2 * nb] = (S[2 * nb] & ~tmM) | (0xfc00fc00u & tmM);
            S[2 * nb + 1] = (S[2 * nb + 1] & ~tmM) | (0xfc00fc00u & tmM);
          } else {
            if (j + 1 >= n) {
              if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
              else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
            }
          }
        }
      }
    };
    auto issueQKOnly = [&](int tq, int s, uint32_t (&S)[16], auto widthTag) __attribute__((always_inline)) {
      constexpr int N = decltype(widthTag)::value;
      fenceR(S); wgFence();
      const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
      const uint64_t qd = qd0 + (uint64_t)(tq * (Q_TILE >> 4));
      if constexpr (N == 16) mmaS8Tail_SS(S, qd, kd);
      else if constexpr (N == 32) mmaS8Half_SS(S, qd, kd);
      else if constexpr (N == 48) mmaS8_48_SS(S, qd, kd);
      else mmaS8_SS(S, qd, kd);
      wgCommit();
    };
    // C137: early-bias LDSM for 8a PV8 (hides 4x LDSM for next Q-tile behind pv8Code + prmt + mmaOLH8; bit-exact)
    auto softmaxPV8PreB = [&](int tqNext, int t, int s, uint32_t (&S)[16], uint32_t (&Snext)[16], PVAcc<true>& acc,
                              __half2& threshold, uint32_t& bFold, uint32_t& ovfBad,
                              auto firstTag, auto widthTag, auto lastTag) __attribute__((always_inline)) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      const float thOff = p.pv8Th;
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
      if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
        const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
        __half2 cOld = kLow;
        if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
        const float2 nf = __half22float2(both);
        if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
        if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
        const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
        if constexpr (!IS_FIRST) {
          uint32_t sc;
          asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
              : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
          asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
          const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
          acc.scaleH(__low2half2(sch), __high2half2(sch));
        }
        threshold = __hadd2(cNew, kOff);
        bFold = foldBpv8<PV8_E5>(asU32(__hmax2(cNew, kLow)), thOff);
      }
      loadBiasOnly(tqNext, t, s, Snext, widthTag, lastTag);
      if constexpr (SPARSE && IS_FIRST) {
        applyLmMask(Snext, std::integral_constant<int, 0>{}, std::integral_constant<int, 8>{});
      }
      __syncwarp();
      fenceR(Snext); fenceR(S);
      const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
      const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
      const uint32_t v8 = V8T ? (v0Stage + (uint32_t)s * STG) : (v8Base + (u & 1u) * (uint32_t)V8_BUF);
      acc.fence();
#pragma unroll
      for (int i = 0; i < 2 * (N / 8); ++i) S[i] = pv8Code<PV8_E5>(S[i], (i & 1) ? b1 : b0);
      {
        uint32_t w[8];
        w[0] = prmt6420(S[0], S[2]); w[1] = prmt6420(S[1], S[3]);
        w[2] = N >= 32 ? prmt6420(S[4], S[6]) : 0u; w[3] = N >= 32 ? prmt6420(S[5], S[7]) : 0u;
        w[4] = N >= 48 ? prmt6420(S[8], S[10]) : 0u; w[5] = N >= 48 ? prmt6420(S[9], S[11]) : 0u;
        w[6] = N >= 64 ? prmt6420(S[12], S[14]) : 0u; w[7] = N >= 64 ? prmt6420(S[13], S[15]) : 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) S[i] = w[i];
      }
      fenceR(S); wgFence();
      mmaOLH8<PV8_E5>(acc.l, acc.o, S, (uint64_t)((v8 >> 4) & 0x3fffu) | v8DescHi);
      if constexpr (N >= 48) mmaOLH8<PV8_E5>(acc.l, acc.o, S + 4, (uint64_t)(((v8 + 32u) >> 4) & 0x3fffu) | v8DescHi);
      if constexpr (V8T) {
        // (#370 ChatGPT / claude: fuse next QK into PV WGMMA group across all V8T LAST widths; 0 C7512, ARRIVE 56->41)
        const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
        const uint64_t qd = qd0 + (uint64_t)(tqNext * (Q_TILE >> 4));
        if constexpr (N == 16) mmaS8Tail_SS(Snext, qd, kd);
        else if constexpr (N == 32) mmaS8Half_SS(Snext, qd, kd);
        else if constexpr (N == 48) mmaS8_48_SS(Snext, qd, kd);
        else mmaS8_SS(Snext, qd, kd);
        wgCommit();
      } else {
        wgCommit();
        issueQKOnly(tqNext, s, Snext, widthTag);
      }
    };
    auto softmaxPV8PreBN = [&](int tNext, int sNext, uint32_t phNext, int s, uint32_t (&S)[16], uint32_t (&Snext)[16], PVAcc<true>& acc,
                              __half2& threshold, uint32_t& bFold, uint32_t& ovfBad,
                              auto firstTag, auto widthTag, auto nextWidthTag, auto nextLastTag) __attribute__((always_inline)) {
      constexpr int NN = decltype(nextWidthTag)::value;
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      const float thOff = p.pv8Th;
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
      if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
        const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
        __half2 cOld = kLow;
        if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
        const float2 nf = __half22float2(both);
        if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
        if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
        const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
        if constexpr (!IS_FIRST) {
          uint32_t sc;
          asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
              : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
          asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
          const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
          acc.scaleH(__low2half2(sch), __high2half2(sch));
        }
        threshold = __hadd2(cNew, kOff);
        bFold = foldBpv8<PV8_E5>(asU32(__hmax2(cNew, kLow)), thOff);
      }
      barWait(full + sNext, phNext);                 // (claude PREB_NEXT: the next STEP's first bias tile, early, as PreB does within a step)
      loadBiasOnly(0, tNext, sNext, Snext, nextWidthTag, nextLastTag);
      __syncwarp();
      fenceR(Snext); fenceR(S);
      const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
      const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
      const uint32_t v8 = V8T ? (v0Stage + (uint32_t)s * STG) : (v8Base + (u & 1u) * (uint32_t)V8_BUF);
      acc.fence();
#pragma unroll
      for (int i = 0; i < 2 * (N / 8); ++i) S[i] = pv8Code<PV8_E5>(S[i], (i & 1) ? b1 : b0);
      {
        uint32_t w[8];
        w[0] = prmt6420(S[0], S[2]); w[1] = prmt6420(S[1], S[3]);
        w[2] = N >= 32 ? prmt6420(S[4], S[6]) : 0u; w[3] = N >= 32 ? prmt6420(S[5], S[7]) : 0u;
        w[4] = N >= 48 ? prmt6420(S[8], S[10]) : 0u; w[5] = N >= 48 ? prmt6420(S[9], S[11]) : 0u;
        w[6] = N >= 64 ? prmt6420(S[12], S[14]) : 0u; w[7] = N >= 64 ? prmt6420(S[13], S[15]) : 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) S[i] = w[i];
      }
      fenceR(S); wgFence();
      mmaOLH8<PV8_E5>(acc.l, acc.o, S, (uint64_t)((v8 >> 4) & 0x3fffu) | v8DescHi);
      if constexpr (N >= 48) mmaOLH8<PV8_E5>(acc.l, acc.o, S + 4, (uint64_t)(((v8 + 32u) >> 4) & 0x3fffu) | v8DescHi);
      if constexpr (V8T) {
        // (#370 ChatGPT / claude: fuse next QK into PV WGMMA group across all V8T LAST widths; 0 C7512, ARRIVE 56->41)
        const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)sNext * (STG >> 4));
        const uint64_t qd = qd0;
        if constexpr (NN == 16) mmaS8Tail_SS(Snext, qd, kd);
        else if constexpr (NN == 32) mmaS8Half_SS(Snext, qd, kd);
        else if constexpr (NN == 48) mmaS8_48_SS(Snext, qd, kd);
        else mmaS8_SS(Snext, qd, kd);
        wgCommit();
      } else {
        wgCommit();
        issueQKOnly(0, sNext, Snext, nextWidthTag);
      }
    };
    // (claude BS8, bias-stationary 4x4: on quad items warpgroup wg owns query tile wg for the item's four rows r = 0..3, so the
    //  stage's bias tile wg is LDSM'd ONCE into bias[] and copied into each row's score words; the 4x4 kernel sits at the smem
    //  roof and the four warpgroups used to LDSM the same four tiles: 232 -> 136 KB of smem reads a stage. Bit-exact: every
    //  row's QK starts from the same masked bias words as before. Row r's Q / K / V: Q slot [tq][row] + r 2048 B, K stage
    //  row r, V8T stage row r.)
    auto qdBS = [&](int r) __attribute__((always_inline)) { return qdBS0 + (uint64_t)(r * 128); };
    auto kdBS = [&](int s, int r) __attribute__((always_inline)) { return KD32_HI | (uint64_t)(kdBS0 - (kvSub >> 4) + (uint32_t)s * (STG >> 4) + (uint32_t)r * 128u); };
    auto v8BS = [&](int s, int r) __attribute__((always_inline)) { return vBS0 - kvSub + (uint32_t)r * ((V8T && p.kv8p) ? 512u : (uint32_t)V_ROW) + (uint32_t)s * STG; };
    // (BS8 half hold, Gemini 13:31: key blocks 0..1 of the stage's tile held in bias[0..7]; blocks 2..3 re-read per row)
    auto loadBlocks = [&](auto loTag, int t, int s, auto& S, auto widthTag, auto lastTag) __attribute__((always_inline)) {
      constexpr int LO = decltype(loTag)::value;   // (0: blocks 0..1; 2: blocks 2..N/16-1)
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      constexpr int HI = LO == 0 ? (N / 16 < 2 ? N / 16 : 2) : N / 16;
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)bIdx * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) __attribute__((always_inline)) {
        uint32_t r4[4];
        if constexpr (BT) ldsm4xT(r4, addr); else ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      if constexpr (LO <= 0 && HI > 0) loadB(0, bBase0 + bStg);
      if constexpr (LO <= 1 && HI > 1) loadB(4, bBase1 + bStg);
      if constexpr (LO <= 2 && HI > 2) loadB(8, bBase2 + bStg);
      if constexpr (LO <= 3 && HI > 3) loadB(12, bBase3 + bStg);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
          if (nb < 2 * LO || nb >= 2 * HI) continue;   // (only the blocks loaded here)
          const int j = baseJ + nb * 8;
          if constexpr (SPARSE && LAST >= 64) {
            const uint32_t tmM = ((0u - (uint32_t)(j + 1 >= n)) & 0xffff0000u) | ((0u - (uint32_t)(j >= n)) & 0x0000ffffu);
            S[2 * nb] = (S[2 * nb] & ~tmM) | (0xfc00fc00u & tmM);
            S[2 * nb + 1] = (S[2 * nb + 1] & ~tmM) | (0xfc00fc00u & tmM);
          } else {
            if (j + 1 >= n) {
              if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
              else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
            }
          }
        }
      }
    };
    auto softmaxPV8BS = [&](int s, int r, uint32_t (&S)[16], uint32_t (&Snext)[16], uint32_t (&bias)[8], PVAcc<true>& acc,
                            __half2& threshold, uint32_t& bFold, uint32_t& ovfBad, int sQK, int rQK, int tNext, uint32_t phNext,
                            auto nextStageTag, auto firstTag, auto widthTag, auto nextWidthTag, auto nextLastTag) __attribute__((always_inline)) {
      constexpr bool NEXT_STAGE = decltype(nextStageTag)::value;
      constexpr int NN = decltype(nextWidthTag)::value;
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      const float thOff = p.pv8Th;
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
      if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
        const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
        __half2 cOld = kLow;
        if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
        const float2 nf = __half22float2(both);
        if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= (0x00008000u >> r);   // (#546: one sticky word, row r at bits 15 - r / 31 - r)
        if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= (0x80000000u >> r);
        const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
        if constexpr (!IS_FIRST) {
          uint32_t sc;
          asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
              : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
          asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
          const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
          acc.scaleH(__low2half2(sch), __high2half2(sch));
        }
        threshold = __hadd2(cNew, kOff);
        bFold = foldBpv8<PV8_E5>(asU32(__hmax2(cNew, kLow)), thOff);
      }
      if constexpr (NEXT_STAGE) {   // (the next stage's held blocks; the old ones died with row 3's seed)
        barWait(full + sQK, phNext);
        loadBlocks(std::integral_constant<int, 0>{}, tNext, sQK, bias, nextWidthTag, nextLastTag);
      }
      loadBlocks(std::integral_constant<int, 2>{}, tNext, sQK, Snext, nextWidthTag, nextLastTag);   // (this row's re-read blocks)
      if constexpr (SPARSE && IS_FIRST && !NEXT_STAGE) {
        applyLmMask(Snext, std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{});
      }
      __syncwarp();
      fenceR(S);
      const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
      const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
      const uint32_t v8 = v8BS(s, r);
      acc.fence();
#pragma unroll
      for (int i = 0; i < 2 * (N / 8); ++i) S[i] = pv8Code<PV8_E5>(S[i], (i & 1) ? b1 : b0);
      {
        uint32_t w[8];
        w[0] = prmt6420(S[0], S[2]); w[1] = prmt6420(S[1], S[3]);
        w[2] = N >= 32 ? prmt6420(S[4], S[6]) : 0u; w[3] = N >= 32 ? prmt6420(S[5], S[7]) : 0u;
        w[4] = N >= 48 ? prmt6420(S[8], S[10]) : 0u; w[5] = N >= 48 ? prmt6420(S[9], S[11]) : 0u;
        w[6] = N >= 64 ? prmt6420(S[12], S[14]) : 0u; w[7] = N >= 64 ? prmt6420(S[13], S[15]) : 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) S[i] = w[i];
      }
#pragma unroll
      for (int i = 0; i < (NN / 4 < 8 ? NN / 4 : 8); ++i) asm volatile("mov.b32 %0, %1;" : "=r"(Snext[i]) : "r"(bias[i]));   // (seed the held blocks after the pack)
      fenceR(S); fenceR(Snext); wgFence();
      {
        const uint64_t v8d = (uint64_t)((v8 >> 4) & 0x3fffu) | v8DescHi;
        mmaOLH8<PV8_E5>(acc.l, acc.o, S, v8d);
        if constexpr (N >= 48) mmaOLH8<PV8_E5>(acc.l, acc.o, S + 4, v8d + 2ull);
      }
      {
        const uint64_t kd = kdBS(sQK, rQK);
        const uint64_t qd = qdBS(rQK);
        if constexpr (NN == 16) mmaS8Tail_SS(Snext, qd, kd);
        else if constexpr (NN == 32) mmaS8Half_SS(Snext, qd, kd);
        else if constexpr (NN == 48) mmaS8_48_SS(Snext, qd, kd);
        else mmaS8_SS(Snext, qd, kd);
      }
      wgCommit();
    };
    auto softmaxPV = [&](int s, uint32_t (&S)[16], PVAcc<true>& acc,
                         __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad, auto firstTag, auto widthTag) __attribute__((always_inline)) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      if constexpr (SPARSE && IS_FIRST) { applyLmMask(S, std::integral_constant<int, 0>{}, std::integral_constant<int, 8>{}); }
      if constexpr (PV8) {
        softmaxPV8<IS_FIRST, N, PV8_E5>(S, acc, threshold, bFold, ovfBad, V8T ? (v0Stage + (uint32_t)s * STG) : (v8Base + (u & 1u) * (uint32_t)V8_BUF), v8DescHi, p.pv8Th);
        return;
      }
      if constexpr (EF == 24) {
        softmaxPV192s<IS_FIRST, N>(s, S, acc, peaks, threshold, bFold, ovfBad, startBaseS, startStepS, (FZ ? true : p.use195) ? 8.5f : 4.5f);
        return;
      }
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      if (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        both = __hmax2(both, peaks);
        const float2 nf = __half22float2(both);
        if constexpr (!IS_FIRST) {
          const float2 of = __half22float2(peaks);
          acc.scale(exp2f(of.x - nf.x), exp2f(of.y - nf.y));
        }
        const float th246 = (EF == 0 && (FZ ? false : p.use246)) ? 8.5f : 4.5f;   // (#246)
        threshold = __halves2half2(__float2half_rd(nf.x + th246), __float2half_rd(nf.y + th246));
        peaks = both;
      }
      const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      acc.fence();
      auto doKk = [&](auto kkTag) __attribute__((always_inline)) {
        constexpr int kk = decltype(kkTag)::value;
        const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
        const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
        const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
        const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
        S[4 * kk + 0] = evalExpH2<EF, kk, 0>(d0);
        S[4 * kk + 2] = evalExpH2<EF, kk, 2>(d2);
        S[4 * kk + 1] = evalExpH2<EF, kk, 1>(d1);
        S[4 * kk + 3] = evalExpH2<EF, kk, 3>(d3);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
        acc.mma(S + 4 * kk, vd);
      };
      doKk(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      wgCommit();
    };
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    if (P8T ? isTri(isPair, q0) : (!P8 && isPair)) {
      PVAcc<true> a0{}, a1{}, a2{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfBad0 = 0u, ovfBad1 = 0u, ovfBad2 = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      if constexpr (SPARSE) {
        barWait(full + curS, curPh);
        loadBiasOnly(0, 0, curS, carry, W64, std::false_type{});
        applyLmMask(carry, std::integral_constant<int, 0>{}, std::integral_constant<int, 8>{});
        issueQKOnly(0, curS, carry, W64);
      } else {
        loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      }
      convV(curS, u & 1u);
      wgWait0(); fenceR(carry);
      auto runStep3 = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) __attribute__((always_inline)) {
        if constexpr (PV8 && !decltype(curLast)::value) {
          softmaxPV8PreB(1, t, curS, carry, next, a0, thresh0, bFold0, ovfBad0, firstTag, curW, curLast);
          wgWait0(); fenceR(carry); fenceR(next); a0.fence();
          softmaxPV8PreB(2, t, curS, next, carry, a1, thresh1, bFold1, ovfBad1, firstTag, curW, curLast);
        } else {
          softmaxPV(curS, carry, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
          loadQK_Q(1, t, curS, curPh, next, curW, curLast);
          wgWait0(); fenceR(carry); fenceR(next); a0.fence();
          softmaxPV(curS, next, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
          loadQK_Q(2, t, curS, curPh, carry, curW, curLast);
        }
        wgWait0(); fenceR(next); fenceR(carry); a1.fence();
        if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty + qs); }
        if constexpr (PV8 && AF3_PREB_NEXT && decltype(hasNext)::value && (LAST != 64 || !decltype(nxtLast)::value)) {
          const int nxtS = (curS + 1 == NST) ? 0 : curS + 1;
          const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
          softmaxPV8PreBN(tNxtArg, nxtS, nxtPh, curS, carry, next, a2, thresh2, bFold2, ovfBad2, firstTag, curW, nxtW, nxtLast);
          convV(nxtS, (u + 1u) & 1u);
          wgWait0(); fenceR(carry); fenceR(next); a2.fence();
          if (lane == 0) barArrive(empty + curS);
#pragma unroll
          for (int i = 0; i < 16; ++i) carry[i] = next[i];
          curS = nxtS; curPh = nxtPh;
        } else {
        softmaxPV(curS, carry, a2, peaks2, thresh2, bFold2, ovfBad2, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          const int nxtS = (curS + 1 == NST) ? 0 : curS + 1;
          const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
          loadQK_Q(0, tNxtArg, nxtS, nxtPh, next, nxtW, nxtLast);
          convV(nxtS, (u + 1u) & 1u);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(carry); a2.fence();
          if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(next);
#pragma unroll
          for (int i = 0; i < 16; ++i) carry[i] = next[i];
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(carry); a2.fence();
          // (ChatGPT #370: check sign bit of final packed e4m3 PV weight on a2; always 0, clears ptxas C7512 on LAST 32/64)
          if constexpr (PV8 && V8T && (LAST == 32 || LAST == 64)) { ovfBad2 |= carry[LAST / 8 - 1] & 0x80000000u; }
          if (lane == 0) barArrive(empty + curS);
        }
        }
      };
      if constexpr (SPARSE) {
        runStep3(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        if constexpr (!HOIST_U) { ++u; }
        int spRem = loadSpCnt() - 3;
#pragma unroll 1
        for (; spRem > 0; --spRem) {
          runStep3(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          if constexpr (!HOIST_U) { ++u; }
        }
        const int spLastT = loadSpLastT();
        if constexpr (HOIST_U) { u += (uint32_t)loadSpCnt(); }
        runStep3(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
        if constexpr (!HOIST_U) { ++u; }
        runStep3(spLastT, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
        if constexpr (!HOIST_U) { ++u; }
      } else {
        runStep3(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u)
          runStep3(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        runStep3(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
        runStep3(tiles - 1, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      }
      writeOut(q0, a0, ovfBad0); writeOut(q0 + BQ, a1, ovfBad1); writeOut(q0 + 2 * BQ, a2, ovfBad2);
    } else if constexpr (BS8) {
      PVAcc<true> a0{}, a1{}, a2{}, a3{};
      __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 thresh2 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfAll = 0u;   // (#546: the four rows' overflow bits in one word)
      uint32_t carry[16], next[16], bias[8];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      barWait(full + curS, curPh);
      loadBiasOnly(bIdx, 0, curS, carry, W64, std::false_type{});
      if constexpr (SPARSE) {
        applyLmMask(carry, std::integral_constant<int, 0>{}, std::integral_constant<int, 8>{});
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) bias[i] = carry[i];
      fenceR(carry); wgFence();
      mmaS8_SS(carry, qdBS(0), kdBS(curS, 0));
      wgCommit();
      wgWait0(); fenceR(carry);
      auto runStep4BS = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) __attribute__((always_inline)) {
        softmaxPV8BS(curS, 0, carry, next, bias, a0, thresh0, bFold0, ovfAll, curS, 1, t, 0u, std::false_type{}, firstTag, curW, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next); a0.fence();
        softmaxPV8BS(curS, 1, next, carry, bias, a1, thresh1, bFold1, ovfAll, curS, 2, t, 0u, std::false_type{}, firstTag, curW, curW, curLast);
        wgWait0(); fenceR(next); fenceR(carry); a1.fence();
        softmaxPV8BS(curS, 2, carry, next, bias, a2, thresh2, bFold2, ovfAll, curS, 3, t, 0u, std::false_type{}, firstTag, curW, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next); a2.fence();
        if constexpr (decltype(hasNext)::value) {
          const int nxtS = (curS + 1 == NST) ? 0 : curS + 1;
          const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
          softmaxPV8BS(curS, 3, next, carry, bias, a3, thresh3, bFold3, ovfAll, nxtS, 0, tNxtArg, nxtPh, std::true_type{}, firstTag, curW, nxtW, nxtLast);
          wgWait0(); fenceR(next); fenceR(carry); a3.fence();
          if (lane == 0) barArrive(empty + curS);
          curS = nxtS; curPh = nxtPh;
        } else {
          if (lane == 0) barArrive(qEmpty + qs);
          uint32_t ovf3 = 0u;
          softmaxPV8<decltype(firstTag)::value, decltype(curW)::value, PV8_E5>(next, a3, thresh3, bFold3, ovf3, v8BS(curS, 3), v8DescHi, p.pv8Th);
          ovfAll |= ovf3 >> 3;
          wgWait0(); fenceR(next); a3.fence();
          if (lane == 0) barArrive(empty + curS);
        }
      };
      if constexpr (SPARSE) {
        runStep4BS(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        if constexpr (!HOIST_U) { ++u; }
        int spRem = loadSpCnt() - 3;
#pragma unroll 1
        for (; spRem > 0; --spRem) {
          runStep4BS(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          if constexpr (!HOIST_U) { ++u; }
        }
        const int spLastT = loadSpLastT();
        if constexpr (HOIST_U) { u += (uint32_t)loadSpCnt(); }
        runStep4BS(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
        if constexpr (!HOIST_U) { ++u; }
        runStep4BS(spLastT, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
        if constexpr (!HOIST_U) { ++u; }
      } else {
        runStep4BS(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u)
          runStep4BS(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        runStep4BS(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
        runStep4BS(tiles - 1, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      }
      const int qw = P8 ? (int)(outRowQPack & 0xffffu) : (q0 + wg * BQ);
      writeOut(qw, a0, ovfAll & 0x80008000u, 0); writeOut(qw, a1, (ovfAll << 1) & 0x80008000u, 1); writeOut(qw, a2, (ovfAll << 2) & 0x80008000u, 2); writeOut(qw, a3, (ovfAll << 3) & 0x80008000u, 3);
    } else {
      PVAcc<true> a0{}, a1{}, a2{}, a3{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      __half2 peaks3 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfBad0 = 0u, ovfBad1 = 0u, ovfBad2 = 0u, ovfBad3 = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      if constexpr (SPARSE) {
        barWait(full + curS, curPh);
        loadBiasOnly(0, 0, curS, carry, W64, std::false_type{});
        applyLmMask(carry, std::integral_constant<int, 0>{}, std::integral_constant<int, 8>{});
        issueQKOnly(0, curS, carry, W64);
      } else {
        loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      }
      convV(curS, u & 1u);
      wgWait0(); fenceR(carry);
      // (four query tiles: carry / next alternate, so the next step's first tile lands in carry with no copy)
      auto runStep4 = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) __attribute__((always_inline)) {
        if constexpr (PV8 && !decltype(curLast)::value) {
          softmaxPV8PreB(1, t, curS, carry, next, a0, thresh0, bFold0, ovfBad0, firstTag, curW, curLast);
          wgWait0(); fenceR(carry); fenceR(next); a0.fence();
          softmaxPV8PreB(2, t, curS, next, carry, a1, thresh1, bFold1, ovfBad1, firstTag, curW, curLast);
          wgWait0(); fenceR(next); fenceR(carry); a1.fence();
          softmaxPV8PreB(3, t, curS, carry, next, a2, thresh2, bFold2, ovfBad2, firstTag, curW, curLast);
        } else {
          softmaxPV(curS, carry, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
          loadQK_Q(1, t, curS, curPh, next, curW, curLast);
          wgWait0(); fenceR(carry); fenceR(next); a0.fence();
          softmaxPV(curS, next, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
          loadQK_Q(2, t, curS, curPh, carry, curW, curLast);
          wgWait0(); fenceR(next); fenceR(carry); a1.fence();
          softmaxPV(curS, carry, a2, peaks2, thresh2, bFold2, ovfBad2, firstTag, curW);
          loadQK_Q(3, t, curS, curPh, next, curW, curLast);
        }
        wgWait0(); fenceR(carry); fenceR(next); a2.fence();
        if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty + qs); }
        if constexpr (PV8 && AF3_PREB_NEXT && decltype(hasNext)::value) {
          const int nxtS = (curS + 1 == NST) ? 0 : curS + 1;
          const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
          softmaxPV8PreBN(t + 1, nxtS, nxtPh, curS, next, carry, a3, thresh3, bFold3, ovfBad3, firstTag, curW, nxtW, nxtLast);
          convV(nxtS, (u + 1u) & 1u);
          wgWait0(); fenceR(next); fenceR(carry); a3.fence();
          if (lane == 0) barArrive(empty + curS);
          curS = nxtS; curPh = nxtPh;
        } else {
        softmaxPV(curS, next, a3, peaks3, thresh3, bFold3, ovfBad3, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          const int nxtS = (curS + 1 == NST) ? 0 : curS + 1;
          const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
          loadQK_Q(0, t + 1, nxtS, nxtPh, carry, nxtW, nxtLast);
          convV(nxtS, (u + 1u) & 1u);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(next); a3.fence();
          if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(carry);
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(next); a3.fence();
          if (lane == 0) barArrive(empty + curS);
        }
        }
      };
      runStep4(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u)
        runStep4(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
      runStep4(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
      runStep4(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      writeOut(q0, a0, ovfBad0); writeOut(q0 + BQ, a1, ovfBad1); writeOut(q0 + 2 * BQ, a2, ovfBad2); writeOut(q0 + 3 * BQ, a3, ovfBad3);
    }
  }
#endif
}
}  // namespace fl90
