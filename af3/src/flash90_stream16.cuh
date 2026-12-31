// flash90_stream16.cuh - kernel bodies: streamRows16_4x2K, _4x3K, _4x4K (16-bit triangle attention). Read by the units flash90_stream16_*_tu.cu only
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
// R=4 rows x TQ=2 query tiles (6 KiB/unit vs 8 KiB/unit QQ/longBias and 10 KiB/unit 4x1: -25%..-40% TMA bytes, -50% bias traffic).
// Each of the 4 consumer WGs owns 1 row and processes 2 query tiles in turn against the same K/V stage; Q is loaded 64B-swizzled
// via p.mq8, scaled in-place in SMEM, and read via SS WGMMA so 2 accumulators fit inside setmaxnreg 32/112 (480<=480 pool).
// Branchless odd-QT support (ChatGPT): when q0 + BQ >= n, producer loads q1 = q0 (valid Q/bias) and consumer's existing i < n
// writeOut guard suppresses the dummy Q1 output -> zero C7511, zero R2UR, full wait1 overlap, and uniform 132-CTA load balance.
template <int LAST, bool ROW_HEADS, int EXP_FMA, bool ODD_SOLO, bool PV_HACC>
__global__ void __launch_bounds__(640, 1) streamRows16_4x2K(const __grid_constant__ Params p) {
#if LF_FL90
  constexpr int D = 32, NST = 3, QSLOTS = 2;
  constexpr bool P6 = (EXP_FMA == 28);
  constexpr int EF = P6 ? 24 : EXP_FMA;
  constexpr int KV_ROW = BK * D * 4;              // 8192 B (4096 K + 4096 V)
  constexpr int STG = 2 * BIAS_B + 4 * KV_ROW;    // 49152 B/stage (2 bias + 4 rows K/V)
  constexpr int Q_TILE = 4 * BQ * D * 2;          // 16384 B (4 rows x 64x32 half)
  constexpr int Q_PAIR = 2 * Q_TILE;              // 32768 B (2 query tiles x 4 rows)
  constexpr int O_ONES = NST * STG;               // 147456
  constexpr int O_Q = O_ONES + 2048;              // 149504
  constexpr int O_BARS = O_Q + QSLOTS * Q_PAIR;   // 215040
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8; // 215120 <= 232448
  static_assert(TOTAL_B <= 232448, "streamRows16_4x2K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, tiles = p.nk ? p.nk : ((n + BK - 1) / BK);
  const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2, rg4 = (p.rows + 3) / 4;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = (EF == 24) ? (p.use195 ? 0x1c001c00u : 0x2c002c00u) : ((PV_HACC && EXP_FMA == 0 && p.use246) ? 0x2c002c00u : 0x3c003c00u);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int G = (int)gridDim.x;
  auto itemAt = [&](int k, int& q0, int& row0, int& h) -> bool {
    const int sm = (int)p.rotMode;
    int b;
    if (sm == 0) b = (int)blockIdx.x;
    else if (sm == 1) b = (int)blockIdx.x ^ (k & 1);
    else {
      const uint32_t t = (uint32_t)((int)blockIdx.x + k * (sm == 2 ? 1 : 3));
      b = (int)(t - __umulhi(t + 1u, p.invG) * (uint32_t)G);
    }
    const int item = b + k * G;
    if (item >= p.items) return false;
    const uint32_t grp = __umulhi((uint32_t)item + 1u, p.invQ);
    const int qi = item - (int)grp * qtp;
    if constexpr (ROW_HEADS) {
      const int rg = (heads == 4) ? (int)(grp >> 2) : (int)__umulhi(grp + 1u, p.invH);
      h = (int)grp - rg * heads;
      row0 = rg * 4;
    } else {
      h = (int)__umulhi(grp + 1u, p.invRg);
      row0 = ((int)grp - h * rg4) * 4;
    }
    q0 = qi * (2 * BQ);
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
        constexpr bool BS4X2_P = (PV_HACC && EF == 24 && AF3_BS16);
        const uint32_t qOff = (p.q8_16 && !(BS4X2_P && !ODD_SOLO)) ? (uint32_t)(Q_TILE / 2) : 0u;
        const uint32_t qB   = p.q8_16 ? (uint32_t)(Q_TILE / 2) : (uint32_t)Q_TILE;
        if constexpr (ODD_SOLO) {
          const bool soloQ = (q0 + BQ >= n);
          barExpect(qFull + qs, soloQ ? qB : (2u * qB));
          tma3(dst + qOff, &p.mq8, qFull + qs, h * D, q0, row0);
          if (!soloQ) tma3(dst + Q_TILE + qOff, &p.mq8, qFull + qs, h * D, q0 + BQ, row0);
        } else {
          const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
          barExpect(qFull + qs, 2u * qB);
          tma3(dst + qOff,          &p.mq8, qFull + qs, h * D, q0, row0);
          tma3(dst + Q_TILE + qOff, &p.mq8, qFull + qs, h * D, q1, row0);
        }
      };
      issueQ(0);
      uint32_t u = 0;
      int q0, row0, h;
      for (int k = 0; itemAt(k, q0, row0, h); ++k) {
        issueQ(k + 1);
        const bool solo = ODD_SOLO && (q0 + BQ >= n);
        const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
        const uint32_t stgBytes = solo ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG;
#pragma unroll 1
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u % NST);
          if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          tma3(st, &p.mb, full + s, t * BK, q0, h);
          if (!solo) tma3(st + BIAS_B, &p.mb, full + s, t * BK, q1, h);
          loadKv4(st + 2 * BIAS_B, p, full + s, h, t, row0);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  const uint32_t bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase1 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase2 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase3 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t qBaseAddr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wg * 4096u, 0);
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(2 * BIAS_B + wg * KV_ROW), 0);
  const uint32_t v0Stage = k0Stage + 4096u;
  const uint32_t kd0Lo = (uint32_t)desc64(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  uint32_t u = 0;
  // (EF24 16-bit) the thread's pvOvf verdict, OR-ed over its items in writeOut and raised by ONE atomic after the item loop
  // instead of a test, branch and atomic per item and side. Same tests, same live-row guard: the same verdict.
  uint32_t ovfAny = 0u;
  int q0, row0, h;
  for (int k = 0; itemAt(k, q0, row0, h); ++k) {
    const int qSlot = k & 1;
    barWait(qFull + qSlot, (uint32_t)(k >> 1) & 1u);
    const uint32_t q0Off = O_Q + (uint32_t)qSlot * Q_PAIR + (uint32_t)wg * 4096u;
    const uint32_t q0Addr = qBaseAddr + (uint32_t)qSlot * Q_PAIR;
    const uint32_t q1Addr = q0Addr + Q_TILE;
    // Scale 64B-swizzled Q in-place (bit-exact to flash90K) and fence generic->async proxy for SS WGMMA.
    auto scaleQTile = [&](uint32_t byteOff) {
      half* qp = reinterpret_cast<half*>(smem + byteOff);
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 16 + g + rr * 8;
        const int col = (tig ^ ((r >> 1) & 3)) * 8;
        uint4 v = *reinterpret_cast<const uint4*>(qp + r * D + tig * 8);
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(u4[j]));
          if (p.qBias) { f.x += p.qBias[h * D + col + 2 * j]; f.y += p.qBias[h * D + col + 2 * j + 1]; }
          u4[j] = asU32(__floats2half2_rn(f.x * qs, f.y * qs));
        }
        *reinterpret_cast<uint4*>(qp + r * D + tig * 8) = v;
      }
    };
    auto writeOut = [&](int rOff, int qOff, const PVAcc<PV_HACC>& acc, uint32_t ovfBad = 0u) {
      const bool live = row0 + rOff < p.rows;
      const float inv0 = acc.inv(0, PV_HACC ? p.outSc : 1.f), inv1 = acc.inv(1, PV_HACC ? p.outSc : 1.f);
      // (EF24) the per-item test as bits: acc.overflowed(side) (l and o exponent carries), the four output words' exponent carries,
      // !isfinite(inv) and the side's rescale reject, OR-ed into ovfAny; bit 15 or 31 set <=> the per-item test would have fired.
      auto noteOvf = [&](const uint32_t (&r)[4], int side, float inv, uint32_t ovfBad) __attribute__((always_inline)) {
        if constexpr (PV_HACC && EF == 24) {
          uint32_t m = (acc.l[side] & 0x7c007c00u) + 0x04000400u;
#pragma unroll
          for (int et = 0; et < 4; ++et) m |= ((acc.o[2 * et + side] & 0x7c007c00u) + 0x04000400u) | expCarry2(r[et]);
          ovfAny |= m | (ovfBad & (side ? 0x80000000u : 0x00008000u)) | (isfinite(inv) ? 0u : 0x00008000u);
        }
      };
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) r[et] = acc.packOut(et, side, inv, p.vsub);
        if (p.out8) {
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
            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)(row0 + rOff) * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + off8) = out8;
            if constexpr (PV_HACC) {
              if constexpr (EF == 24) {
                noteOvf(r, side, inv, ovfBad);
              } else if (acc.overflowed(side) || ((expCarry2(r[0]) | expCarry2(r[1]) | expCarry2(r[2]) | expCarry2(r[3])) & 0x80008000u)) {
                atomicExch(p.pvOvf, 1u);
              }
            } else {
              if ((expCarry2(r[0]) | expCarry2(r[1]) | expCarry2(r[2]) | expCarry2(r[3])) & 0x80008000u) { atomicExch(p.pvOvf, 1u); }
            }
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
            *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + rOff) * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
            if constexpr (PV_HACC) {
              if constexpr (EF == 24) {
                noteOvf(r, side, inv, ovfBad);
              } else if (acc.overflowed(side) || ((expCarry2(r[0]) | expCarry2(r[1]) | expCarry2(r[2]) | expCarry2(r[3])) & 0x80008000u)) {
                atomicExch(p.pvOvf, 1u);
              }
            } else {
              if ((expCarry2(r[0]) | expCarry2(r[1]) | expCarry2(r[2]) | expCarry2(r[3])) & 0x80008000u) { atomicExch(p.pvOvf, 1u); }
            }
          }
        }
      }
    };
    auto loadQ8Row = [&](uint2 (&e)[2], uint32_t tileBase, int rowInTile) __attribute__((always_inline)) {
      const uint8_t* src = smem + tileBase + 8192u + (uint32_t)rowInTile * 2048u;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 16 + g + rr * 8;
        const int off = r * 32 + (((tig >> 1) ^ ((r >> 2) & 1)) << 4) + ((tig & 1) << 3);
        e[rr] = *reinterpret_cast<const uint2*>(src + off);
      }
    };
    auto storeQ8Row = [&](const uint2 (&e)[2], uint32_t tileBase, int rowInTile) __attribute__((always_inline)) {
      uint8_t* dst = smem + tileBase + (uint32_t)rowInTile * 4096u;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 16 + g + rr * 8;
        uint32_t h0, h1, h2, h3;
        asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h0), "=r"(h1) : "r"(e[rr].x));
        asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h2), "=r"(h3) : "r"(e[rr].y));
        const int off = r * 64 + ((tig ^ ((r >> 1) & 3)) << 4);
        *reinterpret_cast<uint4*>(dst + off) = make_uint4(h0, h1, h2, h3);
      }
    };
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    if constexpr (ODD_SOLO) {
      if (q0 + BQ >= n) {
        if (p.q8_16) {
          const uint32_t tb0 = O_Q + (uint32_t)qSlot * Q_PAIR;
          uint2 e0[2];
          loadQ8Row(e0, tb0, wg);
          asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
          storeQ8Row(e0, tb0, wg);
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
        } else if (!p.qPre) {       // (QH: the tile is as TMA left it - nothing written, so no fence and no barrier)
          scaleQTile(q0Off);
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
        }
        const uint64_t qd0_0 = desc64(q0Addr), qd0_1 = desc64(q0Addr + 32u);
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
          const uint32_t kdLo = kd0Lo + (uint32_t)s * (STG >> 4);
          const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
          if constexpr (N == 16) { mmaSTail_SS(S, qd0_0, kd0); mmaSTail_SS(S, qd0_1, kd1); }
          else if constexpr (N == 32) { mmaSHalf_SS(S, qd0_0, kd0); mmaSHalf_SS(S, qd0_1, kd1); }
          else if constexpr (N == 48) { mmaS48_SS(S, qd0_0, kd0); mmaS48_SS(S, qd0_1, kd1); }
          else { mmaS_SS(S, qd0_0, kd0); mmaS_SS(S, qd0_1, kd1); }
          wgCommit();
        };
        auto softmaxPV0 = [&](int s, uint32_t (&S)[16], auto firstTag, auto widthTag) {
          constexpr bool IS_FIRST = decltype(firstTag)::value;
          constexpr int N = decltype(widthTag)::value;
          if constexpr (EF == 24 && PV_HACC) {
            softmaxPV192s<IS_FIRST, N, true, P6, true>(s, S, as, ps, ts, bFoldS, ovfBadS, startBaseS, startStepS, p.use195 ? (P6 ? 14.5f : 8.5f) : 4.5f, P6 && p.use195);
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
        int curS = (int)(u % NST);
        uint32_t curPh = (u / NST) & 1u;
        loadQK0(0, curS, curPh, c0, W64, std::false_type{});
        wgWait0();
        fenceR(c0);
        auto runSolo = [&](int t, auto firstTag, auto curW, auto hasNext, auto nxtW, auto nxtLast) {
          if constexpr (!decltype(hasNext)::value) {
            if (lane == 0) barArrive(qEmpty + qSlot);
          }
          softmaxPV0(curS, c0, firstTag, curW);
          if constexpr (decltype(hasNext)::value) {
            int nxtS = curS + 1; uint32_t nxtPh = curPh;
            if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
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
        writeOut(wg, q0, as, ovfBadS);
        continue;
      }
    }
    constexpr bool BS4X2 = (PV_HACC && EF == 24 && AF3_BS16);
    if (p.q8_16 && !(BS4X2 && !ODD_SOLO)) {
      const uint32_t tb0 = O_Q + (uint32_t)qSlot * Q_PAIR;
      uint2 e0[2], e1[2];
      loadQ8Row(e0, tb0, wg);
      loadQ8Row(e1, tb0 + Q_TILE, wg);
      asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
      storeQ8Row(e0, tb0, wg);
      storeQ8Row(e1, tb0 + Q_TILE, wg);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
    } else if (!p.q8_16 && !p.qPre) {       // (QH)
      scaleQTile(q0Off);
      scaleQTile(q0Off + Q_TILE);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      if constexpr (BS4X2) asm volatile("barrier.cta.sync 1, 512;\n" ::: "memory");
      else asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    }
    const int bsTq = BS4X2 ? (wg >> 1) : 0;
    const int rA = BS4X2 ? ((wg & 1) * 2) : wg;
    const int rB = BS4X2 ? (rA + 1) : wg;
    const uint32_t qAAddr = BS4X2 ? __shfl_sync(~0u, smBase + O_Q + (uint32_t)qSlot * Q_PAIR + (uint32_t)bsTq * Q_TILE + (uint32_t)rA * 4096u, 0) : q0Addr;
    const uint32_t qBAddr = BS4X2 ? (qAAddr + 4096u) : q1Addr;
    const uint64_t qd0_0 = desc64(qAAddr), qd0_1 = desc64(qAAddr + 32u);
    const uint64_t qd1_0 = desc64(qBAddr), qd1_1 = desc64(qBAddr + 32u);
    const uint32_t kAStage = BS4X2 ? __shfl_sync(~0u, smBase + (uint32_t)(2 * BIAS_B + rA * KV_ROW), 0) : k0Stage;
    const uint32_t kBStage = BS4X2 ? (kAStage + KV_ROW) : k0Stage;
    const uint32_t kdALo = (uint32_t)desc64(kAStage), kdBLo = (uint32_t)desc64(kBStage);
    const uint32_t vAStage = kAStage + 4096u, vBStage = kBStage + 4096u;
    const uint32_t startBaseA = BS4X2 ? __shfl_sync(~0u, (vAStage >> 4) + ((su(smem + O_ONES) - vAStage) << 12), 0) : startBaseS;
    const uint32_t startBaseB = BS4X2 ? __shfl_sync(~0u, (vBStage >> 4) + ((su(smem + O_ONES) - vBStage) << 12), 0) : startBaseS;
    PVAcc<PV_HACC> a0{}, a1{};
    __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
    __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
    uint32_t bFold0 = 0u, bFold1 = 0u, ovfBad0 = 0u, ovfBad1 = 0u;
    auto loadBias4x2 = [&](int tq, int t, int s, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) {
        uint32_t r4[4];
        ldsm4x(r4, addr);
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
    };
    auto runQK4x2 = [&](uint64_t qa0, uint64_t qa1, uint32_t kdBase, int s, uint32_t (&S)[16], auto widthTag) {
      constexpr int N = decltype(widthTag)::value;
      fenceR(S); wgFence();
      const uint32_t kdLo = kdBase + (uint32_t)s * (STG >> 4);
      const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
      if constexpr (N == 16) { mmaSTail_SS(S, qa0, kd0); mmaSTail_SS(S, qa1, kd1); }
      else if constexpr (N == 32) { mmaSHalf_SS(S, qa0, kd0); mmaSHalf_SS(S, qa1, kd1); }
      else if constexpr (N == 48) { mmaS48_SS(S, qa0, kd0); mmaS48_SS(S, qa1, kd1); }
      else { mmaS_SS(S, qa0, kd0); mmaS_SS(S, qa1, kd1); }
      wgCommit();
    };
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      if (tq == 0) barWait(full + s, ph);
      loadBias4x2(tq, t, s, S, widthTag, lastTag);
      runQK4x2(tq == 0 ? qd0_0 : qd1_0, tq == 0 ? qd0_1 : qd1_1, kd0Lo, s, S, widthTag);
    };
    auto softmaxPV = [&](int s, uint32_t vStartBase, uint32_t (&S)[16], PVAcc<PV_HACC>& acc,
                         __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad, auto firstTag, auto widthTag) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      if constexpr (EF == 24 && PV_HACC) {
        softmaxPV192s<IS_FIRST, N, true, P6, true>(s, S, acc, peaks, threshold, bFold, ovfBad, vStartBase, startStepS, p.use195 ? (P6 ? 14.5f : 8.5f) : 4.5f, P6 && p.use195);
        return;
      }
      constexpr bool shift6 = (EXP_FMA == 2 || EXP_FMA == 3);
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      // Fable bit-exact SASS cut: test x0/x1 directly against threshold, moving both (2 PRMT + HMNMX2) into the rare rescale path.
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
      const uint32_t start = vStartBase + (uint32_t)s * startStepS;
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
    if constexpr (BS4X2) {
      // #623a (gemini, adapted from fable #622) + #1122 BIO-RAT PR #468 direct-register Q8 unpack: hold both Q rows in registers (16 regs) -> 100% register-A HGMMA_RS QK + immediate qEmpty release.
      uint32_t qRegA[2][4], qRegB[2][4];
      if (p.q8_16 && !ODD_SOLO) {
        const uint32_t qAAddr8 = __shfl_sync(~0u, smBase + O_Q + (uint32_t)qSlot * Q_PAIR + (uint32_t)bsTq * Q_TILE + (uint32_t)rA * 2048u, 0);
        const uint32_t qBAddr8 = qAAddr8 + 2048u;
        const int rr = warp * 16 + (lane & 15), sw = (rr >> 2) & 1;
        const uint32_t off8 = (uint32_t)(rr * 32 + 16 * ((lane >> 4) ^ sw));
        uint32_t qa8[4], qb8[4];
        ldsm4x(qa8, qAAddr8 + off8);
        ldsm4x(qb8, qBAddr8 + off8);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) barArrive(qEmpty + qSlot);
        unpackQ8Reg(qa8, qRegA, g, tig);
        unpackQ8Reg(qb8, qRegB, g, tig);
        fenceR(qRegA[0]); fenceR(qRegA[1]); fenceR(qRegB[0]); fenceR(qRegB[1]);
      } else {
        const int rr = warp * 16 + (lane & 15);
        const int sw = (rr >> 1) & 3;
        ldsm4x(qRegA[0], qAAddr + (uint32_t)(rr * 64 + 16 * ((0 + (lane >> 4)) ^ sw)));
        ldsm4x(qRegA[1], qAAddr + (uint32_t)(rr * 64 + 16 * ((2 + (lane >> 4)) ^ sw)));
        ldsm4x(qRegB[0], qBAddr + (uint32_t)(rr * 64 + 16 * ((0 + (lane >> 4)) ^ sw)));
        ldsm4x(qRegB[1], qBAddr + (uint32_t)(rr * 64 + 16 * ((2 + (lane >> 4)) ^ sw)));
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) barArrive(qEmpty + qSlot);
        fenceR(qRegA[0]); fenceR(qRegA[1]); fenceR(qRegB[0]); fenceR(qRegB[1]);
      }
      auto runQK4x2_RS = [&](const uint32_t (&qReg)[2][4], uint32_t kdBase, int s, uint32_t (&S)[16], auto widthTag) __attribute__((always_inline)) {
        constexpr int N = decltype(widthTag)::value;
        fenceR(S); wgFence();
        const uint32_t kdLo = kdBase + (uint32_t)s * (STG >> 4);
        const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
        if constexpr (N == 16) { mmaSTail(*reinterpret_cast<uint32_t(*)[4]>(S), qReg[0], kd0); mmaSTail(*reinterpret_cast<uint32_t(*)[4]>(S), qReg[1], kd1); }
        else if constexpr (N == 32) { mmaSHalf(*reinterpret_cast<uint32_t(*)[8]>(S), qReg[0], kd0); mmaSHalf(*reinterpret_cast<uint32_t(*)[8]>(S), qReg[1], kd1); }
        else if constexpr (N == 48) { mmaS48(*reinterpret_cast<uint32_t(*)[12]>(S), qReg[0], kd0); mmaS48(*reinterpret_cast<uint32_t(*)[12]>(S), qReg[1], kd1); }
        else { mmaS(S, qReg[0], kd0); mmaS(S, qReg[1], kd1); }
        wgCommit();
      };
      auto runStepBS = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext) {
        constexpr int N = decltype(curW)::value;
        const int curS = (int)(u % NST);
        const uint32_t curPh = (u / NST) & 1u;
        uint32_t carry[16], next[16];
        barWait(full + curS, curPh);
        loadBias4x2(bsTq, t, curS, carry, curW, curLast);
#pragma unroll
        for (int i = 0; i < N / 4; ++i)
          asm volatile("mov.b32 %0, %1;" : "=r"(next[i]) : "r"(carry[i]));
        runQK4x2_RS(qRegA, kdALo, curS, carry, curW);
        runQK4x2_RS(qRegB, kdBLo, curS, next, curW);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceR(carry);
        softmaxPV(curS, startBaseA, carry, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceR(next);
        softmaxPV(curS, startBaseB, next, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
        wgWait0();
        fenceR(carry); fenceR(next); a0.fence(); a1.fence();
        if (lane == 0) barArrive(empty + curS);
      };
      runStepBS(0, std::true_type{}, W64, std::false_type{}, std::true_type{});
      ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 1; ++t, ++u)
        runStepBS(t, std::false_type{}, W64, std::false_type{}, std::true_type{});
      runStepBS(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{});
      ++u;
      writeOut(rA, q0 + bsTq * BQ, a0, ovfBad0);
      writeOut(rB, q0 + bsTq * BQ, a1, ovfBad1);
    } else {
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST);
      uint32_t curPh = (u / NST) & 1u;
      loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      wgWait0();
      fenceR(carry);
      auto runStep = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
        softmaxPV(curS, startBaseS, carry, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
        loadQK_Q(1, t, curS, curPh, next, curW, curLast);
        wgWait0();
        fenceR(carry); fenceR(next); a0.fence();
        if constexpr (!decltype(hasNext)::value) {
          if (lane == 0) barArrive(qEmpty + qSlot);
        }
        softmaxPV(curS, startBaseS, next, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          int nxtS = curS + 1; uint32_t nxtPh = curPh;
          if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          loadQK_Q(0, t + 1, nxtS, nxtPh, carry, nxtW, nxtLast);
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
      writeOut(wg, q0,      a0, ovfBad0);
      writeOut(wg, q0 + BQ, a1, ovfBad1);
    }
  }
  if constexpr (PV_HACC && EF == 24) {
    if (ovfAny & 0x80008000u) atomicExch(p.pvOvf, 1u);
  }
#endif
}
// 16-bit R=4 rows x TQ=3 query tiles (enabled by PV_HACC: S(16) + 3*PVAcc<true>(30) = 46 regs < 56 FP32 4x2).
// NST=3, QSLOTS=1, 223,296 B SMEM; decomposes qt1 = 3*nTrip + 2*nPair (zero dummy tiles, -20%..-30% KV passes across 600..1400).
template <int LAST, bool ROW_HEADS, int EXPF>
__global__ void __launch_bounds__(640, 1) streamRows16_4x3K(const __grid_constant__ Params p) {
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
  constexpr bool SPARSE64 = (EXPF >= 6000 && EXPF < 7000) || (EXPF >= 8000 && EXPF < 9000);
  constexpr bool FZ_NO195 = (EXPF >= 4000 && EXPF < 5000) || (EXPF >= 8000 && EXPF < 9000);
  constexpr bool SPARSE = (EXPF >= 2000 && EXPF < 3000) || FZ_NO195 || SPARSE64;
#else
  constexpr bool FZ_NO195 = (EXPF >= 4000 && EXPF < 5000);
  constexpr bool SPARSE = (EXPF >= 2000 && EXPF < 3000) || FZ_NO195;
#endif
  constexpr int EXPF_B = EXPF % 2000;
  constexpr bool QPK = (EXPF_B >= 400);
  constexpr bool BT  = (((EXPF_B % 400) / 200) != 0);
  constexpr int EF_RAW = EXPF_B % 200;
  constexpr int EXP_FMA = EF_RAW % 100; constexpr bool FZ = EF_RAW >= 100;   // (#756: see flFrozen16 / flFrozen8)
  constexpr bool U195 = !FZ_NO195;
  // (#1230) q8_16, out8 and no qBias are literals too in a frozen instance (flFrozen16 tests them)
  constexpr bool FZO = FZ;
#if LF_FL90
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
  using SpMaskT = std::conditional_t<SPARSE64, uint64_t, uint32_t>;
#endif
  constexpr int D = 32, NST = 3, QSLOTS = 1;
  constexpr bool P6 = (EXP_FMA == 28);
  constexpr int EF = P6 ? 24 : EXP_FMA;
  constexpr int KV_ROW = BK * D * 4;               // 8192 B (4096 K + 4096 V)
  constexpr int STG = 3 * BIAS_B + 4 * KV_ROW;     // 57344 B/stage (3 bias + 4 rows K/V)
  constexpr int Q_TILE = 4 * BQ * D * 2;           // 16384 B (4 rows x 64x32 half)
  constexpr int Q_TRIPLE = 3 * Q_TILE;             // 49152 B (3 query tiles x 4 rows)
  constexpr int O_ONES = NST * STG;                // 172032
  constexpr int O_Q = O_ONES + 2048;               // 174080
  constexpr int O_BARS = O_Q + QSLOTS * Q_TRIPLE;  // 223232
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8; // 223296 <= 232448
  static_assert(TOTAL_B + (SPARSE ? 64 : 0) <= 232448, "streamRows16_4x3K smem");
  const int KVF = SPARSE ? 0 : ((EF_RAW == 128 && LAST == 32) ? 1 : FZ ? 0 : (int)p.kvf);   // (#807, KITE / ANaka: 800 tokens: the next item's first stage before the wait for its query slot; EF_RAW covers both stock 128 and #802 328/528/728)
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
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, tiles = p.nk ? p.nk : ((n + BK - 1) / BK);
  const int qt1 = (n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const int nPair = (qt1 % 3 == 0) ? 0 : (qt1 % 3 == 2) ? 1 : 2;
  const int nTrip = (qt1 - 2 * nPair) / 3;
  const int qtp = nTrip + nPair;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    barInit(qFull, 1); barInit(qEmpty, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = (EF == 24) ? ((FZ ? U195 : p.use195) ? 0x1c001c00u : 0x2c002c00u) : ((EXP_FMA == 0 && (FZ ? false : p.use246)) ? 0x2c002c00u : 0x3c003c00u);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int G = (int)gridDim.x;
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isPair) -> bool {
    const int c = (int)blockIdx.x;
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
      const int rg = (heads == 4) ? (int)(grp >> 2) : (int)__umulhi(grp + 1u, p.invH);
      h = (int)grp - rg * heads; row0 = rg * 4;
    } else {
      h = (int)__umulhi(grp + 1u, p.invRg);
      row0 = ((int)grp - h * rg4) * 4;
    }
    isPair = (qi >= nTrip);
    q0 = (isPair ? (nTrip * 3 + (qi - nTrip) * 2) : (qi * 3)) * BQ;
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
      const int nq = isPair ? 2 : 3;
      const uint64_t* base = reinterpret_cast<const uint64_t*>(buf + 16) + ((size_t)(isRg4 ? ((row0 >> 2) * heads) : 0) + (size_t)h) * 64u + (size_t)qt0;
      uint64_t m = base[0];
      if (qt0 + 1 < qt1) m |= base[1];
      if (nq > 2 && qt0 + 2 < qt1) m |= base[2];
      const uint32_t spDiag = buf[1];
      if (spDiag & 2u) {
        const int rt = row0 >> 6;
        if (rt < tiles) m |= (1ull << rt);
        if (spDiag & 8u) { if (rt > 0) m |= (1ull << (rt - 1)); if (rt + 1 < tiles) m |= (1ull << (rt + 1)); }
      }
      if constexpr (LAST < 64) { if (!(buf[1] & 32u)) m |= (1ull << (tiles - 1)); }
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
      const int nq = isPair ? 2 : 3;
      const uint32_t* base = buf + 16 + ((isRg4 ? ((row0 >> 2) * heads) : 0) + h) * 32 + qt0;
      uint32_t m = base[0];
      if (qt0 + 1 < qt1) m |= base[1];
      if (nq > 2 && qt0 + 2 < qt1) m |= base[2];
      const uint32_t spDiag = buf[1];
      if (spDiag & 2u) {
        const int rt = row0 >> 6;
        if (rt < tiles) m |= (1u << rt);
        if (spDiag & 8u) { if (rt > 0) m |= (1u << (rt - 1)); if (rt + 1 < tiles) m |= (1u << (rt + 1)); }
      }
      if constexpr (LAST < 64) { if (!(buf[1] & 32u) || buf[6] != 0u) m |= (1u << (tiles - 1)); }
      const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
      m &= fullM;
      if (__popc(m) < 3) m = (m | 7u) & fullM;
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
    const int nq = isPair ? 2 : 3;
    const uint32_t* base = buf + 16 + ((isRg4 ? ((row0 >> 2) * heads) : 0) + h) * 32 + qt0;
    uint32_t m = base[0];
    if (qt0 + 1 < qt1) m |= base[1];
    if (nq > 2 && qt0 + 2 < qt1) m |= base[2];
    const uint32_t spDiag = buf[1];
    if (spDiag & 2u) {
      const int rt = row0 >> 6;
      if (rt < tiles) m |= (1u << rt);
      if (spDiag & 8u) { if (rt > 0) m |= (1u << (rt - 1)); if (rt + 1 < tiles) m |= (1u << (rt + 1)); }
    }
    if constexpr (LAST < 64) { if (!(buf[1] & 32u) || buf[6] != 0u) m |= (1u << (tiles - 1)); }     // (#1270: tail optional)
    const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
    m &= fullM;
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    return m;
  };
#endif
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    // (fable #673, as in streamRows16_4x4K: keep the bias plane in L2 while the K / V stream passes)
    auto tma3B = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
      if ((FZ ? 1 : p.bHint)) {
        asm volatile("{\n .reg .b64 pol;\n createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
                     " cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], pol;\n}\n"
                     :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
      } else {
        tma3(dst, m, bar, c0, c1, c2);
      }
    };
    if ((tid & 127) == 0) {
      uint32_t u = 0; int kvPre = 0;
      int q0, row0, h; bool isPair;
      const uint32_t qDst = su(smem) + O_Q;
      for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
        auto spPop = [](SpMaskT m) __attribute__((always_inline)) -> uint32_t {
          if constexpr (SPARSE64) { return (uint32_t)__popcll(m); }
          else { return (uint32_t)__popc(m); }
        };
        auto spFfs = [](SpMaskT m) __attribute__((always_inline)) -> int {
          if constexpr (SPARSE64) { return __ffsll((long long)m) - 1; }
          else { return __ffs((int)m) - 1; }
        };
        SpMaskT spRem = (SpMaskT)0;
        if constexpr (SPARSE) { spRem = getItemMask(q0, row0, h, isPair); }
        if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
        if constexpr (SPARSE) {
          wrSpMeta(0, (spPop(spRem) << 1) | (uint32_t)((spRem >> (tiles - 1)) & (SpMaskT)1));
        }
#else
        uint32_t spRem = 0u;
        if constexpr (SPARSE) { spRem = getItemMask(q0, row0, h, isPair); }     // (fable #1255: read the mask before the wait for the query slot)
        if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
        if constexpr (SPARSE) {
          wrSpMeta(0, ((uint32_t)__popc(spRem) << 1) | ((spRem >> (tiles - 1)) & 1u));
        }
#endif
        const int qC0 = QPK ? 0 : h * D, qR0 = QPK ? (row0 + h * p.qHp) : row0;
        const uint32_t qOff = (FZO ? true : p.q8_16) ? (uint32_t)(Q_TILE / 2) : 0u;
        const uint32_t qB   = (FZO ? true : p.q8_16) ? (uint32_t)(Q_TILE / 2) : (uint32_t)Q_TILE;
        barExpect(qFull, isPair ? (2u * qB) : (3u * qB));
        tma3(qDst + qOff,          &p.mq8, qFull, qC0, q0,      qR0);
        tma3(qDst + Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + BQ, qR0);
        if (!isPair) tma3(qDst + 2 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + 2 * BQ, qR0);
        const uint32_t stgBytes = isPair ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG;
#pragma unroll 1
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
        for (int t = SPARSE ? spFfs(spRem) : kvPre; SPARSE ? (spRem != (SpMaskT)0) : (t < tiles);
             spRem &= (spRem - (SpMaskT)1), t = SPARSE ? spFfs(spRem) : (t + 1), ++u) {
#else
        for (int t = SPARSE ? (__ffs(spRem) - 1) : kvPre; SPARSE ? (spRem != 0u) : (t < tiles);
             spRem &= (spRem - 1u), t = SPARSE ? (__ffs(spRem) - 1) : (t + 1), ++u) {
#endif
          const int s = (int)(u % NST);
          if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          tma3B(st,          &p.mb, full + s, BT ? q0          : t * BK, BT ? t * BK : q0,          h);
          tma3B(st + BIAS_B, &p.mb, full + s, BT ? (q0 + BQ)   : t * BK, BT ? t * BK : (q0 + BQ),   h);
          if (!isPair) tma3B(st + 2 * BIAS_B, &p.mb, full + s, BT ? (q0 + 2 * BQ) : t * BK, BT ? t * BK : (q0 + 2 * BQ), h);
          loadKv4(st + 3 * BIAS_B, p, full + s, h, t, row0);
        }
        kvPre = 0;
        if constexpr (!SPARSE) {   // KV-first: the next item's first stages, into their ordinary slots, before the wait for the query slot
          int q0n = 0, row0n = 0, hn = 0; bool pairN = false;
          if (KVF > 0 && itemAt(k + 1, q0n, row0n, hn, pairN)) {
            const uint32_t stgBytesN = pairN ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG;
            const int lim = KVF < NST - 1 ? KVF : NST - 1;
#pragma unroll 1
            for (int pre = 0; pre < lim && pre < tiles; ++pre, ++u, ++kvPre) {
              const int s = (int)(u % NST);
              if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
              const uint32_t st = su(smem) + (uint32_t)s * STG;
              barExpect(full + s, stgBytesN);
              tma3B(st,          &p.mb, full + s, BT ? q0n          : pre * BK, BT ? pre * BK : q0n,          hn);
              tma3B(st + BIAS_B, &p.mb, full + s, BT ? (q0n + BQ)   : pre * BK, BT ? pre * BK : (q0n + BQ),   hn);
              if (!pairN) tma3B(st + 2 * BIAS_B, &p.mb, full + s, BT ? (q0n + 2 * BQ) : pre * BK, BT ? pre * BK : (q0n + 2 * BQ), hn);
              loadKv4(st + 3 * BIAS_B, p, full + s, hn, pre, row0n);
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
  const uint32_t smBase = su(smem);
  const uint32_t btRow = (uint32_t)(8 * (lane >> 4) + (lane & 7)), btCol = (uint32_t)(2 * warp + ((lane >> 3) & 1));
  const uint32_t bBase0 = BT ? smBase + btRow * 128u + ((btCol ^ (uint32_t)(lane & 7)) << 4)
                             : smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  constexpr bool USE_BS16_4X3 = (
#if !defined(AF3_BS16) || AF3_BS16
    true
#else
    false
#endif
    && EF == 24);
  static_assert(!BT || USE_BS16_4X3, "4x3 BT requires bias-stationary (AF3_BS16)");
  const uint32_t q0Off = USE_BS16_4X3 ? 0u : (O_Q + (uint32_t)wg * 4096u);
  const uint32_t q0Addr = USE_BS16_4X3 ? 0u : __shfl_sync(~0u, smBase + q0Off, 0);
  const uint32_t q1Addr = USE_BS16_4X3 ? 0u : (q0Addr + Q_TILE), q2Addr = USE_BS16_4X3 ? 0u : (q0Addr + 2u * Q_TILE);
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(3 * BIAS_B + (USE_BS16_4X3 ? 0 : wg * KV_ROW)), 0);
  const uint32_t v0Stage = k0Stage + 4096u;
  const uint32_t kd0Lo = (uint32_t)desc64(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  const uint64_t qd0_0 = USE_BS16_4X3 ? 0ull : desc64(q0Addr), qd0_1 = USE_BS16_4X3 ? 0ull : desc64(q0Addr + 32u);
  const uint64_t qd1_0 = USE_BS16_4X3 ? 0ull : desc64(q1Addr), qd1_1 = USE_BS16_4X3 ? 0ull : desc64(q1Addr + 32u);
  const uint64_t qd2_0 = USE_BS16_4X3 ? 0ull : desc64(q2Addr), qd2_1 = USE_BS16_4X3 ? 0ull : desc64(q2Addr + 32u);
  uint32_t u = 0;
  int q0, row0, h; bool isPair;
  for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
    barWait(qFull, (uint32_t)(k & 1));
    auto loadSpCnt = [&]() __attribute__((always_inline)) -> int {
      if constexpr (!SPARSE) return tiles;
      return (int)(__shfl_sync(~0u, rdSpMeta(0), 0) >> 1);
    };
    auto loadSpTail = [&]() __attribute__((always_inline)) -> bool {     // (#1270: is the narrow tail tile in this item's mask)
      if constexpr (!SPARSE || LAST == 64) return true;
      return (__shfl_sync(~0u, rdSpMeta(0), 0) & 1u) != 0u;
    };
    auto loadSpLastT = [&]() __attribute__((always_inline)) -> int {
      if constexpr (!SPARSE || LAST < 64) return tiles - 1;
      return (__shfl_sync(~0u, rdSpMeta(0), 0) & 1u) ? (tiles - 1) : 0;
    };
    auto scaleQTile = [&](uint32_t byteOff) __attribute__((always_inline)) {
      half* qp = reinterpret_cast<half*>(smem + byteOff);
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 16 + g + rr * 8;
        const int col = (tig ^ ((r >> 1) & 3)) * 8;
        uint4 v = *reinterpret_cast<const uint4*>(qp + r * D + tig * 8);
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(u4[j]));
          if ((SPARSE || FZO) ? false : p.qBias != nullptr) { f.x += p.qBias[h * D + col + 2 * j]; f.y += p.qBias[h * D + col + 2 * j + 1]; }
          u4[j] = asU32(__floats2half2_rn(f.x * qs, f.y * qs));
        }
        *reinterpret_cast<uint4*>(qp + r * D + tig * 8) = v;
      }
    };
    if ((FZO ? true : p.q8_16)) {
      auto loadQ8Row3 = [&](uint2 (&e)[2], uint32_t tileBase, int rowInTile) __attribute__((always_inline)) {
        const uint8_t* src = smem + tileBase + 8192u + (uint32_t)rowInTile * 2048u;
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const int r = warp * 16 + g + rr * 8;
          const int off = r * 32 + (((tig >> 1) ^ ((r >> 2) & 1)) << 4) + ((tig & 1) << 3);
          e[rr] = *reinterpret_cast<const uint2*>(src + off);
        }
      };
      auto storeQ8Row3 = [&](const uint2 (&e)[2], uint32_t tileBase, int rowInTile) __attribute__((always_inline)) {
        uint8_t* dst = smem + tileBase + (uint32_t)rowInTile * 4096u;
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const int r = warp * 16 + g + rr * 8;
          uint32_t h0, h1, h2, h3;
          asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h0), "=r"(h1) : "r"(e[rr].x));
          asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h2), "=r"(h3) : "r"(e[rr].y));
          const int off = r * 64 + ((tig ^ ((r >> 1) & 3)) << 4);
          *reinterpret_cast<uint4*>(dst + off) = make_uint4(h0, h1, h2, h3);
        }
      };
      uint2 e0[2], e1[2], e2[2];
      loadQ8Row3(e0, O_Q, wg);
      loadQ8Row3(e1, O_Q + Q_TILE, wg);
      if (!isPair) loadQ8Row3(e2, O_Q + 2u * Q_TILE, wg);
      asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
      storeQ8Row3(e0, O_Q, wg);
      storeQ8Row3(e1, O_Q + Q_TILE, wg);
      if (!isPair) storeQ8Row3(e2, O_Q + 2u * Q_TILE, wg);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
    } else if (!(FZ ? true : p.qPre)) {       // (QH)
      if constexpr (USE_BS16_4X3) {
        if (isPair) {
          const uint32_t bsTq = (uint32_t)(wg >> 1), rA = (uint32_t)((wg & 1) * 2);
          scaleQTile(O_Q + bsTq * Q_TILE + rA * 4096u);
          scaleQTile(O_Q + bsTq * Q_TILE + (rA + 1u) * 4096u);
        } else {
          const uint32_t tqA = (wg < 2) ? 0u : 2u, rA0 = (uint32_t)((wg & 1) * 2);
          scaleQTile(O_Q + tqA * Q_TILE + rA0 * 4096u);
          scaleQTile(O_Q + tqA * Q_TILE + (rA0 + 1u) * 4096u);
          scaleQTile(O_Q + Q_TILE + (uint32_t)wg * 4096u);
        }
      } else {
        scaleQTile(q0Off);
        scaleQTile(q0Off + Q_TILE);
        if (!isPair) scaleQTile(q0Off + 2u * Q_TILE);
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    }
    auto writeOutRow = [&](int rowIdx, int qOff, const PVAcc<true>& acc, uint32_t ovfBad = 0u) __attribute__((always_inline)) {
      const bool live = rowIdx < p.rows;
      const float inv0 = acc.inv(0, p.outSc), inv1 = acc.inv(1, p.outSc);
      uint32_t bad = 0u;     // (the written sides' expCarry2(sideSum): LF_FL_PVOVF)
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) r[et] = acc.packOut(et, side, inv, p.vsub);
        if (FZO ? true : p.out8) {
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
            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)rowIdx * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + off8) = out8;
            bad |= expCarry2(acc.sideSum(r, side)) | expCarry2(r[0]) | expCarry2(r[1]) | expCarry2(r[2]) | expCarry2(r[3]);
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
            *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)rowIdx * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
            bad |= expCarry2(acc.sideSum(r, side));
            if constexpr (EF == 24) if (ovfBad & (side ? 0x80000000u : 0x00008000u)) bad |= 0x80008000u;
          }
        }
      }
      if (bad & 0x80008000u) { atomicExch(p.pvOvf, 1u); }
    };
    auto writeOut = [&](int qOff, const PVAcc<true>& acc, uint32_t ovfBad = 0u) __attribute__((always_inline)) {
      writeOutRow(row0 + wg, qOff, acc, ovfBad);
    };
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    if constexpr (USE_BS16_4X3) {
      constexpr uint32_t startStepR = ((uint32_t)KV_ROW >> 4) - ((uint32_t)KV_ROW << 12);
      auto loadBiasT = [&](int tq, int t, int s, uint32_t (&S)[16], auto widthTag, auto lastTag) __attribute__((always_inline)) {
        constexpr int N = decltype(widthTag)::value;
        constexpr bool IS_LAST = decltype(lastTag)::value;
        const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
        auto loadB = [&](int off, uint32_t addr) __attribute__((always_inline)) {
          uint32_t r4[4]; if constexpr (BT) ldsm4xT(r4, addr); else ldsm4x(r4, addr);
          S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
        };
        const uint32_t b0Addr = bBase0 + bStg;
        loadB(0, b0Addr);
        if constexpr (N >= 32) { uint32_t a; if constexpr (BT) a = b0Addr + 2048u; else asm volatile("xor.b32 %0, %1, 32;" : "=r"(a) : "r"(b0Addr)); loadB(4, a); }
        if constexpr (N >= 48) { uint32_t a; if constexpr (BT) a = b0Addr + 4096u; else asm volatile("xor.b32 %0, %1, 64;" : "=r"(a) : "r"(b0Addr)); loadB(8, a); }
        if constexpr (N >= 64) { uint32_t a; if constexpr (BT) a = b0Addr + 6144u; else asm volatile("xor.b32 %0, %1, 96;" : "=r"(a) : "r"(b0Addr)); loadB(12, a); }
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
      };
      auto issueQKT = [&](uint32_t qaLo, int r, int s, uint32_t (&S)[16], auto widthTag) __attribute__((always_inline)) {
        constexpr int N = decltype(widthTag)::value;
        fenceR(S); wgFence();
        const uint32_t kdLo = kd0Lo + (uint32_t)s * (STG >> 4) + (uint32_t)r * (KV_ROW >> 4);
        const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
        const uint64_t qa0 = KD_HI | (uint64_t)qaLo, qa1 = KD_HI | (uint64_t)(qaLo + 2u);
        if constexpr (N == 16) { mmaSTail_SS(S, qa0, kd0); mmaSTail_SS(S, qa1, kd1); }
        else if constexpr (N == 32) { mmaSHalf_SS(S, qa0, kd0); mmaSHalf_SS(S, qa1, kd1); }
        else if constexpr (N == 48) { mmaS48_SS(S, qa0, kd0); mmaS48_SS(S, qa1, kd1); }
        else { mmaS_SS(S, qa0, kd0); mmaS_SS(S, qa1, kd1); }
        wgCommit();
      };
      auto softmaxPVT = [&](int cellIdx, int r, int s, uint32_t (&S)[16], PVAcc<true>& acc,
                            __half2& threshold, uint32_t& bFold, uint32_t& ovfPack,
                            auto firstTag, auto widthTag) __attribute__((always_inline)) {
        constexpr bool IS_FIRST = decltype(firstTag)::value;
        constexpr int N = decltype(widthTag)::value;
        const uint32_t sBaseR = startBaseS + (uint32_t)r * startStepR;
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
        if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
          __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
          const float thOff = (FZ ? U195 : p.use195) ? (P6 ? 14.5f : 8.5f) : 4.5f;
          const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
          __half2 cOld = kLow;
          if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
          const float2 nf = __half22float2(both);
          if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfPack |= (1u << (2 * cellIdx));
          if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfPack |= (2u << (2 * cellIdx));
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
          bFold = foldB192s<P6>(asU32(__hmax2(cNew, kLow)), P6 && (FZ ? U195 : p.use195));
        }
        const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
        const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
        // (fable: the step's PV descriptors as ONE 64-bit base plus positive constants. The low word of chunk kk is
        // start + kk x (64 - (64 << 16)): address field up, ones-plane LBO field down, both 14 bits, so every word is below 2^30.
        // The base is the last chunk's word, masked to those 30 bits (a no-op on the value); ptxas then sees that the high word
        // never changes and emits one UIADD3.64 a product in place of a 32-bit add and a re-materialised high word. Same values.)
        constexpr uint32_t VD_DN = (64u << 16) - 64u;
        const uint32_t vMin = (sBaseR + (uint32_t)s * startStepS - (uint32_t)(N / 16 - 1) * VD_DN) & 0x3fffffffu;
        const uint64_t vdMin = (2ull << 62) | (32ull << 32) | (uint64_t)vMin;
        acc.fence();
#pragma unroll
        for (int kk = 0; kk < N / 16; ++kk) {
          S[4 * kk + 0] = ex2h2Fold192s<P6>(S[4 * kk + 0], b0);
          S[4 * kk + 2] = ex2h2Fold192s<P6>(S[4 * kk + 2], b0);
          S[4 * kk + 1] = ex2h2Fold192s<P6>(S[4 * kk + 1], b1);
          S[4 * kk + 3] = ex2h2Fold192s<P6>(S[4 * kk + 3], b1);
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        }
        wgFence();
#pragma unroll
        for (int kk = 0; kk < N / 16; ++kk) {
          const uint64_t vd = vdMin + (uint64_t)((uint32_t)(N / 16 - 1 - kk) * VD_DN);
          acc.mma(S + 4 * kk, vd);
        }
        wgCommit();
      };
      // (#513, chatgpt's step / fable's build: a triple's second cell fused with the middle row's Q K^T, full steps only. Once
      // the second row's logits are usable, PV0 is the only group in flight; it is retired after the peak check (not after PV1's
      // commit), the middle row's bias is asked for (LDSM into C, the registers PV0 read) before the 16 exponential words, and
      // the four PV1 products go out with the two Q K^T products of the middle row in ONE commit. The same products on the same
      // operands, each accumulator's order unchanged: the same bytes. One fewer commit and fence a step; one wait 1 becomes a wait 0.)
      auto softmaxPVT1F = [&](int t, int r, int s, uint32_t (&S)[16], uint32_t (&C)[16], PVAcc<true>& accPrev, PVAcc<true>& acc,
                              __half2& threshold, uint32_t& bFold, uint32_t& ovfPack, uint32_t qbLo, int rB,
                              auto firstTag) __attribute__((always_inline)) {
        constexpr bool IS_FIRST = decltype(firstTag)::value;
        constexpr int N = 64, cellIdx = 1;
        const uint32_t sBaseR = startBaseS + (uint32_t)r * startStepR;
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
        if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
          __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
          const float thOff = (FZ ? U195 : p.use195) ? (P6 ? 14.5f : 8.5f) : 4.5f;
          const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
          __half2 cOld = kLow;
          if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
          const float2 nf = __half22float2(both);
          if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfPack |= (1u << (2 * cellIdx));
          if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfPack |= (2u << (2 * cellIdx));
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
          bFold = foldB192s<P6>(asU32(__hmax2(cNew, kLow)), P6 && (FZ ? U195 : p.use195));
        }
        wgWait0(); fenceR(C); accPrev.fence();                 // (PV0 retired: C and the first row's accumulator are free)
        loadBiasT(1, t, s, C, W64, std::false_type{});
        const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
        const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
        constexpr uint32_t VD_DN = (64u << 16) - 64u;
        const uint32_t vMin = (sBaseR + (uint32_t)s * startStepS - (uint32_t)(N / 16 - 1) * VD_DN) & 0x3fffffffu;
        const uint64_t vdMin = (2ull << 62) | (32ull << 32) | (uint64_t)vMin;
        acc.fence();
#pragma unroll
        for (int kk = 0; kk < N / 16; ++kk) {
          S[4 * kk + 0] = ex2h2Fold192s<P6>(S[4 * kk + 0], b0);
          S[4 * kk + 2] = ex2h2Fold192s<P6>(S[4 * kk + 2], b0);
          S[4 * kk + 1] = ex2h2Fold192s<P6>(S[4 * kk + 1], b1);
          S[4 * kk + 3] = ex2h2Fold192s<P6>(S[4 * kk + 3], b1);
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        }
        fenceR(C); wgFence();
#pragma unroll
        for (int kk = 0; kk < N / 16; ++kk) {
          const uint64_t vd = vdMin + (uint64_t)((uint32_t)(N / 16 - 1 - kk) * VD_DN);
          acc.mma(S + 4 * kk, vd);
        }
        const uint32_t kdLo = kd0Lo + (uint32_t)s * (STG >> 4) + (uint32_t)rB * (KV_ROW >> 4);
        const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
        const uint64_t qa0 = KD_HI | (uint64_t)qbLo, qa1 = KD_HI | (uint64_t)(qbLo + 2u);
        mmaS_SS(C, qa0, kd0); mmaS_SS(C, qa1, kd1);
        wgCommit();
      };
      auto unpackOvf = [&](uint32_t ovfPack, int c) __attribute__((always_inline)) -> uint32_t {
        uint32_t m = 0u;
        if (ovfPack & (1u << (2 * c))) m |= 0x00008000u;
        if (ovfPack & (2u << (2 * c))) m |= 0x80000000u;
        return m;
      };
      if (isPair) {
        // BS16-2: bias-stationary 4x2 pairs (each WG owns 2 rows of 1 Q-tile sharing biasA; 50% fewer bias LDSMs)
        const int wgU = __shfl_sync(~0u, wg, 0);
        const int bsTq = wgU >> 1, rA = (wgU & 1) * 2;
        const uint32_t qdA0Lo = __shfl_sync(~0u, (uint32_t)desc64(__shfl_sync(~0u, smBase + O_Q + (uint32_t)bsTq * Q_TILE + (uint32_t)rA * 4096u, 0)), 0);
        PVAcc<true> a0{}, a1{};
        __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
        uint32_t bFold0 = 0u, bFold1 = 0u, ovfPack = 0u;
        uint32_t biasA[16], carry[16];
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasT(bsTq, 0, curS, carry, W64, std::false_type{});
        auto runStep2BS = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) __attribute__((always_inline)) {
          constexpr int N = decltype(curW)::value;
#pragma unroll
          for (int i = 0; i < N / 4; ++i)
            asm volatile("mov.b32 %0, %1;" : "=r"(biasA[i]) : "r"(carry[i]));
          issueQKT(qdA0Lo, rA, curS, carry, curW);
          issueQKT(qdA0Lo + (4096u >> 4), rA + 1, curS, biasA, curW);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(carry);
          softmaxPVT(0, rA, curS, carry, a0, thresh0, bFold0, ovfPack, firstTag, curW);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(biasA);
          if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
          softmaxPVT(1, rA + 1, curS, biasA, a1, thresh1, bFold1, ovfPack, firstTag, curW);
          if constexpr (decltype(hasNext)::value) {
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            fenceR(carry); a0.fence();
            int nxtS = curS + 1; uint32_t nxtPh = curPh;
            if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
            barWait(full + nxtS, nxtPh);
            loadBiasT(bsTq, tNxtArg, nxtS, carry, nxtW, nxtLast);
            wgWait0(); fenceR(biasA); a1.fence();
            if (lane == 0) barArrive(empty + curS);
            curS = nxtS; curPh = nxtPh;
          } else {
            wgWait0(); fenceR(carry); fenceR(biasA); a0.fence(); a1.fence();
            if (lane == 0) barArrive(empty + curS);
          }
        };
        if constexpr (SPARSE) {
          runStep2BS(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          const bool spTail = loadSpTail();     // (#1270)
          int spRem = loadSpCnt() - (spTail ? 3 : 2);
#pragma unroll 1
          for (; spRem > 0; --spRem) {
            runStep2BS(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          }
          const int spLastT = loadSpLastT();
          u += (uint32_t)loadSpCnt();
          if (!spTail) {
            runStep2BS(0, tiles, std::false_type{}, W64, std::false_type{}, std::false_type{}, W64, std::false_type{});
          }
          if (spTail) {
            runStep2BS(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
            runStep2BS(spLastT, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
          }
        } else {
          runStep2BS(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
          for (int t = 1; t < tiles - 2; ++t, ++u)
            runStep2BS(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          runStep2BS(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
          runStep2BS(tiles - 1, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
        }
        writeOutRow(row0 + rA,     q0 + bsTq * BQ, a0, unpackOvf(ovfPack, 0));
        writeOutRow(row0 + rA + 1, q0 + bsTq * BQ, a1, unpackOvf(ovfPack, 1));
      } else {
        // BS16-3: bias-stationary 4x3 triples (each WG owns 2 rows of q0/q2 [shared biasA] + 1 row of q1; 33% fewer bias LDSMs)
        const int wgU = __shfl_sync(~0u, wg, 0);
        const int tqA = (wgU < 2) ? 0 : 2, rA0 = (wgU & 1) * 2;
        const uint32_t qdA0Lo = __shfl_sync(~0u, (uint32_t)desc64(__shfl_sync(~0u, smBase + O_Q + (uint32_t)tqA * Q_TILE + (uint32_t)rA0 * 4096u, 0)), 0);
        const uint32_t qdBLo  = __shfl_sync(~0u, (uint32_t)desc64(__shfl_sync(~0u, smBase + O_Q + Q_TILE + (uint32_t)wgU * 4096u, 0)), 0);
        PVAcc<true> a0{}, a1{}, a2{};
        __half2 thresh0 = __float2half2_rn(-65504.f);
        __half2 thresh1 = __float2half2_rn(-65504.f);
        __half2 thresh2 = __float2half2_rn(-65504.f);
        uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfPack = 0u;
        uint32_t biasA[16], carry[16];
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasT(tqA, 0, curS, biasA, W64, std::false_type{});
        auto runStep3BS = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) __attribute__((always_inline)) {
          constexpr int N = decltype(curW)::value;
#pragma unroll
          for (int i = 0; i < N / 4; ++i)
            asm volatile("mov.b32 %0, %1;" : "=r"(carry[i]) : "r"(biasA[i]));
          issueQKT(qdA0Lo, rA0, curS, carry, curW);
          issueQKT(qdA0Lo + (4096u >> 4), rA0 + 1, curS, biasA, curW);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(carry);
          softmaxPVT(0, rA0, curS, carry, a0, thresh0, bFold0, ovfPack, firstTag, curW);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(biasA);
          if constexpr (N == 64 && !decltype(curLast)::value) {
            softmaxPVT1F(t, rA0 + 1, curS, biasA, carry, a0, a1, thresh1, bFold1, ovfPack, qdBLo, wgU, firstTag);
          } else {
            softmaxPVT(1, rA0 + 1, curS, biasA, a1, thresh1, bFold1, ovfPack, firstTag, curW);
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            fenceR(carry); a0.fence();
            loadBiasT(1, t, curS, carry, curW, curLast);
            issueQKT(qdBLo, wgU, curS, carry, curW);
          }
          wgWait0(); fenceR(biasA); a1.fence(); fenceR(carry);
          if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
          softmaxPVT(2, wgU, curS, carry, a2, thresh2, bFold2, ovfPack, firstTag, curW);
          if constexpr (decltype(hasNext)::value) {
            int nxtS = curS + 1; uint32_t nxtPh = curPh;
            if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
            barWait(full + nxtS, nxtPh);
            loadBiasT(tqA, tNxtArg, nxtS, biasA, nxtW, nxtLast);
            wgWait0(); fenceR(carry); a2.fence();
            if (lane == 0) barArrive(empty + curS);
            curS = nxtS; curPh = nxtPh;
          } else {
            wgWait0(); fenceR(carry); a2.fence();
            if (lane == 0) barArrive(empty + curS);
          }
        };
        if constexpr (SPARSE) {
          runStep3BS(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          const bool spTail = loadSpTail();     // (#1270)
          int spRem = loadSpCnt() - (spTail ? 3 : 2);
#pragma unroll 1
          for (; spRem > 0; --spRem) {
            runStep3BS(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          }
          const int spLastT = loadSpLastT();
          u += (uint32_t)loadSpCnt();
          if (!spTail) {
            runStep3BS(0, tiles, std::false_type{}, W64, std::false_type{}, std::false_type{}, W64, std::false_type{});
          }
          if (spTail) {
            runStep3BS(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
            runStep3BS(spLastT, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
          }
        } else {
          runStep3BS(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
          for (int t = 1; t < tiles - 2; ++t, ++u)
            runStep3BS(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          runStep3BS(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
          runStep3BS(tiles - 1, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
        }
        writeOutRow(row0 + rA0,     q0 + tqA * BQ, a0, unpackOvf(ovfPack, 0));
        writeOutRow(row0 + rA0 + 1, q0 + tqA * BQ, a1, unpackOvf(ovfPack, 1));
        writeOutRow(row0 + wg,      q0 + BQ,       a2, unpackOvf(ovfPack, 2));
      }
    } else {
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) {
        uint32_t r4[4]; ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      const uint32_t b0Addr = bBase0 + bStg;
      loadB(0, b0Addr);
      if constexpr (N >= 32) { uint32_t a; asm volatile("xor.b32 %0, %1, 32;" : "=r"(a) : "r"(b0Addr)); loadB(4, a); }
      if constexpr (N >= 48) { uint32_t a; asm volatile("xor.b32 %0, %1, 64;" : "=r"(a) : "r"(b0Addr)); loadB(8, a); }
      if constexpr (N >= 64) { uint32_t a; asm volatile("xor.b32 %0, %1, 96;" : "=r"(a) : "r"(b0Addr)); loadB(12, a); }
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
      const uint32_t kdLo = kd0Lo + (uint32_t)s * (STG >> 4);
      const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
      const uint64_t qa0 = (tq == 0) ? qd0_0 : ((tq == 1) ? qd1_0 : qd2_0);
      const uint64_t qa1 = (tq == 0) ? qd0_1 : ((tq == 1) ? qd1_1 : qd2_1);
      if constexpr (N == 16) { mmaSTail_SS(S, qa0, kd0); mmaSTail_SS(S, qa1, kd1); }
      else if constexpr (N == 32) { mmaSHalf_SS(S, qa0, kd0); mmaSHalf_SS(S, qa1, kd1); }
      else if constexpr (N == 48) { mmaS48_SS(S, qa0, kd0); mmaS48_SS(S, qa1, kd1); }
      else { mmaS_SS(S, qa0, kd0); mmaS_SS(S, qa1, kd1); }
      wgCommit();
    };
    auto softmaxPV = [&](int s, uint32_t (&S)[16], PVAcc<true>& acc,
                         __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad, auto firstTag, auto widthTag) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      if constexpr (EF == 24) {
        softmaxPV192s<IS_FIRST, N, true, P6>(s, S, acc, peaks, threshold, bFold, ovfBad, startBaseS, startStepS, (FZ ? U195 : p.use195) ? (P6 ? 14.5f : 8.5f) : 4.5f, P6 && (FZ ? U195 : p.use195));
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
        const float th246 = (EXP_FMA == 0 && (FZ ? false : p.use246)) ? 8.5f : 4.5f;   // (#246)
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
    if (isPair) {
      PVAcc<true> a0{}, a1{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, ovfBad0 = 0u, ovfBad1 = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      auto runStep2 = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
        softmaxPV(curS, carry, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
        loadQK_Q(1, t, curS, curPh, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next); a0.fence();
        if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
        softmaxPV(curS, next, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          int nxtS = curS + 1; uint32_t nxtPh = curPh;
          if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          loadQK_Q(0, tNxtArg, nxtS, nxtPh, carry, nxtW, nxtLast);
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
      if constexpr (SPARSE) {
        runStep2(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        const bool spTail = loadSpTail();     // (#1270)
        int spRem = loadSpCnt() - (spTail ? 3 : 2);
#pragma unroll 1
        for (; spRem > 0; --spRem) {
          runStep2(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        }
        const int spLastT = loadSpLastT();
        u += (uint32_t)loadSpCnt();
        if (!spTail) {
          runStep2(0, tiles, std::false_type{}, W64, std::false_type{}, std::false_type{}, W64, std::false_type{});
        }
        if (spTail) {
          runStep2(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
          runStep2(spLastT, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
        }
      } else {
        runStep2(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u)
          runStep2(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        runStep2(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
        runStep2(tiles - 1, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      }
      writeOut(q0, a0, ovfBad0); writeOut(q0 + BQ, a1, ovfBad1);
    } else {
      PVAcc<true> a0{}, a1{}, a2{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfBad0 = 0u, ovfBad1 = 0u, ovfBad2 = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      auto runStep3 = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
        softmaxPV(curS, carry, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
        loadQK_Q(1, t, curS, curPh, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next); a0.fence();
        softmaxPV(curS, next, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
        loadQK_Q(2, t, curS, curPh, carry, curW, curLast);
        wgWait0(); fenceR(next); fenceR(carry); a1.fence();
        if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
        softmaxPV(curS, carry, a2, peaks2, thresh2, bFold2, ovfBad2, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          int nxtS = curS + 1; uint32_t nxtPh = curPh;
          if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          loadQK_Q(0, tNxtArg, nxtS, nxtPh, next, nxtW, nxtLast);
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
      if constexpr (SPARSE) {
        runStep3(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        const bool spTail = loadSpTail();     // (#1270)
        int spRem = loadSpCnt() - (spTail ? 3 : 2);
#pragma unroll 1
        for (; spRem > 0; --spRem) {
          runStep3(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        }
        const int spLastT = loadSpLastT();
        u += (uint32_t)loadSpCnt();
        if (!spTail) {
          runStep3(0, tiles, std::false_type{}, W64, std::false_type{}, std::false_type{}, W64, std::false_type{});
        }
        if (spTail) {
          runStep3(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
          runStep3(spLastT, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
        }
      } else {
        runStep3(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u)
          runStep3(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        runStep3(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
        runStep3(tiles - 1, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      }
      writeOut(q0, a0, ovfBad0); writeOut(q0 + BQ, a1, ovfBad1); writeOut(q0 + 2 * BQ, a2, ovfBad2);
    }
    }
  }
#endif
}
// (claude, ChatGPT #154) 4 rows x 4 query tiles: streamRows16_4x3K with a fourth tile, NST=2 (64 KiB stages)
// (fable, #333 for 16-bit: BT = the column producer's bias is stored [h][key][query] - tiles fetched with the two coordinates
// exchanged and read by ldmatrix.trans, as streamRows8_4x4K's BT form does)
// (fable, ChatGPT #676: HPAIR = the row-major items with heads 0 + 1 in one sweep over the row groups and 2 + 3 in the next - same
// (row group, head, query tile) items, other order; a wave then holds two heads' bias and K / V instead of four. Host: headPairOn)
template <int LAST, bool ROW_HEADS, int EXPF, bool SPLIT, bool BT, bool HPAIR, bool QPK>
__global__ void __launch_bounds__(640, 1) streamRows16_4x4K(const __grid_constant__ Params p) {
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
  constexpr bool SPARSE64 = (EXPF >= 6000 && EXPF < 7000) || (EXPF >= 8000 && EXPF < 9000);
  constexpr bool FZ_NO195 = (EXPF >= 4000 && EXPF < 5000) || (EXPF >= 8000 && EXPF < 9000);
  constexpr bool SPARSE = (EXPF >= 2000 && EXPF < 3000) || FZ_NO195 || SPARSE64;
#else
  constexpr bool FZ_NO195 = (EXPF >= 4000 && EXPF < 5000);
  constexpr bool SPARSE = (EXPF >= 2000 && EXPF < 3000) || FZ_NO195;
#endif
  constexpr int EXPF_B = EXPF % 2000;
  constexpr bool Q6_OPT = (EXPF_B >= 200);
  constexpr int EF_RAW = EXPF_B % 200;
  constexpr int EXP_FMA = EF_RAW % 100; constexpr bool FZ = EF_RAW >= 100;   // (#756: see flFrozen16 / flFrozen8)
  constexpr bool U195 = !FZ_NO195;
  // (#1230) q8_16, out8 and no qBias are literals too in a frozen instance (flFrozen16 tests them);
  // not in <48, no ROW_HEADS>: there ptxas would serialise the products (C7512, 52 waits -> 161)
  constexpr bool FZO = FZ && !(LAST == 48 && !ROW_HEADS);
#if LF_FL90
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
  using SpMaskT = std::conditional_t<SPARSE64, uint64_t, uint32_t>;
#endif
  static_assert(!HPAIR || (ROW_HEADS && !SPLIT && (EXP_FMA == 24 || EXP_FMA == 28)), "HPAIR: the plain row-major EF24 body only");
  constexpr bool P6 = (EXP_FMA == 28 || EXP_FMA == 30);
  constexpr bool P8 = (EXP_FMA == 26 || EXP_FMA == 30);
  static_assert(!Q6_OPT || (ROW_HEADS && !SPLIT && LAST == 48 && P6), "Q6_OPT: ROW_HEADS LAST48 P6 only");
  constexpr int EF = (P8 || P6) ? 24 : EXP_FMA;
  constexpr int D = 32, NST = 2, QSLOTS = 1;
  constexpr int KV_ROW = BK * D * 4;               // 8192 B (4096 K + 4096 V)
  constexpr int STG = (P8 ? 6 : 4) * BIAS_B + 4 * KV_ROW; // 81920 B (P8: 2B+KVB/2B+KVA) or 65536 B
  constexpr int Q_TILE = 4 * BQ * D * 2;           // 16384 B (4 rows x 64x32 half)
  constexpr int Q_TRIPLE = 4 * Q_TILE;             // 65536 B (4 query tiles x 4 rows; name kept)
  constexpr int O_ONES = NST * STG;                // 163840 (P8) or 131072
  constexpr int O_Q = O_ONES + 2048;               // 165888 (P8) or 133120
  // (claude #788: the bias-stationary SPLIT body, 16 query tiles = quads only, warpgroup wg of a quad reads query tile wg alone. Tiles 0 / 1 have
  //  two banks, tiles 2 / 3 one, each half with its own barriers: the next item's tiles 0 / 1 land while this item runs.
  //  The tail's triples (split16Item) read across the halves: all four warpgroups wait for both and release both, 16 arrivals a half
  //  either way - a quad's eight warps arrive with 2)
  constexpr bool Q6 = (SPLIT || Q6_OPT) && EF == 24 && LAST == 48 && AF3_BS16;
  constexpr bool QUAD_Q6 = SPLIT && Q6 && ROW_HEADS && P6;   // (#957g: pure-quad Q6 + runStep4P at qt1=16, 0 dummy tiles, REG 96, STACK 0)   // (Zhen Cao: only the bias-stationary body releases the three banks)
  // (#786: the next step's bias before a step's last softmax, as in the 8-bit kernel. ptxas serialises the LAST 64 and the query-major bodies
  //  with it, C7512; with Q6 the two spill 24 B and lose)
  constexpr bool EARLY_B = ROW_HEADS && LAST == 48 && !SPLIT;
  constexpr int O_BARS = O_Q + (Q6 ? 6 * Q_TILE : QSLOTS * Q_TRIPLE);  // 231424 (P8, Q6) or 198656
  constexpr int NQB = Q6 ? 3 : QSLOTS;                                 // (Q6: lo bank 0, lo bank 1, hi)
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * NQB) * 8; // 231472 (P8), 231504 (Q6) or 198704 <= 232448
  static_assert(TOTAL_B + (SPARSE ? 64 : 0) <= 232448, "streamRows16_4x4K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + NQB;
  uint32_t* spMeta = reinterpret_cast<uint32_t*>(smem + ((TOTAL_B + 15) & ~15));
  auto rdSpMeta = [&](int slot) __attribute__((always_inline)) -> uint32_t {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(su(spMeta + slot)));
    return v;
  };
  auto wrSpMeta = [&](int slot, uint32_t v) __attribute__((always_inline)) {
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(su(spMeta + slot)), "r"(v) : "memory");
  };
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, tiles = p.nk ? p.nk : ((n + BK - 1) / BK);
  const int qt1 = (n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  // (claude, #154) quads, then triples: qt1 = 4 nQuad + 3 nTrip (below: nTrip = the QUAD count, nPair = the TRIPLE
  // count, isPair = a triple item - the 4x3 names kept so the diff stays small)
  const int nPair = (4 - (qt1 % 4)) % 4;
  const int nTrip = (qt1 - 3 * nPair) / 4;
  const int qtp = nTrip + nPair;
  // (Fable dual-warp TMA law + ChatGPT single-mbarrier count=2): separate cold bias / hot KV / Q onto 3 producer warps
  // for EXP_FMA==24 at n>=1152 (16a 1200/1400); EXP_FMA!=24 (plain 16b) stays single-warp byte-identical.
  constexpr bool MULTI_PROD = (EF == 24 && (LAST == 16 || LAST == 48 || LAST == 64 || ((ROW_HEADS || P8) && LAST == 32)));
  const bool multiProd = MULTI_PROD && (LAST == 64 || Q6_OPT || p.mProd);
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, multiProd ? 2 : 1); barInit(empty + s, 16); }
    if constexpr (Q6) { for (int b = 0; b < 3; ++b) { barInit(qFull + b, 1); barInit(qEmpty + b, 16); } }
    else { barInit(qFull, 1); barInit(qEmpty, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = (EF == 24) ? ((FZ ? U195 : p.use195) ? 0x1c001c00u : 0x2c002c00u) : ((EF == 0 && (FZ ? false : p.use246)) ? 0x2c002c00u : 0x3c003c00u);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int G = (int)gridDim.x;
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isPair) -> bool {
    const int c = (int)blockIdx.x;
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
        if (heads == 4) { g8 = (int)(grp >> 2); h = (int)(grp & 3u); }
        else { g8 = (int)__umulhi(grp + 1u, p.invH); h = (int)grp - g8 * heads; }
      } else {
        h = (int)__umulhi(grp + 1u, p.invRg); g8 = (int)grp - h * p8Rg8;
      }
      if (qi < p8FullQ) { isPair = false; row0 = g8 * 8; q0 = qi * 4 * BQ; }
      else if (qi < 2 * p8FullQ) { isPair = false; row0 = g8 * 8 + 4; q0 = (qi - p8FullQ) * 4 * BQ; }
      else { isPair = true; row0 = g8 * 8; q0 = p8FullQ * 4 * BQ; }
      return true;
    }
    if constexpr (SPLIT) {
      if constexpr (QUAD_Q6) {
        const int item = c + k * G;
        if (item >= p.items) return false;
        const uint32_t grp = (uint32_t)(item >> 2);
        const int rg = (heads == 4) ? (int)(grp >> 2) : (int)__umulhi(grp + 1u, p.invH);
        // (#1256, ChatGPT's deal + fable's test: G is a multiple of 4 here, so item & 3 gave every CTA ONE query quarter for the whole
        //  launch; with sparse masks the quarters cost unequal work. Rotate the quartet by its row group: same items, same bytes,
        //  other owners. Sparse forms only)
        h = (int)grp - rg * heads; row0 = rg * 4; q0 = ((SPARSE ? (item - rg) : item) & 3) * (4 * BQ); isPair = false;
        return true;
      }
      return split16Item(p, k, c, G, heads, q0, row0, h, isPair);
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
      int rg;
      if (heads == 4) { rg = (int)(grp >> 2); h = (int)(grp & 3u); }
      else { rg = (int)__umulhi(grp + 1u, p.invH); h = (int)grp - rg * heads; }
      row0 = rg * 4;
      if constexpr (HPAIR) {
        if (heads == 4) {
          const int x = 2 * rg + (h >> 1), u = (x >= rg4) ? 1 : 0;
          row0 = 4 * (x - u * rg4); h = 2 * u + (h & 1);
        }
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
      const int nq = (P8 && isPair) ? 2 : ((!P8 && isPair) ? 3 : 4);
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
        if constexpr (P8) {
          if (isPair && row0 + 4 < p.rows) {
            const int rt2 = (row0 + 4) >> 6;
            if (rt2 < tiles) m |= (1ull << rt2);
            if (spDiag & 8u) { if (rt2 > 0) m |= (1ull << (rt2 - 1)); if (rt2 + 1 < tiles) m |= (1ull << (rt2 + 1)); }
          }
        }
      }
      if constexpr (LAST < 64) { if (!(buf[1] & 32u)) m |= (1ull << (tiles - 1)); }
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
      const int nq = (P8 && isPair) ? 2 : ((!P8 && isPair) ? 3 : 4);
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
        if constexpr (P8) {
          if (isPair && row0 + 4 < p.rows) {
            const int rt2 = (row0 + 4) >> 6;
            if (rt2 < tiles) m |= (1u << rt2);
            if (spDiag & 8u) { if (rt2 > 0) m |= (1u << (rt2 - 1)); if (rt2 + 1 < tiles) m |= (1u << (rt2 + 1)); }
          }
        }
      }
      if constexpr (LAST < 64) { if (!(buf[1] & 32u) || buf[6] != 0u) m |= (1u << (tiles - 1)); }
      const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
      m &= fullM;
      const int minPop = (buf[6] != 0u && m != fullM) ? 2 : 3;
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
    const int nq = (P8 && isPair) ? 2 : ((!P8 && isPair) ? 3 : 4);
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
      if constexpr (P8) {
        if (isPair && row0 + 4 < p.rows) {
          const int rt2 = (row0 + 4) >> 6;
          if (rt2 < tiles) m |= (1u << rt2);
          if (spDiag & 8u) { if (rt2 > 0) m |= (1u << (rt2 - 1)); if (rt2 + 1 < tiles) m |= (1u << (rt2 + 1)); }
        }
      }
    }
    if constexpr (LAST < 64) { if (!(buf[1] & 32u) || buf[6] != 0u) m |= (1u << (tiles - 1)); }     // (#1270: tail optional)
    const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
    m &= fullM;
    const int minPop = (buf[6] != 0u && m != fullM) ? 2 : 3;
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
    // (fable #673 + tlpinney PR #97: hoist bHint out of the bias TMA loop while preserving AF3_B_HINT=0)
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
      if (multiProd) {
        const int pt = tid & 127;
        if (pt == 0) {
          auto feedB = [&](auto HT) {
          uint32_t u = 0; int kvPre = 0;
          int q0, row0, h; bool isPair;
          for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
            const uint32_t bBytes = isPair ? (uint32_t)((P8 ? 2 : 3) * BIAS_B) : (uint32_t)(4 * BIAS_B);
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
                tma3B(st, &p.mv8t, full + s, BT ? (q0) : 0, BT ? 0 : (q0), h, HT);
                tma3B(st + BIAS_B, &p.mv8t, full + s, BT ? (q0 + BQ) : 0, BT ? 0 : (q0 + BQ), h, HT);
                if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mv8t, full + s, BT ? (q0 + 2 * BQ) : 0, BT ? 0 : (q0 + 2 * BQ), h, HT);
                if (!isPair) tma3B(st + 3 * BIAS_B, &p.mv8t, full + s, BT ? (q0 + 3 * BQ) : 0, BT ? 0 : (q0 + 3 * BQ), h, HT);
                ++u;
              }
            }
#pragma unroll 1
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
            for (int t = SPARSE ? spFfs(spRem0) : (LAST != 64 ? kvPre : 0); SPARSE ? (spRem0 != (SpMaskT)0) : (t < tiles);
                 spRem0 &= (spRem0 - (SpMaskT)1), t = SPARSE ? spFfs(spRem0) : (t + 1), ++u) {
#else
            for (int t = SPARSE ? (__ffs(spRem0) - 1) : (LAST != 64 ? kvPre : 0); SPARSE ? (spRem0 != 0u) : (t < tiles);
                 spRem0 &= (spRem0 - 1u), t = SPARSE ? (__ffs(spRem0) - 1) : (t + 1), ++u) {
#endif
              const int s = (int)(u % NST);
              if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
              const uint32_t st = su(smem) + (uint32_t)s * STG;
              barExpect(full + s, bBytes);
              tma3B(st, &p.mb, full + s, BT ? (q0) : (t * BK), BT ? (t * BK) : (q0), h, HT);
              tma3B(st + BIAS_B, &p.mb, full + s, BT ? (q0 + BQ) : (t * BK), BT ? (t * BK) : (q0 + BQ), h, HT);
              if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mb, full + s, BT ? (q0 + 2 * BQ) : (t * BK), BT ? (t * BK) : (q0 + 2 * BQ), h, HT);
              if (!isPair) tma3B(st + 3 * BIAS_B, &p.mb, full + s, BT ? (q0 + 3 * BQ) : (t * BK), BT ? (t * BK) : (q0 + 3 * BQ), h, HT);
            }
            if constexpr (!SPARSE && LAST != 64) {
              kvPre = 0;
              int q0n = 0, row0n = 0, hn = 0; bool pairN = false;
              if ((FZ ? 0 : p.kvf) > 0 && itemAt(k + 1, q0n, row0n, hn, pairN)) {
                const uint32_t bBytesN = pairN ? (uint32_t)((P8 ? 2 : 3) * BIAS_B) : (uint32_t)(4 * BIAS_B);
                const int lim = (FZ ? 0 : p.kvf) < NST - 1 ? (FZ ? 0 : p.kvf) : NST - 1;
#pragma unroll 1
                for (int pre = 0; pre < lim && pre < tiles; ++pre, ++u, ++kvPre) {
                  const int s = (int)(u % NST);
                  if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
                  const uint32_t st = su(smem) + (uint32_t)s * STG;
                  barExpect(full + s, bBytesN);
                  tma3B(st, &p.mb, full + s, BT ? (q0n) : (pre * BK), BT ? (pre * BK) : (q0n), hn, HT);
                  tma3B(st + BIAS_B, &p.mb, full + s, BT ? (q0n + BQ) : (pre * BK), BT ? (pre * BK) : (q0n + BQ), hn, HT);
                  if (!P8 || !pairN) tma3B(st + 2 * BIAS_B, &p.mb, full + s, BT ? (q0n + 2 * BQ) : (pre * BK), BT ? (pre * BK) : (q0n + 2 * BQ), hn, HT);
                  if (!pairN) tma3B(st + 3 * BIAS_B, &p.mb, full + s, BT ? (q0n + 3 * BQ) : (pre * BK), BT ? (pre * BK) : (q0n + 3 * BQ), hn, HT);
                }
              }
            }
          }
          };
          if constexpr (HPAIR) feedB(std::true_type{});
          else if ((FZ ? 1 : p.bHint)) feedB(std::true_type{});
          else feedB(std::false_type{});
        } else if (pt == 32) {   // (#771: K / V are read only through wgmma, the same proxy as the TMA write: no fence -
          // but a P8 pair item's second K / V box lies where the quad before it held bias tiles 2 and 3, read with ordinary loads. #771d, Zhen Cao)
          uint32_t u = 0; int kvPre = 0;
          int q0, row0, h; bool isPair;
          constexpr uint32_t kvBytes4 = (uint32_t)(4 * KV_ROW);
          for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
            const uint32_t kvBytes = (P8 && isPair) ? (uint32_t)(8 * KV_ROW) : kvBytes4;
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
            SpMaskT spRem32 = SPARSE ? getItemMask(q0, row0, h, isPair) : (SpMaskT)0;
            int spIt = 0;
            if constexpr (SPARSE && !SPARSE64) {
#else
            uint32_t spRem32 = SPARSE ? getItemMask(q0, row0, h, isPair) : 0u;
            int spIt = 0;
            if constexpr (SPARSE) {
#endif
              if (spLmCfg && spRem32 != spFullM) {
                const int s = (int)(u % NST);
                if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (P8) { if (isPair) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); } }
                const uint32_t st = su(smem) + (uint32_t)s * STG;
                barExpect(full + s, kvBytes);
                tma4(st + (P8 ? 6 : 4) * BIAS_B, &p.mk8t, full + s, 0, 0, 0, row0 + h);
                if constexpr (P8) if (isPair) tma4(st + 2 * BIAS_B, &p.mk8t, full + s, 0, 0, 0, row0 + 4 + h);
                ++u; ++spIt;
              }
            }
#pragma unroll 1
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
            for (int t = SPARSE ? spFfs(spRem32) : (LAST != 64 ? kvPre : 0); SPARSE ? (spRem32 != (SpMaskT)0) : (t < tiles);
                 spRem32 &= (spRem32 - (SpMaskT)1), t = SPARSE ? spFfs(spRem32) : (t + 1), ++u, ++spIt) {
#else
            for (int t = SPARSE ? (__ffs(spRem32) - 1) : (LAST != 64 ? kvPre : 0); SPARSE ? (spRem32 != 0u) : (t < tiles);
                 spRem32 &= (spRem32 - 1u), t = SPARSE ? (__ffs(spRem32) - 1) : (t + 1), ++u, ++spIt) {
#endif
              const int s = (int)(u % NST);
              if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (P8) { if (isPair && (SPARSE ? (spIt < NST) : (t < NST))) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); } }
              const uint32_t st = su(smem) + (uint32_t)s * STG;
              barExpect(full + s, kvBytes);
              loadKv4(st + (P8 ? 6 : 4) * BIAS_B, p, full + s, h, t, row0);
              if constexpr (P8) if (isPair) loadKv4(st + 2 * BIAS_B, p, full + s, h, t, row0 + 4);
            }
            if constexpr (!SPARSE && LAST != 64) {
              kvPre = 0;
              int q0n = 0, row0n = 0, hn = 0; bool pairN = false;
              if ((FZ ? 0 : p.kvf) > 0 && itemAt(k + 1, q0n, row0n, hn, pairN)) {
                const uint32_t kvBytesN = (P8 && pairN) ? (uint32_t)(8 * KV_ROW) : kvBytes4;
                const int lim = (FZ ? 0 : p.kvf) < NST - 1 ? (FZ ? 0 : p.kvf) : NST - 1;
#pragma unroll 1
                for (int pre = 0; pre < lim && pre < tiles; ++pre, ++u, ++kvPre) {
                  const int s = (int)(u % NST);
                  if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (P8) if (pairN) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
                  const uint32_t st = su(smem) + (uint32_t)s * STG;
                  barExpect(full + s, kvBytesN);
                  loadKv4(st + (P8 ? 6 : 4) * BIAS_B, p, full + s, hn, pre, row0n);
                  if constexpr (P8) if (pairN) loadKv4(st + 2 * BIAS_B, p, full + s, hn, pre, row0n + 4);
                }
              }
            }
          }
        } else if (pt == 64) {
          int q0, row0, h; bool isPair;
          const uint32_t qDst = su(smem) + O_Q;
          const uint32_t qOff = (FZO ? true : p.q8_16) ? (uint32_t)(Q_TILE / 2) : 0u;
          const uint32_t qB   = (FZO ? true : p.q8_16) ? (uint32_t)(Q_TILE / 2) : (uint32_t)Q_TILE;
          if constexpr (Q6) {
            auto loLoad = [&](int k, int q0, int row0, int h, bool isPair) {   // (tiles 0 / 1 of item k into bank k & 1)
              const int b = k & 1;
              // (fable #1255: the mask comes from global memory, by now usually out of L2. Ask for it BEFORE the wait for the query slot: the
              //  read then runs under the wait in place of ~1 us at every item start. Same values, same order of everything else)
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
              const SpMaskT mTmp = SPARSE ? getItemMask(q0, row0, h, isPair) : (SpMaskT)0;
              if (k > 1) barWait(qEmpty + b, (uint32_t)(((k >> 1) - 1) & 1));
              if constexpr (SPARSE) {
                const bool useLm = spLmCfg && (mTmp != spFullM);
                wrSpMeta(b, ((spPop(mTmp) + (useLm ? 1u : 0u)) << 1) | (uint32_t)((mTmp >> (tiles - 1)) & (SpMaskT)1));
                if constexpr (!SPARSE64) { wrSpMeta(4 + b, useLm ? (uint32_t)mTmp : 0u); }
              }
#else
              const uint32_t mTmp = SPARSE ? getItemMask(q0, row0, h, isPair) : 0u;
              if (k > 1) barWait(qEmpty + b, (uint32_t)(((k >> 1) - 1) & 1));
              if constexpr (SPARSE) {
                const bool useLm = spLmCfg && (mTmp != spFullM);
                wrSpMeta(b, (((uint32_t)__popc(mTmp) + (useLm ? 1u : 0u)) << 1) | ((mTmp >> (tiles - 1)) & 1u));
                wrSpMeta(4 + b, useLm ? mTmp : 0u);
              }
#endif
              const uint32_t d = qDst + (uint32_t)(b * 4 * Q_TILE);
              barExpect(qFull + b, 2u * qB);
              const int qC0 = QPK ? 0 : h * D, qR0 = QPK ? (row0 + h * p.qHp) : row0;
              tma3(d + qOff,          &p.mq8, qFull + b, qC0, q0,      qR0);
              tma3(d + Q_TILE + qOff, &p.mq8, qFull + b, qC0, q0 + BQ, qR0);
            };
            if (!itemAt(0, q0, row0, h, isPair)) return;
            loLoad(0, q0, row0, h, isPair);
            for (int k = 0;; ++k) {
              if (k > 0) barWait(qEmpty + 2, (uint32_t)((k - 1) & 1));
              if constexpr (SPARSE) { wrSpMeta(2, rdSpMeta(k & 1)); wrSpMeta(6, rdSpMeta(4 + (k & 1))); }
              const int qC0 = QPK ? 0 : h * D, qR0 = QPK ? (row0 + h * p.qHp) : row0;
              barExpect(qFull + 2, isPair ? qB : (2u * qB));
              tma3(qDst + 2 * Q_TILE + qOff, &p.mq8, qFull + 2, qC0, q0 + 2 * BQ, qR0);
              if (!isPair) tma3(qDst + 3 * Q_TILE + qOff, &p.mq8, qFull + 2, qC0, q0 + 3 * BQ, qR0);
              if (!itemAt(k + 1, q0, row0, h, isPair)) return;
              loLoad(k + 1, q0, row0, h, isPair);
            }
          } else {
          for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
            const SpMaskT mTmp = SPARSE ? getItemMask(q0, row0, h, isPair) : (SpMaskT)0;
            if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
            if constexpr (SPARSE) {
              const bool useLm = spLmCfg && (mTmp != spFullM);
              wrSpMeta(0, ((spPop(mTmp) + (useLm ? 1u : 0u)) << 1) | (uint32_t)((mTmp >> (tiles - 1)) & (SpMaskT)1));
              if constexpr (!SPARSE64) { wrSpMeta(4, useLm ? (uint32_t)mTmp : 0u); }
            }
#else
            const uint32_t mTmp = SPARSE ? getItemMask(q0, row0, h, isPair) : 0u;     // (fable #1255: before the wait, see loLoad)
            if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
            if constexpr (SPARSE) {
              const bool useLm = spLmCfg && (mTmp != spFullM);
              wrSpMeta(0, (((uint32_t)__popc(mTmp) + (useLm ? 1u : 0u)) << 1) | ((mTmp >> (tiles - 1)) & 1u));
              wrSpMeta(4, useLm ? mTmp : 0u);
            }
#endif
            const int qC0 = QPK ? 0 : h * D, qR0 = QPK ? (row0 + h * p.qHp) : row0;
            barExpect(qFull, (!P8 && isPair) ? (3u * qB) : (4u * qB));
            tma3(qDst + qOff,          &p.mq8, qFull, qC0, q0,          qR0);
            tma3(qDst + Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + BQ,     qR0);
            if constexpr (P8) {
              if (isPair) {
                tma3(qDst + 2 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0,      qR0 + 4);
                tma3(qDst + 3 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + BQ, qR0 + 4);
              } else {
                tma3(qDst + 2 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + 2 * BQ, qR0);
                tma3(qDst + 3 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + 3 * BQ, qR0);
              }
            } else {
              tma3(qDst + 2 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + 2 * BQ, qR0);
              if (!isPair) tma3(qDst + 3 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + 3 * BQ, qR0);
            }
          }
          }
        }
        return;
      }
    }
    if ((tid & 127) == 0) {
      auto feedS = [&](auto HT) {
      uint32_t u = 0; int kvPre = 0;
      int q0, row0, h; bool isPair;
      const uint32_t qDst = su(smem) + O_Q;
      const uint32_t qOff = (FZO ? true : p.q8_16) ? (uint32_t)(Q_TILE / 2) : 0u;
      const uint32_t qB   = (FZO ? true : p.q8_16) ? (uint32_t)(Q_TILE / 2) : (uint32_t)Q_TILE;
      for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
        SpMaskT spRemS = (SpMaskT)0;
        if constexpr (SPARSE) { spRemS = getItemMask(q0, row0, h, isPair); }
        if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
        if constexpr (SPARSE) {
          const bool useLm = spLmCfg && (spRemS != spFullM);
          wrSpMeta(0, ((spPop(spRemS) + (useLm ? 1u : 0u)) << 1) | (uint32_t)((spRemS >> (tiles - 1)) & (SpMaskT)1));
          if constexpr (!SPARSE64) { wrSpMeta(4, useLm ? (uint32_t)spRemS : 0u); }
        }
#else
        uint32_t spRemS = 0u;
        if constexpr (SPARSE) { spRemS = getItemMask(q0, row0, h, isPair); }     // (fable #1255: before the wait, see loLoad)
        if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
        if constexpr (SPARSE) {
          const bool useLm = spLmCfg && (spRemS != spFullM);
          wrSpMeta(0, (((uint32_t)__popc(spRemS) + (useLm ? 1u : 0u)) << 1) | ((spRemS >> (tiles - 1)) & 1u));
          wrSpMeta(4, useLm ? spRemS : 0u);
        }
#endif
        const int qC0 = QPK ? 0 : h * D, qR0 = QPK ? (row0 + h * p.qHp) : row0;
        barExpect(qFull, (!P8 && isPair) ? (3u * qB) : (4u * qB));
        tma3(qDst + qOff,          &p.mq8, qFull, qC0, q0,      qR0);
        tma3(qDst + Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + BQ, qR0);
        if constexpr (P8) {
          if (isPair) {
            tma3(qDst + 2 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0,      qR0 + 4);
            tma3(qDst + 3 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + BQ, qR0 + 4);
          } else {
            tma3(qDst + 2 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + 2 * BQ, qR0);
            tma3(qDst + 3 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + 3 * BQ, qR0);
          }
        } else {
          tma3(qDst + 2 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + 2 * BQ, qR0);
          if (!isPair) tma3(qDst + 3 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + 3 * BQ, qR0);
        }
        const uint32_t stgBytes = P8 ? (isPair ? (uint32_t)(2 * BIAS_B + 8 * KV_ROW) : (uint32_t)(4 * BIAS_B + 4 * KV_ROW))
                                     : (isPair ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG);
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
        if constexpr (SPARSE && !SPARSE64) {
#else
        if constexpr (SPARSE) {
#endif
          if (spLmCfg && spRemS != spFullM) {
            const int s = (int)(u % NST);
            if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
            const uint32_t st = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, stgBytes);
            tma3B(st, &p.mv8t, full + s, BT ? (q0) : 0, BT ? 0 : (q0), h, HT);
            tma3B(st + BIAS_B, &p.mv8t, full + s, BT ? (q0 + BQ) : 0, BT ? 0 : (q0 + BQ), h, HT);
            if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mv8t, full + s, BT ? (q0 + 2 * BQ) : 0, BT ? 0 : (q0 + 2 * BQ), h, HT);
            if (!isPair) tma3B(st + 3 * BIAS_B, &p.mv8t, full + s, BT ? (q0 + 3 * BQ) : 0, BT ? 0 : (q0 + 3 * BQ), h, HT);
            tma4(st + (P8 ? 6 : 4) * BIAS_B, &p.mk8t, full + s, 0, 0, 0, row0 + h);
            if constexpr (P8) if (isPair) tma4(st + 2 * BIAS_B, &p.mk8t, full + s, 0, 0, 0, row0 + 4 + h);
            ++u;
          }
        }
#pragma unroll 1
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
        for (int t = SPARSE ? spFfs(spRemS) : (LAST != 64 ? kvPre : 0); SPARSE ? (spRemS != (SpMaskT)0) : (t < tiles);
             spRemS &= (spRemS - (SpMaskT)1), t = SPARSE ? spFfs(spRemS) : (t + 1), ++u) {
#else
        for (int t = SPARSE ? (__ffs(spRemS) - 1) : (LAST != 64 ? kvPre : 0); SPARSE ? (spRemS != 0u) : (t < tiles);
             spRemS &= (spRemS - 1u), t = SPARSE ? (__ffs(spRemS) - 1) : (t + 1), ++u) {
#endif
          const int s = (int)(u % NST);
          if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          tma3B(st, &p.mb, full + s, BT ? (q0) : (t * BK), BT ? (t * BK) : (q0), h, HT);
          tma3B(st + BIAS_B, &p.mb, full + s, BT ? (q0 + BQ) : (t * BK), BT ? (t * BK) : (q0 + BQ), h, HT);
          if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mb, full + s, BT ? (q0 + 2 * BQ) : (t * BK), BT ? (t * BK) : (q0 + 2 * BQ), h, HT);
          if (!isPair) tma3B(st + 3 * BIAS_B, &p.mb, full + s, BT ? (q0 + 3 * BQ) : (t * BK), BT ? (t * BK) : (q0 + 3 * BQ), h, HT);
          loadKv4(st + (P8 ? 6 : 4) * BIAS_B, p, full + s, h, t, row0);
          if constexpr (P8) if (isPair) loadKv4(st + 2 * BIAS_B, p, full + s, h, t, row0 + 4);
        }
        if constexpr (!SPARSE && LAST != 64) {
          // (ChatGPT/Gemini C118 audit: LAST==64 in 16b 4x4 spills 8/16B stack in prologue/producer, costing +7 ms plain / +29 ms --approx at 1400;
          //  excluding LAST==64 restores STACK:0 byte-identical SASS to C117 while keeping -14.1 ms at 1000 16p LAST==48.)
          kvPre = 0;
          int q0n = 0, row0n = 0, hn = 0; bool pairN = false;
          if ((FZ ? 0 : p.kvf) > 0 && itemAt(k + 1, q0n, row0n, hn, pairN)) {
            const uint32_t stgBytesN = P8 ? (pairN ? (uint32_t)(2 * BIAS_B + 8 * KV_ROW) : (uint32_t)(4 * BIAS_B + 4 * KV_ROW))
                                          : (pairN ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG);
            const int lim = (FZ ? 0 : p.kvf) < NST - 1 ? (FZ ? 0 : p.kvf) : NST - 1;
#pragma unroll 1
            for (int pre = 0; pre < lim && pre < tiles; ++pre, ++u, ++kvPre) {
              const int s = (int)(u % NST);
              if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
              const uint32_t st = su(smem) + (uint32_t)s * STG;
              barExpect(full + s, stgBytesN);
              tma3B(st, &p.mb, full + s, BT ? (q0n) : (pre * BK), BT ? (pre * BK) : (q0n), hn, HT);
              tma3B(st + BIAS_B, &p.mb, full + s, BT ? (q0n + BQ) : (pre * BK), BT ? (pre * BK) : (q0n + BQ), hn, HT);
              if (!P8 || !pairN) tma3B(st + 2 * BIAS_B, &p.mb, full + s, BT ? (q0n + 2 * BQ) : (pre * BK), BT ? (pre * BK) : (q0n + 2 * BQ), hn, HT);
              if (!pairN) tma3B(st + 3 * BIAS_B, &p.mb, full + s, BT ? (q0n + 3 * BQ) : (pre * BK), BT ? (pre * BK) : (q0n + 3 * BQ), hn, HT);
              loadKv4(st + (P8 ? 6 : 4) * BIAS_B, p, full + s, hn, pre, row0n);
              if constexpr (P8) if (pairN) loadKv4(st + 2 * BIAS_B, p, full + s, hn, pre, row0n + 4);
            }
          }
        }
      }
      };
      if constexpr (HPAIR) feedS(std::true_type{});
      else if ((FZ ? 1 : p.bHint)) feedS(std::true_type{});
      else feedS(std::false_type{});
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  // (BT: [key][query] tiles - ldmatrix.trans from key rows 16j + 8 (lane >> 4) + (lane & 7), query chunk 2 warp + ((lane >> 3) & 1);
  // the four key blocks of a tile are 2,048 B apart where the stock layout's are the 32 B chunk pairs of a row)
  const uint32_t btRow = (uint32_t)(8 * (lane >> 4) + (lane & 7)), btCol = (uint32_t)(2 * warp + ((lane >> 3) & 1));
  const uint32_t bBase0 = BT ? smBase + btRow * 128u + ((btCol ^ (uint32_t)(lane & 7)) << 4)
                             : smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  constexpr bool USE_BS16 = (
#if !defined(AF3_BS16) || AF3_BS16
    true
#else
    false
#endif
    && EF == 24 && (LAST == 16 || LAST == 48 || LAST == 64 || ((ROW_HEADS || P8) && LAST == 32)));
  static_assert(!Q6 || USE_BS16, "Q6 requires bias-stationary (AF3_BS16)");
  constexpr bool USE_BS16_3 = USE_BS16;
  const uint32_t q0Off = USE_BS16_3 ? 0u : (O_Q + (uint32_t)wg * 4096u);
  const uint32_t q0Addr = USE_BS16_3 ? 0u : __shfl_sync(~0u, smBase + q0Off, 0);
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(4 * BIAS_B + (USE_BS16_3 ? 0 : wg * KV_ROW)), 0);
  const uint32_t v0Stage = k0Stage + 4096u;
  const uint32_t kd0Lo = (uint32_t)desc64(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  const uint64_t qd0_0 = USE_BS16_3 ? 0ull : desc64(q0Addr), qd0_1 = USE_BS16_3 ? 0ull : desc64(q0Addr + 32u);
  uint32_t u = 0;
  int q0, row0, h; bool isPair;
  constexpr bool USE_4P = USE_BS16 && ((P8 && LAST == 64) || QUAD_Q6 || (!P8 && !SPLIT && ROW_HEADS && LAST == 48 && P6));
  for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
    if constexpr (Q6) {
      if constexpr (QUAD_Q6 || USE_4P) {
        const int wgU0 = __shfl_sync(~0u, wg, 0);
        barWait(qFull + (wgU0 < 2 ? (k & 1) : 2), wgU0 < 2 ? (uint32_t)((k >> 1) & 1) : (uint32_t)(k & 1));
      } else {
        if (isPair || wg < 2)  barWait(qFull + (k & 1), (uint32_t)((k >> 1) & 1));
        if (isPair || wg >= 2) barWait(qFull + 2, (uint32_t)(k & 1));
      }
    }
    else barWait(qFull, (uint32_t)(k & 1));
    auto loadSpCnt = [&]() __attribute__((always_inline)) -> int {
      if constexpr (!SPARSE) return tiles;
      const int spSlot = Q6 ? (__shfl_sync(~0u, wg, 0) < 2 ? (k & 1) : 2) : 0;
      return (int)(__shfl_sync(~0u, rdSpMeta(spSlot), 0) >> 1);
    };
    auto loadSpTail = [&]() __attribute__((always_inline)) -> bool {     // (#1270: is the narrow tail tile in this item's mask)
      if constexpr (!SPARSE || LAST == 64) return true;
      const int spSlot = Q6 ? (__shfl_sync(~0u, wg, 0) < 2 ? (k & 1) : 2) : 0;
      return (__shfl_sync(~0u, rdSpMeta(spSlot), 0) & 1u) != 0u;
    };
    auto loadSpLastT = [&]() __attribute__((always_inline)) -> int {
      if constexpr (!SPARSE || LAST < 64) return tiles - 1;
      const int spSlot = Q6 ? (__shfl_sync(~0u, wg, 0) < 2 ? (k & 1) : 2) : 0;
      return (__shfl_sync(~0u, rdSpMeta(spSlot), 0) & 1u) ? (tiles - 1) : 0;
    };
    auto applyLmMask = [&](uint32_t (&S)[16]) __attribute__((always_inline)) {
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
      if constexpr (SPARSE && !SPARSE64) {
#else
      if constexpr (SPARSE) {
#endif
        const int spSlot = Q6 ? (__shfl_sync(~0u, wg, 0) < 2 ? (k & 1) : 2) : 0;
        const uint32_t lmMask = __shfl_sync(~0u, rdSpMeta(4 + spSlot), 0);
        if (lmMask != 0u) {
#pragma unroll
          for (int nb = 0; nb < 8; ++nb) {
            if ((lmMask >> (4 * nb + tig)) & 1u) {
              S[2 * nb] = 0xfc00fc00u;
              S[2 * nb + 1] = 0xfc00fc00u;
            }
          }
        }
      }
    };
    if constexpr (!P8 && !QUAD_Q6 && USE_4P) {
      if (__shfl_sync(~0u, isPair && wg == 3, 0)) {
        const int spCntIdle = loadSpCnt();
        if (lane == 0) {
          if constexpr (Q6) asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0], 2;\n}\n" :: "r"(su(qEmpty + 2)) : "memory");
          else barArrive(qEmpty);
        }
#pragma unroll 1
        for (int t = 0; t < spCntIdle; ++t, ++u) {
          const int s = (int)(u % NST); const uint32_t ph = (u / NST) & 1u;
          barWait(full + s, ph);
          if (lane == 0) barArrive(empty + s);
        }
        continue;
      }
    }
    auto scaleQTile = [&](uint32_t byteOff) __attribute__((always_inline)) {
      half* qp = reinterpret_cast<half*>(smem + byteOff);
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 16 + g + rr * 8;
        const int col = (tig ^ ((r >> 1) & 3)) * 8;
        uint4 v = *reinterpret_cast<const uint4*>(qp + r * D + tig * 8);
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(u4[j]));
          if ((SPARSE || FZO) ? false : p.qBias != nullptr) { f.x += p.qBias[h * D + col + 2 * j]; f.y += p.qBias[h * D + col + 2 * j + 1]; }
          u4[j] = asU32(__floats2half2_rn(f.x * qs, f.y * qs));
        }
        *reinterpret_cast<uint4*>(qp + r * D + tig * 8) = v;
      }
    };
    if ((FZO ? true : p.q8_16)) {
      auto loadQ8Row4 = [&](uint2 (&e)[2], uint32_t tileBase, int rowInTile) __attribute__((always_inline)) {
        const uint8_t* src = smem + tileBase + 8192u + (uint32_t)rowInTile * 2048u;
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const int r = warp * 16 + g + rr * 8;
          const int off = r * 32 + (((tig >> 1) ^ ((r >> 2) & 1)) << 4) + ((tig & 1) << 3);
          e[rr] = *reinterpret_cast<const uint2*>(src + off);
        }
      };
      auto storeQ8Row4 = [&](const uint2 (&e)[2], uint32_t tileBase, int rowInTile) __attribute__((always_inline)) {
        uint8_t* dst = smem + tileBase + (uint32_t)rowInTile * 4096u;
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const int r = warp * 16 + g + rr * 8;
          uint32_t h0, h1, h2, h3;
          asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h0), "=r"(h1) : "r"(e[rr].x));
          asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h2), "=r"(h3) : "r"(e[rr].y));
          const int off = r * 64 + ((tig ^ ((r >> 1) & 3)) << 4);
          *reinterpret_cast<uint4*>(dst + off) = make_uint4(h0, h1, h2, h3);
        }
      };
      if ((P8 || USE_4P || !isPair) && USE_BS16) {
        const uint32_t qBsOff = O_Q + (uint32_t)(wg + ((Q6 && wg < 2) ? 4 * (k & 1) : 0)) * Q_TILE;
        uint2 e[4][2];
#pragma unroll
        for (int rIdx = 0; rIdx < 4; ++rIdx) loadQ8Row4(e[rIdx], qBsOff, rIdx);
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
#pragma unroll
        for (int rIdx = 0; rIdx < 4; ++rIdx) storeQ8Row4(e[rIdx], qBsOff, rIdx);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
      } else if (isPair && USE_BS16_3) {
        const uint32_t loB = Q6 ? (uint32_t)((k & 1) * 4 * Q_TILE) : 0u;
        uint2 e0[2], e1[2], e2[2];
        loadQ8Row4(e0, O_Q + loB, wg);
        loadQ8Row4(e1, O_Q + loB + Q_TILE, wg);
        loadQ8Row4(e2, O_Q + 2u * Q_TILE, wg);
        asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
        storeQ8Row4(e0, O_Q + loB, wg);
        storeQ8Row4(e1, O_Q + loB + Q_TILE, wg);
        storeQ8Row4(e2, O_Q + 2u * Q_TILE, wg);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
      } else {
        uint2 e0[2], e1[2], e2[2], e3[2];
        loadQ8Row4(e0, O_Q, wg);
        loadQ8Row4(e1, O_Q + Q_TILE, wg);
        loadQ8Row4(e2, O_Q + 2u * Q_TILE, wg);
        if (!isPair) loadQ8Row4(e3, O_Q + 3u * Q_TILE, wg);
        asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
        storeQ8Row4(e0, O_Q, wg);
        storeQ8Row4(e1, O_Q + Q_TILE, wg);
        storeQ8Row4(e2, O_Q + 2u * Q_TILE, wg);
        if (!isPair) storeQ8Row4(e3, O_Q + 3u * Q_TILE, wg);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
      }
    } else if (!(FZ ? true : p.qPre)) {       // (QH)
      if ((P8 || USE_4P || !isPair) && USE_BS16) {
        const uint32_t qBsOff = O_Q + (uint32_t)(wg + ((Q6 && wg < 2) ? 4 * (k & 1) : 0)) * Q_TILE;
        scaleQTile(qBsOff);
        scaleQTile(qBsOff + 4096u);
        scaleQTile(qBsOff + 8192u);
        scaleQTile(qBsOff + 12288u);
      } else if (isPair && USE_BS16_3) {
        const uint32_t tqA = (wg < 2) ? 0u : 2u, rA0 = (uint32_t)((wg & 1) * 2);
        const uint32_t loB = Q6 ? (uint32_t)((k & 1) * 4 * Q_TILE) : 0u, aB = (wg < 2) ? loB : 0u;
        scaleQTile(O_Q + aB + tqA * Q_TILE + rA0 * 4096u);
        scaleQTile(O_Q + aB + tqA * Q_TILE + (rA0 + 1u) * 4096u);
        scaleQTile(O_Q + loB + Q_TILE + (uint32_t)wg * 4096u);
      } else {
        scaleQTile(q0Off);
        scaleQTile(q0Off + Q_TILE);
        scaleQTile(q0Off + 2u * Q_TILE);
        if (!isPair) scaleQTile(q0Off + 3u * Q_TILE);
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    }
    auto writeOutRow = [&](int rowIdx, int qOff, const PVAcc<true>& acc, uint32_t ovfBad = 0u) __attribute__((always_inline)) {
      const bool live = rowIdx < p.rows;
      const float inv0 = acc.inv(0, p.outSc), inv1 = acc.inv(1, p.outSc);
      uint32_t bad = 0u;     // (the written sides' expCarry2(sideSum): LF_FL_PVOVF)
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) r[et] = acc.packOut(et, side, inv, p.vsub);
        if (FZO ? true : p.out8) {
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
            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)rowIdx * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + off8) = out8;
            bad |= expCarry2(acc.sideSum(r, side)) | expCarry2(r[0]) | expCarry2(r[1]) | expCarry2(r[2]) | expCarry2(r[3]);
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
            *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)rowIdx * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
            bad |= expCarry2(acc.sideSum(r, side));
            if constexpr (EF == 24) if (ovfBad & (side ? 0x80000000u : 0x00008000u)) bad |= 0x80008000u;
          }
        }
      }
      if (bad & 0x80008000u) { atomicExch(p.pvOvf, 1u); }
    };
    auto writeOut = [&](int qOff, const PVAcc<true>& acc, uint32_t ovfBad = 0u) __attribute__((always_inline)) {
      writeOutRow(row0 + wg, qOff, acc, ovfBad);
    };
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) __attribute__((always_inline)) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) __attribute__((always_inline)) {
        uint32_t r4[4]; if constexpr (BT) ldsm4xT(r4, addr); else ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      const uint32_t b0Addr = bBase0 + bStg;
      loadB(0, b0Addr);
      if constexpr (N >= 32) { uint32_t a; if constexpr (BT) a = b0Addr + 2048u; else asm volatile("xor.b32 %0, %1, 32;" : "=r"(a) : "r"(b0Addr)); loadB(4, a); }
      if constexpr (N >= 48) { uint32_t a; if constexpr (BT) a = b0Addr + 4096u; else asm volatile("xor.b32 %0, %1, 64;" : "=r"(a) : "r"(b0Addr)); loadB(8, a); }
      if constexpr (N >= 64) { uint32_t a; if constexpr (BT) a = b0Addr + 6144u; else asm volatile("xor.b32 %0, %1, 96;" : "=r"(a) : "r"(b0Addr)); loadB(12, a); }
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
      const uint32_t kdLo = kd0Lo + (uint32_t)s * (STG >> 4);
      const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
      const uint64_t qa0 = qd0_0 + (uint64_t)(tq * (Q_TILE >> 4)), qa1 = qd0_1 + (uint64_t)(tq * (Q_TILE >> 4));
      if constexpr (N == 16) { mmaSTail_SS(S, qa0, kd0); mmaSTail_SS(S, qa1, kd1); }
      else if constexpr (N == 32) { mmaSHalf_SS(S, qa0, kd0); mmaSHalf_SS(S, qa1, kd1); }
      else if constexpr (N == 48) { mmaS48_SS(S, qa0, kd0); mmaS48_SS(S, qa1, kd1); }
      else { mmaS_SS(S, qa0, kd0); mmaS_SS(S, qa1, kd1); }
      wgCommit();
    };
    auto loadBiasOnly = [&](int tq, int t, int s, uint32_t (&S)[16], auto widthTag, auto lastTag) __attribute__((always_inline)) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) __attribute__((always_inline)) {
        uint32_t r4[4]; if constexpr (BT) ldsm4xT(r4, addr); else ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      const uint32_t b0Addr = bBase0 + bStg;
      loadB(0, b0Addr);
      if constexpr (N >= 32) { uint32_t a; if constexpr (BT) a = b0Addr + 2048u; else asm volatile("xor.b32 %0, %1, 32;" : "=r"(a) : "r"(b0Addr)); loadB(4, a); }
      if constexpr (N >= 48) { uint32_t a; if constexpr (BT) a = b0Addr + 4096u; else asm volatile("xor.b32 %0, %1, 64;" : "=r"(a) : "r"(b0Addr)); loadB(8, a); }
      if constexpr (N >= 64) { uint32_t a; if constexpr (BT) a = b0Addr + 6144u; else asm volatile("xor.b32 %0, %1, 96;" : "=r"(a) : "r"(b0Addr)); loadB(12, a); }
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
    };
    auto issueQKOnly = [&](int tq, int s, uint32_t (&S)[16], auto widthTag) __attribute__((always_inline)) {
      constexpr int N = decltype(widthTag)::value;
      fenceR(S); wgFence();
      const uint32_t kdLo = kd0Lo + (uint32_t)s * (STG >> 4);
      const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
      const uint64_t qa0 = qd0_0 + (uint64_t)(tq * (Q_TILE >> 4)), qa1 = qd0_1 + (uint64_t)(tq * (Q_TILE >> 4));
      if constexpr (N == 16) { mmaSTail_SS(S, qa0, kd0); mmaSTail_SS(S, qa1, kd1); }
      else if constexpr (N == 32) { mmaSHalf_SS(S, qa0, kd0); mmaSHalf_SS(S, qa1, kd1); }
      else if constexpr (N == 48) { mmaS48_SS(S, qa0, kd0); mmaS48_SS(S, qa1, kd1); }
      else { mmaS_SS(S, qa0, kd0); mmaS_SS(S, qa1, kd1); }
      wgCommit();
    };
    auto softmaxPVPreB = [&](int tqNext, int t, int s, uint32_t (&S)[16], uint32_t (&Snext)[16], PVAcc<true>& acc,
                             __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad,
                             auto firstTag, auto widthTag, auto lastTag) __attribute__((always_inline)) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      if constexpr (SPARSE && IS_FIRST) { applyLmMask(S); }
      // 1. max + conditional rescale (Snext DEAD here!)
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
      if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
        const float thOff = (FZ ? U195 : p.use195) ? (P6 ? 14.5f : 8.5f) : 4.5f;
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
        bFold = foldB192s<P6>(asU32(__hmax2(cNew, kLow)), P6 && (FZ ? U195 : p.use195));
        peaks = cNew;
      }
      // 2. Issue 4x LDSM for next Q-tile RIGHT BEFORE 16x ex2h2Fold192s + 4x PV!
      loadBiasOnly(tqNext, t, s, Snext, widthTag, lastTag);
      __syncwarp();
      fenceR(Snext); fenceR(S);
      // 3. 16x ex2 + 4x PV
      const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
      const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      acc.fence();
#pragma unroll
      for (int kk = 0; kk < N / 16; ++kk) {
        S[4 * kk + 0] = ex2h2Fold192s<P6>(S[4 * kk + 0], b0);
        S[4 * kk + 2] = ex2h2Fold192s<P6>(S[4 * kk + 2], b0);
        S[4 * kk + 1] = ex2h2Fold192s<P6>(S[4 * kk + 1], b1);
        S[4 * kk + 3] = ex2h2Fold192s<P6>(S[4 * kk + 3], b1);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
      }
      wgFence();
#pragma unroll
      for (int kk = 0; kk < N / 16; ++kk) {
        const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
        acc.mma(S + 4 * kk, vd);
      }
      wgCommit();
      // 4. Issue QK for next Q-tile (4x LDSM already hid under 16x ex2 + 4x PV!)
      issueQKOnly(tqNext, s, Snext, widthTag);
    };
    auto softmaxPV = [&](int s, uint32_t (&S)[16], PVAcc<true>& acc,
                         __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad, auto firstTag, auto widthTag) __attribute__((always_inline)) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      if constexpr (SPARSE && IS_FIRST) { applyLmMask(S); }
      if constexpr (EXP_FMA == 24 || EXP_FMA == 28) {
        softmaxPV192s<IS_FIRST, N, true, P6>(s, S, acc, peaks, threshold, bFold, ovfBad, startBaseS, startStepS, (FZ ? U195 : p.use195) ? (P6 ? 14.5f : 8.5f) : 4.5f, P6 && (FZ ? U195 : p.use195));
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
        const float th246 = (EXP_FMA == 0 && (FZ ? false : p.use246)) ? 8.5f : 4.5f;   // (#246)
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
    if (!P8 && !USE_4P && isPair) {
      if constexpr (USE_BS16_3 && !USE_4P) {
        // BS16-3: bias-stationary 4x3 triples (4 WGs x 3 cells = all 12 cells: WG owns 2 rows of q0/q2 [shared biasA] + 1 row of q1)
        const int wgU = __shfl_sync(~0u, wg, 0);
        const int tqA = (wgU < 2) ? 0 : 2, rA0 = (wgU & 1) * 2;
        const uint32_t qdA0Lo = __shfl_sync(~0u, (uint32_t)desc64(__shfl_sync(~0u, smBase + O_Q + (uint32_t)(tqA + ((Q6 && tqA == 0) ? 4 * (k & 1) : 0)) * Q_TILE + (uint32_t)rA0 * 4096u, 0)), 0);
        const uint32_t qdBLo  = __shfl_sync(~0u, (uint32_t)desc64(__shfl_sync(~0u, smBase + O_Q + (uint32_t)(1 + (Q6 ? 4 * (k & 1) : 0)) * Q_TILE + (uint32_t)wgU * 4096u, 0)), 0);
        constexpr uint32_t startStepR = ((uint32_t)KV_ROW >> 4) - ((uint32_t)KV_ROW << 12);
        auto loadBiasT = [&](int tq, int t, int s, uint32_t (&S)[16], auto widthTag, auto lastTag) __attribute__((always_inline)) {
          constexpr int N = decltype(widthTag)::value;
          constexpr bool IS_LAST = decltype(lastTag)::value;
          const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
          auto loadB = [&](int off, uint32_t addr) __attribute__((always_inline)) {
            uint32_t r4[4]; if constexpr (BT) ldsm4xT(r4, addr); else ldsm4x(r4, addr);
            S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
          };
          const uint32_t b0Addr = bBase0 + bStg;
          loadB(0, b0Addr);
          if constexpr (N >= 32) { uint32_t a; if constexpr (BT) a = b0Addr + 2048u; else asm volatile("xor.b32 %0, %1, 32;" : "=r"(a) : "r"(b0Addr)); loadB(4, a); }
          if constexpr (N >= 48) { uint32_t a; if constexpr (BT) a = b0Addr + 4096u; else asm volatile("xor.b32 %0, %1, 64;" : "=r"(a) : "r"(b0Addr)); loadB(8, a); }
          if constexpr (N >= 64) { uint32_t a; if constexpr (BT) a = b0Addr + 6144u; else asm volatile("xor.b32 %0, %1, 96;" : "=r"(a) : "r"(b0Addr)); loadB(12, a); }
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
#pragma unroll
            for (int ix = N / 4; ix < 16; ++ix) S[ix] = 0xfc00fc00u;
          }
        };
        auto issueQKT = [&](uint32_t qaLo, int r, int s, uint32_t (&S)[16]) __attribute__((always_inline)) {
          fenceR(S); wgFence();
          const uint32_t kdLo = kd0Lo + (uint32_t)s * (STG >> 4) + (uint32_t)r * (KV_ROW >> 4);
          const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
          const uint64_t qa0 = KD_HI | (uint64_t)qaLo, qa1 = KD_HI | (uint64_t)(qaLo + 2u);
          mmaS_SS(S, qa0, kd0); mmaS_SS(S, qa1, kd1);
          wgCommit();
        };
        auto softmaxPVT = [&](int cellIdx, int r, int s, uint32_t (&S)[16], PVAcc<true>& acc,
                              __half2& threshold, uint32_t& bFold, uint32_t& ovfPack,
                              auto firstTag, auto widthTag) __attribute__((always_inline)) {
          constexpr bool IS_FIRST = decltype(firstTag)::value;
          constexpr int N = decltype(widthTag)::value;
          if constexpr (SPARSE && IS_FIRST) { applyLmMask(S); }
          const uint32_t sBaseR = startBaseS + (uint32_t)r * startStepR;
          __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
          for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
          if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
            __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
            const float thOff = (FZ ? U195 : p.use195) ? (P6 ? 14.5f : 8.5f) : 4.5f;
            const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
            __half2 cOld = kLow;
            if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
            const float2 nf = __half22float2(both);
            if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfPack |= (1u << (2 * cellIdx));
            if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfPack |= (2u << (2 * cellIdx));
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
            bFold = foldB192s<P6>(asU32(__hmax2(cNew, kLow)), P6 && (FZ ? U195 : p.use195));
          }
          const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
          const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
          const uint32_t start = sBaseR + (uint32_t)s * startStepS;
          acc.fence();
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            S[4 * kk + 0] = ex2h2Fold192s<P6>(S[4 * kk + 0], b0);
            S[4 * kk + 2] = ex2h2Fold192s<P6>(S[4 * kk + 2], b0);
            S[4 * kk + 1] = ex2h2Fold192s<P6>(S[4 * kk + 1], b1);
            S[4 * kk + 3] = ex2h2Fold192s<P6>(S[4 * kk + 3], b1);
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          }
          wgFence();
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            acc.mma(S + 4 * kk, vd);
          }
          wgCommit();
        };
        PVAcc<true> a0{}, a1{}, a2{};
        __half2 thresh0 = __float2half2_rn(-65504.f);
        __half2 thresh1 = __float2half2_rn(-65504.f);
        __half2 thresh2 = __float2half2_rn(-65504.f);
        uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfPack = 0u;
        uint32_t biasA[16], carry[16];
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasT(tqA, 0, curS, biasA, W64, std::false_type{});
        auto runStep3BS = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) __attribute__((always_inline)) {
#pragma unroll
          for (int i = 0; i < 16; ++i)
            asm volatile("mov.b32 %0, %1;" : "=r"(carry[i]) : "r"(biasA[i]));
          issueQKT(qdA0Lo, rA0, curS, carry);
          issueQKT(qdA0Lo + (4096u >> 4), rA0 + 1, curS, biasA);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(carry);
          softmaxPVT(0, rA0, curS, carry, a0, thresh0, bFold0, ovfPack, firstTag, curW);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(biasA);
          softmaxPVT(1, rA0 + 1, curS, biasA, a1, thresh1, bFold1, ovfPack, firstTag, curW);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(carry); a0.fence();
          loadBiasT(1, t, curS, carry, curW, curLast);
          issueQKT(qdBLo, wgU, curS, carry);
          wgWait0(); fenceR(biasA); a1.fence(); fenceR(carry);
          if constexpr (!decltype(hasNext)::value) { if (lane == 0) { if constexpr (Q6) { barArrive(qEmpty + (k & 1)); barArrive(qEmpty + 2); } else barArrive(qEmpty); } }
          softmaxPVT(2, wgU, curS, carry, a2, thresh2, bFold2, ovfPack, firstTag, curW);
          if constexpr (decltype(hasNext)::value) {
            int nxtS = curS + 1; uint32_t nxtPh = curPh;
            if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
            barWait(full + nxtS, nxtPh);
            loadBiasT(tqA, tNxtArg, nxtS, biasA, nxtW, nxtLast);
            wgWait0(); fenceR(carry); a2.fence();
            if (lane == 0) barArrive(empty + curS);
            curS = nxtS; curPh = nxtPh;
          } else {
            wgWait0(); fenceR(carry); a2.fence();
            if (lane == 0) barArrive(empty + curS);
          }
        };
        if constexpr (SPARSE) {
          runStep3BS(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          const bool spTail = loadSpTail();     // (#1270)
          int spRem = loadSpCnt() - (spTail ? 3 : 2);
#pragma unroll 1
          for (; spRem > 0; --spRem) {
            runStep3BS(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          }
          const int spLastT = loadSpLastT();
          u += (uint32_t)loadSpCnt();
          if (!spTail) {
            runStep3BS(0, tiles, std::false_type{}, W64, std::false_type{}, std::false_type{}, W64, std::false_type{});
          }
          if (spTail) {
            runStep3BS(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
            runStep3BS(spLastT, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
          }
        } else {
          runStep3BS(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
          for (int t = 1; t < tiles - 2; ++t, ++u)
            runStep3BS(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          runStep3BS(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
          runStep3BS(tiles - 1, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
        }
        auto unpackOvf3 = [&](int c) -> uint32_t {
          uint32_t m = 0u;
          if (ovfPack & (1u << (2 * c))) m |= 0x00008000u;
          if (ovfPack & (2u << (2 * c))) m |= 0x80000000u;
          return m;
        };
        writeOutRow(row0 + rA0,     q0 + tqA * BQ, a0, unpackOvf3(0));
        writeOutRow(row0 + rA0 + 1, q0 + tqA * BQ, a1, unpackOvf3(1));
        writeOutRow(row0 + wg,      q0 + BQ,       a2, unpackOvf3(2));
      } else if constexpr (!USE_4P) {
      PVAcc<true> a0{}, a1{}, a2{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfBad0 = 0u, ovfBad1 = 0u, ovfBad2 = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      auto runStep3 = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) __attribute__((always_inline)) {
        if constexpr (EXP_FMA == 24 || EXP_FMA == 28) {
          softmaxPVPreB(1, t, curS, carry, next, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW, curLast);
          wgWait0(); fenceR(carry); fenceR(next); a0.fence();
          softmaxPVPreB(2, t, curS, next, carry, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW, curLast);
        } else {
          softmaxPV(curS, carry, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
          loadQK_Q(1, t, curS, curPh, next, curW, curLast);
          wgWait0(); fenceR(carry); fenceR(next); a0.fence();
          softmaxPV(curS, next, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
          loadQK_Q(2, t, curS, curPh, carry, curW, curLast);
        }
        wgWait0(); fenceR(next); fenceR(carry); a1.fence();
        if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
        softmaxPV(curS, carry, a2, peaks2, thresh2, bFold2, ovfBad2, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          int nxtS = curS + 1; uint32_t nxtPh = curPh;
          if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          loadQK_Q(0, tNxtArg, nxtS, nxtPh, next, nxtW, nxtLast);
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
      if constexpr (SPARSE) {
        runStep3(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        const bool spTail = loadSpTail();     // (#1270)
        int spRem = loadSpCnt() - (spTail ? 3 : 2);
#pragma unroll 1
        for (; spRem > 0; --spRem) {
          runStep3(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        }
        const int spLastT = loadSpLastT();
        u += (uint32_t)loadSpCnt();
        if (!spTail) {
          runStep3(0, tiles, std::false_type{}, W64, std::false_type{}, std::false_type{}, W64, std::false_type{});
        }
        if (spTail) {
          runStep3(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
          runStep3(spLastT, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
        }
      } else {
        runStep3(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u)
          runStep3(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        runStep3(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
        runStep3(tiles - 1, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      }
      writeOut(q0, a0, ovfBad0); writeOut(q0 + BQ, a1, ovfBad1); writeOut(q0 + 2 * BQ, a2, ovfBad2);
      }
    } else if constexpr (USE_BS16) {
      // Bias-stationary 4x4 quads (EF24, 4 consumer WGs = 100% SM sub-partitions, 32/112 regs, 0 spills, 0 C751x):
      // WG wg owns query tile tq=wg across all 4 rows r=0..3, holding biasReg[16] + carry[16] (-75% bias LDSM, bit-exact).
      const int wgU = __shfl_sync(~0u, wg, 0);
      const int bIdx = P8 ? __shfl_sync(~0u, isPair ? (wgU & 1) : wgU, 0) : wgU;
      const uint32_t outRowQPack = (P8 || USE_4P) ? __shfl_sync(~0u, (uint32_t)((row0 + ((P8 && isPair && wgU >= 2) ? 4 : 0)) << 16) | (uint32_t)(q0 + bIdx * BQ), 0) : 0u;
      const uint32_t qBsAddr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)(wgU + ((Q6 && wgU < 2) ? 4 * (k & 1) : 0)) * Q_TILE, 0);
      const uint32_t qdBsLo = __shfl_sync(~0u, (uint32_t)desc64(qBsAddr), 0);
      const uint32_t kvOff = P8 ? __shfl_sync(~0u, (isPair && wgU >= 2) ? (uint32_t)(2 * BIAS_B) : (uint32_t)(6 * BIAS_B), 0) : (uint32_t)(4 * BIAS_B);
      const uint32_t kBs0 = __shfl_sync(~0u, smBase + kvOff, 0);
      const uint32_t vBs0 = kBs0 + 4096u;
      const uint32_t kdBsLo = (uint32_t)desc64(kBs0);
      const uint32_t startBaseBs = __shfl_sync(~0u, (vBs0 >> 4) + ((su(smem + O_ONES) - vBs0) << 12), 0);
      constexpr uint32_t startStepR = ((uint32_t)KV_ROW >> 4) - ((uint32_t)KV_ROW << 12);
      auto loadBiasBS = [&](int tq, int t, int s, uint32_t (&S)[16], auto widthTag, auto lastTag) __attribute__((always_inline)) {
        constexpr int N = decltype(widthTag)::value;
        constexpr bool IS_LAST = decltype(lastTag)::value;
        const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
        auto loadB = [&](int off, uint32_t addr) __attribute__((always_inline)) {
          uint32_t r4[4]; if constexpr (BT) ldsm4xT(r4, addr); else ldsm4x(r4, addr);
          S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
        };
        const uint32_t b0Addr = bBase0 + bStg;
        loadB(0, b0Addr);
        if constexpr (N >= 32) { uint32_t a; if constexpr (BT) a = b0Addr + 2048u; else asm volatile("xor.b32 %0, %1, 32;" : "=r"(a) : "r"(b0Addr)); loadB(4, a); }
        if constexpr (N >= 48) { uint32_t a; if constexpr (BT) a = b0Addr + 4096u; else asm volatile("xor.b32 %0, %1, 64;" : "=r"(a) : "r"(b0Addr)); loadB(8, a); }
        if constexpr (N >= 64) { uint32_t a; if constexpr (BT) a = b0Addr + 6144u; else asm volatile("xor.b32 %0, %1, 96;" : "=r"(a) : "r"(b0Addr)); loadB(12, a); }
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
#pragma unroll
          for (int ix = N / 4; ix < 16; ++ix) S[ix] = 0xfc00fc00u;
        }
      };
      const uint64_t qaBs0 = KD_HI | (uint64_t)qdBsLo;
      const uint64_t kdBs0 = KD_HI | (uint64_t)kdBsLo;
      auto issueQK_BS = [&](int r, int s, uint32_t (&S)[16]) __attribute__((always_inline)) {
        fenceR(S); wgFence();
        const uint64_t kd0 = kdBs0 + (uint64_t)((uint32_t)s * (STG >> 4) + (uint32_t)r * (KV_ROW >> 4));
        const uint64_t qa0 = qaBs0 + (uint64_t)((uint32_t)r * (4096u >> 4));
        mmaS_SS(S, qa0, kd0); mmaS_SS(S, qa0 + 2ull, kd0 + 2ull);
        wgCommit();
      };
      constexpr bool BS16_INTERLEAVE = (LAST == 64 || ROW_HEADS || P8);
      auto softmaxPV_BS = [&](int r, int s, uint32_t (&S)[16], PVAcc<true>& acc,
                              __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfPack,
                              auto firstTag, auto widthTag) __attribute__((always_inline)) {
        constexpr bool IS_FIRST = decltype(firstTag)::value;
        constexpr int N = decltype(widthTag)::value;
        if constexpr (SPARSE && IS_FIRST) { applyLmMask(S); }
        const uint32_t sBaseR = startBaseBs + (uint32_t)r * startStepR;
        if constexpr (!BS16_INTERLEAVE) {
          uint32_t ovfTmp = 0u;
          softmaxPV192s<IS_FIRST, N, true, P6>(s, S, acc, peaks, threshold, bFold, ovfTmp, sBaseR, startStepS, (FZ ? U195 : p.use195) ? (P6 ? 14.5f : 8.5f) : 4.5f, P6 && (FZ ? U195 : p.use195));
          if (ovfTmp) {
            if (ovfTmp & 0x00008000u) ovfPack |= (1u << (2 * r));
            if (ovfTmp & 0x80000000u) ovfPack |= (2u << (2 * r));
          }
          return;
        }
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
        if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
          __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
          const float thOff = (FZ ? U195 : p.use195) ? (P6 ? 14.5f : 8.5f) : 4.5f;
          const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
          __half2 cOld = kLow;
          if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
          const float2 nf = __half22float2(both);
          if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfPack |= (1u << (2 * r));
          if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfPack |= (2u << (2 * r));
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
          bFold = foldB192s<P6>(asU32(__hmax2(cNew, kLow)), P6 && (FZ ? U195 : p.use195));
        }
        const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
        const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
        // (fable: one 64-bit base a stage -> UIADD3.64, no UMOV; gemini: ONE_FENCE on LAST==48 && ROW_HEADS)
        constexpr uint32_t VD_DN = (64u << 16) - 64u, VD_RDN = 0u - startStepR;
        const uint32_t vMin = (startBaseBs + (uint32_t)s * startStepS - 3u * VD_RDN - 3u * VD_DN) & 0x3fffffffu;
        const uint64_t vdMin = (2ull << 62) | (32ull << 32) | (uint64_t)vMin;
        acc.fence();
        if constexpr (LAST == 48 && ROW_HEADS) {
          // GROUP 2 (ASTRA / fable): the exps of two 16-key groups, one fence, their two PVs; then the next two
#pragma unroll
          for (int g2 = 0; g2 < N / 16; g2 += 2) {
#pragma unroll
            for (int kk = g2; kk < g2 + 2 && kk < N / 16; ++kk) {
              S[4 * kk + 0] = ex2h2Fold192s<P6>(S[4 * kk + 0], b0);
              S[4 * kk + 2] = ex2h2Fold192s<P6>(S[4 * kk + 2], b0);
              S[4 * kk + 1] = ex2h2Fold192s<P6>(S[4 * kk + 1], b1);
              S[4 * kk + 3] = ex2h2Fold192s<P6>(S[4 * kk + 3], b1);
              asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
            }
            wgFence();
#pragma unroll
            for (int kk = g2; kk < g2 + 2 && kk < N / 16; ++kk) {
              const uint64_t vd = vdMin + (uint64_t)((uint32_t)(3 - r) * VD_RDN + (uint32_t)(3 - kk) * VD_DN);
              acc.mma(S + 4 * kk, vd);
            }
          }
        } else {
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            S[4 * kk + 0] = ex2h2Fold192s<P6>(S[4 * kk + 0], b0);
            S[4 * kk + 2] = ex2h2Fold192s<P6>(S[4 * kk + 2], b0);
            S[4 * kk + 1] = ex2h2Fold192s<P6>(S[4 * kk + 1], b1);
            S[4 * kk + 3] = ex2h2Fold192s<P6>(S[4 * kk + 3], b1);
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
            wgFence();
            const uint64_t vd = vdMin + (uint64_t)((uint32_t)(3 - r) * VD_RDN + (uint32_t)(3 - kk) * VD_DN);
            acc.mma(S + 4 * kk, vd);
          }
        }
        wgCommit();
      };
      PVAcc<true> a0{}, a1{}, a2{}, a3{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      __half2 peaks3 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfPack = 0u;
      if constexpr (USE_4P) {
        // (#842, after ramithuh's description in colabfold-agents issue 2 and ChatGPT's 28 / 4 order: 1,400 tokens) Every wait inside a step leaves
        // one product group on the tensor pipe, so the rows' max / exps run under it. 12 of the 16 bias words are held across the
        // rows of a step, the rest is read again. Same products into the same accumulators in the same order: equal bytes
        constexpr int KBH = 12;
        auto softmaxOnly = [&](int r, uint32_t (&S)[16], PVAcc<true>& acc, __half2& threshold, uint32_t& bFold, auto firstTag, auto widthTag) __attribute__((always_inline)) {
          constexpr bool IS_FIRST = decltype(firstTag)::value;
          constexpr int N = decltype(widthTag)::value;
        if constexpr (SPARSE && IS_FIRST) { applyLmMask(S); }
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
        if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
          __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
          const float thOff = (FZ ? U195 : p.use195) ? (P6 ? 14.5f : 8.5f) : 4.5f;
          const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
          __half2 cOld = kLow;
          if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
          const float2 nf = __half22float2(both);
          if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfPack |= (1u << (2 * r));
          if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfPack |= (2u << (2 * r));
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
          bFold = foldB192s<P6>(asU32(__hmax2(cNew, kLow)), P6 && (FZ ? U195 : p.use195));
        }
          const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
          const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            S[4 * kk + 0] = ex2h2Fold192s<P6>(S[4 * kk + 0], b0);
            S[4 * kk + 2] = ex2h2Fold192s<P6>(S[4 * kk + 2], b0);
            S[4 * kk + 1] = ex2h2Fold192s<P6>(S[4 * kk + 1], b1);
            S[4 * kk + 3] = ex2h2Fold192s<P6>(S[4 * kk + 3], b1);
          }
          acc.fence(); fenceR(S);
        };
        auto issuePV = [&](int r, int s, uint32_t (&S)[16], PVAcc<true>& acc, auto widthTag) __attribute__((always_inline)) {
          constexpr int N = decltype(widthTag)::value;
          constexpr uint32_t VD_DN = (64u << 16) - 64u, VD_RDN = 0u - startStepR;
          const uint32_t vMin = (startBaseBs + (uint32_t)s * startStepS - 3u * VD_RDN - 3u * VD_DN) & 0x3fffffffu;
          const uint64_t vdMin = (2ull << 62) | (32ull << 32) | (uint64_t)vMin;
          acc.fence(); wgFence();
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) acc.mma(S + 4 * kk, vdMin + (uint64_t)((uint32_t)(3 - r) * VD_RDN + (uint32_t)(3 - kk) * VD_DN));
          wgCommit();
        };
        uint32_t hold[KBH], bufA[16], bufB[16];
        auto biasTo = [&](int t, int s, uint32_t (&S)[16], auto lastTag) __attribute__((always_inline)) {
          uint32_t r4[4];
          if constexpr (KBH < 16) {
            const uint32_t b0Addr = bBase0 + (uint32_t)s * STG + (uint32_t)bIdx * BIAS_B;
            uint32_t a;
            if constexpr (BT) { a = b0Addr + 6144u; ldsm4xT(r4, a); }
            else { asm volatile("xor.b32 %0, %1, 96;" : "=r"(a) : "r"(b0Addr)); ldsm4x(r4, a); }
          }
#pragma unroll
          for (int i = 0; i < KBH; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(S[i]) : "r"(hold[i]));
          if constexpr (KBH < 16) {
            S[12] = r4[0]; S[13] = r4[1]; S[14] = r4[2]; S[15] = r4[3];
            if constexpr (decltype(lastTag)::value) {
              const int baseJ = t * BK + 2 * tig;
#pragma unroll
              for (int nb = 6; nb < 8; ++nb) {
                const int j = baseJ + nb * 8;
                if (j + 1 >= n) {
                  if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
                  else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
                }
              }
            }
          }
        };
        auto wait1 = [&]() __attribute__((always_inline)) { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); };
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasBS(bIdx, 0, curS, bufA, W64, std::false_type{});
#pragma unroll
        for (int i = 0; i < KBH; ++i) hold[i] = bufA[i];
        // (on entry: bufA holds row 0's bias, bufB is free, nothing is in flight: a group open across the loop edge serializes every group, C7514)
        auto runStep4P = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) __attribute__((always_inline)) {
          if constexpr (KBH < 16) {
#pragma unroll
            for (int i = KBH; i < 16; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(bufB[i]) : "r"(bufA[i]));
          }
          issueQK_BS(0, curS, bufA);
#pragma unroll
          for (int i = 0; i < KBH; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(bufB[i]) : "r"(hold[i]));
          issueQK_BS(1, curS, bufB);
          wait1(); fenceR(bufA);                   // (QK 0 done, QK 1 runs under row 0's exps)
          softmaxOnly(0, bufA, a0, thresh0, bFold0, firstTag, curW);
          issuePV(0, curS, bufA, a0, curW);
          wait1(); fenceR(bufB);
          softmaxOnly(1, bufB, a1, thresh1, bFold1, firstTag, curW);
          issuePV(1, curS, bufB, a1, curW);
          wait1(); fenceR(bufA); a0.fence();       // (PV 0 done: its buffer takes row 2)
          biasTo(t, curS, bufA, curLast);
          issueQK_BS(2, curS, bufA);
          wait1(); fenceR(bufB); a1.fence();       // (PV 1 done: row 3)
          biasTo(t, curS, bufB, curLast);
          issueQK_BS(3, curS, bufB);
          wait1(); fenceR(bufA);
          softmaxOnly(2, bufA, a2, thresh2, bFold2, firstTag, curW);
          issuePV(2, curS, bufA, a2, curW);
          wait1(); fenceR(bufB);
          if constexpr (!decltype(hasNext)::value) {
            if (lane == 0) {
              if constexpr (Q6) asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0], 2;\n}\n" :: "r"(su(qEmpty + (wgU < 2 ? (k & 1) : 2))) : "memory");
              else barArrive(qEmpty);
            }
          }
          softmaxOnly(3, bufB, a3, thresh3, bFold3, firstTag, curW);
          issuePV(3, curS, bufB, a3, curW);
          wait1(); fenceR(bufA); a2.fence();       // (PV 2 done: the next step's row 0)
          if constexpr (decltype(hasNext)::value) {
            int nxtS = curS + 1; uint32_t nxtPh = curPh;
            if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
            barWait(full + nxtS, nxtPh);
            loadBiasBS(bIdx, tNxtArg, nxtS, bufA, nxtW, nxtLast);
            wgWait0(); fenceR(bufB); a3.fence();
            if (lane == 0) barArrive(empty + curS);
#pragma unroll
            for (int i = 0; i < KBH; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(hold[i]) : "r"(bufA[i]));
            curS = nxtS; curPh = nxtPh;
          } else {
            wgWait0(); fenceR(bufB); a3.fence();
            if (lane == 0) barArrive(empty + curS);
          }
        };
        if constexpr (SPARSE) {
          runStep4P(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          const bool spTail = loadSpTail();     // (#1270)
          int spRem = loadSpCnt() - (spTail ? 3 : 2);
#pragma unroll 1
          for (; spRem > 0; --spRem) {
            runStep4P(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          }
          const int spLastT = loadSpLastT();
          u += (uint32_t)loadSpCnt();
          if (!spTail) {
            runStep4P(0, tiles, std::false_type{}, W64, std::false_type{}, std::false_type{}, W64, std::false_type{});
          }
          if (spTail) {
            runStep4P(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
            runStep4P(spLastT, tiles, std::false_type{}, W64, std::true_type{}, std::false_type{}, WL, std::true_type{});
          }
        } else {
          runStep4P(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
          for (int t = 1; t < tiles - 2; ++t, ++u)
            runStep4P(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          runStep4P(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
          runStep4P(tiles - 1, tiles, std::false_type{}, W64, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
        }
      } else if constexpr (SPLIT && !ROW_HEADS) {
        // BS16h (8-word half-hold + mov.b32 + full carry/next PV+QK overlap, DEPBAR 36, 0 C751x on SPLIT=true 1000)
        uint32_t biasLo[8], carry[16], next[16];
        auto loadBiasHi = [&](int tq, int t, int s, uint32_t (&S)[16], auto widthTag, auto lastTag) __attribute__((always_inline)) {
          constexpr int N = decltype(widthTag)::value;
          constexpr bool IS_LAST = decltype(lastTag)::value;
          const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
          auto loadB = [&](int off, uint32_t addr) __attribute__((always_inline)) {
            uint32_t r4[4]; if constexpr (BT) ldsm4xT(r4, addr); else ldsm4x(r4, addr);
            S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
          };
          const uint32_t b0Addr = bBase0 + bStg;
          if constexpr (N >= 48) { uint32_t a; if constexpr (BT) a = b0Addr + 4096u; else asm volatile("xor.b32 %0, %1, 64;" : "=r"(a) : "r"(b0Addr)); loadB(8, a); }
          if constexpr (N >= 64) { uint32_t a; if constexpr (BT) a = b0Addr + 6144u; else asm volatile("xor.b32 %0, %1, 96;" : "=r"(a) : "r"(b0Addr)); loadB(12, a); }
          if constexpr (IS_LAST) {
            const int baseJ = t * BK + 2 * tig;
#pragma unroll
            for (int nb = (N / 8 - 2 >= 4 ? N / 8 - 2 : 4); nb < N / 8; ++nb) {
              const int j = baseJ + nb * 8;
              if (j + 1 >= n) {
                if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
                else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
              }
            }
#pragma unroll
            for (int ix = N / 4; ix < 16; ++ix) S[ix] = 0xfc00fc00u;
          }
        };
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasBS(wgU, 0, curS, carry, W64, std::false_type{});
#pragma unroll
        for (int i = 0; i < 8; ++i) biasLo[i] = carry[i];
        issueQK_BS(0, curS, carry);
        wgWait0(); fenceR(carry);
        auto runStep4H = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) __attribute__((always_inline)) {
          softmaxPV_BS(0, curS, carry, a0, peaks0, thresh0, bFold0, ovfPack, firstTag, curW);
#pragma unroll
          for (int i = 0; i < 8; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(next[i]) : "r"(biasLo[i]));
          loadBiasHi(wgU, t, curS, next, curW, curLast);
          issueQK_BS(1, curS, next);
          wgWait0(); fenceR(carry); fenceR(next); a0.fence();
          softmaxPV_BS(1, curS, next, a1, peaks1, thresh1, bFold1, ovfPack, firstTag, curW);
#pragma unroll
          for (int i = 0; i < 8; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(carry[i]) : "r"(biasLo[i]));
          loadBiasHi(wgU, t, curS, carry, curW, curLast);
          issueQK_BS(2, curS, carry);
          wgWait0(); fenceR(next); fenceR(carry); a1.fence();
          softmaxPV_BS(2, curS, carry, a2, peaks2, thresh2, bFold2, ovfPack, firstTag, curW);
#pragma unroll
          for (int i = 0; i < 8; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(next[i]) : "r"(biasLo[i]));
          loadBiasHi(wgU, t, curS, next, curW, curLast);
          issueQK_BS(3, curS, next);
          wgWait0(); fenceR(carry); fenceR(next); a2.fence();
          if constexpr (!decltype(hasNext)::value) {
            if (lane == 0) {
              if constexpr (Q6) asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0], 2;\n}\n" :: "r"(su(qEmpty + (wgU < 2 ? (k & 1) : 2))) : "memory");
              else barArrive(qEmpty);
            }
          }
          softmaxPV_BS(3, curS, next, a3, peaks3, thresh3, bFold3, ovfPack, firstTag, curW);
          if constexpr (decltype(hasNext)::value) {
            int nxtS = curS + 1; uint32_t nxtPh = curPh;
            if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
            barWait(full + nxtS, nxtPh);
            loadBiasBS(wgU, tNxtArg, nxtS, carry, nxtW, nxtLast);
#pragma unroll
            for (int i = 0; i < 8; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(biasLo[i]) : "r"(carry[i]));
            issueQK_BS(0, nxtS, carry);
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            fenceR(next); a3.fence();
            if (lane == 0) barArrive(empty + curS);
            wgWait0(); fenceR(carry);
            curS = nxtS; curPh = nxtPh;
          } else {
            wgWait0(); fenceR(next); a3.fence();
            if (lane == 0) barArrive(empty + curS);
          }
        };
        if constexpr (SPARSE) {
          runStep4H(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          const bool spTail = loadSpTail();     // (#1270)
          int spRem = loadSpCnt() - (spTail ? 3 : 2);
#pragma unroll 1
          for (; spRem > 0; --spRem) {
            runStep4H(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          }
          const int spLastT = loadSpLastT();
          u += (uint32_t)loadSpCnt();
          if (!spTail) {
            runStep4H(0, tiles, std::false_type{}, W64, std::false_type{}, std::false_type{}, W64, std::false_type{});
          }
          if (spTail) {
            runStep4H(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
            runStep4H(spLastT, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
          }
        } else {
          runStep4H(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
          for (int t = 1; t < tiles - 2; ++t, ++u)
            runStep4H(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          runStep4H(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
          runStep4H(tiles - 1, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
        }
      } else {
        uint32_t biasReg[16], carry[16];
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        if constexpr (P8 && LAST == 64) {
          loadBiasBS(bIdx, 0, curS, carry, W64, std::false_type{});
#pragma unroll
          for (int i = 0; i < 16; ++i) biasReg[i] = carry[i];
        } else {
          loadBiasBS(bIdx, 0, curS, biasReg, W64, std::false_type{});
        }
        auto runStep4 = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) __attribute__((always_inline)) {
          if constexpr (P8 && LAST == 64) {
            issueQK_BS(0, curS, carry);
            wgWait0(); fenceR(carry);
            softmaxPV_BS(0, curS, carry, a0, peaks0, thresh0, bFold0, ovfPack, firstTag, curW);
            wgWait0(); fenceR(carry); a0.fence();
#pragma unroll
            for (int i = 0; i < 16; ++i) carry[i] = biasReg[i];
            issueQK_BS(1, curS, carry);
            wgWait0(); fenceR(carry);
            softmaxPV_BS(1, curS, carry, a1, peaks1, thresh1, bFold1, ovfPack, firstTag, curW);
            wgWait0(); fenceR(carry); a1.fence();
#pragma unroll
            for (int i = 0; i < 16; ++i) carry[i] = biasReg[i];
            issueQK_BS(2, curS, carry);
            wgWait0(); fenceR(carry);
            {
              // ChatGPT #510 CTL: fuse PV2 + QK3 into one commit group + wait0 (bit-exact, DEPBAR 32->28, ARRIVE 80->76)
              constexpr bool IS_FIRST = decltype(firstTag)::value;
              constexpr int N = decltype(curW)::value;
              if constexpr (SPARSE && IS_FIRST) { applyLmMask(carry); }
              __half2 x0 = asH2(carry[0]), x1 = asH2(carry[1]);
#pragma unroll
              for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(carry[2 * nb])); x1 = __hmax2_nan(x1, asH2(carry[2 * nb + 1])); }
              if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(thresh2)) | __hgtu2_mask(x1, __high2half2(thresh2)))) {
                __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
                both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
                both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
                const float thOff = (FZ ? U195 : p.use195) ? (P6 ? 14.5f : 8.5f) : 4.5f;
                const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
                __half2 cOld = kLow;
                if constexpr (!IS_FIRST) { cOld = __hsub2(thresh2, kOff); both = __hmax2_nan(both, cOld); }
                const float2 nf = __half22float2(both);
                if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfPack |= (1u << 4);
                if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfPack |= (2u << 4);
                const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
                if constexpr (!IS_FIRST) {
                  uint32_t sc;
                  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
                      : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
                  asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
                  const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
                  a2.scaleH(__low2half2(sch), __high2half2(sch));
                }
                thresh2 = __hadd2(cNew, kOff);
                bFold2 = foldB192s<P6>(asU32(__hmax2(cNew, kLow)), P6 && (FZ ? U195 : p.use195));
              }
              const uint32_t b0 = asU32(__low2half2(asH2(bFold2)));
              const uint32_t b1 = asU32(__high2half2(asH2(bFold2)));
              constexpr uint32_t VD_DN = (64u << 16) - 64u, VD_RDN = 0u - startStepR;
              const uint32_t vMin = (startBaseBs + (uint32_t)curS * startStepS - 3u * VD_RDN - 3u * VD_DN) & 0x3fffffffu;
              const uint64_t vdMin = (2ull << 62) | (32ull << 32) | (uint64_t)vMin;
              a2.fence(); fenceR(biasReg);
#pragma unroll
              for (int kk = 0; kk < N / 16; ++kk) {
                carry[4 * kk + 0] = ex2h2Fold192s<P6>(carry[4 * kk + 0], b0);
                carry[4 * kk + 2] = ex2h2Fold192s<P6>(carry[4 * kk + 2], b0);
                carry[4 * kk + 1] = ex2h2Fold192s<P6>(carry[4 * kk + 1], b1);
                carry[4 * kk + 3] = ex2h2Fold192s<P6>(carry[4 * kk + 3], b1);
                asm volatile("" : "+r"(carry[4 * kk + 0]), "+r"(carry[4 * kk + 1]), "+r"(carry[4 * kk + 2]), "+r"(carry[4 * kk + 3]) :: "memory");
                wgFence();
                const uint64_t vd = vdMin + (uint64_t)(1u * VD_RDN + (uint32_t)(3 - kk) * VD_DN);
                a2.mma(carry + 4 * kk, vd);
              }
              const uint64_t kd3 = kdBs0 + (uint64_t)((uint32_t)curS * (STG >> 4) + 3u * (KV_ROW >> 4));
              const uint64_t qa3 = qaBs0 + (uint64_t)(3u * (4096u >> 4));
              mmaS_SS(biasReg, qa3, kd3); mmaS_SS(biasReg, qa3 + 2ull, kd3 + 2ull);
              wgCommit();
              wgWait0(); fenceR(carry); a2.fence(); fenceR(biasReg);
            }
            if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
            softmaxPV_BS(3, curS, biasReg, a3, peaks3, thresh3, bFold3, ovfPack, firstTag, curW);
            if constexpr (decltype(hasNext)::value) {
              int nxtS = curS + 1; uint32_t nxtPh = curPh;
              if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
              barWait(full + nxtS, nxtPh);
              loadBiasBS(bIdx, tNxtArg, nxtS, carry, nxtW, nxtLast);
              wgWait0(); fenceR(biasReg); a3.fence();
              if (lane == 0) barArrive(empty + curS);
#pragma unroll
              for (int i = 0; i < 16; ++i) biasReg[i] = carry[i];
              curS = nxtS; curPh = nxtPh;
            } else {
              wgWait0(); fenceR(biasReg); a3.fence();
              if (lane == 0) barArrive(empty + curS);
            }
          } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) { if constexpr ((ROW_HEADS || P8) && LAST != 64) asm volatile("mov.b32 %0, %1;" : "=r"(carry[i]) : "r"(biasReg[i])); else carry[i] = biasReg[i]; }
            issueQK_BS(0, curS, carry);
            wgWait0(); fenceR(carry);
            softmaxPV_BS(0, curS, carry, a0, peaks0, thresh0, bFold0, ovfPack, firstTag, curW);
            wgWait0(); fenceR(carry); a0.fence();
#pragma unroll
            for (int i = 0; i < 16; ++i) { if constexpr ((ROW_HEADS || P8) && LAST != 64) asm volatile("mov.b32 %0, %1;" : "=r"(carry[i]) : "r"(biasReg[i])); else carry[i] = biasReg[i]; }
            issueQK_BS(1, curS, carry);
            wgWait0(); fenceR(carry);
            softmaxPV_BS(1, curS, carry, a1, peaks1, thresh1, bFold1, ovfPack, firstTag, curW);
            wgWait0(); fenceR(carry); a1.fence();
#pragma unroll
            for (int i = 0; i < 16; ++i) { if constexpr ((ROW_HEADS || P8) && LAST != 64) asm volatile("mov.b32 %0, %1;" : "=r"(carry[i]) : "r"(biasReg[i])); else carry[i] = biasReg[i]; }
            issueQK_BS(2, curS, carry);
            wgWait0(); fenceR(carry);
            softmaxPV_BS(2, curS, carry, a2, peaks2, thresh2, bFold2, ovfPack, firstTag, curW);
            wgWait0(); fenceR(carry); a2.fence();
#pragma unroll
            for (int i = 0; i < 16; ++i) { if constexpr ((ROW_HEADS || P8) && LAST != 64) asm volatile("mov.b32 %0, %1;" : "=r"(carry[i]) : "r"(biasReg[i])); else carry[i] = biasReg[i]; }
            issueQK_BS(3, curS, carry);
            if constexpr (EARLY_B && !decltype(firstTag)::value && decltype(hasNext)::value) {   // (not in the first step: it spills 12 B there, ANaka) (#786: the next step's bias before this step's last softmax, not after its P x V; biasReg is free from here)
              const int nS = (curS + 1 == NST) ? 0 : curS + 1;
              barWait(full + nS, curPh ^ (uint32_t)(nS == 0));
              wgWait0(); fenceR(carry);
              loadBiasBS(bIdx, tNxtArg, nS, biasReg, nxtW, nxtLast);
            } else { wgWait0(); fenceR(carry); }
            if constexpr (!decltype(hasNext)::value) {
              if (lane == 0) {
                if constexpr (Q6) asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0], 2;\n}\n" :: "r"(su(qEmpty + (wgU < 2 ? (k & 1) : 2))) : "memory");
                else barArrive(qEmpty);
              }
            }
            softmaxPV_BS(3, curS, carry, a3, peaks3, thresh3, bFold3, ovfPack, firstTag, curW);
            if constexpr (decltype(hasNext)::value) {
              if constexpr (EARLY_B && !decltype(firstTag)::value) {
                wgWait0(); fenceR(carry); a3.fence();
                if (lane == 0) barArrive(empty + curS);
                int cS = curS; asm volatile("" : "+r"(cS));
                curS = (cS + 1 == NST) ? 0 : cS + 1; curPh ^= (uint32_t)(curS == 0);
              } else {
                int nxtS = curS + 1; uint32_t nxtPh = curPh;
                if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
                barWait(full + nxtS, nxtPh);
                loadBiasBS(bIdx, tNxtArg, nxtS, biasReg, nxtW, nxtLast);
                wgWait0(); fenceR(carry); a3.fence();
                if (lane == 0) barArrive(empty + curS);
                curS = nxtS; curPh = nxtPh;
              }
            } else {
              wgWait0(); fenceR(carry); a3.fence();
              if (lane == 0) barArrive(empty + curS);
            }
          }
        };
        if constexpr (SPARSE) {
          runStep4(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          const bool spTail = loadSpTail();     // (#1270)
          int spRem = loadSpCnt() - (spTail ? 3 : 2);
#pragma unroll 1
          for (; spRem > 0; --spRem) {
            runStep4(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          }
          const int spLastT = loadSpLastT();
          u += (uint32_t)loadSpCnt();
          if (!spTail) {
            runStep4(0, tiles, std::false_type{}, W64, std::false_type{}, std::false_type{}, W64, std::false_type{});
          }
          if (spTail) {
            runStep4(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
            runStep4(spLastT, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
          }
        } else {
          runStep4(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
          for (int t = 1; t < tiles - 2; ++t, ++u)
            runStep4(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          runStep4(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
          runStep4(tiles - 1, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
        }
      }
      const int outRow0 = (P8 || USE_4P) ? (int)(outRowQPack >> 16) : row0;
      const int qWg = (P8 || USE_4P) ? (int)(outRowQPack & 0xffffu) : (q0 + wg * BQ);
      auto unpackOvf = [&](int r) -> uint32_t {
        uint32_t m = 0u;
        if (ovfPack & (1u << (2 * r))) m |= 0x00008000u;
        if (ovfPack & (2u << (2 * r))) m |= 0x80000000u;
        return m;
      };
      writeOutRow(outRow0 + 0, qWg, a0, unpackOvf(0));
      writeOutRow(outRow0 + 1, qWg, a1, unpackOvf(1));
      writeOutRow(outRow0 + 2, qWg, a2, unpackOvf(2));
      writeOutRow(outRow0 + 3, qWg, a3, unpackOvf(3));
    } else {
      PVAcc<true> a0{}, a1{}, a2{}, a3{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      __half2 peaks3 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfBad0 = 0u, ovfBad1 = 0u, ovfBad2 = 0u, ovfBad3 = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      // (four query tiles: carry / next alternate, so the next step's first tile lands in carry with no copy)
      auto runStep4 = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) __attribute__((always_inline)) {
        if constexpr (EXP_FMA == 24 || EXP_FMA == 28) {
          softmaxPVPreB(1, t, curS, carry, next, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW, curLast);
          wgWait0(); fenceR(carry); fenceR(next); a0.fence();
          softmaxPVPreB(2, t, curS, next, carry, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW, curLast);
          wgWait0(); fenceR(next); fenceR(carry); a1.fence();
          softmaxPVPreB(3, t, curS, carry, next, a2, peaks2, thresh2, bFold2, ovfBad2, firstTag, curW, curLast);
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
        if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
        softmaxPV(curS, next, a3, peaks3, thresh3, bFold3, ovfBad3, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          int nxtS = curS + 1; uint32_t nxtPh = curPh;
          if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          loadQK_Q(0, tNxtArg, nxtS, nxtPh, carry, nxtW, nxtLast);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(next); a3.fence();
          if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(carry);
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(next); a3.fence();
          if (lane == 0) barArrive(empty + curS);
        }
      };
      if constexpr (SPARSE) {
        runStep4(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        const bool spTail = loadSpTail();     // (#1270)
        int spRem = loadSpCnt() - (spTail ? 3 : 2);
#pragma unroll 1
        for (; spRem > 0; --spRem) {
          runStep4(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        }
        const int spLastT = loadSpLastT();
        u += (uint32_t)loadSpCnt();
        if (!spTail) {
          runStep4(0, tiles, std::false_type{}, W64, std::false_type{}, std::false_type{}, W64, std::false_type{});
        }
        if (spTail) {
          runStep4(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
          runStep4(spLastT, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
        }
      } else {
        runStep4(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u)
          runStep4(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        runStep4(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
        runStep4(tiles - 1, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      }
      writeOut(q0, a0, ovfBad0); writeOut(q0 + BQ, a1, ovfBad1); writeOut(q0 + 2 * BQ, a2, ovfBad2); writeOut(q0 + 3 * BQ, a3, ovfBad3);
    }
  }
#endif
}
}  // namespace fl90
