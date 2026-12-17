// tok90.cuh - the diffusion transformer's token attention (48-wide heads, a sample a batch row) on Hopper (sm_90a): flash90.cuh's
// arithmetic - f16 scores seeded from the pair bias, the speculative softmax in f16 pairs, P's row sums by the tensor cores, O in
// f32 under the gate - for a grid whose rows are few (the samples) where flash90's are many.
//
// A block: one sample, one head, R query tiles of 64 SHARING the K and V tiles (flash90's rows share the bias tile; here every
// warpgroup has a bias tile of its own). A 48-wide head splits as 32 + 16 channels (64B + 32B swizzles): 4 TMA loads per key tile
// instead of 6, Q K^T in three k-steps (two on desc64, one on desc32), P V in four m64n32k16 + four m64n16k16 (half the wgmmas),
// and the row sum l in f32 ALU registers overlapped with P V (no mmaL or ONES buffer), freeing SMEM for NST = 4 stages.
#pragma once
#if !defined(LF_TOK90_TU)
#include "flash90.cuh"
#endif

namespace tk90 {
#if defined(LF_AF3_MAIN_TU)
inline LF_TLS bool TOK90_BIASPRE = false;
inline LF_TLS float TOK90_E8 = 0.f;
inline LF_TLS bool TOK90_RAN = false;
void tu_run(bool qkv, const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows,
            float scale, const float* qBias, float e8, bool biasPre, bool allowHacc, unsigned* pvOvf,
            bool* ranOut, cudaStream_t stream, bool usePdl, bool approx);
template <bool QKV = false>
#if defined(LF_TOK90_TU)
static inline
#else
inline
#endif
void run(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  const bool allowHacc = !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && n <= 4096;
  unsigned* ovf = nullptr;
  if (allowHacc && n >= 577) { ovf = fl90::pvOvfDev(); fl90::PV_HACC_USED = true; }
  tu_run(QKV, qkvg, bias, stride, out, n, heads, rows, scale, qBias, TOK90_E8, TOK90_BIASPRE, allowHacc, ovf, &TOK90_RAN, STREAM, pdlOn(), approxOn());
}
inline bool use(int n, size_t rows) {
  static const bool on = hopperKernels();
  return on && n >= 64 && rows * n < ((size_t)1 << 24);
}
#else
using namespace fl90;
constexpr int D = 48, PL = BK * 16 * 2, PL32 = BK * 32 * 2, KV_B = 3 * PL;  // 32-ch plane 4 KB + 16-ch plane 2 KB = 6 KB
template <int R, int NST, bool QKV = false, bool SINGLE = false> struct Lay {
  static constexpr int STAGE = R * BIAS_B + 2 * KV_B;                       // bias r ... | K (32+16) | V (32+16)
  static constexpr int QG = R * (QKV ? 1 : 2) * KV_B;                                   // an item's queries and gates: Q r, G r ... (96-byte rows, two slots)
  // One work item per block needs no next query buffer; reuse Q storage for output (H100A e5ff1fe).
  static_assert(!SINGLE || R == 1);
  static constexpr int QGS = NST * STAGE, YS = QGS + (SINGLE ? 0 : 2 * QG);
  static constexpr int BARS = YS + (SINGLE ? QG : R * BQ * D * 2);
  static constexpr int BYTES = BARS + (4 * NST + 4) * 8 + 1024;   // (+ V halves' full/empty for splitRel)
  static constexpr int THREADS = R * 128 + 32;
};

struct Params {
  CUtensorMap mq32;          // qkvg f16 [rows][n][4W]: box {32, 64, 1}, 64B swizzle (channels 0..31 of K or V)
  CUtensorMap mq;            // qkvg f16 [rows][n][4W]: box {16, 64, 1}, 32B swizzle (channels 32..47 of K or V)
  CUtensorMap mb;            // bias f16 [heads][n][stride]: box {64, 64, 1}, 128B swizzle
  CUtensorMap mg;            // qkvg again, box {48, 64, 1} unswizzled: an item's q and gate tiles
  half* out; const float* qBias;
  size_t outRowStride, outPosStride;
  int n, heads, rows, items; float scale;
  float e8;                  // > 0: the output e4m3 at that scale, a byte an element (the FP8 output projection's operand)
  bool splitRel = false;     // split {bias, K} and {V} stage release barriers (OPUS 691a3e5; AF3_TOK_SPLIT=0/1/2)
  bool biasPre = false;      // pre-PDL_WAIT first-stage bias TMA prefetch behind hand QKV (OPUS 691a3e5; AF3_TOK_BPRE=0/1)
  bool headOuter = false;    // [head][sample][qg] order keeps KV contiguous while shrinking bias reuse distance 16x at long n (OPUS 9b7285c4; AF3_TOK_HORDER=1)
  bool pack = false;         // odd-QT wave packing in tok90_2x2K (OPUS f2c31a65; AF3_TOK_2X2_PACK=1)
  bool approx = false;       // --approx: functional/algorithmic approximations (off by default)
  int packFirst = 0;
  unsigned* pvOvf = nullptr;
};
inline LF_TLS bool TOK90_BIASPRE = false;   // set around a call when bias is not rewritten this step and QKV uses hand PDL kernel
// (set around a call by the caller that wants e4m3 out; RAN says the kernel took it)
inline LF_TLS float TOK90_E8 = 0.f;
inline LF_TLS bool TOK90_RAN = false;
inline LF_TLS bool TOK90_ALLOW_HACC = true;
inline LF_TLS bool TOK90_APPROX = false;
inline LF_TLS unsigned* TOK90_PVOVF = nullptr;
inline bool tokApproxOn() {
#if defined(LF_TOK90_TU)
  return TOK90_APPROX;
#else
  return approxOn();
#endif
}

#if LF_FL90
FL90_DEVI void mmaSHalf(uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaS48(uint32_t (&d)[12], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void wgWait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
FL90_DEVI uint16_t pack_e4m3x2(float a, float b) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(b), "f"(a));
  return r;
}
#endif

// (E8: the output e4m3 at p.e8 - a template parameter: tested at run time it cost every launch)
template <int R, int NST, int MB, bool E8 = false, bool QKV = false, bool PIPE = false, int LAST_K = BK, bool SAMPLES_FIRST = false>
__global__ void __launch_bounds__(R * 128 + 32, MB) tok90K(const __grid_constant__ Params p) {
#if LF_FL90
  constexpr bool SHORT_K = LAST_K < BK;
  constexpr bool SINGLE = MB >= 3;
  // Gate splitRel/biasPre at compile time to SINGLE && !SAMPLES_FIRST (261-tok path) so 522-tok keeps zero extra barriers/branches.
  constexpr bool USE_SPLIT = SINGLE && !SAMPLES_FIRST;
  // H100A f6273c5: in long 5-sample schedule (R==2, !PIPE, !QKV), let QK+softmax overlap V arrival with single empty barrier.
  constexpr bool SPLIT_V = R == 2 && SAMPLES_FIRST && !PIPE && !QKV;
  if constexpr (!USE_SPLIT) { PDL_WAIT(); PDL_TRIGGER(); }
  using L = Lay<R, NST, QKV, SINGLE>;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + 2;
  uint64_t* fullV = qEmpty + 2;
  uint64_t* emptyV = fullV + NST;
  const bool spl = USE_SPLIT ? p.splitRel : false;
  constexpr uint32_t KBB = R * BIAS_B + KV_B;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, QGN = (QT + R - 1) / R;
  const int tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 4 * R); }
    for (int s = 0; s < 2; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 4 * R); }
    if constexpr (USE_SPLIT) {
      for (int s = 0; s < NST; ++s) { barInit(fullV + s, 1); barInit(emptyV + s, 4 * R); }
    } else if constexpr (SPLIT_V) {
      for (int s = 0; s < NST; ++s) { barInit(fullV + s, 1); }
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  // Group the five samples of a query tile so they fetch the same
  // bias together. Keep adjacent query groups on the same head for K/V.
  auto locate = [&](int item, int& qg0, int& h, int& row) {
    if constexpr (SINGLE) {
      if constexpr (SAMPLES_FIRST) { row = (int)blockIdx.x; qg0 = (int)blockIdx.y * R; h = (int)blockIdx.z; }
      else { qg0 = (int)blockIdx.x * R; h = (int)blockIdx.y; row = (int)blockIdx.z; }
    } else if constexpr (SAMPLES_FIRST) {
      const int group = item / 5;
      qg0 = (group % QGN) * R;
      h = group / QGN;
      row = item % 5;
    } else {
      const int rest = item / QGN;
      qg0 = (item % QGN) * R;
      h = p.headOuter ? (rest / p.rows) : (rest % p.heads);
      row = p.headOuter ? (rest % p.rows) : (rest / p.heads);
    }
  };
  const bool bPre = USE_SPLIT && p.biasPre && (SINGLE || (int)blockIdx.x < p.items);
  if constexpr (USE_SPLIT) {
    if (bPre && wg == R && lane == 0) {
      int qg0, h, row;
      locate((int)blockIdx.x, qg0, h, row);
      for (int t = 0; t < NST && t < tiles; ++t) {
        barExpect(full + t, spl ? KBB : (uint32_t)L::STAGE);
#pragma unroll
        for (int r = 0; r < R; ++r) { tma3(su(smem) + t * L::STAGE + r * BIAS_B, &p.mb, full + t, t * BK, (qg0 + r) * BQ, h); }
      }
    }
    PDL_WAIT(); PDL_TRIGGER();
  }
  if (wg == R) {                          // ---- the loads
    if (lane == 0) {
      uint32_t u = 0, k = 0;
      auto issueQG = [&](int item, uint32_t kk) {
        int qg0, h, row;
        locate(item, qg0, h, row);
        if (kk >= 2) barWait(qEmpty + (kk & 1), ((kk >> 1) - 1) & 1);
        const uint32_t qg = su(smem) + L::QGS + (kk & 1) * L::QG;
        // Single-item blocks reuse the second Q slot's barrier for the gate (H100A fd35b88b).
        // Only Q must be ready before starting the first score tile.
        barExpect(qFull + (kk & 1), R * (QKV || SINGLE ? 1 : 2) * KV_B);
        if constexpr (SINGLE && !QKV) barExpect(qFull + 1, R * KV_B);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          tma3(qg + r * (QKV ? 1 : 2) * KV_B, &p.mg, qFull + (kk & 1), h * D, (qg0 + r) * BQ, row);
          if constexpr (!QKV && !SINGLE) tma3(qg + r * 2 * KV_B + KV_B, &p.mg, qFull + (kk & 1), 3 * Wd + h * D, (qg0 + r) * BQ, row);
        }
      };
      if (SINGLE || (int)blockIdx.x < p.items) issueQG(SINGLE ? 0 : (int)blockIdx.x, 0);
      for (int item = SINGLE ? 0 : (int)blockIdx.x; SINGLE || item < p.items; item += gridDim.x, ++k) {
        int qg0, h, row;
        locate(item, qg0, h, row);
        if (!SINGLE && item + (int)gridDim.x < p.items) issueQG(item + gridDim.x, k + 1);
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = u % NST;
          if (u >= NST) barWait(empty + s, ((u / NST) - 1) & 1);
          const uint32_t st = su(smem) + s * L::STAGE;
          if (!(bPre && u < (uint32_t)NST)) {
            barExpect(full + s, (spl || SPLIT_V) ? KBB : (uint32_t)L::STAGE);
            if constexpr (SPLIT_V) {
              tma3(st + R * BIAS_B,        &p.mq32, full + s, Wd + h * D,      t * BK, row);
              tma3(st + R * BIAS_B + PL32, &p.mq,   full + s, Wd + h * D + 32, t * BK, row);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) { tma3(st + r * BIAS_B, &p.mb, full + s, t * BK, (qg0 + r) * BQ, h); }
          }
          if constexpr (!SPLIT_V) {
            tma3(st + R * BIAS_B,               &p.mq32, full + s, Wd + h * D,          t * BK, row);
            tma3(st + R * BIAS_B + PL32,        &p.mq,   full + s, Wd + h * D + 32,     t * BK, row);
          }
          uint64_t* vb = full + s;
          if (spl || SPLIT_V) {
            if (spl && u >= NST) barWait(emptyV + s, ((u / NST) - 1) & 1);
            barExpect(fullV + s, KV_B);
            vb = fullV + s;
          }
          tma3(st + R * BIAS_B + KV_B,        &p.mq32, vb, 2 * Wd + h * D,      t * BK, row);
          tma3(st + R * BIAS_B + KV_B + PL32, &p.mq,   vb, 2 * Wd + h * D + 32, t * BK, row);
        }
        // Keep the gate off the critical path of every score tile; overlap with the final PV.
        if constexpr (SINGLE && !QKV) {
#pragma unroll
          for (int r = 0; r < R; ++r) {
            tma3(su(smem) + L::QGS + (2 * r + 1) * KV_B, &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + r) * BQ, row);
          }
        }
        if constexpr (SINGLE) break;
      }
    }
    return;
  }
  // ---- query tile wg's softmax: this thread rows g and g + 8 of the warp's 16 queries, columns 2 tig (+1) of each 8-key block
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  half* Ys = reinterpret_cast<half*>(smem + L::YS) + (size_t)(wg * 4 + warp) * 16 * D;
  uint32_t u = 0, k = 0;
  for (int item = SINGLE ? 0 : (int)blockIdx.x; SINGLE || item < p.items; item += gridDim.x, ++k) {
    int qg0, h, row;
    locate(item, qg0, h, row);
    const int q0 = (qg0 + wg) * BQ;
    float2 qbb[6];
    if constexpr (SINGLE) {
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        qbb[i] = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * D + tig * 2) + i * 4) : make_float2(0.f, 0.f);
      }
    }
    barWait(qFull + (k & 1), (k >> 1) & 1);
    const half* Qs = reinterpret_cast<const half*>(smem + L::QGS + (k & 1) * L::QG + wg * (QKV ? 1 : 2) * KV_B);
    const int ql = warp * 16 + g;
    uint32_t qa[3][4];
    if constexpr (SINGLE) {
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int e = ks * 16 + tig * 2;
        const float2 qb0 = qbb[2 * ks], qb1 = qbb[2 * ks + 1];
        auto q2s = [&](int r, int ee, float2 qb) -> uint32_t {
          float2 f = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + ee));
          return pack2((f.x + qb.x) * qs, (f.y + qb.y) * qs);
        };
        qa[ks][0] = q2s(ql, e, qb0); qa[ks][1] = q2s(ql + 8, e, qb0);
        qa[ks][2] = q2s(ql, e + 8, qb1); qa[ks][3] = q2s(ql + 8, e + 8, qb1);
      }
    } else {
      auto q2 = [&](int r, int e) -> uint32_t {
        float2 f = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e));
        if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
        return pack2(f.x * qs, f.y * qs);
      };
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[ks][0] = q2(ql, e); qa[ks][1] = q2(ql + 8, e); qa[ks][2] = q2(ql, e + 8); qa[ks][3] = q2(ql + 8, e + 8);
      }
    }
    uint32_t ga[6], gb[6];
    auto loadGate = [&] {
#pragma unroll
      for (int et = 0; et < 6; ++et) {
        const int e = et * 8 + tig * 2;
        ga[et] = QKV ? 0u : *reinterpret_cast<const uint32_t*>(Qs + BQ * D + ql * D + e);
        gb[et] = QKV ? 0u : *reinterpret_cast<const uint32_t*>(Qs + BQ * D + (ql + 8) * D + e);
      }
    };
    if constexpr (!SINGLE) loadGate();
    if (!SINGLE && lane == 0) barArrive(qEmpty + (k & 1));
    float o0[16], o1[8];
#pragma unroll
    for (int i = 0; i < 16; ++i) o0[i] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) o1[i] = 0.f;
    float l0 = 0.f, l1 = 0.f;
    // H100A b8a9be9: 2-register packed half2 running maxima + threshold for SINGLE (zero spills at MB=4!).
    __half2 sRun = __float2half2_rn(-INFINITY), sLim{};
    __half2 hn0 = __float2half2_rn(-INFINITY), hn1 = hn0, th0{}, th1{};

    auto loadAndQK = [&](auto& S, uint32_t st, int t) {
      constexpr int keys = (int)(sizeof(S) / sizeof(S[0])) * 4;
      const uint32_t bS = st + wg * BIAS_B, kS = st + R * BIAS_B;
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
      if (keys < BK || (!SHORT_K && t == tiles - 1)) {                 // keys past n: -inf
#pragma unroll
        for (int nb = keys == 48 ? 4 : 0; nb < keys / 8; ++nb) {
          const int jg = t * BK + nb * 8 + tig * 2;
          if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
        }
      }
      fenceR(S);
      wgFence();
      const uint64_t dk64 = desc64(kS);
      if constexpr (keys == 16) {
        mmaSTail(S, qa[0], dk64);
        mmaSTail(S, qa[1], dk64 + 2ull);
        mmaSTail(S, qa[2], desc32(kS + PL32));
      } else if constexpr (keys == 32) {
        mmaSHalf(S, qa[0], dk64);
        mmaSHalf(S, qa[1], dk64 + 2ull);
        mmaSHalf(S, qa[2], desc32(kS + PL32));
      } else if constexpr (keys == 48) {
        mmaS48(S, qa[0], dk64);
        mmaS48(S, qa[1], dk64 + 2ull);
        mmaS48(S, qa[2], desc32(kS + PL32));
      } else {
        mmaS(S, qa[0], dk64);
        mmaS(S, qa[1], dk64 + 2ull);
        mmaS(S, qa[2], desc32(kS + PL32));
      }
      wgCommit();
    };
    auto softmaxAndScale = [&](auto& S, int t) {
      constexpr int keys = (int)(sizeof(S) / sizeof(S[0])) * 4;
      fenceR(S);
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      __half2 sh0, sh1;
      if constexpr (SINGLE) {
        __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        if (t == 0 || __any_sync(~0u, __hgt2_mask(both, sLim))) {
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
          if (t != 0) {
            both = __hmax2(both, sRun);
            const float c0 = exp2f(__low2float(sRun) - __low2float(both));
            const float c1 = exp2f(__high2float(sRun) - __high2float(both));
#pragma unroll
            for (int et = 0; et < 4; ++et) { o0[4 * et] *= c0; o0[4 * et + 1] *= c0; o0[4 * et + 2] *= c1; o0[4 * et + 3] *= c1; }
#pragma unroll
            for (int et = 0; et < 2; ++et) { o1[4 * et] *= c0; o1[4 * et + 1] *= c0; o1[4 * et + 2] *= c1; o1[4 * et + 3] *= c1; }
            l0 *= c0; l1 *= c1;
          }
          sRun = both;
          sLim = __halves2half2(__float2half_rd(__low2float(both) + 8.f), __float2half_rd(__high2float(both) + 8.f));
        }
        sh0 = __low2half2(sRun); sh1 = __high2half2(sRun);
      } else {
        bool fullStep = true;
        if (t > 0) fullStep = __any_sync(~0u, __hgt2_mask(x0, th0) | __hgt2_mask(x1, th1));
        if (fullStep) {
          __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
          const float t0 = __low2float(both), t1 = __high2float(both);
          float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
          if (t == 0) {
            mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1));
          } else {
            const float n0 = __half2float(__float2half(fmaxf(mx0, t0))), n1 = __half2float(__float2half(fmaxf(mx1, t1)));
            const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
            mx0 = n0; mx1 = n1;
#pragma unroll
            for (int et = 0; et < 4; ++et) { o0[4 * et] *= c0; o0[4 * et + 1] *= c0; o0[4 * et + 2] *= c1; o0[4 * et + 3] *= c1; }
#pragma unroll
            for (int et = 0; et < 2; ++et) { o1[4 * et] *= c0; o1[4 * et + 1] *= c0; o1[4 * et + 2] *= c1; o1[4 * et + 3] *= c1; }
            l0 *= c0; l1 *= c1;
          }
          th0 = __half2half2(__float2half_rd(mx0 + 8.f));
          th1 = __half2half2(__float2half_rd(mx1 + 8.f));
          hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
        }
        sh0 = hn0; sh1 = hn1;
      }
      if (p.approx && p.n >= 192) {
#pragma unroll
        for (int nb = 0; nb < keys / 8; ++nb) {
          S[2 * nb] = fl90::ex2h2Schraud(asU32(__hsub2(asH2(S[2 * nb]), sh0)));
          S[2 * nb + 1] = fl90::ex2h2Schraud(asU32(__hsub2(asH2(S[2 * nb + 1]), sh1)));
        }
      } else {
#pragma unroll
        for (int nb = 0; nb < keys / 8; ++nb) {
          S[2 * nb] = ex2h2(asU32(__hsub2(asH2(S[2 * nb]), sh0)));
          S[2 * nb + 1] = ex2h2(asU32(__hsub2(asH2(S[2 * nb + 1]), sh1)));
        }
      }
    };
    auto issuePVAndSumL = [&](auto& S, uint32_t st) {
      constexpr int keys = (int)(sizeof(S) / sizeof(S[0])) * 4;
      const uint32_t vS = st + R * BIAS_B + KV_B;
      float p0, p1;
      if constexpr (keys == 16) {
        const float2 a = __half22float2(__hadd2(asH2(S[0]), asH2(S[2])));
        const float2 b = __half22float2(__hadd2(asH2(S[1]), asH2(S[3])));
        p0 = a.x + a.y;
        p1 = b.x + b.y;
      } else if constexpr (keys == 32) {
        __half2 a0 = __hadd2(asH2(S[0]), asH2(S[2])), a1 = __hadd2(asH2(S[4]), asH2(S[6]));
        __half2 b0 = __hadd2(asH2(S[1]), asH2(S[3])), b1 = __hadd2(asH2(S[5]), asH2(S[7]));
        float2 fa = __half22float2(__hadd2(a0, a1)), fb = __half22float2(__hadd2(b0, b1));
        p0 = fa.x + fa.y;
        p1 = fb.x + fb.y;
      } else if constexpr (keys == 48) {
        __half2 a0 = __hadd2(asH2(S[0]), asH2(S[2])), a1 = __hadd2(asH2(S[4]), asH2(S[6]));
        __half2 a2 = __hadd2(asH2(S[8]), asH2(S[10]));
        __half2 b0 = __hadd2(asH2(S[1]), asH2(S[3])), b1 = __hadd2(asH2(S[5]), asH2(S[7]));
        __half2 b2 = __hadd2(asH2(S[9]), asH2(S[11]));
        float2 fa0 = __half22float2(__hadd2(a0, a1)), fa1 = __half22float2(a2);
        float2 fb0 = __half22float2(__hadd2(b0, b1)), fb1 = __half22float2(b2);
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y);
        p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      } else {
        __half2 a0 = __hadd2(asH2(S[0]), asH2(S[2])), a1 = __hadd2(asH2(S[4]), asH2(S[6]));
        __half2 a2 = __hadd2(asH2(S[8]), asH2(S[10])), a3 = __hadd2(asH2(S[12]), asH2(S[14]));
        __half2 b0 = __hadd2(asH2(S[1]), asH2(S[3])), b1 = __hadd2(asH2(S[5]), asH2(S[7]));
        __half2 b2 = __hadd2(asH2(S[9]), asH2(S[11])), b3 = __hadd2(asH2(S[13]), asH2(S[15]));
        float2 fa0 = __half22float2(__hadd2(a0, a1)), fa1 = __half22float2(__hadd2(a2, a3));
        float2 fb0 = __half22float2(__hadd2(b0, b1)), fb1 = __half22float2(__hadd2(b2, b3));
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y);
        p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      }
      fenceR(S); fenceF(o0); fenceF(o1);
      wgFence();
      const uint64_t dv64 = desc64(vS), dv32 = desc32(vS + PL32);
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        mmaO(o0,   S + 4 * kk, dv64 + (uint64_t)(kk * 64));
        mmaO16(o1, S + 4 * kk, dv32 + (uint64_t)(kk * 32));
      }
      wgCommit();
      l0 += p0;
      l1 += p1;
    };

    constexpr bool overlapTail = SHORT_K && (R == 1 || QKV || PIPE);
    const int fullTiles = SHORT_K ? (tiles - 1) : tiles;
    if constexpr (R == 1 || QKV || PIPE) {
      // Pipelined PV(t) + QK(t+1): overlaps tile t+1's bias ldmatrix + Q K^T with tile t's P V (zero C751x, zero spills)
      int sCur = u % NST;
      barWait(full + sCur, (u / NST) & 1);
      uint32_t stCur = su(smem) + sCur * L::STAGE;
      uint32_t Scur[16];
      loadAndQK(Scur, stCur, 0);
      wgWait0();
      if (spl && lane == 0) barArrive(empty + sCur);
      softmaxAndScale(Scur, 0);
      for (int t = 0; t < fullTiles; ++t, ++u) {
        if (spl) barWait(fullV + sCur, (u / NST) & 1);
        issuePVAndSumL(Scur, stCur);
        if (t + 1 < fullTiles) {
          const int sNxt = (u + 1) % NST;
          barWait(full + sNxt, ((u + 1) / NST) & 1);
          const uint32_t stNxt = su(smem) + sNxt * L::STAGE;
          uint32_t Snxt[16];
          loadAndQK(Snxt, stNxt, t + 1);
          wgWait1();
          fenceF(o0); fenceF(o1);
          if (lane == 0) barArrive((spl ? emptyV : empty) + sCur);
          wgWait0();
          if (spl && lane == 0) barArrive(empty + sNxt);
          softmaxAndScale(Snxt, t + 1);
#pragma unroll
          for (int i = 0; i < 16; ++i) { Scur[i] = Snxt[i]; }
          sCur = sNxt; stCur = stNxt;
        } else if constexpr (overlapTail) {
          const int sT = (u + 1) % NST;
          barWait(full + sT, ((u + 1) / NST) & 1);
          const uint32_t stT = su(smem) + sT * L::STAGE;
          uint32_t St[LAST_K / 4];
          loadAndQK(St, stT, fullTiles);
          wgWait1();
          fenceF(o0); fenceF(o1);
          if (lane == 0) barArrive((spl ? emptyV : empty) + sCur);
          wgWait0();
          if (spl && lane == 0) barArrive(empty + sT);
          softmaxAndScale(St, fullTiles);
          if (spl || SPLIT_V) barWait(fullV + sT, ((u + 1) / NST) & 1);
          issuePVAndSumL(St, stT);
          wgWait0();
          fenceF(o0); fenceF(o1);
          if (lane == 0) barArrive((spl ? emptyV : empty) + sT);
          ++u;
        } else {
          wgWait0();
          fenceF(o0); fenceF(o1);
          if (lane == 0) barArrive((spl ? emptyV : empty) + sCur);
        }
      }
    } else {
      for (int t = 0; t < fullTiles; ++t, ++u) {
        const int s = u % NST;
        barWait(full + s, (u / NST) & 1);
        const uint32_t st = su(smem) + s * L::STAGE;
        uint32_t S[16];
        loadAndQK(S, st, t);
        wgWait0();
        if (spl && lane == 0) barArrive(empty + s);
        softmaxAndScale(S, t);
        if (spl || SPLIT_V) barWait(fullV + s, (u / NST) & 1);
        issuePVAndSumL(S, st);
        wgWait0();
        fenceF(o0); fenceF(o1);
        if (lane == 0) barArrive((spl ? emptyV : empty) + s);
      }
    }
    if constexpr (SHORT_K && !overlapTail) {
      // Consume the same ring slot as a full tile. Omitted columns
      // have zero probability, so they contribute nothing to PV or L.
      const int s = u % NST;
      barWait(full + s, (u / NST) & 1);
      const uint32_t st = su(smem) + s * L::STAGE;
      uint32_t St[LAST_K / 4];
      loadAndQK(St, st, fullTiles);
      wgWait0();
      if (spl && lane == 0) barArrive(empty + s);
      softmaxAndScale(St, fullTiles);
      if (spl || SPLIT_V) barWait(fullV + s, (u / NST) & 1);
      issuePVAndSumL(St, st);
      wgWait0();
      fenceF(o0); fenceF(o1);
      if (lane == 0) barArrive((spl ? emptyV : empty) + s);
      ++u;
    }
    if constexpr (SINGLE && !QKV) barWait(qFull + 1, 0);
    if constexpr (SINGLE) loadGate();
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    const float inv0 = (E8 ? p.e8 : 1.f) / l0, inv1 = (E8 ? p.e8 : 1.f) / l1;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
      const float* op = et < 4 ? (o0 + 4 * et) : (o1 + 4 * (et - 4));
      auto sg = [](float v) { if constexpr (QKV) return 0.5f; float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
        continue;
      }
      *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
    }
    __syncwarp();
    if constexpr (E8) {                    // (a row is three pieces of 16 bytes)
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {     // (a row is six pieces of 16 bytes)
        const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c);
      }
    }
    __syncwarp();
    if constexpr (SINGLE) break;
  }
#endif
}

// Single-item R=2, MB=2 Hopper token attention (OPUS 2d5448d; AF3_TOK_R2=1 default, 0 off, 2 force SWZ=0, 3 force SWZ=1):
// two 64-query warpgroups share K+V TMA tiles (-40% K/V L2 traffic), splits Q (qFull+0) from G (qFull+1 overlapped behind
// K-loop), skips OOB r=1 TMA loads and exits wg=1 early when (qg0+1)*BQ >= n, aliases Ys onto dead Q SMEM, REG:96 STACK:0.
template <int NST, bool QKV = false> struct LayR2S {
  static constexpr int R = 2;
  static constexpr int STAGE = R * BIAS_B + 2 * KV_B;
  static constexpr int QG = R * KV_B;                      // Q then Gate then Ys reuse the same R*KV_B slab -> 2 CTAs fit 196 KiB carveout!
  static constexpr int QGS = NST * STAGE;
  static constexpr int BARS = QGS + QG;
  static constexpr int BYTES = BARS + (2 * NST + 3) * 8;   // 98,376 B at NST=3 (2 CTAs + 2 KB resv = 198,800 <= 200,704 B = 196 KiB)
  static constexpr int THREADS = R * 128 + 32;
};

template <int NST, bool E8, bool SHORT_K, bool SWZ, bool QKV = false>
__global__ void __launch_bounds__(2 * 128 + 32, 2) tok90R2SingleK(const __grid_constant__ Params p) {
#if LF_FL90
  using L = LayR2S<NST, QKV>;
  constexpr int R = L::R;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + 2;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  const int qg0 = 2 * (int)(SWZ ? blockIdx.z : blockIdx.x);
  const int h   = (int)(SWZ ? blockIdx.x : blockIdx.y);
  const int row = (int)(SWZ ? blockIdx.y : blockIdx.z);
  const bool live1 = (qg0 + 1) * BQ < n;
  const int nWg = live1 ? 2 : 1;
  const uint32_t stageBytes = (uint32_t)(nWg * BIAS_B + 2 * KV_B);
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n"
                 :: "l"(&p.mb), "l"(&p.mg), "l"(&p.mq32), "l"(&p.mq));
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 4 * nWg); }
    barInit(qFull, 1); barInit(qFull + 1, 1); barInit(qEmpty, 4 * nWg);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  const bool bPre = p.biasPre;
  if (bPre && wg == R && lane == 0) {
    for (int t = 0; t < NST && t < tiles; ++t) {
      barExpect(full + t, stageBytes);
      tma3(su(smem) + t * L::STAGE, &p.mb, full + t, t * BK, qg0 * BQ, h);
      if (live1) tma3(su(smem) + t * L::STAGE + BIAS_B, &p.mb, full + t, t * BK, (qg0 + 1) * BQ, h);
    }
  }
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  float2 qbb[6];
  if (wg < R && !(wg == 1 && !live1)) {
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      qbb[i] = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * D + tig * 2) + i * 4) : make_float2(0.f, 0.f);
    }
  }
  PDL_WAIT(); PDL_TRIGGER();
  if (wg == R) {
    if (lane == 0) {
      barExpect(qFull, (uint32_t)(nWg * KV_B));
      tma3(su(smem) + L::QGS, &p.mg, qFull, h * D, qg0 * BQ, row);
      if (live1) tma3(su(smem) + L::QGS + KV_B, &p.mg, qFull, h * D, (qg0 + 1) * BQ, row);
      const int gateAt = tiles > NST ? (NST - 1) : (tiles - 1);
      for (int t = 0; t < tiles; ++t) {
        const int s = t % NST;
        if (t >= NST) barWait(empty + s, ((t / NST) - 1) & 1);
        const uint32_t st = su(smem) + s * L::STAGE;
        if (!(bPre && t < NST)) {
          barExpect(full + s, stageBytes);
          tma3(st, &p.mb, full + s, t * BK, qg0 * BQ, h);
          if (live1) tma3(st + BIAS_B, &p.mb, full + s, t * BK, (qg0 + 1) * BQ, h);
        }
        tma3(st + R * BIAS_B,               &p.mq32, full + s, Wd + h * D,          t * BK, row);
        tma3(st + R * BIAS_B + PL32,        &p.mq,   full + s, Wd + h * D + 32,     t * BK, row);
        tma3(st + R * BIAS_B + KV_B,        &p.mq32, full + s, 2 * Wd + h * D,      t * BK, row);
        tma3(st + R * BIAS_B + KV_B + PL32, &p.mq,   full + s, 2 * Wd + h * D + 32, t * BK, row);
        if constexpr (!QKV) {
          if (t == gateAt) {
            barWait(qEmpty, 0);
            barExpect(qFull + 1, (uint32_t)(nWg * KV_B));
            tma3(su(smem) + L::QGS, &p.mg, qFull + 1, 3 * Wd + h * D, qg0 * BQ, row);
            if (live1) tma3(su(smem) + L::QGS + KV_B, &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 1) * BQ, row);
          }
        }
      }
    }
    return;
  }
  if (wg == 1 && !live1) return;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  const int q0 = (qg0 + wg) * BQ;
  barWait(qFull, 0);
  const half* Qs = reinterpret_cast<const half*>(smem + L::QGS + wg * KV_B);
  const uint32_t qSu = su(Qs);
  uint32_t qa[3][4];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4];
    ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    const float2 qb0 = qbb[2 * ks], qb1 = qbb[2 * ks + 1];
    auto sc2 = [&](uint32_t raw, float2 qb) -> uint32_t {
      const float2 f = __half22float2(asH2(raw));
      return pack2((f.x + qb.x) * qs, (f.y + qb.y) * qs);
    };
    qa[ks][0] = sc2(r4[0], qb0); qa[ks][1] = sc2(r4[1], qb0);
    qa[ks][2] = sc2(r4[2], qb1); qa[ks][3] = sc2(r4[3], qb1);
  }
  if constexpr (!QKV) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty);
  }
  float o0[16] = {}, o1[8] = {}, l0 = 0.f, l1 = 0.f;
  __half2 hn0 = __float2half2_rn(-INFINITY), hn1 = hn0;
  uint32_t threshold = 0u;
  auto loadAndQK = [&](auto& S, uint32_t st, int t) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    const uint32_t bS = st + wg * BIAS_B, kS = st + R * BIAS_B;
#pragma unroll
    for (int nb = 0; nb < keys / 8; nb += 2) {
      uint32_t r4[4];
      ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
    if (keys < BK || (!SHORT_K && t == tiles - 1)) {
#pragma unroll
      for (int nb = 0; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S); wgFence();
    const uint64_t dk64 = desc64(kS);
    if constexpr (keys == 16) {
      mmaSTail(S, qa[0], dk64); mmaSTail(S, qa[1], dk64 + 2ull); mmaSTail(S, qa[2], desc32(kS + PL32));
    } else {
      mmaS(S, qa[0], dk64); mmaS(S, qa[1], dk64 + 2ull); mmaS(S, qa[2], desc32(kS + PL32));
    }
    wgCommit();
  };
  auto softmaxAndScale = [&](auto& S, int t) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    fenceR(S);
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
    __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
    if (t == 0 || __any_sync(~0u, __hgt2_mask(both, asH2(threshold)))) {
      both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
      both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
      const float t0 = __low2float(both), t1 = __high2float(both);
      float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
      if (t == 0) { mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1)); }
      else {
        const float n0 = __half2float(__float2half(fmaxf(mx0, t0))), n1 = __half2float(__float2half(fmaxf(mx1, t1)));
        const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
        mx0 = n0; mx1 = n1;
#pragma unroll
        for (int et = 0; et < 4; ++et) { o0[4 * et] *= c0; o0[4 * et + 1] *= c0; o0[4 * et + 2] *= c1; o0[4 * et + 3] *= c1; }
#pragma unroll
        for (int et = 0; et < 2; ++et) { o1[4 * et] *= c0; o1[4 * et + 1] *= c0; o1[4 * et + 2] *= c1; o1[4 * et + 3] *= c1; }
        l0 *= c0; l1 *= c1;
      }
      threshold = asU32(__halves2half2(__float2half_rd(mx0 + 8.f), __float2half_rd(mx1 + 8.f)));
      hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
    }
  };
  auto issuePVAndSumL = [&](auto& S, uint32_t st) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    const uint32_t vS = st + R * BIAS_B + KV_B;
    float p0, p1;
    __half2 a[keys / 16], b[keys / 16];
    const uint64_t dv64 = desc64(vS), dv32 = desc32(vS + PL32);
    fenceF(o0); fenceF(o1);
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      auto z = S + kk * 4;
      if (p.approx) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
          z[j] = fl90::ex2h2Schraud(asU32(__hsub2(asH2(z[j]), j & 1 ? hn1 : hn0)));
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
          z[j] = ex2h2(asU32(__hsub2(asH2(z[j]), j & 1 ? hn1 : hn0)));
      }
      a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
      b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
      asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      wgFence();
      mmaO(o0, z, dv64 + (uint64_t)(kk * 64));
      mmaO16(o1, z, dv32 + (uint64_t)(kk * 32));
    }
    wgCommit();
    if constexpr (keys == 16) {
      const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
      p0 = fa.x + fa.y; p1 = fb.x + fb.y;
    } else {
      float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
      float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
      p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
    }
    l0 += p0; l1 += p1;
  };
  const int fullTiles = tiles - int(SHORT_K);
  int sCur = 0;
  barWait(full, 0);
  uint32_t stCur = su(smem);
  uint32_t Scur[16];
  loadAndQK(Scur, stCur, 0);
  wgWait0();
  softmaxAndScale(Scur, 0);
  for (int t = 0; t + 1 < fullTiles; ++t) {
    issuePVAndSumL(Scur, stCur);
    const int sNxt = (t + 1) % NST;
    barWait(full + sNxt, ((t + 1) / NST) & 1);
    const uint32_t stNxt = su(smem) + sNxt * L::STAGE;
    uint32_t Snxt[16];
    loadAndQK(Snxt, stNxt, t + 1);
    wgWait1();
    fenceF(o0); fenceF(o1);
    if (lane == 0) barArrive(empty + sCur);
    wgWait0();
    softmaxAndScale(Snxt, t + 1);
#pragma unroll
    for (int i = 0; i < 16; ++i) { Scur[i] = Snxt[i]; }
    sCur = sNxt; stCur = stNxt;
  }
  uint32_t ga[6], gb[6];
  float inv0, inv1;
  auto prepEpi = [&]() {
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    const float mult = (QKV ? 0.5f : 1.f) * (E8 ? p.e8 : 1.f);
    inv0 = mult / l0; inv1 = mult / l1;
    if constexpr (!QKV) {
      barWait(qFull + 1, 0);
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        uint32_t r4[4];
        ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
        ga[2 * ks] = r4[0]; gb[2 * ks] = r4[1]; ga[2 * ks + 1] = r4[2]; gb[2 * ks + 1] = r4[3];
      }
    }
  };
  issuePVAndSumL(Scur, stCur);
  if constexpr (SHORT_K) {
    const int s = fullTiles % NST;
    barWait(full + s, (fullTiles / NST) & 1);
    const uint32_t st = su(smem) + s * L::STAGE;
    uint32_t S[4];
    loadAndQK(S, st, fullTiles);
    wgWait0();
    fenceF(o0); fenceF(o1);
    softmaxAndScale(S, fullTiles);
    issuePVAndSumL(S, st);
    prepEpi();
    wgWait0();
    fenceF(o0); fenceF(o1);
  } else {
    prepEpi();
    wgWait0();
    fenceF(o0); fenceF(o1);
  }
  __syncwarp();
  half* Ys = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B) + (size_t)warp * 16 * D;
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    const float* op = et < 4 ? (o0 + 4 * et) : (o1 + 4 * (et - 4));
    if constexpr (QKV) {
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op[0] * inv0, op[1] * inv0);
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op[2] * inv1, op[3] * inv1);
      } else {
        const int ex = e ^ ((g & 4) << 1);
        *reinterpret_cast<half2*>(Ys + g * D + ex) = __floats2half2_rn(op[0] * inv0, op[1] * inv0);
        *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) = __floats2half2_rn(op[2] * inv1, op[3] * inv1);
      }
    } else {
      const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
      } else {
        const int ex = e ^ ((g & 4) << 1);
        *reinterpret_cast<half2*>(Ys + g * D + ex) = __floats2half2_rn(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
        *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) = __floats2half2_rn(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
      }
    }
  }
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n) {
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
      }
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
      if (i < n) {
        *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + (c ^ ((r & 4) << 1)));
      }
    }
  }
#endif
}

// One-wave R=3, MB=2 Hopper token attention for 513..528 tokens (OPUS 519e655a; AF3_TOK_R3=1 default):
// all 3 WGs (384 threads) are live consumers with no dedicated producer warp, giving 16 * 5 * 3 = 240 CTAs
// (1.05 waves on 114 SMs, 1 wave on 132 SMs vs R=2's 400 CTAs) and cutting K/V TMA traffic by 40%.
struct LayR3W {
  static constexpr int R = 3, NST = 2;
  static constexpr int STAGE = R * BIAS_B + 2 * KV_B;      // 36,864 B
  static constexpr int QG = R * KV_B;                      // 18,432 B (Q, then Gate after 7 __syncthreads, then Ys per-warp)
  static constexpr int QGS = NST * STAGE;                  // 73,728 B
  static constexpr int BARS = QGS + QG;                    // 92,160 B
  static constexpr int BYTES = BARS + 4 * 8;               // 92,192 B (x2 + 2 KB resv = 186,432 <= 200,704 B = 196 KiB carveout!)
  static constexpr int THREADS = R * 128;                  // 384
};

template <bool E8>
__global__ void __launch_bounds__(384, 2) tok90R3OneWaveK(const __grid_constant__ Params p) {
#if LF_FL90
  using L = LayR3W;
  constexpr int R = L::R, NST = L::NST, Wd = 16 * D;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* qFull = full + NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), warp = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int n = p.n, h = (int)blockIdx.x, row = (int)blockIdx.y, qg0 = 3 * (int)blockIdx.z;
  const int q0 = (qg0 + wg) * BQ;
  const bool bPre = p.biasPre;

  auto issueTile = [&](int t, bool needBias) {
    const int s = t & 1;
    const uint32_t st = su(smem) + s * L::STAGE;
    if (needBias) {
      barExpect(full + s, L::STAGE);
      tma3(st,              &p.mb, full + s, t * BK, qg0 * BQ,       h);
      tma3(st + BIAS_B,     &p.mb, full + s, t * BK, (qg0 + 1) * BQ, h);
      tma3(st + 2 * BIAS_B, &p.mb, full + s, t * BK, (qg0 + 2) * BQ, h);
    }
    tma3(st + R * BIAS_B,               &p.mq32, full + s, Wd + h * D,          t * BK, row);
    tma3(st + R * BIAS_B + PL32,        &p.mq,   full + s, Wd + h * D + 32,     t * BK, row);
    tma3(st + R * BIAS_B + KV_B,        &p.mq32, full + s, 2 * Wd + h * D,      t * BK, row);
    tma3(st + R * BIAS_B + KV_B + PL32, &p.mq,   full + s, 2 * Wd + h * D + 32, t * BK, row);
  };

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n"
                 :: "l"(&p.mb), "l"(&p.mg), "l"(&p.mq32), "l"(&p.mq));
    barInit(full, 1); barInit(full + 1, 1);
    barInit(qFull, 1); barInit(qFull + 1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (bPre) {
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const uint32_t st = su(smem) + t * L::STAGE;
        barExpect(full + t, L::STAGE);
        tma3(st,              &p.mb, full + t, t * BK, qg0 * BQ,       h);
        tma3(st + BIAS_B,     &p.mb, full + t, t * BK, (qg0 + 1) * BQ, h);
        tma3(st + 2 * BIAS_B, &p.mb, full + t, t * BK, (qg0 + 2) * BQ, h);
      }
    }
  }
  __syncthreads();
  float2 qbb[6];
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    qbb[i] = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * D + tig * 2) + i * 4) : make_float2(0.f, 0.f);
  }
  PDL_WAIT(); PDL_TRIGGER();
  if (tid == 0) {
    barExpect(qFull, (uint32_t)(R * KV_B));
    tma3(su(smem) + L::QGS,            &p.mg, qFull, h * D, qg0 * BQ,       row);
    tma3(su(smem) + L::QGS + KV_B,     &p.mg, qFull, h * D, (qg0 + 1) * BQ, row);
    tma3(su(smem) + L::QGS + 2 * KV_B, &p.mg, qFull, h * D, (qg0 + 2) * BQ, row);
    issueTile(0, !bPre);
    issueTile(1, !bPre);
  }

  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  barWait(qFull, 0);
  const uint32_t qSu = su(smem) + (uint32_t)(L::QGS + wg * KV_B);
  uint32_t qa[3][4];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4];
    ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    const float2 qb0 = qbb[2 * ks], qb1 = qbb[2 * ks + 1];
    auto sc2 = [&](uint32_t raw, float2 qb) -> uint32_t {
      const float2 f = __half22float2(asH2(raw));
      return pack2((f.x + qb.x) * qs, (f.y + qb.y) * qs);
    };
    qa[ks][0] = sc2(r4[0], qb0); qa[ks][1] = sc2(r4[1], qb0);
    qa[ks][2] = sc2(r4[2], qb1); qa[ks][3] = sc2(r4[3], qb1);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

  float o0[16], o1[8];
#pragma unroll
  for (int i = 0; i < 16; ++i) o0[i] = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) o1[i] = 0.f;
  float l0 = 0.f, l1 = 0.f;
  __half2 hn0 = __float2half2_rn(-INFINITY), hn1 = hn0;
  uint32_t threshold = 0u;

  auto loadAndQK = [&](auto& S, uint32_t st, int t) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    const uint32_t bS = st + wg * BIAS_B, kS = st + R * BIAS_B;
#pragma unroll
    for (int nb = 0; nb < keys / 8; nb += 2) {
      uint32_t r4[4];
      ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
    if constexpr (keys < BK) {
#pragma unroll
      for (int nb = 0; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S); wgFence();
    const uint64_t dk64 = desc64(kS);
    if constexpr (keys == 16) {
      mmaSTail(S, qa[0], dk64); mmaSTail(S, qa[1], dk64 + 2ull); mmaSTail(S, qa[2], desc32(kS + PL32));
    } else {
      mmaS(S, qa[0], dk64); mmaS(S, qa[1], dk64 + 2ull); mmaS(S, qa[2], desc32(kS + PL32));
    }
    wgCommit();
  };
  auto softmaxAndScale = [&](auto& S, int t) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    fenceR(S);
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
    __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
    if (t == 0 || __any_sync(~0u, __hgt2_mask(both, asH2(threshold)))) {
      both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
      both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
      const float t0 = __low2float(both), t1 = __high2float(both);
      float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
      if (t == 0) { mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1)); }
      else {
        const float n0 = __half2float(__float2half(fmaxf(mx0, t0))), n1 = __half2float(__float2half(fmaxf(mx1, t1)));
        const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
        mx0 = n0; mx1 = n1;
#pragma unroll
        for (int et = 0; et < 4; ++et) { o0[4 * et] *= c0; o0[4 * et + 1] *= c0; o0[4 * et + 2] *= c1; o0[4 * et + 3] *= c1; }
#pragma unroll
        for (int et = 0; et < 2; ++et) { o1[4 * et] *= c0; o1[4 * et + 1] *= c0; o1[4 * et + 2] *= c1; o1[4 * et + 3] *= c1; }
        l0 *= c0; l1 *= c1;
      }
      threshold = asU32(__halves2half2(__float2half_rd(mx0 + 8.f), __float2half_rd(mx1 + 8.f)));
      hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
    }
  };
  auto issuePVAndSumL = [&](auto& S, uint32_t st) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    const uint32_t vS = st + R * BIAS_B + KV_B;
    float p0, p1;
    __half2 a[keys / 16], b[keys / 16];
    const uint64_t dv64 = desc64(vS), dv32 = desc32(vS + PL32);
    fenceF(o0); fenceF(o1);
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      auto z = S + kk * 4;
      if (p.approx) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
          z[j] = fl90::ex2h2Schraud(asU32(__hsub2(asH2(z[j]), j & 1 ? hn1 : hn0)));
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
          z[j] = ex2h2(asU32(__hsub2(asH2(z[j]), j & 1 ? hn1 : hn0)));
      }
      a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
      b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
      asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      wgFence();
      mmaO(o0, z, dv64 + (uint64_t)(kk * 64));
      mmaO16(o1, z, dv32 + (uint64_t)(kk * 32));
    }
    wgCommit();
    if constexpr (keys == 16) {
      const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
      p0 = fa.x + fa.y; p1 = fb.x + fb.y;
    } else {
      float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
      float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
      p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
    }
    l0 += p0; l1 += p1;
  };

  barWait(full, 0);
  uint32_t Scur[16];
  loadAndQK(Scur, su(smem), 0);
  wgWait0();
  softmaxAndScale(Scur, 0);
  uint32_t stCur = su(smem);
#pragma unroll 1
  for (int t = 0; t < 7; ++t) {
    issuePVAndSumL(Scur, stCur);
    wgWait0();
    fenceF(o0); fenceF(o1);
    __syncthreads();
    if (tid == 0) issueTile(t + 2, true);
    const int sNxt = (t + 1) & 1;
    barWait(full + sNxt, ((t + 1) >> 1) & 1);
    stCur = su(smem) + sNxt * L::STAGE;
    loadAndQK(Scur, stCur, t + 1);
    wgWait0();
    softmaxAndScale(Scur, t + 1);
  }
  if (tid == 0) {
    barExpect(qFull + 1, (uint32_t)(R * KV_B));
    tma3(su(smem) + L::QGS,            &p.mg, qFull + 1, 3 * Wd + h * D, qg0 * BQ,       row);
    tma3(su(smem) + L::QGS + KV_B,     &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 1) * BQ, row);
    tma3(su(smem) + L::QGS + 2 * KV_B, &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 2) * BQ, row);
  }
  issuePVAndSumL(Scur, stCur);
  wgWait0();
  fenceF(o0); fenceF(o1);
  barWait(full, 0);
  uint32_t ga[6], gb[6];
  float inv0, inv1;
  {
    uint32_t S[4];
    loadAndQK(S, su(smem), 8);
    wgWait0();
    softmaxAndScale(S, 8);
    issuePVAndSumL(S, su(smem));
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    inv0 = (E8 ? p.e8 : 1.f) / l0; inv1 = (E8 ? p.e8 : 1.f) / l1;
    barWait(qFull + 1, 0);
#pragma unroll
    for (int ks = 0; ks < 3; ++ks) {
      uint32_t r4[4];
      ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
      ga[2 * ks] = r4[0]; gb[2 * ks] = r4[1]; ga[2 * ks + 1] = r4[2]; gb[2 * ks + 1] = r4[3];
    }
    wgWait0();
    fenceF(o0); fenceF(o1);
  }
  __syncwarp();
  half* Ys = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B) + (size_t)warp * 16 * D;
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
    const float* op = et < 4 ? (o0 + 4 * et) : (o1 + 4 * (et - 4));
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
    if constexpr (E8) {
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
    } else {
      const int ex = e ^ ((g & 4) << 1);
      *reinterpret_cast<half2*>(Ys + g * D + ex) = __floats2half2_rn(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) = __floats2half2_rn(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
    }
  }
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + (c ^ ((r & 4) << 1)));
    }
  }
#endif
}

inline void runR3OneWave(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  using L = LayR3W;
  static_assert(L::BYTES * 2 <= 232448, "tok90R3OneWave shared memory");
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "tok90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  Params p;
  const uint64_t pitch = 4 * W;
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  p.mq32 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
  p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  p.mg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                    { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.out = out; p.qBias = qBias; p.outRowStride = (size_t)n * W; p.outPosStride = W;
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.e8 = TOK90_E8; p.approx = tokApproxOn(); TOK90_RAN = true;
  p.splitRel = false;
  p.approx = tokApproxOn();
  static const bool biasPre = !(getenv("AF3_TOK_BPRE") && !atoi(getenv("AF3_TOK_BPRE")));
  p.biasPre = biasPre && TOK90_BIASPRE;
  const dim3 grid((unsigned)heads, (unsigned)rows, 3u);
  if (p.e8 > 0.f) {
    static LF_TLS bool ready = false;
    if (!ready) { CK(cudaFuncSetAttribute(tok90R3OneWaveK<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
    pdlLaunch(tok90R3OneWaveK<true>, grid, dim3(L::THREADS), (size_t)L::BYTES, p);
  } else {
    static LF_TLS bool ready = false;
    if (!ready) { CK(cudaFuncSetAttribute(tok90R3OneWaveK<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
    pdlLaunch(tok90R3OneWaveK<false>, grid, dim3(L::THREADS), (size_t)L::BYTES, p);
  }
}

template <int NST, bool SWZ, bool QKV = false>
inline void runR2Single(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  using L = LayR2S<NST, QKV>;
  static_assert(L::BYTES * 2 <= 232448, "tok90R2Single shared memory");
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "tok90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  Params p;
  const uint64_t pitch = (QKV ? 3 : 4) * W;
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  p.mq32 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
  p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  p.mg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                    { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.out = out; p.qBias = qBias; p.outRowStride = (size_t)n * W; p.outPosStride = W;
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.e8 = TOK90_E8; p.approx = tokApproxOn(); TOK90_RAN = true;
  p.splitRel = false;
  p.approx = tokApproxOn();
  static const bool biasPre = !(getenv("AF3_TOK_BPRE") && !atoi(getenv("AF3_TOK_BPRE")));
  p.biasPre = biasPre && TOK90_BIASPRE;
  const int QT = (n + BQ - 1) / BQ, QGN = (QT + 1) / 2;
  p.items = (int)((size_t)QGN * heads * rows);
  const dim3 grid = SWZ ? dim3((unsigned)heads, (unsigned)rows, (unsigned)QGN)
                        : dim3((unsigned)QGN, (unsigned)heads, (unsigned)rows);
  auto launch = [&](auto e8Tag) {
    constexpr bool E8 = decltype(e8Tag)::value;
    auto go = [&](auto tail) {
      auto kernel = tok90R2SingleK<NST, E8, decltype(tail)::value, SWZ, QKV>;
      static LF_TLS bool ready = false;
      if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
      pdlLaunch(kernel, grid, dim3(L::THREADS), (size_t)L::BYTES, p);
    };
    if (n >= 128 && (n - 1) % BK < 16) go(std::true_type{});
    else go(std::false_type{});
  };
  if (p.e8 > 0.f) launch(std::true_type{});
  else launch(std::false_type{});
}

template <int R, int NST, int MB, bool QKV = false>
void runR(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  constexpr bool SINGLE = MB >= 3;
  using L = Lay<R, NST, QKV, SINGLE>;
  static_assert(L::BYTES * MB <= 232448, "tok90 shared memory");
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "tok90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute((tok90K<R, NST, MB, false, QKV>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); attr = true; }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  Params p;
  const uint64_t pitch = (QKV ? 3 : 4) * W;
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  p.mq32 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
  p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  p.mg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                    { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.out = out; p.qBias = qBias; p.outRowStride = (size_t)n * W; p.outPosStride = W;
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.e8 = TOK90_E8; p.approx = tokApproxOn(); TOK90_RAN = true;
  static const int splitRel = getenv("AF3_TOK_SPLIT") ? atoi(getenv("AF3_TOK_SPLIT")) : 2;
  p.splitRel = splitRel >= 2 || (splitRel == 1 && TOK90_E8 > 0.f);
  p.approx = tokApproxOn();
  static const bool biasPre = !(getenv("AF3_TOK_BPRE") && !atoi(getenv("AF3_TOK_BPRE")));
  p.biasPre = biasPre && TOK90_BIASPRE;
  const int QT = (n + BQ - 1) / BQ, QGN = (QT + R - 1) / R;
  p.items = (int)((size_t)QGN * heads * rows);
  static const bool headOuter = !(getenv("AF3_TOK_HORDER") && !atoi(getenv("AF3_TOK_HORDER")));
  p.headOuter = headOuter && !SINGLE && rows > 1;
  auto launch = [&](auto e8Tag, auto pipeTag, unsigned grid) {
    constexpr bool E8 = decltype(e8Tag)::value, PIPE = decltype(pipeTag)::value;
    auto dispatch = [&](auto tail, auto samplesFirst) {
      constexpr bool SF = decltype(samplesFirst)::value;
      const dim3 gr = !SINGLE ? dim3(grid)
                              : (SF ? dim3((unsigned)rows, (unsigned)QGN, (unsigned)heads)
                                    : dim3((unsigned)QGN, (unsigned)heads, (unsigned)rows));
      auto kernel = tok90K<R, NST, MB, E8, QKV, PIPE, decltype(tail)::value, SF>;
      static LF_TLS bool ready = false;
      if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
      if (rows * (size_t)n <= 1536) pdlLaunch(kernel, gr, dim3(L::THREADS), (size_t)L::BYTES, p);
      else kernel<<<gr, L::THREADS, L::BYTES, STREAM>>>(p);
    };
    auto go = [&](auto tail) {
      if constexpr (R == 2 || MB == 3) {
        if (sms == 114 && rows == 5 && heads == 16 && n >= 385)
          return dispatch(tail, std::true_type{});
      }
      dispatch(tail, std::false_type{});
    };
    if (shortTail(sms) && n >= 128) {
      const int last = (n - 1) % BK + 1;
      if (last <= 16) return go(std::integral_constant<int, 16>{});
      if constexpr (!QKV && MB != 2) {
        if (last <= 32 && rows == 5 && heads == 16) return go(std::integral_constant<int, 32>{});
        if (last <= 48 && rows == 5 && heads == 16) return go(std::integral_constant<int, 48>{});
      }
    }
    go(std::integral_constant<int, BK>{});
  };
  if (SINGLE && p.e8 > 0.f) { launch(std::true_type{}, std::false_type{}, (unsigned)p.items); return; }
  if (!SINGLE && p.e8 > 0.f) {
    if constexpr (R == 2 && !QKV) {
      if (sms == 114 && rows == 5 && n >= 321) { launch(std::true_type{}, std::true_type{}, (unsigned)std::min(p.items, sms * MB)); return; }
    }
    launch(std::true_type{}, std::false_type{}, (unsigned)std::min(p.items, sms * MB));
    return;
  }
  if constexpr (R == 2 && !QKV) {
    if (sms == 114 && rows == 5 && heads == 16 && n >= 385) { launch(std::false_type{}, std::true_type{}, (unsigned)std::min(p.items, sms * MB)); return; }
  }
  launch(std::false_type{}, std::false_type{}, (unsigned)(SINGLE ? p.items : std::min(p.items, sms * MB)));
}
// the shipped forms, by test_tok90 on a GH200 (us a call over 24 back to back, against flashGridHalf's 64-key form; one sample):
// one query tile a block and two blocks an SM - 256 tokens 6.0 / 9.1, 384 7.5 / 11.7, 512 8.8 / 13.9, 768 13.8 / 23.8,
// 1,024 17.9 / 30.1 - and from 896 tokens, or past four work items an SM, two query tiles a block (1,024: 17.0; five samples at
// 512 27.2 / 39.3, at 1,024 77.2 / 118.7). Four tiles a block were behind at every length (1,024: 26.9), one block an SM of one
// tile level to 512 and behind from 768 (20.1). relRMS from an f32 reference 5.5e-4 against 3.7e-4: the scores are f16 here.
// 4-WG/5-WG Multi-Sample Shared-Bias Token Attention + Odd-QT Wave Packing (OPUS f2c31a65):
template <bool PIPE = false>
struct Lay2x2 {
  static constexpr int NST = 4;
  static constexpr int STAGE = 4 * BIAS_B + 2 * KV_B;          // 44 KiB (holds either 2 bias + 2 KV = 40 KiB, or 4 bias + 1 KV = 44 KiB)
  static constexpr int QG = 4 * 2 * KV_B;                      // 48 KiB (1 slot; reused for YS = 24 KiB after barrier.cta.sync 1, 512)
  static constexpr int QGS = NST * STAGE;
  static constexpr int BARS = QGS + QG;
  static constexpr int BYTES = BARS + (2 * NST + 2) * 8 + 1024;
  static constexpr int THREADS = PIPE ? (4 * 128 + 128) : (4 * 128 + 32); // 640 thr (32/112 setmaxnreg) for PIPE, 544 thr otherwise
};
static_assert(Lay2x2<false>::BYTES <= 232448, "tok90_2x2K shared memory");
static_assert(Lay2x2<true>::BYTES <= 232448, "tok90_2x2K PIPE shared memory");

template <bool H> struct TokPvAcc { float o0[16]; float o1[8]; };
template <> struct TokPvAcc<true> { uint32_t o0[8]; uint32_t o1[4]; };

#if LF_FL90
FL90_DEVI void mmaO_H(uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaO16_H(uint32_t (&d)[4], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f16.f16.f16 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
template <int EXP_FMA, int J>
FL90_DEVI uint32_t tokEvalExp(uint32_t d, int kk) {
  (void)kk;
  if constexpr (EXP_FMA == 0) return ex2h2(d);
  else if constexpr (EXP_FMA == 18) return fl90::ex2h2Schraud2(d);
  else if constexpr (EXP_FMA == 17) return fl90::ex2h2Schraud(d);
  else if constexpr (EXP_FMA == 16) {
    if constexpr (J == 1 || J == 2) return fl90::ex2h2Quad8(d);
    else return ex2h2(d);
  } else if constexpr (EXP_FMA == 14) {
    if constexpr (J == 1) return ((kk & 1) || !(kk & 2)) ? fl90::ex2h2Quad8(d) : ex2h2(d);
    else if constexpr (J == 2) return ((kk & 1) || (kk & 2)) ? fl90::ex2h2Quad8(d) : ex2h2(d);
    else return ex2h2(d);
  } else {
    return ex2h2(d);
  }
}
#endif

#ifdef TOK_HACC_AUDIT
__device__ uint32_t TOK_AUDIT_MAXO = 0;
__device__ uint32_t TOK_AUDIT_MAXL = 0;
__device__ unsigned long long TOK_AUDIT_NONFIN = 0;
__device__ unsigned long long TOK_AUDIT_TILES = 0;
static void dumpTokAudit() {
  uint32_t mo = 0, ml = 0; unsigned long long nf = 0, tl = 0;
  cudaMemcpyFromSymbol(&mo, TOK_AUDIT_MAXO, sizeof(mo));
  cudaMemcpyFromSymbol(&ml, TOK_AUDIT_MAXL, sizeof(ml));
  cudaMemcpyFromSymbol(&nf, TOK_AUDIT_NONFIN, sizeof(nf));
  cudaMemcpyFromSymbol(&tl, TOK_AUDIT_TILES, sizeof(tl));
  float fmo, fml; memcpy(&fmo, &mo, 4); memcpy(&fml, &ml, 4);
  fprintf(stderr, "[TOK_HACC_AUDIT] tiles=%llu nonfinite=%llu max|O|=%.2f max(l)=%.2f\n", tl, nf, fmo, fml);
}
#endif

template <bool E8 = false, int LAST_W = 64, bool PEAKS = true, bool DOKK = true, bool PIPE = false, bool EREL = false, bool HACC_PV = false, int EXP_FMA = 0>
__global__ void __launch_bounds__(Lay2x2<PIPE>::THREADS, 1) tok90_2x2K(const __grid_constant__ Params p) {
#if LF_FL90
  using L = Lay2x2<PIPE>;
  constexpr int NST = L::NST;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_2x2K LAST_W");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, QGN2 = (QT + 1) / 2, QGN4 = (QT + 3) / 4;
  const int QGP = QT / 2;
  const bool has2H = p.pack && ((QT & 3) == 1);
  const int QGQ = p.pack ? (has2H ? (QT / 4) : QGN4) : QGN4;
  const int regPerH = p.pack ? (2 * QGP + QGQ) : (2 * QGN2 + QGN4);
  const int nReg = p.pack ? (p.heads * regPerH) : p.items;
  int pd = (int)blockIdx.x - p.packFirst;
  if (pd < 0) pd += (int)gridDim.x;
  const bool uses4x1 = p.pack && pd < p.heads;
  const int nst = uses4x1 ? 3 : NST;
  const uint32_t stageB = uses4x1 ? (uint32_t)(BIAS_B + 8 * KV_B) : (uint32_t)L::STAGE; // 56 KiB x 3 = 168 KiB <= 176 KiB = 4 x 44 KiB
  const uint32_t stageD = stageB >> 4;
  const int tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    barInit(qFull, 1); barInit(qEmpty, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 4) {
    if constexpr (PIPE) { asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory"); }
    if ((tid & 127) == 0) {
      uint32_t u = 0, k = 0, pph = 0, pStOff = 0;
      int ps = 0;
      auto advP = [&]() {
        ++u;
        if (++ps == nst) { ps = 0; pph ^= 1u; pStOff = 0u; }
        else pStOff += stageB;
      };
      for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
        if (k > 0) barWait(qEmpty, (k - 1) & 1);
        const uint32_t qg = su(smem) + L::QGS;
        if (item < nReg) {
          const int h = item / regPerH, loc = item - h * regPerH;
          const int pairLim = p.pack ? (2 * QGP) : (2 * QGN2);
          const int qgn2 = p.pack ? QGP : QGN2;
          const bool isQuad = loc >= pairLim;
          barExpect(qFull, L::QG);
          if (!isQuad) {
            const int sp = loc / qgn2, qg0 = (loc - sp * qgn2) * 2;
            const int r0 = sp * 2, r1 = r0 + 1;
            tma3(qg + 0 * KV_B, &p.mg, qFull, h * D,          (qg0 + 0) * BQ, r0);
            tma3(qg + 1 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qg0 + 0) * BQ, r0);
            tma3(qg + 2 * KV_B, &p.mg, qFull, h * D,          (qg0 + 1) * BQ, r0);
            tma3(qg + 3 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qg0 + 1) * BQ, r0);
            tma3(qg + 4 * KV_B, &p.mg, qFull, h * D,          (qg0 + 0) * BQ, r1);
            tma3(qg + 5 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qg0 + 0) * BQ, r1);
            tma3(qg + 6 * KV_B, &p.mg, qFull, h * D,          (qg0 + 1) * BQ, r1);
            tma3(qg + 7 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qg0 + 1) * BQ, r1);
            for (int t = 0; t < tiles; ++t) {
              if (u >= (uint32_t)nst) barWait(empty + ps, pph ^ 1u);
              const uint32_t st = su(smem) + pStOff;
              barExpect(full + ps, 2 * BIAS_B + 4 * KV_B);
              tma3(st + 0 * BIAS_B,                    &p.mb,   full + ps, t * BK,          (qg0 + 0) * BQ, h);
              tma3(st + 1 * BIAS_B,                    &p.mb,   full + ps, t * BK,          (qg0 + 1) * BQ, h);
              tma3(st + 2 * BIAS_B + 0 * KV_B,         &p.mq32, full + ps, Wd + h * D,      t * BK,         r0);
              tma3(st + 2 * BIAS_B + 0 * KV_B + PL32,  &p.mq,   full + ps, Wd + h * D + 32, t * BK,         r0);
              tma3(st + 2 * BIAS_B + 1 * KV_B,         &p.mq32, full + ps, 2*Wd + h * D,    t * BK,         r0);
              tma3(st + 2 * BIAS_B + 1 * KV_B + PL32,  &p.mq,   full + ps, 2*Wd + h * D+32, t * BK,         r0);
              tma3(st + 2 * BIAS_B + 2 * KV_B,         &p.mq32, full + ps, Wd + h * D,      t * BK,         r1);
              tma3(st + 2 * BIAS_B + 2 * KV_B + PL32,  &p.mq,   full + ps, Wd + h * D + 32, t * BK,         r1);
              tma3(st + 2 * BIAS_B + 3 * KV_B,         &p.mq32, full + ps, 2*Wd + h * D,    t * BK,         r1);
              tma3(st + 2 * BIAS_B + 3 * KV_B + PL32,  &p.mq,   full + ps, 2*Wd + h * D+32, t * BK,         r1);
              advP();
            }
          } else {
            const int qg0 = (loc - pairLim) * 4;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              tma3(qg + (2 * r + 0) * KV_B, &p.mg, qFull, h * D,          (qg0 + r) * BQ, 4);
              tma3(qg + (2 * r + 1) * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qg0 + r) * BQ, 4);
            }
            for (int t = 0; t < tiles; ++t) {
              if (u >= (uint32_t)nst) barWait(empty + ps, pph ^ 1u);
              const uint32_t st = su(smem) + pStOff;
              barExpect(full + ps, 4 * BIAS_B + 2 * KV_B);
#pragma unroll
              for (int r = 0; r < 4; ++r) tma3(st + r * BIAS_B, &p.mb, full + ps, t * BK, (qg0 + r) * BQ, h);
              tma3(st + 4 * BIAS_B,               &p.mq32, full + ps, Wd + h * D,      t * BK, 4);
              tma3(st + 4 * BIAS_B + PL32,        &p.mq,   full + ps, Wd + h * D + 32, t * BK, 4);
              tma3(st + 4 * BIAS_B + KV_B,        &p.mq32, full + ps, 2*Wd + h * D,    t * BK, 4);
              tma3(st + 4 * BIAS_B + KV_B + PL32, &p.mq,   full + ps, 2*Wd + h * D+32, t * BK, 4);
              advP();
            }
          }
        } else if (item < nReg + p.heads) {
          // Board #72/#73: 4 samples (0..3) x final query tile (QT-1), sharing 1 bias (56 KiB/stage, nst=3).
          const int h = item - nReg, qtLast = QT - 1;
          barExpect(qFull, L::QG);
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            tma3(qg + (2 * r + 0) * KV_B, &p.mg, qFull, h * D,          qtLast * BQ, r);
            tma3(qg + (2 * r + 1) * KV_B, &p.mg, qFull, 3 * Wd + h * D, qtLast * BQ, r);
          }
          for (int t = 0; t < tiles; ++t) {
            if (u >= (uint32_t)nst) barWait(empty + ps, pph ^ 1u);
            const uint32_t st = su(smem) + pStOff;
            barExpect(full + ps, BIAS_B + 8 * KV_B);
            tma3(st, &p.mb, full + ps, t * BK, qtLast * BQ, h);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              tma3(st + BIAS_B + (2 * r + 0) * KV_B,        &p.mq32, full + ps, Wd + h * D,      t * BK, r);
              tma3(st + BIAS_B + (2 * r + 0) * KV_B + PL32, &p.mq,   full + ps, Wd + h * D + 32, t * BK, r);
              tma3(st + BIAS_B + (2 * r + 1) * KV_B,        &p.mq32, full + ps, 2*Wd + h * D,    t * BK, r);
              tma3(st + BIAS_B + (2 * r + 1) * KV_B + PL32, &p.mq,   full + ps, 2*Wd + h * D+32, t * BK, r);
            }
            advP();
          }
        } else {
          // Board #74: sample 4 x final query tile (QT-1) pairing adjacent heads (h0, h0+1) (40 KiB/stage, 2 live WGs).
          const int h0 = (item - nReg - p.heads) * 2, h1 = h0 + 1, qtLast = QT - 1;
          barExpect(qFull, 4 * KV_B);
          tma3(qg + 0 * KV_B, &p.mg, qFull, h0 * D,          qtLast * BQ, 4);
          tma3(qg + 1 * KV_B, &p.mg, qFull, 3 * Wd + h0 * D, qtLast * BQ, 4);
          tma3(qg + 2 * KV_B, &p.mg, qFull, h1 * D,          qtLast * BQ, 4);
          tma3(qg + 3 * KV_B, &p.mg, qFull, 3 * Wd + h1 * D, qtLast * BQ, 4);
          for (int t = 0; t < tiles; ++t) {
            if (u >= (uint32_t)nst) barWait(empty + ps, pph ^ 1u);
            const uint32_t st = su(smem) + pStOff;
            barExpect(full + ps, 2 * BIAS_B + 4 * KV_B);
            tma3(st + 0 * BIAS_B,                    &p.mb,   full + ps, t * BK,           qtLast * BQ, h0);
            tma3(st + 1 * BIAS_B,                    &p.mb,   full + ps, t * BK,           qtLast * BQ, h1);
            tma3(st + 2 * BIAS_B + 0 * KV_B,         &p.mq32, full + ps, Wd + h0 * D,      t * BK,      4);
            tma3(st + 2 * BIAS_B + 0 * KV_B + PL32,  &p.mq,   full + ps, Wd + h0 * D + 32, t * BK,      4);
            tma3(st + 2 * BIAS_B + 1 * KV_B,         &p.mq32, full + ps, 2*Wd + h0 * D,    t * BK,      4);
            tma3(st + 2 * BIAS_B + 1 * KV_B + PL32,  &p.mq,   full + ps, 2*Wd + h0 * D+32, t * BK,      4);
            tma3(st + 2 * BIAS_B + 2 * KV_B,         &p.mq32, full + ps, Wd + h1 * D,      t * BK,      4);
            tma3(st + 2 * BIAS_B + 2 * KV_B + PL32,  &p.mq,   full + ps, Wd + h1 * D + 32, t * BK,      4);
            tma3(st + 2 * BIAS_B + 3 * KV_B,         &p.mq32, full + ps, 2*Wd + h1 * D,    t * BK,      4);
            tma3(st + 2 * BIAS_B + 3 * KV_B + PL32,  &p.mq,   full + ps, 2*Wd + h1 * D+32, t * BK,      4);
            advP();
          }
        }
      }
    }
    return;
  }

  if constexpr (PIPE) { asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory"); }
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  half* Ys = reinterpret_cast<half*>(smem + L::QGS) + (size_t)(wg * 4 + warp) * 16 * D;
  int cs = 0; uint32_t cph = 0, cStOff = 0, cSD = 0, k = 0;
  auto advC = [&](int& s, uint32_t& ph, uint32_t& so, uint32_t& sd) {
    if (++s == nst) { s = 0; ph ^= 1u; so = 0u; sd = 0u; }
    else { so += stageB; sd += stageD; }
  };
  for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
    const bool is4x1 = p.pack && item >= nReg && item < nReg + p.heads;
    const bool is2H  = p.pack && item >= nReg + p.heads;
    int h, row, qt;
    bool isQuad = false;
    if (!is4x1 && !is2H) {
      h = item / regPerH;
      const int loc = item - h * regPerH;
      const int pairLim = p.pack ? (2 * QGP) : (2 * QGN2);
      const int qgn2 = p.pack ? QGP : QGN2;
      isQuad = loc >= pairLim;
      const int sp = isQuad ? 0 : (loc / qgn2);
      row = isQuad ? 4 : (sp * 2 + (wg >> 1));
      qt = isQuad ? ((loc - pairLim) * 4 + wg) : ((loc - sp * qgn2) * 2 + (wg & 1));
    } else if (is4x1) {
      h = item - nReg; row = wg; qt = QT - 1;
    } else {
      h = (item - nReg - p.heads) * 2 + (wg & 1); row = 4; qt = QT - 1;
    }
    const int q0 = qt * BQ;
    const bool active = is2H ? (wg < 2) : (q0 < n);

    barWait(qFull, k & 1);
    const half* Qs = reinterpret_cast<const half*>(smem + L::QGS + wg * 2 * KV_B);
    const int ql = warp * 16 + g;
    auto q2 = [&](int r, int e) -> uint32_t {
      float2 f = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e));
      if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
      return pack2(f.x * qs, f.y * qs);
    };
    uint32_t qa[3][4];
    uint32_t ga[6], gb[6];
    if (active) {
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[ks][0] = q2(ql, e); qa[ks][1] = q2(ql + 8, e); qa[ks][2] = q2(ql, e + 8); qa[ks][3] = q2(ql + 8, e + 8);
      }
#pragma unroll
      for (int et = 0; et < 6; ++et) {
        const int e = et * 8 + tig * 2;
        ga[et] = *reinterpret_cast<const uint32_t*>(Qs + BQ * D + ql * D + e);
        gb[et] = *reinterpret_cast<const uint32_t*>(Qs + BQ * D + (ql + 8) * D + e);
      }
    }
    asm volatile("barrier.cta.sync 1, 512;\n" ::: "memory");

    if (!active) {
      for (int t = 0; t < tiles; ++t) {
        barWait(full + cs, cph);
        if (lane == 0) barArrive(empty + cs);
        advC(cs, cph, cStOff, cSD);
      }
      if (lane == 0) barArrive(qEmpty);
      continue;
    }

    const uint32_t bOffStage = is4x1 ? 0u : is2H ? (uint32_t)(wg * BIAS_B)
                                                 : (uint32_t)((isQuad ? wg : (wg & 1)) * BIAS_B);
    const uint32_t kOffStage = is4x1 ? (uint32_t)(BIAS_B + wg * 2 * KV_B)
                             : is2H  ? (uint32_t)(2 * BIAS_B + wg * 2 * KV_B)
                                     : (uint32_t)(isQuad ? (4 * BIAS_B) : (2 * BIAS_B + (wg >> 1) * 2 * KV_B));
    const uint32_t k0Base = __shfl_sync(~0u, su(smem) + kOffStage, 0);
    const uint32_t v0Base = k0Base + KV_B;
    const uint32_t kd64_0 = (uint32_t)desc64(k0Base), kd32_0 = (uint32_t)desc32(k0Base + PL32);
    const uint32_t vd64_0 = (uint32_t)desc64(v0Base), vd32_0 = (uint32_t)desc32(v0Base + PL32);
    constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
    constexpr uint64_t D32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
    TokPvAcc<HACC_PV> acc{};
    auto fenceO = [&]() {
      if constexpr (HACC_PV) { fenceR(acc.o0); fenceR(acc.o1); }
      else { fenceF(acc.o0); fenceF(acc.o1); }
    };
    float l0 = 0.f, l1 = 0.f;
    __half2 hn0 = __float2half2_rn(-INFINITY), hn1 = hn0, th0{}, th1{};
    __half2 peaks = __float2half2_rn(-INFINITY), threshold{};

    auto loadQK = [&](int t, int s, uint32_t ph, uint32_t stOff, uint32_t sD, auto& S, auto keysTag, auto lastTag) {
      constexpr int keys = decltype(keysTag)::value;
      constexpr int LAST_M = decltype(lastTag)::value;
      barWait(full + s, ph);
      const uint32_t bS = su(smem) + stOff + bOffStage;
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
      if constexpr (LAST_M == 1) {
        constexpr int firstMask = keys / 8 - 2;
#pragma unroll
        for (int nb = firstMask; nb < keys / 8; ++nb) {
          const int jg = t * BK + nb * 8 + tig * 2;
          if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
        }
      }
      fenceR(S);
      wgFence();
      const uint32_t k64Lo = kd64_0 + sD;
      const uint64_t dk0 = D64_HI | (uint64_t)k64Lo, dk1 = D64_HI | (uint64_t)(k64Lo + 2u);
      const uint64_t dk2 = D32_HI | (uint64_t)(kd32_0 + sD);
      if constexpr (keys == 16) {
        mmaSTail(S, qa[0], dk0); mmaSTail(S, qa[1], dk1); mmaSTail(S, qa[2], dk2);
      } else if constexpr (keys == 32) {
        mmaSHalf(S, qa[0], dk0); mmaSHalf(S, qa[1], dk1); mmaSHalf(S, qa[2], dk2);
      } else if constexpr (keys == 48) {
        mmaS48(S, qa[0], dk0); mmaS48(S, qa[1], dk1); mmaS48(S, qa[2], dk2);
      } else {
        mmaS(S, qa[0], dk0); mmaS(S, qa[1], dk1); mmaS(S, qa[2], dk2);
      }
      wgCommit();
    };
    auto pvFromS = [&](auto& S, uint32_t sD, auto keysTag, auto firstTag) {
      constexpr int keys = decltype(keysTag)::value;
      constexpr int FIRST_M = decltype(firstTag)::value;
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < keys / 8; ++nb) {
        if constexpr (EXP_FMA == 18) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
        else                         { x0 = __hmax2(x0, asH2(S[2 * nb]));     x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      }
      if constexpr (PEAKS) {
        __half2 both = (EXP_FMA == 18) ? __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1))
                                       : __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        const uint32_t over = (EXP_FMA == 18) ? __hgtu2_mask(both, threshold) : __hgt2_mask(both, threshold);
        if (FIRST_M == 1 || __any_sync(~0u, over)) {
          both = (EXP_FMA == 18) ? __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)) : __hmax2(both, __shfl_xor_sync(~0u, both, 1));
          both = (EXP_FMA == 18) ? __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2)) : __hmax2(both, __shfl_xor_sync(~0u, both, 2));
          if constexpr (HACC_PV) both = __hadd2(both, __float2half2_rn(3.5f));
          both = (EXP_FMA == 18) ? __hmax2_nan(both, peaks) : __hmax2(both, peaks);
          const float2 nf = __half22float2(both);
          if constexpr (FIRST_M != 1) {
            const float2 of = __half22float2(peaks);
            const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
            if constexpr (HACC_PV) {
              const __half2 c0h = __float2half2_rn(c0), c1h = __float2half2_rn(c1);
#pragma unroll
              for (int et = 0; et < 4; ++et) {
                acc.o0[2 * et + 0] = asU32(__hmul2(asH2(acc.o0[2 * et + 0]), c0h));
                acc.o0[2 * et + 1] = asU32(__hmul2(asH2(acc.o0[2 * et + 1]), c1h));
              }
#pragma unroll
              for (int et = 0; et < 2; ++et) {
                acc.o1[2 * et + 0] = asU32(__hmul2(asH2(acc.o1[2 * et + 0]), c0h));
                acc.o1[2 * et + 1] = asU32(__hmul2(asH2(acc.o1[2 * et + 1]), c1h));
              }
            } else {
#pragma unroll
              for (int et = 0; et < 4; ++et) { acc.o0[4 * et] *= c0; acc.o0[4 * et + 1] *= c0; acc.o0[4 * et + 2] *= c1; acc.o0[4 * et + 3] *= c1; }
#pragma unroll
              for (int et = 0; et < 2; ++et) { acc.o1[4 * et] *= c0; acc.o1[4 * et + 1] *= c0; acc.o1[4 * et + 2] *= c1; acc.o1[4 * et + 3] *= c1; }
            }
            l0 *= c0; l1 *= c1;
          }
          constexpr float thOff = HACC_PV ? 1.5f : 8.f;
          threshold = __halves2half2(__float2half_rd(nf.x + thOff), __float2half_rd(nf.y + thOff));
          peaks = both;
        }
      } else {
        bool fullStep = true;
        if constexpr (FIRST_M == 0) fullStep = __any_sync(~0u, __hgt2_mask(x0, th0) | __hgt2_mask(x1, th1));
        if (fullStep) {
          __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
          const float t0 = __low2float(both), t1 = __high2float(both);
          float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
          if constexpr (FIRST_M == 1) {
            mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1));
          } else {
            const float n0 = __half2float(__float2half(fmaxf(mx0, t0))), n1 = __half2float(__float2half(fmaxf(mx1, t1)));
            const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
            mx0 = n0; mx1 = n1;
            if constexpr (!HACC_PV) {
#pragma unroll
              for (int et = 0; et < 4; ++et) { acc.o0[4 * et] *= c0; acc.o0[4 * et + 1] *= c0; acc.o0[4 * et + 2] *= c1; acc.o0[4 * et + 3] *= c1; }
#pragma unroll
              for (int et = 0; et < 2; ++et) { acc.o1[4 * et] *= c0; acc.o1[4 * et + 1] *= c0; acc.o1[4 * et + 2] *= c1; acc.o1[4 * et + 3] *= c1; }
            }
            l0 *= c0; l1 *= c1;
          }
          th0 = __half2half2(__float2half_rd(mx0 + 8.f));
          th1 = __half2half2(__float2half_rd(mx1 + 8.f));
          hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
        }
      }
      const __half2 p0h = PEAKS ? __low2half2(peaks) : hn0, p1h = PEAKS ? __high2half2(peaks) : hn1;
      const uint32_t v64Lo = vd64_0 + sD, v32Lo = vd32_0 + sD;
      __half2 a[keys / 16], b[keys / 16];
      fenceO();
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        uint32_t* z = S + 4 * kk;
        z[0] = tokEvalExp<EXP_FMA, 0>(asU32(__hsub2(asH2(z[0]), p0h)), kk);
        z[2] = tokEvalExp<EXP_FMA, 2>(asU32(__hsub2(asH2(z[2]), p0h)), kk);
        z[1] = tokEvalExp<EXP_FMA, 1>(asU32(__hsub2(asH2(z[1]), p1h)), kk);
        z[3] = tokEvalExp<EXP_FMA, 3>(asU32(__hsub2(asH2(z[3]), p1h)), kk);
        a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
        b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
        asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
        wgFence();
        if constexpr (HACC_PV) {
          mmaO_H(acc.o0,   z, D64_HI | (uint64_t)(v64Lo + (uint32_t)(kk * 64)));
          mmaO16_H(acc.o1, z, D32_HI | (uint64_t)(v32Lo + (uint32_t)(kk * 32)));
        } else {
          mmaO(acc.o0,   z, D64_HI | (uint64_t)(v64Lo + (uint32_t)(kk * 64)));
          mmaO16(acc.o1, z, D32_HI | (uint64_t)(v32Lo + (uint32_t)(kk * 32)));
        }
      }
      wgCommit();
      float p0, p1;
      if constexpr (keys == 16) {
        const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
        p0 = fa.x + fa.y; p1 = fb.x + fb.y;
      } else if constexpr (keys == 32) {
        const float2 fa = __half22float2(__hadd2(a[0], a[1])), fb = __half22float2(__hadd2(b[0], b[1]));
        p0 = fa.x + fa.y; p1 = fb.x + fb.y;
      } else if constexpr (keys == 48) {
        const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(a[2]);
        const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(b[2]);
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      } else {
        const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
        const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      }
      l0 += p0; l1 += p1;
    };

    constexpr auto F1 = std::integral_constant<int, 1>{};
    constexpr auto F0 = std::integral_constant<int, 0>{};
    constexpr auto L1 = std::integral_constant<int, 1>{};
    constexpr auto L0 = std::integral_constant<int, 0>{};
    if constexpr (PIPE) {
      uint32_t carry[BK / 4];
      auto stepPipe = [&](int t, auto curW, auto nxtW, auto firstTag, auto nxtLastTag) {
        constexpr int N = decltype(curW)::value, N2 = decltype(nxtW)::value;
        uint32_t S[N / 4];
#pragma unroll
        for (int i = 0; i < N / 4; ++i) S[i] = carry[i];
        uint64_t* const relBar = empty + cs;
        pvFromS(S, cSD, curW, firstTag);
        int ns = cs; uint32_t nph = cph, nStOff = cStOff, nSD = cSD;
        advC(ns, nph, nStOff, nSD);
        if constexpr (N2 > 0) {
          uint32_t next[N2 / 4];
          loadQK(t + 1, ns, nph, nStOff, nSD, next, nxtW, nxtLastTag);
          if constexpr (EREL) {
            wgWait1();
            fenceR(S); fenceO();
            if (lane == 0) barArrive(relBar);
            wgWait0();
            fenceR(next);
          } else {
            wgWait0();
            fenceR(S); fenceR(next);
          }
#pragma unroll
          for (int i = 0; i < N2 / 4; ++i) carry[i] = next[i];
        } else {
          wgWait0();
          fenceR(S);
        }
        if constexpr (!EREL || N2 == 0) {
          fenceO();
          if (lane == 0) barArrive(relBar);
        }
        cs = ns; cph = nph; cStOff = nStOff; cSD = nSD;
      };
      loadQK(0, cs, cph, cStOff, cSD, carry, std::integral_constant<int, BK>{}, L0);
      wgWait0();
      fenceR(carry);
      stepPipe(0, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F1, L0);
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t)
        stepPipe(t, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F0, L0);
      stepPipe(tiles - 2, std::integral_constant<int, BK>{}, std::integral_constant<int, LAST_W>{}, F0, L1);
      stepPipe(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, F0, L0);
    } else {
      auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) {
        constexpr int keys = decltype(keysTag)::value;
        uint64_t* const relBar = empty + cs;
        uint32_t S[keys / 4];
        loadQK(t, cs, cph, cStOff, cSD, S, keysTag, lastTag);
        wgWait0();
        fenceR(S);
        pvFromS(S, cSD, keysTag, firstTag);
        wgWait0();
        fenceR(S); fenceO();
        if (lane == 0) barArrive(relBar);
        advC(cs, cph, cStOff, cSD);
      };
      doStep(0, std::integral_constant<int, BK>{}, F1, L0);
#pragma unroll 1
      for (int t = 1; t < tiles - 1; ++t) doStep(t, std::integral_constant<int, BK>{}, F0, L0);
      doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, F0, L1);
    }

    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
#ifdef TOK_HACC_AUDIT
    if constexpr (HACC_PV) {
      float locMax = 0.f; unsigned long long locNf = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float2 f = __half22float2(asH2(acc.o0[i]));
        if (!isfinite(f.x) || !isfinite(f.y)) locNf++;
        else { locMax = fmaxf(locMax, fabsf(f.x)); locMax = fmaxf(locMax, fabsf(f.y)); }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(asH2(acc.o1[i]));
        if (!isfinite(f.x) || !isfinite(f.y)) locNf++;
        else { locMax = fmaxf(locMax, fabsf(f.x)); locMax = fmaxf(locMax, fabsf(f.y)); }
      }
      if (!isfinite(l0) || !isfinite(l1)) locNf++;
      uint32_t uo = __float_as_uint(locMax), ul = __float_as_uint(fmaxf(fabsf(l0), fabsf(l1)));
      atomicMax(&TOK_AUDIT_MAXO, uo);
      atomicMax(&TOK_AUDIT_MAXL, ul);
      if (locNf) atomicAdd(&TOK_AUDIT_NONFIN, locNf);
      if (lane == 0) atomicAdd(&TOK_AUDIT_TILES, (unsigned long long)tiles);
    }
#endif
    if constexpr (HACC_PV) {
      uint32_t ov = 0u;
      const int i0 = q0 + warp * 16 + g, i1 = i0 + 8;
      if (i0 < n) {
        if (!isfinite(l0)) { ov = 0x80008000u; }
        if constexpr (PEAKS && EXP_FMA == 18) { ov |= __hgtu2_mask(peaks, __float2half2_rn(65472.f)) & 0x8000u; }
#pragma unroll
        for (int et = 0; et < 4; ++et) { ov |= (acc.o0[2 * et + 0] & 0x7c007c00u) + 0x04000400u; }
#pragma unroll
        for (int et = 0; et < 2; ++et) { ov |= (acc.o1[2 * et + 0] & 0x7c007c00u) + 0x04000400u; }
      }
      if (i1 < n) {
        if (!isfinite(l1)) { ov = 0x80008000u; }
        if constexpr (PEAKS && EXP_FMA == 18) { ov |= __hgtu2_mask(peaks, __float2half2_rn(65472.f)) & 0x80000000u; }
#pragma unroll
        for (int et = 0; et < 4; ++et) { ov |= (acc.o0[2 * et + 1] & 0x7c007c00u) + 0x04000400u; }
#pragma unroll
        for (int et = 0; et < 2; ++et) { ov |= (acc.o1[2 * et + 1] & 0x7c007c00u) + 0x04000400u; }
      }
      if ((ov & 0x80008000u) != 0u && p.pvOvf) { atomicExch(p.pvOvf, 1u); }
    }
    const float inv0 = (E8 ? p.e8 : 1.f) / l0, inv1 = (E8 ? p.e8 : 1.f) / l1;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
      float v0, v1, v2, v3;
      if constexpr (HACC_PV) {
        const float2 f0 = __half22float2(asH2(et < 4 ? acc.o0[2 * et + 0] : acc.o1[2 * (et - 4) + 0]));
        const float2 f1 = __half22float2(asH2(et < 4 ? acc.o0[2 * et + 1] : acc.o1[2 * (et - 4) + 1]));
        v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
      } else {
        const float* op = et < 4 ? (acc.o0 + 4 * et) : (acc.o1 + 4 * (et - 4));
        v0 = op[0]; v1 = op[1]; v2 = op[2]; v3 = op[3];
      }
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(v0 * inv0 * sg(a.x), v1 * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(v2 * inv1 * sg(b.x), v3 * inv1 * sg(b.y));
        continue;
      }
      const int ex = e ^ ((g & 4) << 1);
      *reinterpret_cast<half2*>(Ys + g * D + ex) = __floats2half2_rn(v0 * inv0 * sg(a.x), v1 * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) = __floats2half2_rn(v2 * inv1 * sg(b.x), v3 * inv1 * sg(b.y));
    }
    __syncwarp();
    if constexpr (E8) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(Ys + r * D + (c ^ ((r & 4) << 1)));
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty);
  }
#endif
}

// 5-WG Multi-Sample Shared-Bias Token Attention (ChatGPT Board #75, AF3_TOK_5WG):
// Covers 5 samples x 2 consecutive query tiles in TWO CTAs (5 active WGs/CTA: 2x2 + 1 sample-4 query, 52 KiB/stage x 3 + 60 KiB QG = 216 KiB).
// Drops L=1000 320 -> 256 items (3 -> 2 waves on 132 SMs) and L=1400 448 -> 352 (4 -> 3 waves).
// Leaves gates in SMEM during attention loop (-12 live regs/thr) and reuses each WG's dead Q slot as 6 KiB Y scratch (40/88 setmaxnreg, 768 thr).
struct Lay5Wg {
  static constexpr int NST = 3;
  static constexpr int STAGE = 2 * BIAS_B + 6 * KV_B;          // 16 + 36 = 52 KiB (53,248 B)
  static constexpr int QG = 5 * 2 * KV_B;                      // 60 KiB (61,440 B): 5 WGs x (Q 6 KiB + G 6 KiB)
  static constexpr int QGS = NST * STAGE;                      // 156 KiB (159,744 B)
  static constexpr int BARS = QGS + QG;                        // 216 KiB (221,184 B)
  static constexpr int BYTES = BARS + (2 * NST + 2) * 8 + 1024; // 222,272 B <= 232,448 B
  static constexpr int THREADS = 5 * 128 + 128;                // 768 thr (6 WGs -> 80 regs/thr -> 40/88 setmaxnreg)
};
static_assert(Lay5Wg::BYTES <= 232448, "tok90_5wgK shared memory");

template <bool E8, int LAST_W>
__global__ void __launch_bounds__(Lay5Wg::THREADS, 1) tok90_5wgK(const __grid_constant__ Params p) {
#if LF_FL90
  using L = Lay5Wg;
  constexpr int NST = L::NST;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_5wgK LAST_W");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 20); }
    barInit(qFull, 1); barInit(qEmpty, 20);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 5) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0, k = 0, pph = 0, pStOff = 0;
      int ps = 0;
      for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
        const int h = item / QT, loc = item - h * QT;
        const int qBase = (loc & ~1), hi = (loc & 1);
        const int r0 = hi * 2, r1 = r0 + 1;
        if (k > 0) barWait(qEmpty, (k - 1) & 1);
        const uint32_t qg = su(smem) + L::QGS;
        barExpect(qFull, L::QG);
        tma3(qg + 0 * KV_B, &p.mg, qFull, h * D,          (qBase + 0) * BQ, r0);
        tma3(qg + 1 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qBase + 0) * BQ, r0);
        tma3(qg + 2 * KV_B, &p.mg, qFull, h * D,          (qBase + 1) * BQ, r0);
        tma3(qg + 3 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qBase + 1) * BQ, r0);
        tma3(qg + 4 * KV_B, &p.mg, qFull, h * D,          (qBase + 0) * BQ, r1);
        tma3(qg + 5 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qBase + 0) * BQ, r1);
        tma3(qg + 6 * KV_B, &p.mg, qFull, h * D,          (qBase + 1) * BQ, r1);
        tma3(qg + 7 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qBase + 1) * BQ, r1);
        tma3(qg + 8 * KV_B, &p.mg, qFull, h * D,          (qBase + hi) * BQ, 4);
        tma3(qg + 9 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qBase + hi) * BQ, 4);
        for (int t = 0; t < tiles; ++t) {
          if (u >= (uint32_t)NST) barWait(empty + ps, pph ^ 1u);
          const uint32_t st = su(smem) + pStOff;
          barExpect(full + ps, L::STAGE);
          tma3(st + 0 * BIAS_B,                    &p.mb,   full + ps, t * BK,          (qBase + 0) * BQ, h);
          tma3(st + 1 * BIAS_B,                    &p.mb,   full + ps, t * BK,          (qBase + 1) * BQ, h);
          tma3(st + 2 * BIAS_B + 0 * KV_B,         &p.mq32, full + ps, Wd + h * D,      t * BK,           r0);
          tma3(st + 2 * BIAS_B + 0 * KV_B + PL32,  &p.mq,   full + ps, Wd + h * D + 32, t * BK,           r0);
          tma3(st + 2 * BIAS_B + 1 * KV_B,         &p.mq32, full + ps, 2*Wd + h * D,    t * BK,           r0);
          tma3(st + 2 * BIAS_B + 1 * KV_B + PL32,  &p.mq,   full + ps, 2*Wd + h * D+32, t * BK,           r0);
          tma3(st + 2 * BIAS_B + 2 * KV_B,         &p.mq32, full + ps, Wd + h * D,      t * BK,           r1);
          tma3(st + 2 * BIAS_B + 2 * KV_B + PL32,  &p.mq,   full + ps, Wd + h * D + 32, t * BK,           r1);
          tma3(st + 2 * BIAS_B + 3 * KV_B,         &p.mq32, full + ps, 2*Wd + h * D,    t * BK,           r1);
          tma3(st + 2 * BIAS_B + 3 * KV_B + PL32,  &p.mq,   full + ps, 2*Wd + h * D+32, t * BK,           r1);
          tma3(st + 2 * BIAS_B + 4 * KV_B,         &p.mq32, full + ps, Wd + h * D,      t * BK,           4);
          tma3(st + 2 * BIAS_B + 4 * KV_B + PL32,  &p.mq,   full + ps, Wd + h * D + 32, t * BK,           4);
          tma3(st + 2 * BIAS_B + 5 * KV_B,         &p.mq32, full + ps, 2*Wd + h * D,    t * BK,           4);
          tma3(st + 2 * BIAS_B + 5 * KV_B + PL32,  &p.mq,   full + ps, 2*Wd + h * D+32, t * BK,           4);
          ++u;
          if (++ps == NST) { ps = 0; pph ^= 1u; pStOff = 0u; }
          else pStOff += (uint32_t)L::STAGE;
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  constexpr uint64_t D32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  constexpr uint32_t STAGE_B = (uint32_t)L::STAGE, STAGE_D = STAGE_B >> 4;
  const uint32_t kOffStage = (uint32_t)(2 * BIAS_B + (wg >> 1) * 2 * KV_B);
  const uint32_t k0Base = __shfl_sync(~0u, su(smem) + kOffStage, 0);
  const uint32_t v0Base = k0Base + KV_B;
  const uint32_t kd64_0 = (uint32_t)desc64(k0Base), kd32_0 = (uint32_t)desc32(k0Base + PL32);
  const uint32_t vd64_0 = (uint32_t)desc64(v0Base), vd32_0 = (uint32_t)desc32(v0Base + PL32);
  const half* Qs = reinterpret_cast<const half*>(smem + L::QGS + wg * 2 * KV_B);
  const half* Gs = Qs + BQ * D;
  half* Ys = reinterpret_cast<half*>(smem + L::QGS + wg * 2 * KV_B) + (size_t)warp * 16 * D;
  int cs = 0; uint32_t cph = 0, cStOff = 0, cSD = 0, k = 0;
  auto advC = [&](int& s, uint32_t& ph, uint32_t& so, uint32_t& sd) {
    if (++s == NST) { s = 0; ph ^= 1u; so = 0u; sd = 0u; }
    else { so += STAGE_B; sd += STAGE_D; }
  };
  for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
    const int h = item / QT, loc = item - h * QT;
    const int qBase = (loc & ~1), hi = (loc & 1);
    const int row = (wg < 4) ? (hi * 2 + (wg >> 1)) : 4;
    const int qt = qBase + ((wg < 4) ? (wg & 1) : hi);
    const int q0 = qt * BQ;
    const uint32_t bOffStage = (uint32_t)(((wg < 4) ? (wg & 1) : hi) * BIAS_B);

    barWait(qFull, k & 1);
    const int ql = warp * 16 + g;
    auto q2 = [&](int r, int e) -> uint32_t {
      float2 f = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e));
      if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
      return pack2(f.x * qs, f.y * qs);
    };
    uint32_t qa[3][4];
#pragma unroll
    for (int ks = 0; ks < 3; ++ks) {
      const int e = ks * 16 + tig * 2;
      qa[ks][0] = q2(ql, e); qa[ks][1] = q2(ql + 8, e); qa[ks][2] = q2(ql, e + 8); qa[ks][3] = q2(ql + 8, e + 8);
    }
    __syncwarp();

    float o0[16], o1[8];
#pragma unroll
    for (int i = 0; i < 16; ++i) o0[i] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) o1[i] = 0.f;
    float l0 = 0.f, l1 = 0.f;
    __half2 peaks = __float2half2_rn(-INFINITY), threshold{};

    auto loadQK = [&](int t, int s, uint32_t ph, uint32_t stOff, uint32_t sD, auto& S, auto keysTag, auto lastTag) {
      constexpr int keys = decltype(keysTag)::value;
      constexpr int LAST_M = decltype(lastTag)::value;
      barWait(full + s, ph);
      const uint32_t bS = su(smem) + stOff + bOffStage;
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
      if constexpr (LAST_M == 1) {
        constexpr int firstMask = keys / 8 - 2;
#pragma unroll
        for (int nb = firstMask; nb < keys / 8; ++nb) {
          const int jg = t * BK + nb * 8 + tig * 2;
          if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
        }
      }
      fenceR(S);
      wgFence();
      const uint32_t k64Lo = kd64_0 + sD;
      const uint64_t dk0 = D64_HI | (uint64_t)k64Lo, dk1 = D64_HI | (uint64_t)(k64Lo + 2u);
      const uint64_t dk2 = D32_HI | (uint64_t)(kd32_0 + sD);
      if constexpr (keys == 16) {
        mmaSTail(S, qa[0], dk0); mmaSTail(S, qa[1], dk1); mmaSTail(S, qa[2], dk2);
      } else if constexpr (keys == 32) {
        mmaSHalf(S, qa[0], dk0); mmaSHalf(S, qa[1], dk1); mmaSHalf(S, qa[2], dk2);
      } else if constexpr (keys == 48) {
        mmaS48(S, qa[0], dk0); mmaS48(S, qa[1], dk1); mmaS48(S, qa[2], dk2);
      } else {
        mmaS(S, qa[0], dk0); mmaS(S, qa[1], dk1); mmaS(S, qa[2], dk2);
      }
      wgCommit();
    };
    auto pvFromS = [&](auto& S, uint32_t sD, auto keysTag, auto firstTag) {
      constexpr int keys = decltype(keysTag)::value;
      constexpr int FIRST_M = decltype(firstTag)::value;
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
      if (FIRST_M == 1 || __any_sync(~0u, __hgt2_mask(both, threshold))) {
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        both = __hmax2(both, peaks);
        const float2 nf = __half22float2(both);
        if constexpr (FIRST_M != 1) {
          const float2 of = __half22float2(peaks);
          const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
          for (int et = 0; et < 4; ++et) { o0[4 * et] *= c0; o0[4 * et + 1] *= c0; o0[4 * et + 2] *= c1; o0[4 * et + 3] *= c1; }
#pragma unroll
          for (int et = 0; et < 2; ++et) { o1[4 * et] *= c0; o1[4 * et + 1] *= c0; o1[4 * et + 2] *= c1; o1[4 * et + 3] *= c1; }
          l0 *= c0; l1 *= c1;
        }
        threshold = __halves2half2(__float2half_rd(nf.x + 8.f), __float2half_rd(nf.y + 8.f));
        peaks = both;
      }
      const __half2 p0h = __low2half2(peaks), p1h = __high2half2(peaks);
      const uint32_t v64Lo = vd64_0 + sD, v32Lo = vd32_0 + sD;
      __half2 a[keys / 16], b[keys / 16];
      fenceF(o0); fenceF(o1);
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        uint32_t* z = S + 4 * kk;
        if (p.approx) {
          z[0] = fl90::ex2h2Schraud(asU32(__hsub2(asH2(z[0]), p0h)));
          z[1] = fl90::ex2h2Schraud(asU32(__hsub2(asH2(z[1]), p1h)));
          z[2] = fl90::ex2h2Schraud(asU32(__hsub2(asH2(z[2]), p0h)));
          z[3] = fl90::ex2h2Schraud(asU32(__hsub2(asH2(z[3]), p1h)));
        } else {
          z[0] = ex2h2(asU32(__hsub2(asH2(z[0]), p0h)));
          z[1] = ex2h2(asU32(__hsub2(asH2(z[1]), p1h)));
          z[2] = ex2h2(asU32(__hsub2(asH2(z[2]), p0h)));
          z[3] = ex2h2(asU32(__hsub2(asH2(z[3]), p1h)));
        }
        a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
        b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
        asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
        wgFence();
        mmaO(o0,   z, D64_HI | (uint64_t)(v64Lo + (uint32_t)(kk * 64)));
        mmaO16(o1, z, D32_HI | (uint64_t)(v32Lo + (uint32_t)(kk * 32)));
      }
      wgCommit();
      float p0, p1;
      if constexpr (keys == 16) {
        const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
        p0 = fa.x + fa.y; p1 = fb.x + fb.y;
      } else if constexpr (keys == 32) {
        const float2 fa = __half22float2(__hadd2(a[0], a[1])), fb = __half22float2(__hadd2(b[0], b[1]));
        p0 = fa.x + fa.y; p1 = fb.x + fb.y;
      } else if constexpr (keys == 48) {
        const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(a[2]);
        const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(b[2]);
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      } else {
        const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
        const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      }
      l0 += p0; l1 += p1;
    };

    constexpr auto F1 = std::integral_constant<int, 1>{};
    constexpr auto F0 = std::integral_constant<int, 0>{};
    constexpr auto L1 = std::integral_constant<int, 1>{};
    constexpr auto L0 = std::integral_constant<int, 0>{};
    auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) {
      constexpr int keys = decltype(keysTag)::value;
      uint64_t* const relBar = empty + cs;
      uint32_t S[keys / 4];
      loadQK(t, cs, cph, cStOff, cSD, S, keysTag, lastTag);
      wgWait0();
      fenceR(S);
      pvFromS(S, cSD, keysTag, firstTag);
      wgWait0();
      fenceR(S); fenceF(o0); fenceF(o1);
      if (lane == 0) barArrive(relBar);
      advC(cs, cph, cStOff, cSD);
    };
    doStep(0, std::integral_constant<int, BK>{}, F1, L0);
#pragma unroll 1
    for (int t = 1; t < tiles - 1; ++t) doStep(t, std::integral_constant<int, BK>{}, F0, L0);
    doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, F0, L1);

    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    const float inv0 = (E8 ? p.e8 : 1.f) / l0, inv1 = (E8 ? p.e8 : 1.f) / l1;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
      const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
      const float* op = et < 4 ? (o0 + 4 * et) : (o1 + 4 * (et - 4));
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
        continue;
      }
      *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
    }
    __syncwarp();
    if constexpr (E8) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty);
  }
#endif
}

inline void run2x2(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  const size_t W = (size_t)heads * D;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  Params p{};
  const uint64_t pitch = 4 * W;
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  p.mq32 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
  p.mq   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  p.mg   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mb   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                      { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.out = out; p.qBias = qBias; p.outRowStride = (size_t)n * W; p.outPosStride = W;
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.e8 = TOK90_E8; p.approx = tokApproxOn(); TOK90_RAN = true;
  const int QT = (n + BQ - 1) / BQ, QGN2 = (QT + 1) / 2, QGN4 = (QT + 3) / 4;
  const int origItems = heads * (2 * QGN2 + QGN4);
  const int last = (n - 1) % BK + 1;
  static const int tok5wg = getenv("AF3_TOK_5WG") ? atoi(getenv("AF3_TOK_5WG")) : 1; // 0=off, 1=auto (5*w5 < 4*w2: 2x2K at 2048, 5wg at 4096), 2=any wave drop
  const int items5 = heads * QT;
  const int w5 = (items5 + sms - 1) / sms, w2 = (origItems + sms - 1) / sms;
  if (tok5wg > 0 && rows == 5 && (QT & 1) == 0 && QT >= 10 && (tok5wg >= 2 ? (w5 < w2) : (5 * w5 < 4 * w2))) {
    p.items = items5;
    const unsigned grid5 = (unsigned)std::min(p.items, sms);
    auto launch5 = [&](auto e8Tag) {
      constexpr bool E8 = decltype(e8Tag)::value;
      auto go5 = [&](auto lwTag) {
        constexpr int LW = decltype(lwTag)::value;
        auto kernel = tok90_5wgK<E8, LW>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay5Wg::BYTES)); ready = true; }
        pdlLaunch(kernel, dim3(grid5), dim3(Lay5Wg::THREADS), (size_t)Lay5Wg::BYTES, p);
      };
      if (last <= 16)      go5(std::integral_constant<int, 16>{});
      else if (last <= 32) go5(std::integral_constant<int, 32>{});
      else if (last <= 48) go5(std::integral_constant<int, 48>{});
      else                 go5(std::integral_constant<int, 64>{});
    };
    if (p.e8 > 0.f) launch5(std::true_type{});
    else launch5(std::false_type{});
    return;
  }
  static const bool tokPack = !(getenv("AF3_TOK_2X2_PACK") && !atoi(getenv("AF3_TOK_2X2_PACK")));
  const int QGP = QT / 2;
  const bool has2H = (QT & 3) == 1;
  const int QGQ = has2H ? (QT / 4) : QGN4;
  const int nReg = heads * (2 * QGP + QGQ);
  const int packedItems = nReg + heads + (has2H ? (heads / 2) : 0);
  p.pack = tokPack && rows == 5 && (QT & 1) == 1 && (heads & 1) == 0 && QT >= 5 &&
           ((packedItems + sms - 1) / sms < (origItems + sms - 1) / sms);
  p.items = p.pack ? packedItems : origItems;
  const unsigned grid = (unsigned)std::min(p.items, sms);
  p.packFirst = p.pack ? (nReg % (int)grid) : 0;
  static const int tok2x2Pipe = getenv("AF3_TOK_2X2_PIPE") ? atoi(getenv("AF3_TOK_2X2_PIPE")) : 1; // 0=off, 1=pipe, 2=pipe+erel
  static const int tokHaccEnv = getenv("AF3_TOK_HACC") ? atoi(getenv("AF3_TOK_HACC")) : 1;
#if defined(LF_TOK90_TU)
  const int tokHacc = TOK90_ALLOW_HACC ? tokHaccEnv : 0;
  p.pvOvf = tokHacc ? TOK90_PVOVF : nullptr;
#else
  const bool allowTokHacc = !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && n <= 4096;
  const int tokHacc = allowTokHacc ? tokHaccEnv : 0;
  if (tokHacc) { p.pvOvf = fl90::pvOvfDev(); fl90::PV_HACC_USED = true; }
#endif
  static const int tokEfEnv = getenv("AF3_TOK_EF") ? atoi(getenv("AF3_TOK_EF")) : -1;
#ifdef TOK_HACC_AUDIT
  static bool auditReg = false;
  if (!auditReg) { atexit(dumpTokAudit); auditReg = true; }
#endif
  auto launch = [&](auto e8Tag) {
    constexpr bool E8 = decltype(e8Tag)::value;
    const int tokEf = tokEfEnv >= 0 ? tokEfEnv : (tokHacc ? (p.approx ? 18 : (E8 && n > 640 ? 14 : 16)) : 0);
    auto go = [&](auto lwTag, auto pipeTag, auto erelTag, auto haTag, auto efTag) {
      constexpr int LW = decltype(lwTag)::value, EF = decltype(efTag)::value;
      constexpr bool PP = decltype(pipeTag)::value, ER = decltype(erelTag)::value, HA = decltype(haTag)::value;
      using L = Lay2x2<PP>;
      auto kernel = tok90_2x2K<E8, LW, true, true, PP, ER, HA, EF>;
      static LF_TLS bool ready = false;
      if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
      pdlLaunch(kernel, dim3(grid), dim3(L::THREADS), (size_t)L::BYTES, p);
    };
    auto goMode = [&](auto lwTag, auto pipeTag, auto erelTag) {
      constexpr bool PP = decltype(pipeTag)::value, ER = decltype(erelTag)::value;
      if constexpr (PP && !ER) {
        if (tokHacc && tokEf == 18)      go(lwTag, pipeTag, erelTag, std::true_type{}, std::integral_constant<int, 18>{});
        else if (tokHacc && tokEf == 16) go(lwTag, pipeTag, erelTag, std::true_type{}, std::integral_constant<int, 16>{});
        else if (tokHacc && tokEf == 14) go(lwTag, pipeTag, erelTag, std::true_type{}, std::integral_constant<int, 14>{});
        else if (tokHacc)                go(lwTag, pipeTag, erelTag, std::true_type{}, std::integral_constant<int, 0>{});
        else                             go(lwTag, pipeTag, erelTag, std::false_type{}, std::integral_constant<int, 0>{});
      } else {
        go(lwTag, pipeTag, erelTag, std::false_type{}, std::integral_constant<int, 0>{});
      }
    };
    auto goPipe = [&](auto lwTag) {
      if (tok2x2Pipe >= 2) goMode(lwTag, std::true_type{}, std::true_type{});
      else if (tok2x2Pipe == 1) goMode(lwTag, std::true_type{}, std::false_type{});
      else goMode(lwTag, std::false_type{}, std::false_type{});
    };
    if (last <= 16)      goPipe(std::integral_constant<int, 16>{});
    else if (last <= 32) goPipe(std::integral_constant<int, 32>{});
    else if (last <= 48) goPipe(std::integral_constant<int, 48>{});
    else                 goPipe(std::integral_constant<int, 64>{});
  };
  if (p.e8 > 0.f) launch(std::true_type{});
  else launch(std::false_type{});
}


template <bool QKV = false>
#if defined(LF_TOK90_TU)
static inline
#else
inline
#endif
void run(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static const int tokR2 = getenv("AF3_TOK_R2") ? atoi(getenv("AF3_TOK_R2")) : 1;
  static const int tokR3 = getenv("AF3_TOK_R3") ? atoi(getenv("AF3_TOK_R3")) : 1;
  if constexpr (!QKV) {
    static const bool tok2x2 = !(getenv("AF3_TOK_2X2") && !atoi(getenv("AF3_TOK_2X2")));
    static const int tok2x2Min = getenv("AF3_TOK_2X2_MIN") ? atoi(getenv("AF3_TOK_2X2_MIN")) : 577;
    if (tok2x2 && sms >= 114 && rows == 5 && heads == 16 && n >= tok2x2Min)
      return run2x2(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
    // 240 CTAs = 1 wave at MB=2 on >=132 SMs (264 slots), but spills 12 CTAs into wave 2 on 114 SMs (+13.5/+3.3 ms vs R=2).
    if ((tokR3 >= 2 || (tokR3 == 1 && sms >= 132)) && rows == 5 && heads == 16 && n >= 513 && n <= 528)
      return runR3OneWave(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
  }
  // On 114 SMs, 261-tok 16-bit (240 CTAs = 1.05 waves at MB=2) is faster on 1-wave MB=4 (400 CTAs <= 456 slots);
  // keep R=2 single-item on 8-bit (261/522) and 16-bit >384 tokens (522) and all >=132-SM cards.
  if (tokR2 && sms >= 114 && rows == 5 && heads == 16 && n >= 193 && n <= 576 &&
      (tokR2 >= 2 || sms >= 132 || TOK90_E8 > 0.f || n > 384)) {
    const int items = ((n + BQ - 1) / BQ + 1) / 2 * heads * (int)rows;
    const bool swz = (tokR2 == 2) ? false : ((tokR2 == 3) ? true : (items > sms * 2));
    static const int nst8 = getenv("AF3_TOK_R2_NST8") ? atoi(getenv("AF3_TOK_R2_NST8")) : 3;
    if (!swz) return runR2Single<2, false, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
    if (TOK90_E8 > 0.f && nst8 == 2) return runR2Single<2, true, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
    return runR2Single<3, true, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
  }
  // H100A e5ff1fe + GH200 cb21237: 5 samples x 16 heads -> 4 blocks/SM at 193..384, 3 blocks/SM at 513..576.
  // TOK90_MB4: 0 off, 1 f16-output only, 2 both f16 and e4m3 outputs (default 2 on >=114 SMs).
  static const int mb4 = getenv("TOK90_MB4") ? atoi(getenv("TOK90_MB4")) : (sms >= 114 ? 2 : 0);
  if (mb4 && rows == 5 && heads == 16 && (TOK90_E8 == 0.f || mb4 == 2)) {
    if (n >= 193 && n <= 384) return runR<1, 2, 4, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
    if (n >= 513 && n <= 576) return runR<1, 3, 3, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
  }
  if (n <= 1024 && rows * heads * ((n + BQ - 1) / BQ) <= (size_t)4 * sms) runR<1, 4, 2, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
  else runR<2, 4, 1, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
}
// tok90 beats flashGridHalf at every tested shape on both GH200 and H100 PCIe (test_tok90 with run's <2,3,1>:
// on H100 PCIe 1,024x5 122.7 vs 164.6 us, 1,024x8 180.7 vs 260.6, 1,664x5 329.9 vs 414.0, 2,048x5 470.7 vs 605.5;
// hopper-sync's slower H100 numbers matched test_tok90's <1,3,1> default, which run() never dispatches)
inline bool use(int n, size_t rows) {
  static const bool on = hopperKernels();
  return on && n >= 64 && rows * n < ((size_t)1 << 24);
}
#endif
}  // namespace tk90
