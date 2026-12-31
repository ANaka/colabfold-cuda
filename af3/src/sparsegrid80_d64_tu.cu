// sparsegrid80_d64_tu.cu - Standalone TU for Ampere (sm_80 / sm_86) D=64 Sparse Grid Attention:
//   - LF_SPARSE_GRID80_D64      : True-Softmax Sub-128 Adaptive-K (Chai-1 / D=64)
//   - LF_SPARSE_GRID80_D64_FAST : Lean RB=8 pooled Fixed-K (IntelliFold-2 / Chai-1 / D=64)
//
// Gated strictly behind LF_SPARSE_GRID80_D64 || LF_SPARSE_GRID80_D64_FAST (empty TU when both == 0).
// Device bodies guarded by SG80_D64_DEV (__CUDA_ARCH__ in [800, 890)) so multi-arch builds
// including sm_75 (T4), sm_89 (Ada), sm_90a (Hopper), and sm_100a/120a (Blackwell) compile cleanly.

#include "sparsegrid80_d64.cuh"

#if LF_SPARSE_GRID80_D64 || LF_SPARSE_GRID80_D64_FAST
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <type_traits>
#if LF_SPARSE_GRID80_D64 && LF_SPARSE_GRID80_D64_HIST
#include <cstdio>
#include <cstdlib>
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
#define SG80_D64_DEV 1
#else
#define SG80_D64_DEV 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800)
#define SG80_D64_MIN_BLOCKS 4
#else
#define SG80_D64_MIN_BLOCKS 2
#endif

namespace sparsegrid80_d64 {
namespace {

constexpr float LOG2E = 1.4426950408889634f;
constexpr int MAX_DEVS = 64;

inline bool validKernelImage(const cudaFuncAttributes& a) {
  const int sm = a.binaryVersion > 0 ? a.binaryVersion : a.ptxVersion;
  return a.ptxVersion >= 80 && a.ptxVersion < 89 && a.numRegs > 4 && sm >= 80 && sm < 89;
}

#if LF_SPARSE_GRID80_D64
// Persistent per-device 48-byte D64Config for zero-graph-break lastPass tightening.
std::atomic<D64Config*> g_devCfg[MAX_DEVS];
std::atomic<int> g_devCfgMode[MAX_DEVS];  // -1=unset, 0=normal, 1=lastPass, 2=custom
std::mutex g_cfgMutex;
std::once_flag g_cfgInitFlag;

inline void ensureCfgArraysInit() {
  std::call_once(g_cfgInitFlag, [] {
    for (int i = 0; i < MAX_DEVS; ++i) {
      g_devCfg[i].store(nullptr, std::memory_order_relaxed);
      g_devCfgMode[i].store(-1, std::memory_order_relaxed);
    }
  });
}

inline const D64Config& cachedNormalCfg() {
  static const D64Config kNormal = makeNormalConfig();
  return kNormal;
}

inline const D64Config& cachedLastCfg() {
  static const D64Config kLast = makeLastPassConfig();
  return kLast;
}

#if LF_SPARSE_GRID80_D64_HIST
// 5-tier diagnostic histogram: [0]=K64, [1]=K128, [2]=K192, [3]=K256, [4]=DENSE
__device__ unsigned long long d_d64_hist[5];

inline void reportD64Hist() {
  static std::atomic<bool> done{false};
  bool exp = false;
  if (!done.compare_exchange_strong(exp, true)) return;
  unsigned long long h[5] = {0, 0, 0, 0, 0};
  if (cudaMemcpyFromSymbol(h, d_d64_hist, sizeof(h)) != cudaSuccess) {
    (void)cudaGetLastError();
    return;
  }
  const unsigned long long tot = h[0] + h[1] + h[2] + h[3] + h[4];
  if (tot == 0) return;
  const double inv = 100.0 / (double)tot;
  fprintf(stderr,
          "sparsegrid80-d64 hist: total=%llu | K64=%llu (%.1f%%) | K128=%llu (%.1f%%) | "
          "K192=%llu (%.1f%%) | K256=%llu (%.1f%%) | DENSE=%llu (%.1f%%)\n",
          tot, h[0], h[0] * inv, h[1], h[1] * inv, h[2], h[2] * inv, h[3], h[3] * inv, h[4], h[4] * inv);
}

inline void armD64Hist() {
  static std::atomic<bool> once{false};
  bool exp = false;
  if (once.compare_exchange_strong(exp, true)) std::atexit(reportD64Hist);
}
#endif
#endif  // LF_SPARSE_GRID80_D64

#if SG80_D64_DEV
__device__ __forceinline__ __half2 d64AsH2(uint32_t u) {
  __half2 h;
  std::memcpy(&h, &u, sizeof(h));
  return h;
}

__device__ __forceinline__ uint32_t d64AsU32(__half2 h) {
  uint32_t u;
  std::memcpy(&u, &h, sizeof(u));
  return u;
}

__device__ __forceinline__ bool d64Uint4HasNonFiniteF16(uint4 v) {
  const uint32_t bad =
      ((v.x & 0x7C00u) == 0x7C00u) | ((v.x & 0x7C000000u) == 0x7C000000u) |
      ((v.y & 0x7C00u) == 0x7C00u) | ((v.y & 0x7C000000u) == 0x7C000000u) |
      ((v.z & 0x7C00u) == 0x7C00u) | ((v.z & 0x7C000000u) == 0x7C000000u) |
      ((v.w & 0x7C00u) == 0x7C00u) | ((v.w & 0x7C000000u) == 0x7C000000u);
  return bad != 0u;
}

// Convert any non-finite FP16 lane (-Inf/+Inf/NaN) in a packed half2 to a quiet NaN
// (0xFC00 -> 0xFE00, 0x7C00 -> 0x7E00) while leaving all finite lanes bit-exact.
__device__ __forceinline__ uint32_t d64NonFiniteToNan2(uint32_t x) {
  const uint32_t lo = ((x & 0x7C00u) == 0x7C00u) ? 0x0200u : 0u;
  const uint32_t hi = ((x & 0x7C000000u) == 0x7C000000u) ? 0x02000000u : 0u;
  return x | lo | hi;
}

__device__ __forceinline__ uint32_t d64F32ToOrd(float x) {
  if (!(x == x)) x = __int_as_float(0x7f800000);
  uint32_t u = __float_as_uint(x);
  if (u == 0x80000000u) u = 0u;
  return u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}

// 0-bank-conflict XOR swizzles (in half elements):
//   - 64-half rows (128 B = 32 banks): chunk c in 0..7 XOR (r & 7).
//     Conflict-free for cp.async.16, ldmatrix.x4, and ldmatrix.x4.trans!
//   - 32-half rows (64 B = 16 banks): chunk c in 0..3 XOR ((r >> 1) & 3).
//     Conflict-free for cp.async.16 and ldmatrix.x4!
__device__ __forceinline__ int d64Swizzle64(int r, int c) {
  return r * 64 + (c ^ ((r & 7) << 3));
}

__device__ __forceinline__ int d64Swizzle32(int r, int c) {
  return r * 32 + (c ^ (((r >> 1) & 3) << 3));
}

__device__ __forceinline__ void d64Cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ void d64StZero16(uint32_t dst) {
  asm volatile("st.shared.v4.u32 [%0], {0, 0, 0, 0};" :: "r"(dst) : "memory");
}

__device__ __forceinline__ void d64Cp16z(uint32_t dst, const void* src, bool ok) {
  if (ok) {
    d64Cp16(dst, src);
  } else {
    d64StZero16(dst);
  }
}

__device__ __forceinline__ void d64CpCommit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int WAIT_N>
__device__ __forceinline__ void d64CpWait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(WAIT_N) : "memory");
}

__device__ __forceinline__ void d64Ldsm4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

__device__ __forceinline__ void d64Ldsm4t(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

#if LF_SPARSE_GRID80_D64
__device__ __forceinline__ void d64Mma16816f32(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

__device__ __forceinline__ void d64Mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void d64MmaPairAccLsum(
    uint32_t* o0, uint32_t* o1, uint32_t& ls0, uint32_t& ls1,
    const uint32_t* pa, uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
  d64Mma16816h(o0, pa, b0, b1);
  d64Mma16816h(o1, pa, b2, b3);
  ls0 = d64AsU32(__hadd2(d64AsH2(ls0), __hadd2(d64AsH2(pa[0]), d64AsH2(pa[2]))));
  ls1 = d64AsU32(__hadd2(d64AsH2(ls1), __hadd2(d64AsH2(pa[1]), d64AsH2(pa[3]))));
}

__device__ __forceinline__ uint32_t d64Ex2h2(uint32_t d) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(d));
  return r;
}

__device__ __forceinline__ uint32_t d64Ex2FmaM8(uint32_t d) {
  const __half2 u = __hmax2_nan(d64AsH2(d), d64AsH2(0xCB80CB80u));
  const __half2 magic = d64AsH2(0x640F640Fu);
  const __half2 t = __hadd2(u, magic);
  const __half2 f = __hsub2(u, __hsub2(t, magic));
  __half2 p = __hfma2(d64AsH2(0x13B013B0u), f, d64AsH2(0x198C198Cu));
  p = __hfma2(p, f, d64AsH2(0x1C001C00u));
  const uint32_t exp2n = (d64AsU32(t) & 0x001F001Fu) << 10;
  return d64AsU32(__hmul2(p, d64AsH2(exp2n)));
}

__device__ __forceinline__ float d64SigmH(float x) {
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-x * LOG2E));
  return __frcp_rn(1.0f + e);
}

#if LF_SPARSE_GRID80_D64
__device__ __forceinline__ float d64Exp2f(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float d64CombineLog2Mean(float a, float b, float wa, float wb) {
  if (wb <= 0.0f) return a;
  if (wa <= 0.0f) return b;
  const float mx = fmaxf(a, b);
  return mx + log2f(fmaxf(wa * d64Exp2f(a - mx) + wb * d64Exp2f(b - mx), 1e-30f));
}
#endif

#if LF_SPARSE_GRID80_D64_FAST
__device__ __forceinline__ float d64DotU4(uint4 qv, const float2 kf[4]) {
  const half2* qh = reinterpret_cast<const half2*>(&qv);
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 fq = __half22float2(qh[j]);
    acc = fmaf(fq.x, kf[j].x, fmaf(fq.y, kf[j].y, acc));
  }
  return acc;
}
#endif
#endif  // SG80_D64_DEV

#if LF_SPARSE_GRID80_D64
// ---------------------------------------------------------------------------
// Kernel 1: Vectorized 8-Lane All-8-Row D=64 Q/K Pooler + V NaN/Inf Sentinel
//   - Scans ALL rows r in [0, nRows) inside RB=8 and ALL tokens inside QB=32 / BK=8.
//   - 8 channel groups (g8 = lane & 7, c0 = g8 * 8) x 4 token lanes (tLane = lane >> 3),
//     looping over 2 token halves (tp = 0, 1) to cover all 8 tokens of BK=8.
//   - Bitwise FP16 NaN/Inf check across EVERY Q, K, AND V element -> q_bad / k_bad
//     (guarantees PLUMB Rule #1 even for a NaN/Inf hidden in a distant low-attention V!).
//   - Computes intra-block L2 spread via E[||K||^2] - ||E[K]||^2 in 1 extra register!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 6)
tsm64_pool_qkv_k(
    const half* __restrict__ qkvg,     // [B, N, 4*H, 64]
    half* __restrict__ q_row_out,      // [G*H, 8, NQ_BLK, 2, 64]
    half* __restrict__ k_row_out,      // [G*H, 8, NK_BLK, 64]
    float* __restrict__ k_spr_out,     // [G*H, 8, NK_BLK]
    uint8_t* __restrict__ q_bad_out,   // [G*H, NQ_BLK]
    uint8_t* __restrict__ k_bad_out,   // [G*H, NK_BLK]
    int B, int N, int heads, int NQ_BLK, int NK_BLK) {
#if SG80_D64_DEV
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const int tLane = lane >> 3;  // 0..3 (token group within BK=8)
  const int g8 = lane & 7;      // 0..7 (8-channel group across D=64)
  const int c0 = g8 * 8;

  const int qb = (int)blockIdx.x;
  const int gh = (int)blockIdx.y;
  const int g = gh / heads;
  const int h = gh % heads;

  const int b0 = g * D64_RB;
  const int b1 = min(B, b0 + D64_RB);
  const int nRows = b1 - b0;
  const int kb = qb * 4 + warp;
  const int k0 = kb * D64_BK;
  const int k1 = min(N, k0 + D64_BK);
  const int nTok = (k0 < N) ? (k1 - k0) : 0;

  const size_t Wd = (size_t)heads * D64_D;
  const size_t posStride = 4 * Wd;
  const size_t rowStride = (size_t)N * posStride;

  __shared__ float sQsum[D64_RB][4][D64_D];  // 8,192 B
  __shared__ int sQcnt[4];
  __shared__ int sQbad[4];

  int qBadWarp = 0;
  int kBadWarp = 0;
  const float invTok = (nTok > 0) ? (1.0f / (float)nTok) : 0.0f;

  for (int r = 0; r < D64_RB; ++r) {
    const bool rOk = (r < nRows);
    const size_t rowBase = (size_t)(rOk ? (b0 + r) : 0) * rowStride + (size_t)h * D64_D + c0;

    float qAcc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float kAcc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float kSqSum = 0.0f;

#pragma unroll
    for (int tp = 0; tp < 2; ++tp) {
      const int tok = tLane + tp * 4;
      const bool live = rOk && (tok < nTok);
      if (live) {
        const half* p = qkvg + rowBase + (size_t)(k0 + tok) * posStride;
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(p));
        const uint4 kv = __ldg(reinterpret_cast<const uint4*>(p + Wd));
        const uint4 vv = __ldg(reinterpret_cast<const uint4*>(p + 2 * Wd));
        if (d64Uint4HasNonFiniteF16(qv)) qBadWarp = 1;
        if (d64Uint4HasNonFiniteF16(kv) || d64Uint4HasNonFiniteF16(vv)) kBadWarp = 1;

        const half2* qh = reinterpret_cast<const half2*>(&qv);
        const half2* kh = reinterpret_cast<const half2*>(&kv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 fq = __half22float2(qh[j]);
          const float2 fk = __half22float2(kh[j]);
          qAcc[2 * j]     += fq.x;
          qAcc[2 * j + 1] += fq.y;
          kAcc[2 * j]     += fk.x;
          kAcc[2 * j + 1] += fk.y;
          kSqSum = fmaf(fk.x, fk.x, fmaf(fk.y, fk.y, kSqSum));
        }
      }
    }

    // Reduce across the 4 token lanes (tLane = 0..3 -> XOR masks 8 and 16).
#pragma unroll
    for (int mask = 8; mask <= 16; mask <<= 1) {
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        qAcc[c] += __shfl_xor_sync(0xffffffffu, qAcc[c], mask);
        kAcc[c] += __shfl_xor_sync(0xffffffffu, kAcc[c], mask);
      }
      kSqSum += __shfl_xor_sync(0xffffffffu, kSqSum, mask);
    }

    // Compute kMu and ||kMu||^2 across all 64 dims.
    float kMu[8];
    float muSq = 0.0f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      kMu[c] = kAcc[c] * invTok;
      muSq = fmaf(kMu[c], kMu[c], muSq);
    }
    // Reduce kSqSum and muSq across the 8 channel groups (g8 = 0..7 -> XOR masks 1, 2, 4).
#pragma unroll
    for (int mask = 1; mask <= 4; mask <<= 1) {
      kSqSum += __shfl_xor_sync(0xffffffffu, kSqSum, mask);
      muSq   += __shfl_xor_sync(0xffffffffu, muSq, mask);
    }

    if (kb < NK_BLK) {
      if (tLane == 0) {
        uint4 kPack;
        half2* dstH2 = reinterpret_cast<half2*>(&kPack);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          dstH2[j] = __floats2half2_rn(kMu[2 * j], kMu[2 * j + 1]);
        }
        if (d64Uint4HasNonFiniteF16(kPack)) kBadWarp = 1;
        *reinterpret_cast<uint4*>(k_row_out + (((size_t)gh * D64_RB + r) * NK_BLK + kb) * D64_D + c0) = kPack;
      }
      if (lane == 0) {
        const float var = fmaxf(0.0f, kSqSum * invTok - muSq);
        const float spr = rOk ? sqrtf(var) : 0.0f;
        if (rOk && !isfinite(spr)) kBadWarp = 1;
        k_spr_out[((size_t)gh * D64_RB + r) * NK_BLK + kb] = isfinite(spr) ? spr : 0.0f;
      }
    }

    if (tLane == 0) {
#pragma unroll
      for (int c = 0; c < 8; ++c) sQsum[r][warp][c0 + c] = qAcc[c];
    }
  }

  const int anyKBad = __any_sync(0xffffffffu, kBadWarp != 0) ? 1 : 0;
  const int anyQBad = __any_sync(0xffffffffu, qBadWarp != 0) ? 1 : 0;
  if (lane == 0) {
    if (kb < NK_BLK) k_bad_out[(size_t)gh * NK_BLK + kb] = (uint8_t)anyKBad;
    sQcnt[warp] = nTok;
    sQbad[warp] = anyQBad;
  }
  __syncthreads();

  // All 4 warps write Q_row[gh, r=0..7, qb, sub=0..1, 64] in 1 parallel coalesced pass:
  //   sub = warp >> 1 (0 or 1), r = (warp & 1) * 4 + (lane >> 3) (0..7), c0 = (lane & 7) * 8.
  const int s = warp >> 1;
  const int r = (warp & 1) * 4 + (lane >> 3);
  const int cntS = sQcnt[2 * s] + sQcnt[2 * s + 1];
  const float invS = (cntS > 0) ? (1.0f / (float)cntS) : 0.0f;
  uint4 qPack;
  half2* dstH2 = reinterpret_cast<half2*>(&qPack);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float v0 = (sQsum[r][2 * s][c0 + 2 * j]     + sQsum[r][2 * s + 1][c0 + 2 * j])     * invS;
    const float v1 = (sQsum[r][2 * s][c0 + 2 * j + 1] + sQsum[r][2 * s + 1][c0 + 2 * j + 1]) * invS;
    dstH2[j] = __floats2half2_rn(v0, v1);
  }
  const int qMomentBad = (r < nRows && d64Uint4HasNonFiniteF16(qPack)) ? 1 : 0;
  *reinterpret_cast<uint4*>(
      q_row_out + ((((size_t)gh * D64_RB + r) * NQ_BLK + qb) * 2 + s) * D64_D + c0) = qPack;

  if (__any_sync(0xffffffffu, qMomentBad != 0) && lane == 0) {
    atomicOr(&sQbad[0], 1);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    q_bad_out[(size_t)gh * NQ_BLK + qb] = (uint8_t)((sQbad[0] | sQbad[1] | sQbad[2] | sQbad[3]) != 0);
  }
#else
  (void)qkvg; (void)q_row_out; (void)k_row_out; (void)k_spr_out; (void)q_bad_out; (void)k_bad_out;
  (void)B; (void)N; (void)heads; (void)NQ_BLK; (void)NK_BLK;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 2: Exact Log2 Per-Query-Normalized Bias Aggregator (8 queries/CTA -> >=89% A100/A30 fill)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(64, 16)
tsm64_agg_bias_k(
    const half* __restrict__ bias_log2,  // [H, N, stride]
    float* __restrict__ b_q8_out,        // [H, NK_BLK, NK_BLK]
    float* __restrict__ b_q8max_out,     // [H, NK_BLK, NK_BLK]
    uint8_t* __restrict__ b_bad_out,     // [H, NK_BLK]
    int N, int stride, int NK_BLK) {
#if SG80_D64_DEV
  const int q8 = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int tid = (int)threadIdx.x;
  const int q0 = q8 * D64_BK;
  const int q1 = min(N, q0 + D64_BK);
  const int qCnt = q1 - q0;
  if (qCnt <= 0) return;

  const half* bHead = bias_log2 + (size_t)h * N * stride;
  const size_t outBase = ((size_t)h * NK_BLK + q8) * NK_BLK;

  __shared__ float s_row_lse2[8];
  __shared__ int s_any_bad;
  if (tid == 0) s_any_bad = 0;
  __syncthreads();

  const float ninf = __int_as_float(0xff800000);

  // Pass 1: 8 threads per query -> exact per-query row_lse2(q) & NaN/Inf detection.
  {
    const int qIdx = tid >> 3;
    const int sub = tid & 7;
    const bool liveQ = (qIdx < qCnt);
    const half* qRow = bHead + (size_t)(liveQ ? (q0 + qIdx) : 0) * stride;
    float mx = ninf;
    int bad = 0;
    if (liveQ) {
      for (int kb = sub; kb < NK_BLK; kb += 8) {
        const int k0 = kb * D64_BK;
        if (k0 + D64_BK <= N) {
          const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(qRow + k0));
          if (d64Uint4HasNonFiniteF16(v4)) {
            bad = 1;
          } else {
            const half2* h2 = reinterpret_cast<const half2*>(&v4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float2 f = __half22float2(h2[j]);
              mx = fmaxf(mx, fmaxf(f.x, f.y));
            }
          }
        } else {
          for (int k = k0; k < N; ++k) {
            const float v = __half2float(qRow[k]);
            if (!isfinite(v)) bad = 1;
            else mx = fmaxf(mx, v);
          }
        }
      }
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    bad |= __shfl_xor_sync(0xffffffffu, bad, 1);
    bad |= __shfl_xor_sync(0xffffffffu, bad, 2);
    bad |= __shfl_xor_sync(0xffffffffu, bad, 4);
    if (liveQ && !isfinite(mx)) bad = 1;

    float esum = 0.0f;
    if (liveQ && !bad) {
      for (int kb = sub; kb < NK_BLK; kb += 8) {
        const int k0 = kb * D64_BK;
        if (k0 + D64_BK <= N) {
          const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(qRow + k0));
          const half2* h2 = reinterpret_cast<const half2*>(&v4);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h2[j]);
            esum += d64Exp2f(f.x - mx) + d64Exp2f(f.y - mx);
          }
        } else {
          for (int k = k0; k < N; ++k) {
            esum += d64Exp2f(__half2float(qRow[k]) - mx);
          }
        }
      }
    }
    esum += __shfl_xor_sync(0xffffffffu, esum, 1);
    esum += __shfl_xor_sync(0xffffffffu, esum, 2);
    esum += __shfl_xor_sync(0xffffffffu, esum, 4);

    if (sub == 0) {
      s_row_lse2[qIdx] = (liveQ && !bad) ? (mx + log2f(fmaxf(esum, 1.0f))) : 0.0f;
      if (liveQ && bad) atomicOr(&s_any_bad, 1);
    }
  }
  __syncthreads();

  if (tid == 0) {
    b_bad_out[(size_t)h * NK_BLK + q8] = (uint8_t)(s_any_bad != 0);
  }
  if (s_any_bad != 0) return;

  // Pass 2: 8 lanes per kb -> exact log2 mean & single-query max over q in q8.
  const int grp = tid >> 3;
  const int qLoc = tid & 7;
  const bool liveQ = (qLoc < qCnt);
  const float rlse2 = liveQ ? s_row_lse2[qLoc] : 0.0f;
  const half* qRow = bHead + (size_t)(liveQ ? (q0 + qLoc) : 0) * stride;
  const float invQ = 1.0f / (float)qCnt;

  for (int kb = grp; kb < NK_BLK; kb += 8) {
    float lp = ninf;
    if (liveQ) {
      const int k0 = kb * D64_BK;
      float bmx = ninf;
      float bsum = 0.0f;
      if (k0 + D64_BK <= N) {
        const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(qRow + k0));
        const half2* h2 = reinterpret_cast<const half2*>(&v4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __half22float2(h2[j]);
          bmx = fmaxf(bmx, fmaxf(f.x, f.y));
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __half22float2(h2[j]);
          bsum += d64Exp2f(f.x - bmx) + d64Exp2f(f.y - bmx);
        }
      } else {
        for (int k = k0; k < N; ++k) bmx = fmaxf(bmx, __half2float(qRow[k]));
        for (int k = k0; k < N; ++k) bsum += d64Exp2f(__half2float(qRow[k]) - bmx);
      }
      lp = (bmx + log2f(fmaxf(bsum, 1.0f))) - rlse2;
    }

    float m8 = lp;
    m8 = fmaxf(m8, __shfl_xor_sync(0xffffffffu, m8, 1));
    m8 = fmaxf(m8, __shfl_xor_sync(0xffffffffu, m8, 2));
    m8 = fmaxf(m8, __shfl_xor_sync(0xffffffffu, m8, 4));
    float s8 = (liveQ && isfinite(m8)) ? d64Exp2f(lp - m8) : 0.0f;
    s8 += __shfl_xor_sync(0xffffffffu, s8, 1);
    s8 += __shfl_xor_sync(0xffffffffu, s8, 2);
    s8 += __shfl_xor_sync(0xffffffffu, s8, 4);

    if (qLoc == 0) {
      b_q8_out[outBase + kb] = m8 + log2f(fmaxf(s8 * invQ, 1e-30f));
      b_q8max_out[outBase + kb] = m8;
    }
  }
#else
  (void)bias_log2; (void)b_q8_out; (void)b_q8max_out; (void)b_bad_out;
  (void)N; (void)stride; (void)NK_BLK;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 3: HMMA.16816.F32 True-Softmax 8-Row D=64 Selector (5 Tiers: K64..DENSE)
//   - 1 CTA = (qb0..qb0+7, gh), 256 threads = 8 warps (1 warp per row r in RB=8!).
//   - Static SMEM kept at 13,344 B by loading Q_sub in 2 halves of 32 dims into sTmp[8][512],
//     reusing sTmp[8][512] for [8, 64] K_row tiles, and unioning Pass-2 chunk scratch with Step 3-5 buffers!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 3)
tsm64_select_k(
    const half* __restrict__ Q_row,      // [G*H, 8, NQ_BLK, 2, 64]
    const half* __restrict__ K_row,      // [G*H, 8, NK_BLK, 64]
    const float* __restrict__ k_spr,     // [G*H, 8, NK_BLK]
    const uint8_t* __restrict__ q_bad,   // [G*H, NQ_BLK]
    const uint8_t* __restrict__ k_bad,   // [G*H, NK_BLK]
    const float* __restrict__ b_q8,      // [H, NK_BLK, NK_BLK]
    const float* __restrict__ b_q8max,   // [H, NK_BLK, NK_BLK]
    const uint8_t* __restrict__ b_bad,   // [H, NK_BLK]
    const D64Config* __restrict__ cfgPtr,
    int32_t* __restrict__ BlkIdx,        // [G*H, NQ_BLK, 32]
    uint8_t* __restrict__ BlkCnt,        // [G*H, NQ_BLK] (8, 16, 24, 32, or 0=dense)
    int B, int N, int heads, int NQ_BLK, int NK_BLK, float scaleLog2) {
#if SG80_D64_DEV
  const int qb0 = (int)blockIdx.x * 8;
  const int nQb = min(8, NQ_BLK - qb0);
  if (nQb <= 0) return;

  const int gh = (int)blockIdx.y;
  const int g = gh / heads;
  const int h = gh % heads;
  const int nRows = min(D64_RB, B - g * D64_RB);
  if (nRows <= 0) return;

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_m = lane >> 2;   // 0..7
  const int t_n = lane & 3;    // 0..3

  extern __shared__ __align__(16) unsigned char dynSmem[];
  float* sP_sum = reinterpret_cast<float*>(dynSmem);                        // [8 * NK_BLK]
  uint32_t* sP_max = reinterpret_cast<uint32_t*>(sP_sum + 8 * NK_BLK);      // [8 * NK_BLK]
  half* sBsub = reinterpret_cast<half*>(sP_max + 8 * NK_BLK);               // [16 * NK_BLK]

  __shared__ __align__(16) half sTmp[D64_RB][512];                          // 8,192 B ([16,32] Q half -> [8,64] K tile)
  __shared__ float sLse2[D64_RB][16];                                       //   512 B
  __shared__ union {
    struct {
      float sum[64][9];                                                     // 2,304 B (0-bank-conflict stride 9)
      float maxv[64][9];                                                    // 2,304 B (0-bank-conflict stride 9)
    } chunk;                                                                // 4,608 B (Pass 2 fixed-order reduction)
    struct {
      float rowCov[8][D64_RB][4];                                           // 1,024 B (Steps 4-5)
      int top32[8][32];                                                     // 1,024 B (Steps 3-5)
      float unSelMax[8][4];                                                 //   128 B (Steps 3-5)
    } sel;                                                                  // 2,176 B
  } sWork;                                                                  // 4,608 B
  __shared__ int sQbBad[8];                                                 //    32 B

  if (tid < 8) {
    const int qb = qb0 + tid;
    int bad = 1;
    if (tid < nQb) {
      bad = (q_bad[(size_t)gh * NQ_BLK + qb] != 0) ? 1 : 0;
      const int q8a = qb * 4;
      const int q8b = min(NK_BLK, q8a + 4);
      for (int q8 = q8a; q8 < q8b; ++q8) {
        if (b_bad[(size_t)h * NK_BLK + q8] != 0) bad = 1;
      }
    }
    sQbBad[tid] = bad;
  }
  const int totalBins = 8 * NK_BLK;
  for (int i = tid; i < totalBins; i += 256) {
    sP_sum[i] = 0.0f;
    sP_max[i] = 0u;
  }
  int locKBad = 0;
  const uint8_t* kbPtr = k_bad + (size_t)gh * NK_BLK;
  for (int kb = tid; kb < NK_BLK; kb += 256) {
    if (kbPtr[kb] != 0u) locKBad = 1;
  }
  const int anyKBad = __syncthreads_or(locKBad != 0);

  if (anyKBad != 0 || NK_BLK <= 8) {
    if (tid < nQb) {
      BlkCnt[(size_t)gh * NQ_BLK + (qb0 + tid)] = 0u;
#if LF_SPARSE_GRID80_D64_HIST
      atomicAdd(&d_d64_hist[4], 1ull);
#endif
    }
    return;
  }

  const int cfgMinBlk = cfgPtr ? cfgPtr->minBlk : 8;
  if (cfgMinBlk == 0) {
    if (tid < nQb) {
      BlkCnt[(size_t)gh * NQ_BLK + (qb0 + tid)] = 0u;
#if LF_SPARSE_GRID80_D64_HIST
      atomicAdd(&d_d64_hist[4], 1ull);
#endif
    }
    return;
  }

  const bool rowLive = (warp < nRows);
  const half* qRowBase = Q_row + ((size_t)gh * D64_RB + warp) * NQ_BLK * 2 * D64_D;
  const half* kRowBase = K_row + ((size_t)gh * D64_RB + warp) * NK_BLK * D64_D;
  const float* kSprBase = k_spr + ((size_t)gh * D64_RB + warp) * NK_BLK;
  const float* bQ8Head = b_q8 + (size_t)h * NK_BLK * NK_BLK;
  const float* bQ8MaxHead = b_q8max + (size_t)h * NK_BLK * NK_BLK;

  // Precompute sBsub[16][NK_BLK] ONCE cooperatively across all 256 threads.
  // Any half overflow (+/-Inf or NaN) on a live bias summary forces exact DENSE fallback.
  int badSummary = 0;
  {
    const int nSubTot = nQb * 2 * NK_BLK;
    for (int idx = tid; idx < nSubTot; idx += 256) {
      const int subRow = idx / NK_BLK;
      const int kb = idx - subRow * NK_BLK;
      const int qi = subRow >> 1;
      const int s = subRow & 1;
      const int qb = qb0 + qi;
      const int q8a = qb * 4 + s * 2;
      const int q8b = q8a + 1;
      const int cA = max(0, min(8, N - q8a * 8));
      const int cB = max(0, min(8, N - q8b * 8));
      float bv = -60.0f;
      if (sQbBad[qi] == 0 && cA > 0) {
        const float a = __ldg(bQ8Head + (size_t)q8a * NK_BLK + kb);
        if (cB <= 0) {
          bv = a;
        } else {
          const float b = __ldg(bQ8Head + (size_t)q8b * NK_BLK + kb);
          const float inv = 1.0f / (float)(cA + cB);
          bv = d64CombineLog2Mean(a, b, (float)cA * inv, (float)cB * inv);
        }
      }
      const half packed = __float2half_rn(bv);
      sBsub[idx] = packed;
      if (sQbBad[qi] == 0 && !isfinite(__half2float(packed))) badSummary = 1;
    }
  }
  // Snapshot initial sQbBad live bits before the barrier so plain reads cannot
  // overlap Pass 1's atomicOr(&sQbBad[...], 1) updates from other warps.
  const int qi0 = g_m >> 1;
  const int s0 = g_m & 1;
  const int qi1 = (g_m + 8) >> 1;
  const int s1 = (g_m + 8) & 1;
  const bool live0 = rowLive && (qi0 < nQb) && (sQbBad[qi0] == 0);
  const bool live1 = rowLive && (qi1 < nQb) && (sQbBad[qi1] == 0);
  if (__syncthreads_or(badSummary != 0) != 0) {
    if (tid < nQb) {
      BlkCnt[(size_t)gh * NQ_BLK + (qb0 + tid)] = 0u;
#if LF_SPARSE_GRID80_D64_HIST
      atomicAdd(&d_d64_hist[4], 1ull);
#endif
    }
    return;
  }

  // Load warp r's [16, 64] Q_sub in two [16, 32] halves via sTmp[warp] -> qa[4][4] (16 regs).
  uint32_t qa[4][4] = {};
  float qNorm2_0 = 0.0f, qNorm2_1 = 0.0f;
  {
    half* qS = sTmp[warp];
    const int c0 = t_n * 8;
    const int qrL = lane & 15;
#pragma unroll
    for (int dh = 0; dh < 2; ++dh) {
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int qr = pass * 8 + g_m;
        const int qi = qr >> 1;
        const int s = qr & 1;
        const bool ok = rowLive && (qi < nQb);
        const uint4 v = ok ? __ldg(reinterpret_cast<const uint4*>(
                                 qRowBase + ((size_t)(qb0 + qi) * 2 + s) * D64_D + dh * 32 + c0))
                           : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(qS + d64Swizzle32(qr, c0)) = v;
        float n2 = 0.0f;
        if (ok) {
          const half2* h2 = reinterpret_cast<const half2*>(&v);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h2[j]);
            n2 = fmaf(f.x, f.x, fmaf(f.y, f.y, n2));
          }
        }
        n2 += __shfl_xor_sync(0xffffffffu, n2, 1);
        n2 += __shfl_xor_sync(0xffffffffu, n2, 2);
        if (pass == 0) qNorm2_0 += n2;
        else           qNorm2_1 += n2;
      }
      __syncwarp();
      d64Ldsm4(qa[2 * dh],     (uint32_t)__cvta_generic_to_shared(qS + d64Swizzle32(qrL, (lane >> 4) * 8)));
      d64Ldsm4(qa[2 * dh + 1], (uint32_t)__cvta_generic_to_shared(qS + d64Swizzle32(qrL, 16 + (lane >> 4) * 8)));
      __syncwarp();
    }
  }
  const float qNorm0 = sqrtf(fmaxf(0.0f, qNorm2_0));
  const float qNorm1 = sqrtf(fmaxf(0.0f, qNorm2_1));

  const half* sBsub0 = sBsub + (size_t)g_m * NK_BLK;
  const half* sBsub1 = sBsub + (size_t)(g_m + 8) * NK_BLK;

  const int qRem0 = max(0, min(32, N - (qb0 + qi0) * D64_QB));
  const int qRem1 = max(0, min(32, N - (qb0 + qi1) * D64_QB));
  const float wSub0 = (qRem0 > 0) ? ((float)(s0 == 0 ? min(16, qRem0) : max(0, qRem0 - 16)) / (float)qRem0) : 0.0f;
  const float wSub1 = (qRem1 > 0) ? ((float)(s1 == 0 ? min(16, qRem1) : max(0, qRem1 - 16)) / (float)qRem1) : 0.0f;

  // Step 1 (Pass 1): HMMA.16816.F32 stream over K_row ([8, 64] tiles) -> exact online LSE2 + mean k_spread.
  const float ninf = __int_as_float(0xff800000);
  float mx0 = ninf, z0 = 0.0f;
  float mx1 = ninf, z1 = 0.0f;
  float sprSum = 0.0f;
  half* kS = sTmp[warp];
  const int kLoadRow0 = lane >> 3;          // 0..3
  const int kLoadCol  = (lane & 7) * 8;     // 0..56
  const uint32_t kLdAddr0 = (uint32_t)__cvta_generic_to_shared(kS + d64Swizzle64(lane & 7, (lane >> 3) * 8));
  const uint32_t kLdAddr1 = (uint32_t)__cvta_generic_to_shared(kS + d64Swizzle64(lane & 7, 32 + (lane >> 3) * 8));

  for (int kb0 = 0; kb0 < NK_BLK; kb0 += 8) {
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      const int kr = kLoadRow0 + kp * 4;
      const int kbLoad = kb0 + kr;
      const bool kOk = rowLive && (kbLoad < NK_BLK);
      const uint4 kv = kOk ? __ldg(reinterpret_cast<const uint4*>(kRowBase + (size_t)kbLoad * D64_D + kLoadCol))
                           : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(kS + d64Swizzle64(kr, kLoadCol)) = kv;
      if (kLoadCol == 0 && kOk) sprSum += __ldg(kSprBase + kbLoad);
    }
    __syncwarp();

    uint32_t kbReg[4];
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    d64Ldsm4(kbReg, kLdAddr0);
    d64Mma16816f32(d, qa[0], kbReg[0], kbReg[1]);
    d64Mma16816f32(d, qa[1], kbReg[2], kbReg[3]);
    d64Ldsm4(kbReg, kLdAddr1);
    d64Mma16816f32(d, qa[2], kbReg[0], kbReg[1]);
    d64Mma16816f32(d, qa[3], kbReg[2], kbReg[3]);

    const int kbA = kb0 + 2 * t_n;
    const int kbB = kbA + 1;
    const bool okA = (kbA < NK_BLK);
    const bool okB = (kbB < NK_BLK);

    if (live0 && wSub0 > 0.0f) {
      const float L00 = okA ? fmaf(d[0], scaleLog2, __half2float(sBsub0[kbA])) : ninf;
      const float L01 = okB ? fmaf(d[1], scaleLog2, __half2float(sBsub0[kbB])) : ninf;
      const float mNew = fmaxf(mx0, fmaxf(L00, L01));
      if (isfinite(mNew)) {
        const float sc = isfinite(mx0) ? d64Exp2f(mx0 - mNew) : 0.0f;
        z0 = z0 * sc + (okA ? d64Exp2f(L00 - mNew) : 0.0f) + (okB ? d64Exp2f(L01 - mNew) : 0.0f);
        mx0 = mNew;
      }
    }
    if (live1 && wSub1 > 0.0f) {
      const float L10 = okA ? fmaf(d[2], scaleLog2, __half2float(sBsub1[kbA])) : ninf;
      const float L11 = okB ? fmaf(d[3], scaleLog2, __half2float(sBsub1[kbB])) : ninf;
      const float mNew = fmaxf(mx1, fmaxf(L10, L11));
      if (isfinite(mNew)) {
        const float sc = isfinite(mx1) ? d64Exp2f(mx1 - mNew) : 0.0f;
        z1 = z1 * sc + (okA ? d64Exp2f(L10 - mNew) : 0.0f) + (okB ? d64Exp2f(L11 - mNew) : 0.0f);
        mx1 = mNew;
      }
    }
  }

  {
    float gm0 = mx0;
    gm0 = fmaxf(gm0, __shfl_xor_sync(0xffffffffu, gm0, 1));
    gm0 = fmaxf(gm0, __shfl_xor_sync(0xffffffffu, gm0, 2));
    float gz0 = (isfinite(mx0) && isfinite(gm0)) ? (z0 * d64Exp2f(mx0 - gm0)) : 0.0f;
    gz0 += __shfl_xor_sync(0xffffffffu, gz0, 1);
    gz0 += __shfl_xor_sync(0xffffffffu, gz0, 2);
    mx0 = (live0 && wSub0 > 0.0f && isfinite(gm0) && gz0 > 0.0f) ? (gm0 + log2f(gz0)) : ninf;

    float gm1 = mx1;
    gm1 = fmaxf(gm1, __shfl_xor_sync(0xffffffffu, gm1, 1));
    gm1 = fmaxf(gm1, __shfl_xor_sync(0xffffffffu, gm1, 2));
    float gz1 = (isfinite(mx1) && isfinite(gm1)) ? (z1 * d64Exp2f(mx1 - gm1)) : 0.0f;
    gz1 += __shfl_xor_sync(0xffffffffu, gz1, 1);
    gz1 += __shfl_xor_sync(0xffffffffu, gz1, 2);
    mx1 = (live1 && wSub1 > 0.0f && isfinite(gm1) && gz1 > 0.0f) ? (gm1 + log2f(gz1)) : ninf;

    if (t_n == 0) {
      sLse2[warp][g_m] = mx0;
      sLse2[warp][g_m + 8] = mx1;
      if (live0 && wSub0 > 0.0f && !isfinite(mx0)) atomicOr(&sQbBad[qi0], 1);
      if (live1 && wSub1 > 0.0f && !isfinite(mx1)) atomicOr(&sQbBad[qi1], 1);
    }
  }
  if (kLoadCol != 0) sprSum = 0.0f;
#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    sprSum += __shfl_xor_sync(0xffffffffu, sprSum, mask);
  }
  const float sprThr = isfinite(sprSum) ? (1.5f * (sprSum / (float)NK_BLK)) : 0.0f;

  // Step 2 (Pass 2): Lockstep chunk-synchronized re-stream of L2-hot K_row with
  // deterministic fixed-order (r = 0..7) FP32 sum & peak reduction (zero FP32 atomics).
  const int nKChunks = (NK_BLK + 7) >> 3;
  for (int iter = 0; iter < nKChunks; ++iter) {
    const int kb0 = iter * 8;
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      const int kr = kLoadRow0 + kp * 4;
      const int kbLoad = kb0 + kr;
      const bool kOk = rowLive && (kbLoad < NK_BLK);
      const uint4 kv = kOk ? __ldg(reinterpret_cast<const uint4*>(kRowBase + (size_t)kbLoad * D64_D + kLoadCol))
                           : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(kS + d64Swizzle64(kr, kLoadCol)) = kv;
    }
    __syncwarp();

    uint32_t kbReg[4];
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    d64Ldsm4(kbReg, kLdAddr0);
    d64Mma16816f32(d, qa[0], kbReg[0], kbReg[1]);
    d64Mma16816f32(d, qa[1], kbReg[2], kbReg[3]);
    d64Ldsm4(kbReg, kLdAddr1);
    d64Mma16816f32(d, qa[2], kbReg[0], kbReg[1]);
    d64Mma16816f32(d, qa[3], kbReg[2], kbReg[3]);

    const int kbA = kb0 + 2 * t_n;
    const int kbB = kbA + 1;
    const bool okA = (kbA < NK_BLK);
    const bool okB = (kbB < NK_BLK);

    const float sprA = (rowLive && okA) ? fmaxf(0.0f, __ldg(kSprBase + kbA) - sprThr) : 0.0f;
    const float sprB = (rowLive && okB) ? fmaxf(0.0f, __ldg(kSprBase + kbB) - sprThr) : 0.0f;

    float p0A = 0.0f, p0B = 0.0f, sp0A = 0.0f, sp0B = 0.0f;
    if (live0 && wSub0 > 0.0f && isfinite(mx0)) {
      if (okA) {
        const float bA = __half2float(sBsub0[kbA]);
        p0A = d64Exp2f(fmaf(d[0], scaleLog2, bA) - mx0);
        if (sprA > 0.0f) sp0A = d64Exp2f(fminf(fmaf(0.5f * qNorm0 * sprA, scaleLog2, bA) - mx0, 0.0f));
      }
      if (okB) {
        const float bB = __half2float(sBsub0[kbB]);
        p0B = d64Exp2f(fmaf(d[1], scaleLog2, bB) - mx0);
        if (sprB > 0.0f) sp0B = d64Exp2f(fminf(fmaf(0.5f * qNorm0 * sprB, scaleLog2, bB) - mx0, 0.0f));
      }
    }
    const float p0A_o = __shfl_xor_sync(0xffffffffu, p0A, 4);
    const float p0B_o = __shfl_xor_sync(0xffffffffu, p0B, 4);
    const float sp0A_o = __shfl_xor_sync(0xffffffffu, sp0A, 4);
    const float sp0B_o = __shfl_xor_sync(0xffffffffu, sp0B, 4);
    const float w0_o = __shfl_xor_sync(0xffffffffu, wSub0, 4);
    if (s0 == 0) {
      const int bin0 = qi0 * 8 + 2 * t_n;
      sWork.chunk.sum[bin0][warp]      = (live0 && okA) ? (wSub0 * p0A + w0_o * p0A_o) : 0.0f;
      sWork.chunk.sum[bin0 + 1][warp]  = (live0 && okB) ? (wSub0 * p0B + w0_o * p0B_o) : 0.0f;
      sWork.chunk.maxv[bin0][warp]     = (live0 && okA) ? (0.50f * fmaxf(p0A, p0A_o) + 0.50f * fmaxf(sp0A, sp0A_o)) : 0.0f;
      sWork.chunk.maxv[bin0 + 1][warp] = (live0 && okB) ? (0.50f * fmaxf(p0B, p0B_o) + 0.50f * fmaxf(sp0B, sp0B_o)) : 0.0f;
    }

    float p1A = 0.0f, p1B = 0.0f, sp1A = 0.0f, sp1B = 0.0f;
    if (live1 && wSub1 > 0.0f && isfinite(mx1)) {
      if (okA) {
        const float bA = __half2float(sBsub1[kbA]);
        p1A = d64Exp2f(fmaf(d[2], scaleLog2, bA) - mx1);
        if (sprA > 0.0f) sp1A = d64Exp2f(fminf(fmaf(0.5f * qNorm1 * sprA, scaleLog2, bA) - mx1, 0.0f));
      }
      if (okB) {
        const float bB = __half2float(sBsub1[kbB]);
        p1B = d64Exp2f(fmaf(d[3], scaleLog2, bB) - mx1);
        if (sprB > 0.0f) sp1B = d64Exp2f(fminf(fmaf(0.5f * qNorm1 * sprB, scaleLog2, bB) - mx1, 0.0f));
      }
    }
    const float p1A_o = __shfl_xor_sync(0xffffffffu, p1A, 4);
    const float p1B_o = __shfl_xor_sync(0xffffffffu, p1B, 4);
    const float sp1A_o = __shfl_xor_sync(0xffffffffu, sp1A, 4);
    const float sp1B_o = __shfl_xor_sync(0xffffffffu, sp1B, 4);
    const float w1_o = __shfl_xor_sync(0xffffffffu, wSub1, 4);
    if (s1 == 0) {
      const int bin1 = qi1 * 8 + 2 * t_n;
      sWork.chunk.sum[bin1][warp]      = (live1 && okA) ? (wSub1 * p1A + w1_o * p1A_o) : 0.0f;
      sWork.chunk.sum[bin1 + 1][warp]  = (live1 && okB) ? (wSub1 * p1B + w1_o * p1B_o) : 0.0f;
      sWork.chunk.maxv[bin1][warp]     = (live1 && okA) ? (0.50f * fmaxf(p1A, p1A_o) + 0.50f * fmaxf(sp1A, sp1A_o)) : 0.0f;
      sWork.chunk.maxv[bin1 + 1][warp] = (live1 && okB) ? (0.50f * fmaxf(p1B, p1B_o) + 0.50f * fmaxf(sp1B, sp1B_o)) : 0.0f;
    }

    __syncthreads();
    if (tid < 64) {
      const int qi = tid >> 3;
      const int kbLoc = tid & 7;
      const int kb = kb0 + kbLoc;
      if (kb < NK_BLK) {
        float accSum = 0.0f;
        float accMax = 0.0f;
#pragma unroll
        for (int r = 0; r < D64_RB; ++r) {
          accSum += sWork.chunk.sum[tid][r];
          accMax = fmaxf(accMax, sWork.chunk.maxv[tid][r]);
        }
        sP_sum[qi * NK_BLK + kb] = accSum;
        sP_max[qi * NK_BLK + kb] = __float_as_uint(accMax);
      }
    }
    __syncthreads();
  }

  // Step 3: Exact top-32 via O(NK_BLK) warp binary search + 15-step descending warp bitonic sort.
  const int nTop = min(D64_MAX_NK_KEEP, NK_BLK);
  if (warp < nQb && sQbBad[warp] == 0) {
    const int qb = qb0 + warp;
    const int q8a = qb * 4;
    const int q8cnt = min(4, NK_BLK - q8a);
    const float invRows = 1.0f / (float)nRows;
    float* scPtr = sP_sum + warp * NK_BLK;
    uint32_t* ordPtr = sP_max + warp * NK_BLK;

    auto evalBqMax = [&](int kb) -> float {
      float m = ninf;
#pragma unroll
      for (int qj = 0; qj < 4; ++qj) {
        if (qj < q8cnt) m = fmaxf(m, __ldg(bQ8MaxHead + (size_t)(q8a + qj) * NK_BLK + kb));
      }
      return m;
    };

    uint32_t hiKey = 0u, loKey = 0xFFFFFFFFu;
    for (int kb = lane; kb < NK_BLK; kb += 32) {
      const float pMean = scPtr[kb] * invRows;
      const float pPeak = __uint_as_float(ordPtr[kb]);
      const float pBmax = d64Exp2f(evalBqMax(kb));
      float sc = pMean + pPeak + 0.20f * fmaxf(0.0f, pBmax - 0.15f);
#if LF_SPARSE_GRID80_D64_PIN_DIAG
      if (kb >= 4 * qb && kb < 4 * qb + 4) sc += 10.0f;
#endif
#if LF_SPARSE_GRID80_D64_PIN_TAIL
      if (kb == NK_BLK - 1) sc += 10.0f;
#endif
      scPtr[kb] = sc;
      const uint32_t ord = d64F32ToOrd(sc);
      ordPtr[kb] = ord;
      hiKey = max(hiKey, ord);
      loKey = min(loKey, ord);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      hiKey = max(hiKey, __shfl_xor_sync(0xffffffffu, hiKey, off));
      loKey = min(loKey, __shfl_xor_sync(0xffffffffu, loKey, off));
    }

    uint32_t lo = loKey, hi = hiKey, thr = lo;
    int gtCnt = -1;
    if (nTop < NK_BLK) {
      for (int it = 0; it < 32; ++it) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        int cnt = 0;
        for (int baseIdx = 0; baseIdx < NK_BLK; baseIdx += 32) {
          const int idx = baseIdx + lane;
          cnt += __popc(__ballot_sync(0xffffffffu, (idx < NK_BLK) && (ordPtr[idx] > mid)));
        }
        if (cnt == nTop) {
          thr = mid;
          gtCnt = cnt;
          break;
        }
        if (cnt > nTop) lo = mid + 1u;
        else            hi = mid;
        if (lo >= hi) {
          thr = lo;
          break;
        }
      }
    }

    int gtTot = 0;
    if (nTop < NK_BLK && gtCnt != nTop) {
      for (int baseIdx = 0; baseIdx < NK_BLK; baseIdx += 32) {
        const int idx = baseIdx + lane;
        gtTot += __popc(__ballot_sync(0xffffffffu, (idx < NK_BLK) && (ordPtr[idx] > thr)));
      }
    }
    const int eqNeed = (nTop < NK_BLK) ? ((gtCnt == nTop) ? 0 : (nTop - gtTot)) : 0;

    const unsigned bit = 1u << lane;
    int pos = 0, eqTaken = 0;
    float u32 = ninf;
    for (int baseIdx = 0; baseIdx < NK_BLK; baseIdx += 32) {
      const int idx = baseIdx + lane;
      const bool ok = (idx < NK_BLK);
      bool take = false;
      unsigned mEq = 0u;
      if (nTop >= NK_BLK) {
        take = ok;
      } else if (gtCnt == nTop) {
        take = ok && (ordPtr[idx] > thr);
      } else {
        const uint32_t k = ok ? ordPtr[idx] : 0u;
        const bool isGt = ok && (k > thr);
        const bool isEq = ok && (k == thr);
        mEq = __ballot_sync(0xffffffffu, isEq);
        const int eqBefore = eqTaken + __popc(mEq & (bit - 1u));
        take = isGt || (isEq && eqBefore < eqNeed);
      }
      const unsigned mTake = __ballot_sync(0xffffffffu, take);
      if (take) {
        const int dst = pos + __popc(mTake & (bit - 1u));
        if (dst < nTop) sWork.sel.top32[warp][dst] = idx;
      } else if (ok) {
        u32 = fmaxf(u32, evalBqMax(idx));
      }
      pos += __popc(mTake);
      eqTaken += __popc(mEq);
    }
    __syncwarp();
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      u32 = fmaxf(u32, __shfl_xor_sync(0xffffffffu, u32, off));
    }

    int myKb = (lane < nTop) ? sWork.sel.top32[warp][lane] : 0x7FFFFFFF;
    float myKey = (lane < nTop) ? scPtr[myKb] : ninf;
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
      for (int j = k >> 1; j > 0; j >>= 1) {
        const float oKey = __shfl_xor_sync(0xffffffffu, myKey, j);
        const int oKb = __shfl_xor_sync(0xffffffffu, myKb, j);
        const bool dir = ((lane & k) == 0);
        const bool pH = ((lane & j) != 0);
        const bool myGt = (myKey > oKey) || (myKey == oKey && myKb < oKb);
        const bool takeO = (dir == pH) ? myGt : !myGt;
        if (takeO) {
          myKey = oKey;
          myKb = oKb;
        }
      }
    }
    sWork.sel.top32[warp][lane] = myKb;

    const float myBm = (lane < nTop) ? evalBqMax(myKb) : ninf;
    float mTier = myBm;
    mTier = fmaxf(mTier, __shfl_xor_sync(0xffffffffu, mTier, 1));
    mTier = fmaxf(mTier, __shfl_xor_sync(0xffffffffu, mTier, 2));
    mTier = fmaxf(mTier, __shfl_xor_sync(0xffffffffu, mTier, 4));
    const float m8_15  = __shfl_sync(0xffffffffu, mTier, 8);
    const float m16_23 = __shfl_sync(0xffffffffu, mTier, 16);
    const float m24_31 = __shfl_sync(0xffffffffu, mTier, 24);
    if (lane == 0) {
      const float u24 = fmaxf(u32, m24_31);
      const float u16 = fmaxf(u24, m16_23);
      const float u8  = fmaxf(u16, m8_15);
      sWork.sel.unSelMax[warp][0] = u8;
      sWork.sel.unSelMax[warp][1] = u16;
      sWork.sel.unSelMax[warp][2] = u24;
      sWork.sel.unSelMax[warp][3] = u32;
    }
  }
  __syncthreads();

  // Step 4: Exact per-row retained true-softmax mass cov_r(64/128/192/256) on sTop32.
  //   8 channel groups (g8 = lane & 7, c0 = g8 * 8) x 4 block lanes (tLane = lane >> 3),
  //   looping over 8 passes (tc = 0..7) for the 32 ranked blocks -> same 16 regs for qf0/qf1!
  if (rowLive) {
    const int tLane = lane >> 3;  // 0..3
    const int g8 = lane & 7;      // 0..7
    const int c0 = g8 * 8;
    for (int qi = 0; qi < nQb; ++qi) {
      if (sQbBad[qi] != 0) continue;
      const int qb = qb0 + qi;
      const float lse0 = sLse2[warp][2 * qi];
      const float lse1 = sLse2[warp][2 * qi + 1];
      const int qRem = max(0, min(32, N - qb * D64_QB));
      const float w0 = (qRem > 0) ? ((float)min(16, qRem) / (float)qRem) : 0.0f;
      const float w1 = (qRem > 0) ? ((float)max(0, qRem - 16) / (float)qRem) : 0.0f;

      const uint4 qv0 = __ldg(reinterpret_cast<const uint4*>(qRowBase + ((size_t)qb * 2 + 0) * D64_D + c0));
      const uint4 qv1 = __ldg(reinterpret_cast<const uint4*>(qRowBase + ((size_t)qb * 2 + 1) * D64_D + c0));
      const half2* qh0 = reinterpret_cast<const half2*>(&qv0);
      const half2* qh1 = reinterpret_cast<const half2*>(&qv1);
      float qf0[8], qf1[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f0 = __half22float2(qh0[j]);
        const float2 f1 = __half22float2(qh1[j]);
        qf0[2 * j] = f0.x; qf0[2 * j + 1] = f0.y;
        qf1[2 * j] = f1.x; qf1[2 * j + 1] = f1.y;
      }

      float cumMass = 0.0f;
      float tierCov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int tc = 0; tc < 8; ++tc) {
        const int rankIdx = tc * 4 + tLane;
        const int kb = (rankIdx < nTop) ? sWork.sel.top32[qi][rankIdx] : -1;
        float dot0 = 0.0f, dot1 = 0.0f;
        if (kb >= 0) {
          const uint4 kv = __ldg(reinterpret_cast<const uint4*>(kRowBase + (size_t)kb * D64_D + c0));
          const half2* kh = reinterpret_cast<const half2*>(&kv);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 fk = __half22float2(kh[j]);
            dot0 = fmaf(qf0[2 * j], fk.x, fmaf(qf0[2 * j + 1], fk.y, dot0));
            dot1 = fmaf(qf1[2 * j], fk.x, fmaf(qf1[2 * j + 1], fk.y, dot1));
          }
        }
        dot0 += __shfl_xor_sync(0xffffffffu, dot0, 1);
        dot0 += __shfl_xor_sync(0xffffffffu, dot0, 2);
        dot0 += __shfl_xor_sync(0xffffffffu, dot0, 4);
        dot1 += __shfl_xor_sync(0xffffffffu, dot1, 1);
        dot1 += __shfl_xor_sync(0xffffffffu, dot1, 2);
        dot1 += __shfl_xor_sync(0xffffffffu, dot1, 4);

        float pRow = 0.0f;
        if (kb >= 0 && g8 == 0) {
          const half* sB0 = sBsub + (size_t)(2 * qi + 0) * NK_BLK;
          const half* sB1 = sBsub + (size_t)(2 * qi + 1) * NK_BLK;
          const float p0 = (w0 > 0.0f && isfinite(lse0)) ? d64Exp2f(fmaf(dot0, scaleLog2, __half2float(sB0[kb])) - lse0) : 0.0f;
          const float p1 = (w1 > 0.0f && isfinite(lse1)) ? d64Exp2f(fmaf(dot1, scaleLog2, __half2float(sB1[kb])) - lse1) : 0.0f;
          pRow = w0 * p0 + w1 * p1;
        }
        pRow += __shfl_xor_sync(0xffffffffu, pRow, 8);
        pRow += __shfl_xor_sync(0xffffffffu, pRow, 16);
        cumMass += pRow;
        if ((tc & 1) == 1) {
          tierCov[tc >> 1] = cumMass;
        }
      }
      if (lane == 0) {
        sWork.sel.rowCov[qi][warp][0] = tierCov[0];
        sWork.sel.rowCov[qi][warp][1] = tierCov[1];
        sWork.sel.rowCov[qi][warp][2] = tierCov[2];
        sWork.sel.rowCov[qi][warp][3] = tierCov[3];
      }
    }
  }
  __syncthreads();

  // Step 5: Decide 5-tier BlkCnt using BOTH group-mean AND worst-row min mass, then sort BlkIdx ascending.
  if (warp < nQb) {
    const int qb = qb0 + warp;
    const size_t ghq = (size_t)gh * NQ_BLK + qb;
    int chosen = 0;  // 0 = DENSE
    if (lane == 0) {
      if (sQbBad[warp] == 0) {
        const float thr64      = cfgPtr ? cfgPtr->thr64      : ((float)LF_SPARSE_GRID80_D64_THR64 * 0.001f);
        const float thr128     = cfgPtr ? cfgPtr->thr128     : ((float)LF_SPARSE_GRID80_D64_THR128 * 0.001f);
        const float thr192     = cfgPtr ? cfgPtr->thr192     : ((float)LF_SPARSE_GRID80_D64_THR192 * 0.001f);
        const float thrDense   = cfgPtr ? cfgPtr->thrDense   : ((float)LF_SPARSE_GRID80_D64_THR_DENSE * 0.001f);
        const float worst64    = cfgPtr ? cfgPtr->worst64    : ((float)LF_SPARSE_GRID80_D64_WORST64 * 0.001f);
        const float worst128   = cfgPtr ? cfgPtr->worst128   : ((float)LF_SPARSE_GRID80_D64_WORST128 * 0.001f);
        const float worst192   = cfgPtr ? cfgPtr->worst192   : ((float)LF_SPARSE_GRID80_D64_WORST192 * 0.001f);
        const float worstDense = cfgPtr ? cfgPtr->worstDense : ((float)LF_SPARSE_GRID80_D64_WORST_DENSE * 0.001f);
        const float log2Gap    = cfgPtr ? cfgPtr->log2PeakGap
                                        : ((LF_SPARSE_GRID80_D64_PEAK_GAP >= 1000) ? 1e30f
                                           : log2f((float)LF_SPARSE_GRID80_D64_PEAK_GAP * 0.001f));

        const float invR = 1.0f / (float)nRows;
        float mCov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float wCov[4] = {1e30f, 1e30f, 1e30f, 1e30f};
        for (int r = 0; r < nRows; ++r) {
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            const float c = sWork.sel.rowCov[warp][r][t];
            mCov[t] += c;
            wCov[t] = fminf(wCov[t], c);
          }
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) mCov[t] *= invR;

        const float u8  = sWork.sel.unSelMax[warp][0];
        const float u16 = sWork.sel.unSelMax[warp][1];
        const float u24 = sWork.sel.unSelMax[warp][2];
        const float u32 = sWork.sel.unSelMax[warp][3];

        if (cfgMinBlk <= 8 && 8 < NK_BLK &&
            mCov[0] >= thr64 && wCov[0] >= worst64 && u8 <= log2Gap) {
          chosen = 8;
        } else if (cfgMinBlk <= 16 && 16 < NK_BLK &&
                   mCov[1] >= thr128 && wCov[1] >= worst128 && u16 <= log2Gap) {
          chosen = 16;
        } else if (cfgMinBlk <= 24 && 24 < NK_BLK &&
                   mCov[2] >= thr192 && wCov[2] >= worst192 && u24 <= log2Gap) {
          chosen = 24;
        } else if (cfgMinBlk <= 32 && 32 < NK_BLK &&
                   mCov[3] >= thrDense && wCov[3] >= worstDense && u32 <= log2Gap) {
          chosen = 32;
        }
      }
      BlkCnt[ghq] = (uint8_t)chosen;
#if LF_SPARSE_GRID80_D64_HIST
      const int bin = (chosen == 8) ? 0 : (chosen == 16) ? 1 : (chosen == 24) ? 2 : (chosen == 32) ? 3 : 4;
      atomicAdd(&d_d64_hist[bin], 1ull);
#endif
    }
    chosen = __shfl_sync(0xffffffffu, chosen, 0);
    if (chosen > 0) {
      int myKb = (lane < chosen) ? sWork.sel.top32[warp][lane] : 0x7FFFFFFF;
#pragma unroll
      for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
          const int oKb = __shfl_xor_sync(0xffffffffu, myKb, j);
          const bool dir = ((lane & k) == 0);
          const bool pH = ((lane & j) != 0);
          const bool myGt = (myKb > oKb);
          const bool takeO = (dir == pH) ? !myGt : myGt;
          if (takeO) myKb = oKb;
        }
      }
      if (lane < chosen) {
        BlkIdx[ghq * D64_MAX_NK_KEEP + lane] = myKb;
      }
    }
  }
#else
  (void)Q_row; (void)K_row; (void)k_spr; (void)q_bad; (void)k_bad;
  (void)b_q8; (void)b_q8max; (void)b_bad; (void)cfgPtr; (void)BlkIdx; (void)BlkCnt;
  (void)B; (void)N; (void)heads; (void)NQ_BLK; (void)NK_BLK; (void)scaleLog2;
#endif
}
#endif  // LF_SPARSE_GRID80_D64

#if LF_SPARSE_GRID80_D64_FAST
// ---------------------------------------------------------------------------
// Fast Kernel 1: Single-Pass Streaming RB=8 Pooled D=64 Q/K Pooler + V NaN/Inf Sentinel
//   - Pools Q (arithmetic mean + exact RMS spread) per (rg8, h, qb) [D=64] in FP16 + float rad.
//   - Pools K (norm-weighted mean + exact weighted RMS spread) per (rg8, h, kb) [D=64] in
//     transposed [G*H, 8, NK_BLK, 8] FP16 layout for 100% coalesced uint4 loads in d64_fast_topk_k.
//   - Scans ALL rows in RB=8 (stride LF_SPARSE_GRID80_D64_FAST_RSTRIDE=1 default) with bitwise
//     FP16 non-finite checks on Q, K, and (when CHECK_V=1) V -> q_bad / k_bad.
//   - 1,072 B SMEM, 0 B stack/local spills, unconditional full-warp shuffles.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 6)
d64_fast_pool_qkv_k(
    const half* __restrict__ qkvg,     // [B, N, 4*H, 64]
    half* __restrict__ q_blk_out,      // [G*H, NQ_BLK, 64]
    float* __restrict__ q_rad_out,     // [G*H, NQ_BLK]
    uint8_t* __restrict__ q_bad_out,   // [G*H, NQ_BLK]
    half* __restrict__ k_blk_out,      // [G*H, 8, NK_BLK, 8]
    float* __restrict__ k_rad_out,     // [G*H, NK_BLK]
    uint8_t* __restrict__ k_bad_out,   // [G*H, NK_BLK]
    int B, int N, int heads, int NQ_BLK, int NK_BLK) {
#if SG80_D64_DEV
  constexpr int RSTRIDE = LF_SPARSE_GRID80_D64_FAST_RSTRIDE;
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const int tLane = lane >> 3;  // 0..3 (token lane inside BK=8)
  const int g8 = lane & 7;      // 0..7 (8-channel group across D=64)
  const int c0 = g8 * 8;

  const int qb = (int)blockIdx.x;
  const int gh = (int)blockIdx.y;
  const int g = gh / heads;
  const int h = gh % heads;

  const int b0 = g * D64_RB;
  const int b1 = min(B, b0 + D64_RB);
  const int nRows = b1 - b0;
  const int kb = qb * 4 + warp;
  const int k0 = kb * D64_BK;
  const int k1 = min(N, k0 + D64_BK);
  const int nTok = (k0 < N) ? (k1 - k0) : 0;
  const int nSampledRows = (nRows + RSTRIDE - 1) / RSTRIDE;
  const int nSamples = nSampledRows * nTok;

  const size_t Wd = (size_t)heads * D64_D;
  const size_t posStride = 4 * Wd;
  const size_t rowStride = (size_t)N * posStride;

  __shared__ float sQsum[4][D64_D];  // 1,024 B
  __shared__ float sQsq[4];          //    16 B
  __shared__ int   sQcnt[4];         //    16 B
  __shared__ int   sQbad[4];         //    16 B

  float qAcc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float kAcc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float qSqSum = 0.0f;
  float kWsum = 0.0f;
  float kWSqSum = 0.0f;
  int qBadWarp = 0;
  int kBadWarp = 0;

  for (int r = 0; r < D64_RB; r += RSTRIDE) {
    const bool rOk = (r < nRows);
    const size_t rowBase = (size_t)(rOk ? (b0 + r) : 0) * rowStride + (size_t)h * D64_D + c0;

#pragma unroll
    for (int tp = 0; tp < 2; ++tp) {
      const int tok = tLane + tp * 4;
      const bool live = rOk && (tok < nTok);
      float kf[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float n2 = 0.0f;
      if (live) {
        const half* p = qkvg + rowBase + (size_t)(k0 + tok) * posStride;
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(p));
        const uint4 kv = __ldg(reinterpret_cast<const uint4*>(p + Wd));
        if (d64Uint4HasNonFiniteF16(qv)) qBadWarp = 1;
        if (d64Uint4HasNonFiniteF16(kv)) kBadWarp = 1;
#if LF_SPARSE_GRID80_D64_FAST_CHECK_V
        const uint4 vv = __ldg(reinterpret_cast<const uint4*>(p + 2 * Wd));
        if (d64Uint4HasNonFiniteF16(vv)) kBadWarp = 1;
#endif
        const half2* qh = reinterpret_cast<const half2*>(&qv);
        const half2* kh = reinterpret_cast<const half2*>(&kv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 fq = __half22float2(qh[j]);
          const float2 fk = __half22float2(kh[j]);
          qAcc[2 * j]     += fq.x;
          qAcc[2 * j + 1] += fq.y;
          qSqSum = fmaf(fq.x, fq.x, fmaf(fq.y, fq.y, qSqSum));
          kf[2 * j]     = fk.x;
          kf[2 * j + 1] = fk.y;
          n2 = fmaf(fk.x, fk.x, fmaf(fk.y, fk.y, n2));
        }
      }
      // Reduce ||K||^2 across the 8 channel groups (g8 = 0..7 -> XOR masks 1, 2, 4).
#pragma unroll
      for (int mask = 1; mask <= 4; mask <<= 1) {
        n2 += __shfl_xor_sync(0xffffffffu, n2, mask);
      }
      if (live) {
        const float w = sqrtf(n2 + 1e-8f);
        kWsum += w;
        kWSqSum = fmaf(w, n2, kWSqSum);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          kAcc[c] = fmaf(kf[c], w, kAcc[c]);
        }
      }
    }
  }

  // Reduce across the 4 token lanes (tLane = 0..3 -> XOR masks 8, 16).
#pragma unroll
  for (int mask = 8; mask <= 16; mask <<= 1) {
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      qAcc[c] += __shfl_xor_sync(0xffffffffu, qAcc[c], mask);
      kAcc[c] += __shfl_xor_sync(0xffffffffu, kAcc[c], mask);
    }
    qSqSum  += __shfl_xor_sync(0xffffffffu, qSqSum, mask);
    kWsum   += __shfl_xor_sync(0xffffffffu, kWsum, mask);
    kWSqSum += __shfl_xor_sync(0xffffffffu, kWSqSum, mask);
  }
  // Finish reducing qSqSum across the 8 channel groups (g8 = 0..7 -> XOR masks 1, 2, 4).
#pragma unroll
  for (int mask = 1; mask <= 4; mask <<= 1) {
    qSqSum += __shfl_xor_sync(0xffffffffu, qSqSum, mask);
  }

  if (kb < NK_BLK) {
    const float invKw = (nSamples > 0 && !(kWsum <= 1e-8f) && isfinite(kWsum)) ? (1.0f / kWsum) : 0.0f;
    float kMu[8];
    float muKsq = 0.0f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      kMu[c] = kAcc[c] * invKw;
      muKsq = fmaf(kMu[c], kMu[c], muKsq);
    }
#pragma unroll
    for (int mask = 1; mask <= 4; mask <<= 1) {
      muKsq += __shfl_xor_sync(0xffffffffu, muKsq, mask);
    }
    if (tLane == 0) {
      uint4 kPack;
      half2* dstH2 = reinterpret_cast<half2*>(&kPack);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        dstH2[j] = __floats2half2_rn(kMu[2 * j], kMu[2 * j + 1]);
      }
      if (d64Uint4HasNonFiniteF16(kPack)) kBadWarp = 1;
      *reinterpret_cast<uint4*>(k_blk_out + (((size_t)gh * 8 + g8) * NK_BLK + kb) * 8) = kPack;
    }
    const float kVar = fmaxf(0.0f, kWSqSum * invKw - muKsq);
    const float kRad = (nSamples > 0) ? sqrtf(kVar) : 0.0f;
    if (lane == 0 && nSamples > 0 && !isfinite(kRad)) kBadWarp = 1;
    const int anyKBad = __any_sync(0xffffffffu, kBadWarp != 0) ? 1 : 0;
    if (lane == 0) {
      k_rad_out[(size_t)gh * NK_BLK + kb] = isfinite(kRad) ? kRad : 0.0f;
      k_bad_out[(size_t)gh * NK_BLK + kb] = (uint8_t)anyKBad;
    }
  }

  const int anyQBadW = __any_sync(0xffffffffu, qBadWarp != 0) ? 1 : 0;
  if (tLane == 0) {
#pragma unroll
    for (int c = 0; c < 8; ++c) sQsum[warp][c0 + c] = qAcc[c];
  }
  if (lane == 0) {
    sQsq[warp] = qSqSum;
    sQcnt[warp] = nSamples;
    sQbad[warp] = anyQBadW;
  }
  __syncthreads();

  if (warp == 0) {
    const int totCnt = sQcnt[0] + sQcnt[1] + sQcnt[2] + sQcnt[3];
    const float invTot = (totCnt > 0) ? (1.0f / (float)totCnt) : 0.0f;
    float mq[8];
    float muQsq = 0.0f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      mq[c] = (sQsum[0][c0 + c] + sQsum[1][c0 + c] + sQsum[2][c0 + c] + sQsum[3][c0 + c]) * invTot;
      muQsq = fmaf(mq[c], mq[c], muQsq);
    }
#pragma unroll
    for (int mask = 1; mask <= 4; mask <<= 1) {
      muQsq += __shfl_xor_sync(0xffffffffu, muQsq, mask);
    }
    int qMomBad = 0;
    if (tLane == 0) {
      uint4 qPack;
      half2* dstH2 = reinterpret_cast<half2*>(&qPack);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        dstH2[j] = __floats2half2_rn(mq[2 * j], mq[2 * j + 1]);
      }
      if (totCnt > 0 && d64Uint4HasNonFiniteF16(qPack)) qMomBad = 1;
      *reinterpret_cast<uint4*>(q_blk_out + ((size_t)gh * NQ_BLK + qb) * D64_D + c0) = qPack;
    }
    const float totQsq = sQsq[0] + sQsq[1] + sQsq[2] + sQsq[3];
    const float qRad = (totCnt > 0) ? sqrtf(fmaxf(0.0f, totQsq * invTot - muQsq)) : 0.0f;
    if (lane == 0 && totCnt > 0 && !isfinite(qRad)) qMomBad = 1;
    const int anyQMomBad = __any_sync(0xffffffffu, qMomBad != 0) ? 1 : 0;
    if (lane == 0) {
      q_rad_out[(size_t)gh * NQ_BLK + qb] = isfinite(qRad) ? qRad : 0.0f;
      q_bad_out[(size_t)gh * NQ_BLK + qb] = (uint8_t)((sQbad[0] | sQbad[1] | sQbad[2] | sQbad[3] | anyQMomBad) != 0);
    }
  }
#else
  (void)qkvg; (void)q_blk_out; (void)q_rad_out; (void)q_bad_out;
  (void)k_blk_out; (void)k_rad_out; (void)k_bad_out;
  (void)B; (void)N; (void)heads; (void)NQ_BLK; (void)NK_BLK;
#endif
}

// ---------------------------------------------------------------------------
// Fast Kernel 2: Vectorized uint4 PairBias Block Aggregator (mirrors wide_agg_bias_k)
//   - Computes b_lse, b_mean, and b_pmass per (h, qb, kb) for H in [4..16], NK_BLK <= 512.
//   - Strict bitwise FP16 non-finite guard catches NaN, +Inf, AND -Inf without poisoning
//     finite blocks' gmax/gsum, forcing +Inf into b_lse/b_pmass so top-K always selects it.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
d64_fast_agg_bias_k(
    const half* __restrict__ bias_log2,  // [H, N, stride]
    float* __restrict__ b_lse_out,       // [H, NQ_BLK, NK_BLK]
    float* __restrict__ b_mean_out,      // [H, NQ_BLK, NK_BLK]
    float* __restrict__ b_pmass_out,     // [H, NQ_BLK, NK_BLK]
    int N, int stride, int NQ_BLK, int NK_BLK) {
#if SG80_D64_DEV
  const int qb = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int tid = (int)threadIdx.x;
  const int q0 = qb * D64_QB;
  const int q1 = min(N, q0 + D64_QB);
  const half* bHead = bias_log2 + (size_t)h * N * stride;

  __shared__ float s_lse_t[D64_MAX_NK_BLK];  // 2,048 B
  __shared__ float s_wmax[4];                //    16 B
  __shared__ float s_wsum[4];                //    16 B

  const float pinf = __int_as_float(0x7f800000);
  float local_max_t = -1e30f;

  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    const int k0 = kb * D64_BK;
    const int k1 = min(N, k0 + D64_BK);
    float mx = -1e30f;
    float sum = 0.0f;
    int cnt = 0;
    int bad = 0;
    if (k0 + D64_BK <= N) {
      for (int q = q0; q < q1; ++q) {
        const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(bHead + (size_t)q * stride + k0));
        if (d64Uint4HasNonFiniteF16(v4)) {
          bad = 1;
        } else {
          const half2* h2 = reinterpret_cast<const half2*>(&v4);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h2[j]);
            const float v0 = f.x * D64_FAST_INV_LOG2E;
            const float v1 = f.y * D64_FAST_INV_LOG2E;
            mx = fmaxf(mx, fmaxf(v0, v1));
            sum += v0 + v1;
          }
        }
      }
      cnt = (q1 - q0) * D64_BK;
    } else {
      for (int q = q0; q < q1; ++q) {
        const half* row = bHead + (size_t)q * stride;
        for (int k = k0; k < k1; ++k) {
          const float v = __half2float(row[k]) * D64_FAST_INV_LOG2E;
          if (!isfinite(v)) bad = 1;
          else {
            mx = fmaxf(mx, v);
            sum += v;
          }
          ++cnt;
        }
      }
    }

    const size_t o = ((size_t)h * NQ_BLK + qb) * NK_BLK + kb;
    if (bad != 0) {
      b_lse_out[o] = pinf;
      b_mean_out[o] = 0.0f;
      s_lse_t[kb] = pinf;
      continue;
    }

    float esum = 0.0f;
    if (k0 + D64_BK <= N) {
      for (int q = q0; q < q1; ++q) {
        const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(bHead + (size_t)q * stride + k0));
        const half2* h2 = reinterpret_cast<const half2*>(&v4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __half22float2(h2[j]);
          esum += __expf(f.x * D64_FAST_INV_LOG2E - mx) + __expf(f.y * D64_FAST_INV_LOG2E - mx);
        }
      }
    } else {
      for (int q = q0; q < q1; ++q) {
        const half* row = bHead + (size_t)q * stride;
        for (int k = k0; k < k1; ++k) {
          esum += __expf(__half2float(row[k]) * D64_FAST_INV_LOG2E - mx);
        }
      }
    }

    const float lse = mx + logf(esum / (float)max(cnt, 1) + 1e-12f);
    const float mean = sum / (float)max(cnt, 1);
    b_lse_out[o] = lse;
    b_mean_out[o] = mean;
    const float lt = lse * D64_FAST_INV_T_PM;
    s_lse_t[kb] = lt;
    if (isfinite(lt)) local_max_t = fmaxf(local_max_t, lt);
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max_t = fmaxf(local_max_t, __shfl_down_sync(0xffffffffu, local_max_t, off));
  }
  if ((tid & 31) == 0) s_wmax[tid >> 5] = local_max_t;
  __syncthreads();
  const float gmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
  __syncthreads();

  float local_esum = 0.0f;
  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    const float lt = s_lse_t[kb];
    const bool fin = isfinite(lt);
    const float e = fin ? __expf(lt - gmax) : 0.0f;
    s_lse_t[kb] = fin ? e : lt;
    local_esum += e;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_esum += __shfl_down_sync(0xffffffffu, local_esum, off);
  }
  if ((tid & 31) == 0) s_wsum[tid >> 5] = local_esum;
  __syncthreads();
  const float gsum = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3] + 1e-12f;

  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    const size_t o = ((size_t)h * NQ_BLK + qb) * NK_BLK + kb;
    const float v = s_lse_t[kb];
    b_pmass_out[o] = isfinite(v) ? (v / gsum) : v;
  }
#else
  (void)bias_log2; (void)b_lse_out; (void)b_mean_out; (void)b_pmass_out;
  (void)N; (void)stride; (void)NQ_BLK; (void)NK_BLK;
#endif
}

// ---------------------------------------------------------------------------
// Fast Kernel 3: 4-QB-Tiled Warp-Binary-Search Fixed-K Top-K Selector
//   - Loads FP16 K_blk ONCE per 4 query blocks (4x HBM reuse, coalesced uint4 loads).
//   - Scalar dot0..dot3 + #pragma unroll 1 over d=0..7 -> 0 B stack frame, 0 B spills.
//   - 3-tier uint32 priority: non-finite/k_bad (0xFFFFFFFF) > pinned diag/tail/anchor
//     ([0xFF800000, 0xFFBFFFFF]) > finite score ([0x00800000, 0xFF7FFFFF]).
//   - Emits exact NK_KEEP_T unique strictly ascending indices in [0, NK_BLK).
// ---------------------------------------------------------------------------
template <int NK_KEEP_T>
__global__ void __launch_bounds__(128, 4)
d64_fast_topk_k(
    const half* __restrict__ Q_blk,      // [G*H, NQ_BLK, 64]
    const float* __restrict__ q_rad,     // [G*H, NQ_BLK]
    const half* __restrict__ K_blk,      // [G*H, 8, NK_BLK, 8]
    const float* __restrict__ k_rad,     // [G*H, NK_BLK]
    const uint8_t* __restrict__ k_bad,   // [G*H, NK_BLK]
    const float* __restrict__ b_lse,     // [H, NQ_BLK, NK_BLK]
    const float* __restrict__ b_mean,    // [H, NQ_BLK, NK_BLK]
    const float* __restrict__ b_pmass,   // [H, NQ_BLK, NK_BLK]
    int32_t* __restrict__ BlkIdx,        // [G*H, NQ_BLK, NK_KEEP_T]
    int heads, int NQ_BLK, int NK_BLK, float scale) {
#if SG80_D64_DEV
  static_assert((NK_KEEP_T % 4) == 0 && NK_KEEP_T >= 8 && NK_KEEP_T <= 32,
                "NK_KEEP_T must be a multiple of 4 in [8, 32]");
  const int qb0 = (int)blockIdx.x * 4;
  const int gh = (int)blockIdx.y;
  const int h = gh % heads;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ uint4 s_q[4][8];                    //   512 B
  __shared__ float s_qr[4];                      //    16 B
  __shared__ uint32_t s_ord[4][D64_MAX_NK_BLK];  // 8,192 B

  if (tid < 32) {
    const int qbi = tid >> 3;
    const int d8 = tid & 7;
    const int qb = qb0 + qbi;
    s_q[qbi][d8] = (qb < NQ_BLK)
        ? __ldg(reinterpret_cast<const uint4*>(Q_blk + ((size_t)gh * NQ_BLK + qb) * D64_D) + d8)
        : make_uint4(0u, 0u, 0u, 0u);
  }
  if (tid < 4) {
    const int qb = qb0 + tid;
    s_qr[tid] = (qb < NQ_BLK) ? __ldg(q_rad + (size_t)gh * NQ_BLK + qb) : 0.0f;
  }
  __syncthreads();

  const uint4* k_base = reinterpret_cast<const uint4*>(K_blk + (size_t)gh * NK_BLK * D64_D);
  const float* kr_base = k_rad + (size_t)gh * NK_BLK;
  const uint8_t* kb_bad_base = k_bad + (size_t)gh * NK_BLK;
  const float qr0 = s_qr[0], qr1 = s_qr[1], qr2 = s_qr[2], qr3 = s_qr[3];

  auto storeOrd = [&](int qbi, float dot, float qr, float kr, uint8_t kbBad, int kb) {
    const int qb = qb0 + qbi;
    if (qb < NQ_BLK) {
      const size_t b_off = ((size_t)h * NQ_BLK + qb) * NK_BLK + kb;
      const float bl = __ldg(b_lse + b_off);
      const float bm = __ldg(b_mean + b_off);
      const float bp = __ldg(b_pmass + b_off);
      const float sc = (dot + D64_FAST_C_ENV * qr * kr) * scale
                     + D64_FAST_W_LSE * bl
                     + D64_FAST_W_PM * bp
                     + D64_FAST_W_BM * (bm > 0.0f ? bm : 0.0f);
      uint32_t ord;
      if (kbBad != 0u || !isfinite(sc)) {
        ord = 0xFFFFFFFFu;
      } else {
        const uint32_t baseOrd = d64F32ToOrd(sc);
        bool pin = false;
#if LF_SPARSE_GRID80_D64_FAST_PIN_DIAG
        if (kb >= 4 * qb && kb < 4 * qb + 4) pin = true;
#endif
#if LF_SPARSE_GRID80_D64_FAST_PIN_TAIL
        if (kb == NK_BLK - 1) pin = true;
#endif
#if LF_SPARSE_GRID80_D64_FAST_PIN_ANCHOR
        if (kb == 0) pin = true;
#endif
        ord = pin ? (0xFF800000u + (baseOrd >> 10)) : baseOrd;
      }
      s_ord[qbi][kb] = ord;
    }
  };

  for (int kb = tid; kb < NK_BLK; kb += 128) {
    float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
    const uint4* kp = k_base + kb;
#pragma unroll 1
    for (int d = 0; d < 8; ++d) {
      const uint4 kv = __ldg(kp + (size_t)d * NK_BLK);
      const half2* kh = reinterpret_cast<const half2*>(&kv);
      float2 kf[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) kf[j] = __half22float2(kh[j]);
      dot0 += d64DotU4(s_q[0][d], kf);
      dot1 += d64DotU4(s_q[1][d], kf);
      dot2 += d64DotU4(s_q[2][d], kf);
      dot3 += d64DotU4(s_q[3][d], kf);
    }
    const float kr = __ldg(kr_base + kb);
    const uint8_t kbBad = __ldg(kb_bad_base + kb);
    storeOrd(0, dot0, qr0, kr, kbBad, kb);
    storeOrd(1, dot1, qr1, kr, kbBad, kb);
    storeOrd(2, dot2, qr2, kr, kbBad, kb);
    storeOrd(3, dot3, qr3, kr, kbBad, kb);
  }
  __syncthreads();

  const int qb = qb0 + warp;
  if (qb >= NQ_BLK) return;
  const uint32_t* ordPtr = s_ord[warp];
  int32_t* out_idx = BlkIdx + ((size_t)gh * NQ_BLK + qb) * NK_KEEP_T;

  uint32_t hiKey = 0u, loKey = 0xFFFFFFFFu;
  for (int idx = lane; idx < NK_BLK; idx += 32) {
    const uint32_t k = ordPtr[idx];
    hiKey = max(hiKey, k);
    loKey = min(loKey, k);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    hiKey = max(hiKey, __shfl_xor_sync(0xffffffffu, hiKey, off));
    loKey = min(loKey, __shfl_xor_sync(0xffffffffu, loKey, off));
  }

  uint32_t lo = loKey, hi = hiKey, thr = lo;
  int gtCnt = -1;
  for (int it = 0; it < 32; ++it) {
    const uint32_t mid = lo + ((hi - lo) >> 1);
    int cnt = 0;
    for (int baseIdx = 0; baseIdx < NK_BLK; baseIdx += 32) {
      const int idx = baseIdx + lane;
      cnt += __popc(__ballot_sync(0xffffffffu, (idx < NK_BLK) && (ordPtr[idx] > mid)));
    }
    if (cnt == NK_KEEP_T) {
      thr = mid;
      gtCnt = cnt;
      break;
    }
    if (cnt > NK_KEEP_T) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
    if (lo >= hi) {
      thr = lo;
      break;
    }
  }

  const unsigned bit = 1u << lane;
  if (gtCnt == NK_KEEP_T) {
    int pos = 0;
    for (int baseIdx = 0; baseIdx < NK_BLK; baseIdx += 32) {
      const int idx = baseIdx + lane;
      const unsigned m = __ballot_sync(0xffffffffu, (idx < NK_BLK) && (ordPtr[idx] > thr));
      if (m & bit) {
        const int dst = pos + __popc(m & (bit - 1u));
        if (dst < NK_KEEP_T) out_idx[dst] = idx;
      }
      pos += __popc(m);
    }
  } else {
    int gtTot = 0;
    for (int baseIdx = 0; baseIdx < NK_BLK; baseIdx += 32) {
      const int idx = baseIdx + lane;
      gtTot += __popc(__ballot_sync(0xffffffffu, (idx < NK_BLK) && (ordPtr[idx] > thr)));
    }
    const int eqNeed = NK_KEEP_T - gtTot;
    int pos = 0, eqTaken = 0;
    for (int baseIdx = 0; baseIdx < NK_BLK; baseIdx += 32) {
      const int idx = baseIdx + lane;
      const bool ok = idx < NK_BLK;
      const uint32_t k = ok ? ordPtr[idx] : 0u;
      const bool isGt = ok && (k > thr);
      const bool isEq = ok && (k == thr);
      const unsigned mEq = __ballot_sync(0xffffffffu, isEq);
      const int eqBefore = eqTaken + __popc(mEq & (bit - 1u));
      const unsigned mTake = __ballot_sync(0xffffffffu, isGt || (isEq && eqBefore < eqNeed));
      if (mTake & bit) {
        const int dst = pos + __popc(mTake & (bit - 1u));
        if (dst < NK_KEEP_T) out_idx[dst] = idx;
      }
      pos += __popc(mTake);
      eqTaken += __popc(mEq);
    }
  }
#else
  (void)Q_blk; (void)q_rad; (void)K_blk; (void)k_rad; (void)k_bad;
  (void)b_lse; (void)b_mean; (void)b_pmass; (void)BlkIdx;
  (void)heads; (void)NQ_BLK; (void)NK_BLK; (void)scale;
#endif
}
#endif  // LF_SPARSE_GRID80_D64_FAST

// ---------------------------------------------------------------------------
// Kernel 4: 0-B-Static-SMEM 4-CTA/SM D=64 Sparse Flash Attention Consumer
//   - FIXED_NK_KEEP == 0 : 5-tier adaptive consumer reading BlkCnt in {8, 16, 24, 32, 0=DENSE}.
//   - FIXED_NK_KEEP > 0  : Compile-time fixed-K consumer (8/16/24/32 blocks, 2/4/6/8 slabs)
//                          with ZERO BlkCnt read, ZERO isDense branch, ZERO CTA wave divergence!
//   - ZERO static SMEM (#1388 rule): BlkIdx[0..nBlk-1] lives in 1 register `myBlk` per lane
//     and is read via full-warp __shfl_sync(0xffffffffu, myBlk, idx).
//   - 36,864 B dynamic SMEM + 0 B static SMEM + 1,024 B reserve = 37,888 B ->
//     4 CTAs/SM (16 warps/SM) on 164 KiB sm_80 A100/A30 and 2 CTAs/SM on 100 KiB sm_86!
//   - Zero-padding XOR-swizzled 64-half K/V and 32-half Bias tiles (0 bank conflicts).
// ---------------------------------------------------------------------------
template <class OT, int HYB_EXP, int FIXED_NK_KEEP = 0>
__global__ void __launch_bounds__(128, SG80_D64_MIN_BLOCKS)
sparseFlash80D64K(
    const half* __restrict__ qkvg,
    const half* __restrict__ bias,
    int biasStride,
    const int32_t* __restrict__ BlkIdx,
    const uint8_t* __restrict__ BlkCnt,
    OT* __restrict__ out,
    int n, int heads, float scale,
    size_t rowsTotal, size_t rowStride, size_t posStride,
    size_t outRowStride, size_t outPosStride,
    unsigned* __restrict__ pvOvf) {
#if SG80_D64_DEV
  static_assert(FIXED_NK_KEEP == 0 || ((FIXED_NK_KEEP % 4) == 0 && FIXED_NK_KEEP >= 8 && FIXED_NK_KEEP <= 32),
                "FIXED_NK_KEEP must be 0 (adaptive) or a multiple of 4 in [8, 32]");
  constexpr int D = D64_D, RR = 2, BQ = D64_QB, BK_SLAB = D64_BK_SLAB;
  constexpr size_t KV_BYTES = (size_t)RR * 2 * BK_SLAB * D * 2;  // 16,384 B
  constexpr size_t B_BYTES  = (size_t)BQ * BK_SLAB * 2;          //  2,048 B
  constexpr size_t STAGE    = KV_BYTES + B_BYTES;                // 18,432 B
  static_assert(2 * STAGE == D64_SMEM_BYTES, "exact 36 KiB dynamic SMEM + 0 B static SMEM");
  static_assert((size_t)RR * BQ * D * 2 <= STAGE, "Q and G buffers fit in idle stage");
  static_assert((size_t)4 * 16 * (D + 8) * 2 <= STAGE, "Ys output staging fits in idle stage");

  extern __shared__ __align__(16) unsigned char smem[];

  const int tid = (int)threadIdx.x;
  const int rg = tid >> 6;          // 0..1 (row within RR=2)
  const int tr = tid & 63;          // 0..63 (thread within row group)
  const int warp = tr >> 5;         // 0..1 (16-query warp within BQ=32)
  const int lane = tid & 31;
  const int g_mma = lane >> 2;      // 0..7
  const int tig = lane & 3;         // 0..3

  const unsigned perHead = (unsigned)((rowsTotal + RR - 1) / RR);
  const int h = (int)(blockIdx.y / perHead);
  const uint32_t pairIdx = (uint32_t)(perHead - 1u - (blockIdx.y % perHead));
  const uint32_t bRow = pairIdx * (uint32_t)RR;
  const int qb = (int)blockIdx.x;
  const int q0 = qb * BQ;
  if (q0 >= n) return;

  const int g = (int)(bRow / D64_RB);
  const int nqBlk = (int)gridDim.x;
  const size_t ghq = ((size_t)g * heads + h) * nqBlk + qb;
  int nBlk;
  bool isDense;
  int nSlabs;
  if constexpr (FIXED_NK_KEEP > 0) {
    (void)BlkCnt;
    nBlk = FIXED_NK_KEEP;
    isDense = false;
    nSlabs = FIXED_NK_KEEP / 4;
  } else {
    nBlk = (int)BlkCnt[ghq];
    isDense = (nBlk == 0);
    const int nkBlk = (n + 7) >> 3;
    nSlabs = isDense ? ((nkBlk + 3) >> 2) : (nBlk >> 2);
  }
  constexpr int IDX_STRIDE = (FIXED_NK_KEEP > 0) ? FIXED_NK_KEEP : D64_MAX_NK_KEEP;

  // Register-only block table: 0 B static SMEM! Every lane in every warp holds BlkIdx[lane].
  const int myBlk = (!isDense && lane < nBlk) ? __ldg(BlkIdx + ghq * IDX_STRIDE + lane) : 0;

  uint32_t rl = bRow + (uint32_t)rg;
  if ((size_t)rl >= rowsTotal) rl = (uint32_t)(rowsTotal - 1);

  const int Wd = heads * D;
  const half* base = qkvg + (size_t)rl * rowStride + (size_t)h * D;
  const half* bHead = bias + (size_t)h * n * biasStride;
  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);

  // K/V load geometry: 64 threads/row -> 8 token rows (kvRow0=0..7) x 8 chunks (kvCol0=0..56),
  // 4 iterations k=0..3 cover all 32 keys of BK_SLAB (each iteration k is 1 uniform BK=8 block!).
  const int kvRow0 = tr >> 3;         // 0..7
  const int kvCol0 = (tr & 7) * 8;    // 0..56
  // Bias load geometry: 128 threads -> 32 query rows (bQi=0..31) x 4 chunks (bKb=0..3) = 1 cp.async/thread!
  const int bQi = tid >> 2;           // 0..31
  const int bKb = tid & 3;            // 0..3
  const bool bRowOk = (q0 + bQi) < n;
  const bool warpLive = (q0 + warp * 16) < n;

  // All __shfl_sync(0xffffffffu, myBlk, idx) calls execute in full-warp convergence!
  auto issueSlab = [&](int slab, int st) {
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
    const uint32_t kvBase = smBase + stOff + (uint32_t)(rg * 2 * BK_SLAB * D * 2);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int row = kvRow0 + k * 8;
      const int idx = slab * 4 + k;
      const int kbShfl = __shfl_sync(0xffffffffu, myBlk, idx);
      const int kb = (FIXED_NK_KEEP > 0) ? kbShfl : (isDense ? idx : kbShfl);
      const int phys = kb * 8 + kvRow0;
      const bool ok = (phys < n);
      const half* p = base + (size_t)(ok ? phys : 0) * posStride + Wd + kvCol0;
      const uint32_t dstK = kvBase + (uint32_t)(d64Swizzle64(row, kvCol0) * 2);
      d64Cp16z(dstK, p, ok);
      d64Cp16z(dstK + (uint32_t)(BK_SLAB * D * 2), p + Wd, ok);
    }
    const int bIdx = slab * 4 + bKb;
    const int kbBShfl = __shfl_sync(0xffffffffu, myBlk, bIdx);
    const int kbB = (FIXED_NK_KEEP > 0) ? kbBShfl : (isDense ? bIdx : kbBShfl);
    const int physK0 = kbB * 8;
    const bool kbOk = (physK0 < n);
    const uint32_t bSm = smBase + stOff + (uint32_t)KV_BYTES + (uint32_t)(d64Swizzle32(bQi, bKb * 8) * 2);
    d64Cp16z(bSm, bHead + (size_t)(bRowOk ? (q0 + bQi) : 0) * biasStride + (kbOk ? physK0 : 0), bRowOk && kbOk);
    d64CpCommit();
  };

  issueSlab(0, 0);

  // Coalesced Q prologue via idle Stage 1 SMEM -> qa[4][4] (16 regs), prescaled by scale * LOG2E.
  uint32_t qa[4][4];
  {
    half* Qs = reinterpret_cast<half*>(smem + STAGE) + rg * BQ * D;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int qr = kvRow0 + k * 8;
      const int i = q0 + qr;
      const uint4 v = (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * posStride + kvCol0)
                              : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(Qs + d64Swizzle64(qr, kvCol0)) = v;
    }
    __syncthreads();
    const __half2 hsc = __float2half2_rn(scale * LOG2E);
    const int qr = warp * 16 + (lane & 15);
    const int halfOff = (lane >> 4) * 8;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      d64Ldsm4(qa[ks], (uint32_t)__cvta_generic_to_shared(Qs + d64Swizzle64(qr, ks * 16 + halfOff)));
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        qa[ks][e] = d64AsU32(__hmul2(d64AsH2(qa[ks][e]), hsc));
      }
    }
  }

  uint32_t o[8][2] = {};
  uint32_t lsH0 = 0u, lsH1 = 0u;
  __half2 mxh = d64AsH2(0xFC00FC00u);  // (-Inf, -Inf)
  const __half2 h8 = __float2half2_rn(8.0f);

  auto computeSlab = [&](int slab, int st, bool isFirst) {
    const uint32_t stBase = smBase + (st ? (uint32_t)STAGE : 0u);
    const uint32_t K = stBase + (uint32_t)(rg * 2 * BK_SLAB * D * 2);
    const uint32_t V = K + (uint32_t)(BK_SLAB * D * 2);
    const uint32_t B = stBase + (uint32_t)KV_BYTES;

    // Initialize QK accumulators to 0 (do NOT pre-write 0xFC00 padding sentinel before MMA)
    // so live-key partial-sum overflow to -Inf stays strictly independent of padding.
    uint32_t sh[4][2] = {};
    uint32_t kbReg[2][4];
    d64Ldsm4(kbReg[0], K + (uint32_t)(d64Swizzle64(lane & 7, (lane >> 3) * 8) * 2));

    // Q @ K^T: 4 key-blocks x 2 D-halves = 8 double-buffered ldmatrix.x4 steps (16 HMMA.16816.F16).
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int cur = s & 1;
      const int nt = s >> 1;
      const int k2 = s & 1;
      if (s + 1 < 8) {
        const int nnt = (s + 1) >> 1;
        const int nk2 = (s + 1) & 1;
        d64Ldsm4(kbReg[cur ^ 1], K + (uint32_t)(d64Swizzle64(nnt * 8 + (lane & 7), nk2 * 32 + (lane >> 3) * 8) * 2));
      }
      d64Mma16816h(sh[nt], qa[2 * k2],     kbReg[cur][0], kbReg[cur][1]);
      d64Mma16816h(sh[nt], qa[2 * k2 + 1], kbReg[cur][2], kbReg[cur][3]);
    }

    // Add bias after QK MMA, then promote any non-finite live logit (-Inf/+Inf/NaN) to
    // quiet NaN (0xFE00/0x7E00) so __hmax2_nan propagates NaN and sets pvOvf cleanly.
    const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int nt = 0; nt < 4; nt += 2) {
      uint32_t r4[4];
      d64Ldsm4(r4, B + (uint32_t)(d64Swizzle32(brow, (nt + (lane >> 4)) * 8) * 2));
      sh[nt][0]     = d64NonFiniteToNan2(d64AsU32(__hadd2(d64AsH2(sh[nt][0]),     d64AsH2(r4[0]))));
      sh[nt][1]     = d64NonFiniteToNan2(d64AsU32(__hadd2(d64AsH2(sh[nt][1]),     d64AsH2(r4[1]))));
      sh[nt + 1][0] = d64NonFiniteToNan2(d64AsU32(__hadd2(d64AsH2(sh[nt + 1][0]), d64AsH2(r4[2]))));
      sh[nt + 1][1] = d64NonFiniteToNan2(d64AsU32(__hadd2(d64AsH2(sh[nt + 1][1]), d64AsH2(r4[3]))));
    }

    // Apply padding mask (-Inf = 0xFC00) AFTER QK MMA + live-lane non-finite promotion so
    // padded keys remain masked out and never falsely set pvOvf.
    // CTA-uniform guard -> full-warp __shfl_sync(0xffffffffu, myBlk, idx).
    bool needTailMask = ((n & 7) != 0);
    if constexpr (FIXED_NK_KEEP == 0) {
      needTailMask = needTailMask || (isDense && (slab == nSlabs - 1) && ((n & 31) != 0));
    }
    if (needTailMask) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int idx = slab * 4 + nt;
        const int kbShfl = __shfl_sync(0xffffffffu, myBlk, idx);
        const int kb = (FIXED_NK_KEEP > 0) ? kbShfl : (isDense ? idx : kbShfl);
        const int phys0 = kb * 8 + tig * 2;
        if (phys0 >= n) {
          sh[nt][0] = 0xFC00FC00u; sh[nt][1] = 0xFC00FC00u;
        } else if (phys0 + 1 >= n) {
          sh[nt][0] = (sh[nt][0] & 0xFFFFu) | 0xFC000000u;
          sh[nt][1] = (sh[nt][1] & 0xFFFFu) | 0xFC000000u;
        }
      }
    }

    __half2 x0 = __hmax2_nan(d64AsH2(sh[0][0]), d64AsH2(sh[1][0]));
    __half2 x1 = __hmax2_nan(d64AsH2(sh[0][1]), d64AsH2(sh[1][1]));
    x0 = __hmax2_nan(x0, __hmax2_nan(d64AsH2(sh[2][0]), d64AsH2(sh[3][0])));
    x1 = __hmax2_nan(x1, __hmax2_nan(d64AsH2(sh[2][1]), d64AsH2(sh[3][1])));
    uint32_t m = d64AsU32(__hmax2_nan(d64AsH2(__byte_perm(d64AsU32(x0), d64AsU32(x1), 0x5410u)),
                                      d64AsH2(__byte_perm(d64AsU32(x0), d64AsU32(x1), 0x7632u))));
    m = d64AsU32(__hmax2_nan(d64AsH2(m), d64AsH2(__shfl_xor_sync(0xffffffffu, m, 1))));
    m = d64AsU32(__hmax2_nan(d64AsH2(m), d64AsH2(__shfl_xor_sync(0xffffffffu, m, 2))));

    uint32_t vb[2][4];
    d64Ldsm4t(vb[0], V + (uint32_t)(d64Swizzle64(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));

    const __half2 nm = __hmax2_nan(mxh, d64AsH2(m));
    const uint32_t nmRaw = d64AsU32(nm);
    const uint32_t nmSafeU =
        (((nmRaw & 0xFFFFu) == 0xFC00u) ? 0u : (nmRaw & 0xFFFFu)) |
        (((nmRaw & 0xFFFF0000u) == 0xFC000000u) ? 0u : (nmRaw & 0xFFFF0000u));
    if (!isFirst && __any_sync(0xffffffffu, d64AsU32(__hgt2(nm, mxh)) != 0u)) {
      const uint32_t sc2 = d64Ex2h2(d64AsU32(__hsub2(mxh, d64AsH2(nmSafeU))));
      const __half2 hc0 = d64AsH2(__byte_perm(sc2, sc2, 0x1010u));
      const __half2 hc1 = d64AsH2(__byte_perm(sc2, sc2, 0x3232u));
#pragma unroll
      for (int et = 0; et < 8; ++et) {
        o[et][0] = d64AsU32(__hmul2(d64AsH2(o[et][0]), hc0));
        o[et][1] = d64AsU32(__hmul2(d64AsH2(o[et][1]), hc1));
      }
      lsH0 = d64AsU32(__hmul2(d64AsH2(lsH0), hc0));
      lsH1 = d64AsU32(__hmul2(d64AsH2(lsH1), hc1));
    }
    mxh = nm;

    const __half2 hm0 = d64AsH2(__byte_perm(nmSafeU, nmSafeU, 0x1010u));
    const __half2 hm1 = d64AsH2(__byte_perm(nmSafeU, nmSafeU, 0x3232u));

    // P @ V: 2 key-steps (t=0..1) x 4 dim-pairs (ep=0..3 -> 8 D-tiles = 16 HMMA.16816.F16).
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      uint32_t pa[4];
      pa[0] = d64Ex2h2(d64AsU32(__hsub2(__hsub2(d64AsH2(sh[2 * t][0]),     hm0), h8)));
      pa[1] = d64Ex2h2(d64AsU32(__hsub2(__hsub2(d64AsH2(sh[2 * t][1]),     hm1), h8)));
      if constexpr (HYB_EXP >= 2) {
        pa[2] = d64Ex2FmaM8(d64AsU32(__hsub2(d64AsH2(sh[2 * t + 1][0]), hm0)));
      } else {
        pa[2] = d64Ex2h2(d64AsU32(__hsub2(__hsub2(d64AsH2(sh[2 * t + 1][0]), hm0), h8)));
      }
      if constexpr (HYB_EXP >= 1) {
        pa[3] = d64Ex2FmaM8(d64AsU32(__hsub2(d64AsH2(sh[2 * t + 1][1]), hm1)));
      } else {
        pa[3] = d64Ex2h2(d64AsU32(__hsub2(__hsub2(d64AsH2(sh[2 * t + 1][1]), hm1), h8)));
      }
#pragma unroll
      for (int ep = 0; ep < 4; ++ep) {
        const int cur = (t * 4 + ep) & 1;
        if (ep + 1 < 4) {
          d64Ldsm4t(vb[cur ^ 1], V + (uint32_t)(d64Swizzle64(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ((ep + 1) * 2 + (lane >> 4)) * 8) * 2));
        } else if (t + 1 < 2) {
          d64Ldsm4t(vb[cur ^ 1], V + (uint32_t)(d64Swizzle64((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
        }
        if (ep < 3) {
          d64Mma16816h(o[2 * ep],     pa, vb[cur][0], vb[cur][1]);
          d64Mma16816h(o[2 * ep + 1], pa, vb[cur][2], vb[cur][3]);
        } else {
          d64MmaPairAccLsum(o[6], o[7], lsH0, lsH1, pa, vb[cur][0], vb[cur][1], vb[cur][2], vb[cur][3]);
        }
      }
    }
  };

  for (int slab = 0; slab < nSlabs; ++slab) {
    const int st = slab & 1;
    d64CpWait<0>(); __syncthreads();
    if (slab + 1 < nSlabs) {
      issueSlab(slab + 1, st ^ 1);
    } else {
      const uint32_t gBase = smBase + ((st ^ 1) ? (uint32_t)STAGE : 0u) + (uint32_t)(rg * BQ * D * 2);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int qr = kvRow0 + k * 8;
        const bool ok = (q0 + qr) < n;
        d64Cp16z(gBase + (uint32_t)((qr * D + kvCol0) * 2),
                 base + (size_t)(ok ? (q0 + qr) : 0) * posStride + 3 * Wd + kvCol0, ok);
      }
      d64CpCommit();
    }
    if (warpLive) computeSlab(slab, st, slab == 0);
  }
  d64CpWait<0>(); __syncthreads();

  const uint32_t rl_ep = bRow + (uint32_t)rg;
  if (!warpLive || (size_t)rl_ep >= rowsTotal) return;

  const half* G = reinterpret_cast<const half*>(smem + (size_t)(nSlabs & 1) * STAGE) + (size_t)rg * BQ * D;
  uint16_t* Ys = reinterpret_cast<uint16_t*>(smem + (size_t)((nSlabs - 1) & 1) * STAGE) + (size_t)(tid >> 5) * 16 * (D + 8);

  const float2 f0 = __half22float2(d64AsH2(lsH0));
  const float2 f1 = __half22float2(d64AsH2(lsH1));
  float s0 = f0.x + f0.y, s1 = f1.x + f1.y;
  s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
  const float inv0 = 1.0f / s0, inv1 = 1.0f / s1;
  const int r0 = warp * 16 + g_mma, r1 = r0 + 8;

#pragma unroll
  for (int et = 0; et < 8; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 o0 = __half22float2(d64AsH2(o[et][0]));
    const float2 o1 = __half22float2(d64AsH2(o[et][1]));
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D + e));
    const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D + e));
    const float y00 = o0.x * inv0 * d64SigmH(a.x), y01 = o0.y * inv0 * d64SigmH(a.y);
    const float y10 = o1.x * inv1 * d64SigmH(b2.x), y11 = o1.y * inv1 * d64SigmH(b2.y);
    if constexpr (std::is_same_v<OT, half>) {
      *reinterpret_cast<half2*>(Ys + g_mma * (D + 8) + e)       = __floats2half2_rn(y00, y01);
      *reinterpret_cast<half2*>(Ys + (g_mma + 8) * (D + 8) + e) = __floats2half2_rn(y10, y11);
    } else {
      *reinterpret_cast<__nv_bfloat162*>(Ys + g_mma * (D + 8) + e)       = __floats2bfloat162_rn(y00, y01);
      *reinterpret_cast<__nv_bfloat162*>(Ys + (g_mma + 8) * (D + 8) + e) = __floats2bfloat162_rn(y10, y11);
    }
  }
  __syncwarp();

  // Coalesced 128-byte stores: 8 lanes/row x 4 rows/step x 4 steps = 16 rows x 64 dims.
  uint32_t bad = 0u;
#pragma unroll
  for (int rowOff = 0; rowOff < 16; rowOff += 4) {
    const int r = rowOff + (lane >> 3);
    const int c = (lane & 7) * 8;
    const int i = q0 + warp * 16 + r;
    if (i < n) {
      const uint4 v = *reinterpret_cast<const uint4*>(Ys + r * (D + 8) + c);
      if constexpr (std::is_same_v<OT, half>) {
        bad |= ((v.x & 0x7C00u) == 0x7C00u) | ((v.x & 0x7C000000u) == 0x7C000000u) |
               ((v.y & 0x7C00u) == 0x7C00u) | ((v.y & 0x7C000000u) == 0x7C000000u) |
               ((v.z & 0x7C00u) == 0x7C00u) | ((v.z & 0x7C000000u) == 0x7C000000u) |
               ((v.w & 0x7C00u) == 0x7C00u) | ((v.w & 0x7C000000u) == 0x7C000000u);
      } else {
        bad |= ((v.x & 0x7F80u) == 0x7F80u) | ((v.x & 0x7F800000u) == 0x7F800000u) |
               ((v.y & 0x7F80u) == 0x7F80u) | ((v.y & 0x7F800000u) == 0x7F800000u) |
               ((v.z & 0x7F80u) == 0x7F80u) | ((v.z & 0x7F800000u) == 0x7F800000u) |
               ((v.w & 0x7F80u) == 0x7F80u) | ((v.w & 0x7F800000u) == 0x7F800000u);
      }
      *reinterpret_cast<uint4*>(out + (size_t)rl_ep * outRowStride + (size_t)i * outPosStride + (size_t)h * D + c) = v;
    }
  }
  if (__any_sync(0xffffffffu, bad != 0u) && lane == 0 && pvOvf) {
    atomicExch(pvOvf, 1u);
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)BlkIdx; (void)BlkCnt; (void)out;
  (void)n; (void)heads; (void)scale; (void)rowsTotal; (void)rowStride; (void)posStride;
  (void)outRowStride; (void)outPosStride; (void)pvOvf;
#endif
}

#if LF_SPARSE_GRID80_D64
template <class OT>
inline bool launchImpl(const half* qkvg, const half* bias, int stride, OT* out,
                       int n, int heads, size_t rows, float scale, bool trOut,
                       void* metaBuf, unsigned* pvOvf, cudaStream_t stream) {
  if (!bias || !metaBuf || n <= 0 || heads < 4 || heads > 16 || rows == 0 || (stride & 7) != 0) return false;
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out | (uintptr_t)metaBuf) & 15) != 0) return false;
  const int nqBlk = (n + D64_QB - 1) / D64_QB;
  const int nkBlk = (n + D64_BK - 1) / D64_BK;
  if (stride < nkBlk * D64_BK || nkBlk > D64_MAX_NK_BLK) return false;

  const size_t Wd = (size_t)heads * D64_D;
  const size_t posStride = 4 * Wd;
  const size_t rowStride = (size_t)n * posStride;
  const size_t outRowStride = trOut ? Wd : (size_t)n * Wd;
  const size_t outPosStride = trOut ? rows * Wd : Wd;
  if ((rowStride & 7) != 0 || (posStride & 7) != 0 || (outRowStride & 7) != 0 || (outPosStride & 7) != 0) return false;

  const int B = (int)rows;
  const int G = (B + D64_RB - 1) / D64_RB;
  const D64Layout m = layout(n, rows, heads);
  char* base = static_cast<char*>(metaBuf);
  half* Q_row = reinterpret_cast<half*>(base + m.offQrow);
  half* K_row = reinterpret_cast<half*>(base + m.offKrow);
  float* k_spr = reinterpret_cast<float*>(base + m.offKspr);
  uint8_t* q_bad = reinterpret_cast<uint8_t*>(base + m.offQbad);
  uint8_t* k_bad = reinterpret_cast<uint8_t*>(base + m.offKbad);
  float* b_q8 = reinterpret_cast<float*>(base + m.offBq8);
  float* b_q8max = reinterpret_cast<float*>(base + m.offBq8max);
  uint8_t* b_bad = reinterpret_cast<uint8_t*>(base + m.offBbad);
  uint8_t* BlkCnt = reinterpret_cast<uint8_t*>(base + m.offBlkCnt);
  int32_t* BlkIdx = reinterpret_cast<int32_t*>(base + m.offBlkIdx);

  ensureCfgArraysInit();
  int dev = -1;
  const D64Config* cfgPtr = nullptr;
  if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < MAX_DEVS) {
    cfgPtr = g_devCfg[dev].load(std::memory_order_acquire);
  }

  tsm64_pool_qkv_k<<<dim3((unsigned)nqBlk, (unsigned)(G * heads)), 128, 0, stream>>>(
      qkvg, Q_row, K_row, k_spr, q_bad, k_bad, B, n, heads, nqBlk, nkBlk);
  tsm64_agg_bias_k<<<dim3((unsigned)nkBlk, (unsigned)heads), 64, 0, stream>>>(
      bias, b_q8, b_q8max, b_bad, n, stride, nkBlk);

  const size_t selDynSmem = (size_t)8 * (size_t)nkBlk * (sizeof(float) + sizeof(uint32_t)) +
                            (size_t)16 * (size_t)nkBlk * sizeof(half);
  tsm64_select_k<<<dim3((unsigned)((nqBlk + 7) / 8), (unsigned)(G * heads)), 256, selDynSmem, stream>>>(
      Q_row, K_row, k_spr, q_bad, k_bad, b_q8, b_q8max, b_bad, cfgPtr, BlkIdx, BlkCnt,
      B, n, heads, nqBlk, nkBlk, scale * LOG2E);

#if LF_SPARSE_GRID80_D64_HIST
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
    armD64Hist();
  }
#endif

  size_t per = (size_t)(65535 / heads) * 2;
  per &= ~(size_t)(D64_RB - 1);
  if (per == 0) per = D64_RB;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = (rows - at < per) ? (rows - at) : per;
    const size_t gOffCnt = (at / D64_RB) * (size_t)heads * nqBlk;
    const size_t gOffIdx = gOffCnt * D64_MAX_NK_KEEP;
    const dim3 grid((unsigned)nqBlk, (unsigned)(heads * ((r + 1) / 2)));
    if constexpr (std::is_same_v<OT, half>) {
      sparseFlash80D64K<half, LF_SPARSE_GRID80_D64_HYB_EXP, 0><<<grid, 128, D64_SMEM_BYTES, stream>>>(
          qkvg + at * rowStride, bias, stride, BlkIdx + gOffIdx, BlkCnt + gOffCnt, out + at * outRowStride,
          n, heads, scale, r, rowStride, posStride, outRowStride, outPosStride, pvOvf);
    } else {
      sparseFlash80D64K<__nv_bfloat16, LF_SPARSE_GRID80_D64_HYB_EXP, 0><<<grid, 128, D64_SMEM_BYTES, stream>>>(
          qkvg + at * rowStride, bias, stride, BlkIdx + gOffIdx, BlkCnt + gOffCnt, out + at * outRowStride,
          n, heads, scale, r, rowStride, posStride, outRowStride, outPosStride, pvOvf);
    }
  }
  return true;
}
#endif  // LF_SPARSE_GRID80_D64

#if LF_SPARSE_GRID80_D64_FAST
// Per-device fast readiness and optional managed workspace (multi-device + capture safe).
std::atomic<int> g_fastDevState[MAX_DEVS];
std::atomic<void*> g_fastWs[MAX_DEVS];
std::atomic<size_t> g_fastWsBytes[MAX_DEVS];
std::mutex g_fastMutex;
std::once_flag g_fastInitFlag;

inline void ensureFastArraysInit() {
  std::call_once(g_fastInitFlag, [] {
    for (int i = 0; i < MAX_DEVS; ++i) {
      g_fastDevState[i].store(-1, std::memory_order_relaxed);
      g_fastWs[i].store(nullptr, std::memory_order_relaxed);
      g_fastWsBytes[i].store(0u, std::memory_order_relaxed);
    }
  });
}

template <int NK_KEEP_T>
inline bool checkFastTierAttrs() {
  cudaFuncAttributes aT{}, aH{}, aB{};
  if (cudaFuncGetAttributes(&aT, d64_fast_topk_k<NK_KEEP_T>) != cudaSuccess ||
      cudaFuncGetAttributes(&aH, sparseFlash80D64K<half, LF_SPARSE_GRID80_D64_FAST_HYB_EXP, NK_KEEP_T>) != cudaSuccess ||
      cudaFuncGetAttributes(&aB, sparseFlash80D64K<__nv_bfloat16, LF_SPARSE_GRID80_D64_FAST_HYB_EXP, NK_KEEP_T>) != cudaSuccess ||
      !validKernelImage(aT) || !validKernelImage(aH) || !validKernelImage(aB)) {
    return false;
  }
  return cudaFuncSetAttribute(sparseFlash80D64K<half, LF_SPARSE_GRID80_D64_FAST_HYB_EXP, NK_KEEP_T>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize, (int)D64_SMEM_BYTES) == cudaSuccess &&
         cudaFuncSetAttribute(sparseFlash80D64K<__nv_bfloat16, LF_SPARSE_GRID80_D64_FAST_HYB_EXP, NK_KEEP_T>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize, (int)D64_SMEM_BYTES) == cudaSuccess;
}

template <class OT, int NK_KEEP_T>
inline cudaError_t launchFastTier(
    const half* qkvg, const half* bias, int stride, OT* out,
    int B, int n, int heads, int nqBlk, int nkBlk, int G,
    float scale, size_t rows, size_t rowStride, size_t posStride,
    size_t outRowStride, size_t outPosStride,
    half* Q_blk, float* q_rad, uint8_t* q_bad,
    half* K_blk, float* k_rad, uint8_t* k_bad,
    float* b_lse, float* b_mean, float* b_pm,
    int32_t* BlkIdx, unsigned* pvOvf, cudaStream_t stream) {
  d64_fast_pool_qkv_k<<<dim3((unsigned)nqBlk, (unsigned)(G * heads)), 128, 0, stream>>>(
      qkvg, Q_blk, q_rad, q_bad, K_blk, k_rad, k_bad, B, n, heads, nqBlk, nkBlk);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  d64_fast_agg_bias_k<<<dim3((unsigned)nqBlk, (unsigned)heads), 128, 0, stream>>>(
      bias, b_lse, b_mean, b_pm, n, stride, nqBlk, nkBlk);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  d64_fast_topk_k<NK_KEEP_T><<<dim3((unsigned)((nqBlk + 3) / 4), (unsigned)(G * heads)), 128, 0, stream>>>(
      Q_blk, q_rad, K_blk, k_rad, k_bad, b_lse, b_mean, b_pm, BlkIdx, heads, nqBlk, nkBlk, scale);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  size_t per = (size_t)(65535 / heads) * 2;
  per &= ~(size_t)(D64_RB - 1);
  if (per == 0) per = D64_RB;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = (rows - at < per) ? (rows - at) : per;
    const size_t gOffIdx = (at / D64_RB) * (size_t)heads * (size_t)nqBlk * (size_t)NK_KEEP_T;
    const dim3 grid((unsigned)nqBlk, (unsigned)(heads * ((r + 1) / 2)));
    sparseFlash80D64K<OT, LF_SPARSE_GRID80_D64_FAST_HYB_EXP, NK_KEEP_T>
        <<<grid, 128, D64_SMEM_BYTES, stream>>>(
            qkvg + at * rowStride, bias, stride, BlkIdx + gOffIdx, nullptr, out + at * outRowStride,
            n, heads, scale, r, rowStride, posStride, outRowStride, outPosStride, pvOvf);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  }
  return cudaSuccess;
}

template <class OT>
inline bool launchFastImpl(const half* qkvg, const half* bias, int stride, OT* out,
                           int n, int heads, size_t rows, float scale, bool trOut,
                           void* metaBuf, unsigned* pvOvf, cudaStream_t stream,
                           cudaError_t* outErr) {
  if (outErr) *outErr = cudaSuccess;
  if (!qkvg || !bias || !out || n <= 0 || heads < 4 || heads > 16 || rows == 0 || (stride & 7) != 0) {
    return false;
  }
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15) != 0) return false;
  const int nqBlk = (n + D64_QB - 1) / D64_QB;
  const int nkBlk = (n + D64_BK - 1) / D64_BK;
  const int nkKeep = fastNkKeep(n);
  if (stride < nkBlk * D64_BK || nkBlk > D64_MAX_NK_BLK) return false;
  if (nkKeep != 8 && nkKeep != 16 && nkKeep != 24 && nkKeep != 32) return false;
  if (nkKeep >= nkBlk) return false;

  const size_t Wd = (size_t)heads * D64_D;
  const size_t posStride = 4 * Wd;
  const size_t rowStride = (size_t)n * posStride;
  const size_t outRowStride = trOut ? Wd : (size_t)n * Wd;
  const size_t outPosStride = trOut ? rows * Wd : Wd;
  if ((rowStride & 7) != 0 || (posStride & 7) != 0 || (outRowStride & 7) != 0 || (outPosStride & 7) != 0) {
    return false;
  }

  ensureFastArraysInit();
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MAX_DEVS) {
    (void)cudaGetLastError();
    return false;
  }
  if (g_fastDevState[dev].load(std::memory_order_acquire) != 1) {
    if (!fastReady(stream)) return false;
  }

  const D64FastLayout m = fastLayoutFor(n, rows, heads, nkKeep);
  void* ws = metaBuf;
  if (!ws) {
    void* devWs = g_fastWs[dev].load(std::memory_order_acquire);
    const size_t devBytes = g_fastWsBytes[dev].load(std::memory_order_acquire);
    if (!devWs || devBytes < m.totalBytes) {
      if (!prepareFastWorkspace(m.totalBytes, stream)) return false;
      devWs = g_fastWs[dev].load(std::memory_order_acquire);
      if (!devWs || g_fastWsBytes[dev].load(std::memory_order_acquire) < m.totalBytes) return false;
    }
    ws = devWs;
  }
  if (((uintptr_t)ws & 15) != 0) return false;

  const int B = (int)rows;
  const int G = (B + D64_RB - 1) / D64_RB;
  char* base = static_cast<char*>(ws);
  half* Q_blk     = reinterpret_cast<half*>(base + m.offQblk);
  float* q_rad    = reinterpret_cast<float*>(base + m.offQrad);
  uint8_t* q_bad  = reinterpret_cast<uint8_t*>(base + m.offQbad);
  half* K_blk     = reinterpret_cast<half*>(base + m.offKblk);
  float* k_rad    = reinterpret_cast<float*>(base + m.offKrad);
  uint8_t* k_bad  = reinterpret_cast<uint8_t*>(base + m.offKbad);
  float* b_lse    = reinterpret_cast<float*>(base + m.offBlse);
  float* b_mean   = reinterpret_cast<float*>(base + m.offBmean);
  float* b_pm     = reinterpret_cast<float*>(base + m.offBpm);
  int32_t* BlkIdx = reinterpret_cast<int32_t*>(base + m.offBlkIdx);

  cudaError_t err = cudaErrorInvalidValue;
  switch (nkKeep) {
    case 8:
      err = launchFastTier<OT, 8>(qkvg, bias, stride, out, B, n, heads, nqBlk, nkBlk, G, scale, rows,
                                  rowStride, posStride, outRowStride, outPosStride,
                                  Q_blk, q_rad, q_bad, K_blk, k_rad, k_bad, b_lse, b_mean, b_pm,
                                  BlkIdx, pvOvf, stream);
      break;
    case 16:
      err = launchFastTier<OT, 16>(qkvg, bias, stride, out, B, n, heads, nqBlk, nkBlk, G, scale, rows,
                                   rowStride, posStride, outRowStride, outPosStride,
                                   Q_blk, q_rad, q_bad, K_blk, k_rad, k_bad, b_lse, b_mean, b_pm,
                                   BlkIdx, pvOvf, stream);
      break;
    case 24:
      err = launchFastTier<OT, 24>(qkvg, bias, stride, out, B, n, heads, nqBlk, nkBlk, G, scale, rows,
                                   rowStride, posStride, outRowStride, outPosStride,
                                   Q_blk, q_rad, q_bad, K_blk, k_rad, k_bad, b_lse, b_mean, b_pm,
                                   BlkIdx, pvOvf, stream);
      break;
    case 32:
      err = launchFastTier<OT, 32>(qkvg, bias, stride, out, B, n, heads, nqBlk, nkBlk, G, scale, rows,
                                   rowStride, posStride, outRowStride, outPosStride,
                                   Q_blk, q_rad, q_bad, K_blk, k_rad, k_bad, b_lse, b_mean, b_pm,
                                   BlkIdx, pvOvf, stream);
      break;
    default:
      return false;
  }
  if (err != cudaSuccess) {
    if (outErr) *outErr = err;
    return false;
  }
  ++FAST_CALLS;
  return true;
}
#endif  // LF_SPARSE_GRID80_D64_FAST

}  // namespace

#if LF_SPARSE_GRID80_D64
bool prepareCfg(cudaStream_t stream) {
  ensureCfgArraysInit();
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MAX_DEVS) {
    (void)cudaGetLastError();
    return false;
  }
  if (g_devCfg[dev].load(std::memory_order_acquire) != nullptr) return true;

  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    (void)cudaGetLastError();
    return false;
  }

  std::lock_guard<std::mutex> lock(g_cfgMutex);
  if (g_devCfg[dev].load(std::memory_order_acquire) != nullptr) return true;
  D64Config* p = nullptr;
  if (cudaMalloc(&p, sizeof(D64Config)) != cudaSuccess || !p) {
    (void)cudaGetLastError();
    return false;
  }
  const D64Config& norm = cachedNormalCfg();
  if (cudaMemcpyAsync(p, &norm, sizeof(D64Config), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
    (void)cudaGetLastError();
    (void)cudaFree(p);
    return false;
  }
  g_devCfg[dev].store(p, std::memory_order_release);
  g_devCfgMode[dev].store(0, std::memory_order_release);
  return true;
}

void setPassConfig(bool isLastPass, cudaStream_t stream) {
  ensureCfgArraysInit();
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MAX_DEVS) {
    (void)cudaGetLastError();
    return;
  }
  D64Config* p = g_devCfg[dev].load(std::memory_order_acquire);
  if (!p) {
    if (!prepareCfg(stream)) return;
    p = g_devCfg[dev].load(std::memory_order_acquire);
    if (!p) return;
  }
  const int want = isLastPass ? 1 : 0;
  if (g_devCfgMode[dev].load(std::memory_order_acquire) == want) return;
  const D64Config& src = isLastPass ? cachedLastCfg() : cachedNormalCfg();
  if (cudaMemcpyAsync(p, &src, sizeof(D64Config), cudaMemcpyHostToDevice, stream) == cudaSuccess) {
    g_devCfgMode[dev].store(want, std::memory_order_release);
  } else {
    (void)cudaGetLastError();
  }
}

bool setCustomConfig(const D64Config& cfg, cudaStream_t stream) {
  ensureCfgArraysInit();
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MAX_DEVS) {
    (void)cudaGetLastError();
    return false;
  }
  D64Config* p = g_devCfg[dev].load(std::memory_order_acquire);
  if (!p) {
    if (!prepareCfg(stream)) return false;
    p = g_devCfg[dev].load(std::memory_order_acquire);
    if (!p) return false;
  }
  static D64Config kCustom{};
  {
    std::lock_guard<std::mutex> lock(g_cfgMutex);
    kCustom = cfg;
    if (cudaMemcpyAsync(p, &kCustom, sizeof(D64Config), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  g_devCfgMode[dev].store(2, std::memory_order_release);
  return true;
}

void releaseCfg() {
  ensureCfgArraysInit();
  std::lock_guard<std::mutex> lock(g_cfgMutex);
  int origDev = -1;
  (void)cudaGetDevice(&origDev);
  for (int i = 0; i < MAX_DEVS; ++i) {
    D64Config* p = g_devCfg[i].exchange(nullptr, std::memory_order_acq_rel);
    g_devCfgMode[i].store(-1, std::memory_order_release);
    if (p) {
      if (cudaSetDevice(i) == cudaSuccess) {
        (void)cudaFree(p);
      }
      (void)cudaGetLastError();
    }
  }
  if (origDev >= 0) {
    (void)cudaSetDevice(origDev);
    (void)cudaGetLastError();
  }
}

bool ready() {
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
    (void)cudaGetLastError();
    return false;
  }
  static std::atomic<int> devState[MAX_DEVS];
  static std::once_flag initFlag;
  std::call_once(initFlag, [] {
    for (int i = 0; i < MAX_DEVS; ++i) devState[i].store(-1, std::memory_order_relaxed);
  });
  if (dev < MAX_DEVS) {
    const int cached = devState[dev].load(std::memory_order_acquire);
    if (cached >= 0) return cached != 0;
  }
  int major = -1, minor = -1, maxSmemOptIn = 0, perSm = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmemOptIn, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    if (dev < MAX_DEVS) devState[dev].store(0, std::memory_order_release);
    return false;
  }
  const int cc = major * 10 + minor;
  if (!deviceOk(cc) || (size_t)maxSmemOptIn < D64_SMEM_BYTES || (size_t)perSm < 2 * D64_SMEM_BYTES) {
    if (dev < MAX_DEVS) devState[dev].store(0, std::memory_order_release);
    return false;
  }
  cudaFuncAttributes aH{}, aB{}, aP{}, aA{}, aS{};
  const bool ok =
      cudaFuncGetAttributes(&aH, sparseFlash80D64K<half, LF_SPARSE_GRID80_D64_HYB_EXP, 0>) == cudaSuccess &&
      cudaFuncGetAttributes(&aB, sparseFlash80D64K<__nv_bfloat16, LF_SPARSE_GRID80_D64_HYB_EXP, 0>) == cudaSuccess &&
      cudaFuncGetAttributes(&aP, tsm64_pool_qkv_k) == cudaSuccess &&
      cudaFuncGetAttributes(&aA, tsm64_agg_bias_k) == cudaSuccess &&
      cudaFuncGetAttributes(&aS, tsm64_select_k) == cudaSuccess &&
      validKernelImage(aH) &&
      validKernelImage(aB) &&
      validKernelImage(aP) &&
      validKernelImage(aA) &&
      validKernelImage(aS);
  if (!ok) {
    (void)cudaGetLastError();
    if (dev < MAX_DEVS) devState[dev].store(0, std::memory_order_release);
    return false;
  }
  const bool setOk =
      cudaFuncSetAttribute(sparseFlash80D64K<half, LF_SPARSE_GRID80_D64_HYB_EXP, 0>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)D64_SMEM_BYTES) == cudaSuccess &&
      cudaFuncSetAttribute(sparseFlash80D64K<__nv_bfloat16, LF_SPARSE_GRID80_D64_HYB_EXP, 0>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)D64_SMEM_BYTES) == cudaSuccess &&
      cudaFuncSetAttribute(tsm64_select_k,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(D64_MAX_NK_BLK * 96)) == cudaSuccess;
  if (!setOk) {
    (void)cudaGetLastError();
    if (dev < MAX_DEVS) devState[dev].store(0, std::memory_order_release);
    return false;
  }
#if LF_SPARSE_GRID80_D64_HIST
  armD64Hist();
#endif
  if (dev < MAX_DEVS) devState[dev].store(1, std::memory_order_release);
  return true;
}

bool launchF16(const half* qkvg, const half* bias, int stride, half* out,
               int n, int heads, size_t rows, float scale, bool trOut,
               void* metaBuf, unsigned* pvOvf, cudaStream_t stream) {
  return launchImpl<half>(qkvg, bias, stride, out, n, heads, rows, scale, trOut, metaBuf, pvOvf, stream);
}

bool launchBf16(const half* qkvg, const half* bias, int stride, __nv_bfloat16* out,
                int n, int heads, size_t rows, float scale, bool trOut,
                void* metaBuf, unsigned* pvOvf, cudaStream_t stream) {
  return launchImpl<__nv_bfloat16>(qkvg, bias, stride, out, n, heads, rows, scale, trOut, metaBuf, pvOvf, stream);
}
#endif  // LF_SPARSE_GRID80_D64

#if LF_SPARSE_GRID80_D64_FAST
bool fastReady(cudaStream_t stream) {
  ensureFastArraysInit();
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MAX_DEVS) {
    (void)cudaGetLastError();
    return false;
  }
  const int cached = g_fastDevState[dev].load(std::memory_order_acquire);
  if (cached >= 0) return cached != 0;

  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    (void)cudaGetLastError();
    return false;
  }

  std::lock_guard<std::mutex> lock(g_fastMutex);
  const int recheck = g_fastDevState[dev].load(std::memory_order_acquire);
  if (recheck >= 0) return recheck != 0;

  int major = -1, minor = -1, maxSmemOptIn = 0, perSm = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmemOptIn, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    g_fastDevState[dev].store(0, std::memory_order_release);
    return false;
  }
  const int cc = major * 10 + minor;
  if (!fastDeviceOk(cc) || (size_t)maxSmemOptIn < D64_SMEM_BYTES || (size_t)perSm < 2 * D64_SMEM_BYTES) {
    g_fastDevState[dev].store(0, std::memory_order_release);
    return false;
  }

  cudaFuncAttributes aP{}, aA{};
  const bool ok =
      cudaFuncGetAttributes(&aP, d64_fast_pool_qkv_k) == cudaSuccess &&
      cudaFuncGetAttributes(&aA, d64_fast_agg_bias_k) == cudaSuccess &&
      validKernelImage(aP) &&
      validKernelImage(aA) &&
      checkFastTierAttrs<8>() &&
      checkFastTierAttrs<16>() &&
      checkFastTierAttrs<24>() &&
      checkFastTierAttrs<32>();
  if (!ok) {
    (void)cudaGetLastError();
    g_fastDevState[dev].store(0, std::memory_order_release);
    return false;
  }
  g_fastDevState[dev].store(1, std::memory_order_release);
  return true;
}

bool prepareFastWorkspace(size_t bytes, cudaStream_t stream) {
  ensureFastArraysInit();
  if (bytes == 0) return true;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MAX_DEVS) {
    (void)cudaGetLastError();
    return false;
  }
  if (g_fastWs[dev].load(std::memory_order_acquire) != nullptr &&
      g_fastWsBytes[dev].load(std::memory_order_acquire) >= bytes) {
    return true;
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    (void)cudaGetLastError();
    return false;
  }
  std::lock_guard<std::mutex> lock(g_fastMutex);
  if (g_fastWs[dev].load(std::memory_order_acquire) != nullptr &&
      g_fastWsBytes[dev].load(std::memory_order_acquire) >= bytes) {
    return true;
  }
  void* fresh = nullptr;
  if (cudaMalloc(&fresh, bytes) != cudaSuccess || !fresh) {
    (void)cudaGetLastError();
    return false;
  }
  void* old = g_fastWs[dev].exchange(fresh, std::memory_order_acq_rel);
  g_fastWsBytes[dev].store(bytes, std::memory_order_release);
  if (old) {
    (void)cudaStreamSynchronize(stream);
    (void)cudaFree(old);
    (void)cudaGetLastError();
  }
  return true;
}

void releaseFast() {
  ensureFastArraysInit();
  std::lock_guard<std::mutex> lock(g_fastMutex);
  int origDev = -1;
  (void)cudaGetDevice(&origDev);
  for (int i = 0; i < MAX_DEVS; ++i) {
    void* p = g_fastWs[i].exchange(nullptr, std::memory_order_acq_rel);
    g_fastWsBytes[i].store(0u, std::memory_order_release);
    if (p) {
      if (cudaSetDevice(i) == cudaSuccess) {
        (void)cudaFree(p);
      }
      (void)cudaGetLastError();
    }
  }
  if (origDev >= 0) {
    (void)cudaSetDevice(origDev);
    (void)cudaGetLastError();
  }
  FAST_PASS_DENSE = false;
  FAST_CALLS = 0;
}

bool launchFastF16(const half* qkvg, const half* bias, int stride, half* out,
                   int n, int heads, size_t rows, float scale, bool trOut,
                   void* metaBuf, unsigned* pvOvf, cudaStream_t stream,
                   cudaError_t* outErr) {
  return launchFastImpl<half>(qkvg, bias, stride, out, n, heads, rows, scale, trOut,
                              metaBuf, pvOvf, stream, outErr);
}

bool launchFastBf16(const half* qkvg, const half* bias, int stride, __nv_bfloat16* out,
                    int n, int heads, size_t rows, float scale, bool trOut,
                    void* metaBuf, unsigned* pvOvf, cudaStream_t stream,
                    cudaError_t* outErr) {
  return launchFastImpl<__nv_bfloat16>(qkvg, bias, stride, out, n, heads, rows, scale, trOut,
                                       metaBuf, pvOvf, stream, outErr);
}
#endif  // LF_SPARSE_GRID80_D64_FAST

}  // namespace sparsegrid80_d64
#endif  // LF_SPARSE_GRID80_D64 || LF_SPARSE_GRID80_D64_FAST
