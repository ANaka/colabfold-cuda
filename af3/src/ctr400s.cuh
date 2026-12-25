// ctr400s.cuh - the 16-bit triangle contraction on 400/416-row planes (Bench7 400 tokens + off-grid 416)
// on Hopper, in place of cuBLASLt's batched GEMM (nvjet 144x128, 53 us standalone):
//   p[c][r][s] = alpha sum_k x[c][r][k] y[c][s][k]   (x, y bf16 [C][ld][ld], K contiguous; p bf16, not in place; f32 accumulation)
// A persistent warp-specialised wgmma GEMM: output tiles of 128 rows x 208 columns (400 = 2 x 208 - 16, 416 = 2 x 208: the columns
// past the plane are TMA zeros and are not stored; 208 columns are 416 bytes, so every stored row starts on a 32-byte sector), K in
// 64-wide tiles under the 128B swizzle through a ring of [x 128 x 64 | y 208 x 64] stages. One loader thread; two consumer warpgroups
// each multiply 64 rows of the tile against the whole y tile (m64n208k16) and stage their 64 x 208 product for a TMA store that drains
// under the next tile's main loop. The products are the same f32 sums in the same k order as cuBLASLt's: the bytes are equal.
// (#280 Travis Pinney: extend to np=416; #1016 WARP / Stanislav S Moroz / Travis Pinney: constexpr LAST_KS cuts zero-padded tail
//  k-steps (1 at 400, 2 at 416), XOR tile decode balances L2, and mt==3 tail rows 384..415 skip the idle WG with alternating owner.)
#pragma once
#include "tc8_90.cuh"
#ifndef CTR_DEVI
#define CTR_DEVI __device__ __forceinline__
#endif
#include "ctrS_mma.inc"

namespace ctr4s {
using namespace tc8;
#ifndef CTR_DEVI
#define CTR_DEVI __device__ __forceinline__
#endif
#if LF_TC8
using namespace ::ctrSm;
#endif
constexpr int BM = 128, BN = 208, A_T = BM * 128, B_T = BN * 128, STAGE = A_T + B_T, STG = BM * BN * 2;
constexpr int NST_FIT = (232448 - 1024 - 512 - STG) / STAGE;
constexpr int NST = NST_FIT > 8 ? 8 : NST_FIT;           // (4 stages)
constexpr int OFF_C = NST * STAGE, OFF_BAR = OFF_C + STG;
constexpr int SMEM = OFF_BAR + (2 * NST) * 8 + 1024;
static_assert(NST >= 2 && SMEM <= 232448 && (B_T % 1024) == 0, "ctr4s shared memory");
struct Params { CUtensorMap ma, mb, mp; int MT, NT, tiles, kt, trig; float alpha; };
inline int ON = 1;      // (--ctr400=0: cuBLASLt as before)
inline bool applies(int np, int m) { return m <= 0 && (np == 400 || np == 416) && hopperKernels(); }
#if LF_TC8
template <int LAST_KS = 4>
__global__ void __launch_bounds__(384, 1) contract4sK(const __grid_constant__ Params p) {
  static_assert(LAST_KS >= 1 && LAST_KS <= 4, "ctr4s LAST_KS");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + OFF_BAR);
  uint64_t* empty = full + NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  if (tid == 0) {
    pfTmaps(&p.ma, &p.mb, &p.mp);
    for (int i = 0; i < NST; ++i) { barInit(full + i, 1); barInit(empty + i, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  if (p.trig == 1) { PDL_TRIGGER(); }
  const int per = p.MT * p.NT;
  auto decodeTile = [&](int t, int& c, int& mt, int& nt) __attribute__((always_inline)) {
    c = t / per;
    const int r = t - c * per;
    if (p.MT == 4 && p.NT == 2) {
      nt = (r >> 2) & 1;
      mt = (r & 3) ^ (nt << 1) ^ (c & 1);
    } else {
      mt = r / p.NT;
      nt = r - mt * p.NT;
    }
  };
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 256) {
      int slot = 0, lap = 0, cnt = 0;
      for (int t = blockIdx.x; t < p.tiles; t += gridDim.x) {
        int c, mt, nt;
        decodeTile(t, c, mt, nt);
        for (int kt = 0; kt < p.kt; ++kt) {
          if (cnt >= NST) barWait(empty + slot, (uint32_t)((lap - 1) & 1));
          const uint32_t st = su(smem) + (uint32_t)(slot * STAGE);
          barExpect(full + slot, (uint32_t)STAGE);
          tma3(st, &p.ma, full + slot, kt * 64, mt * BM, c);
          tma3(st + A_T, &p.mb, full + slot, kt * 64, nt * BN, c);
          ++cnt; slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int w = wg, g = lane >> 2, q = lane & 3;
  const bool lead = wiw == 0 && lane == 0;
  uint8_t* stg = smem + OFF_C + w * (64 * BN * 2);
  const float al = p.alpha;
  int slot = 0, lap = 0, pass = 0;
  bool stored = false;
  for (int t = blockIdx.x; t < p.tiles; t += gridDim.x, ++pass) {
    int c, mt, nt;
    decodeTile(t, c, mt, nt);
    const bool isTail = (mt == 3);
    const int owner = isTail ? ((pass >> 2) & 1) : w;
    if (isTail && w != owner) {
      for (int kt = 0; kt < p.kt; ++kt) {
        barWait(full + slot, (uint32_t)(lap & 1));
        if (lead) barArrive(empty + slot);
        slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
      }
      continue;
    }
    const int aRowW = isTail ? 0 : w;
    float d[BN / 2];
    const int ktFull = (LAST_KS < 4) ? (p.kt - 1) : p.kt;
    for (int kt = 0; kt < ktFull; ++kt) {
      barWait(full + slot, (uint32_t)(lap & 1));
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(smem) + (uint32_t)(slot * STAGE) + (uint32_t)(aRowW * 64 * 128), b0 = su(smem) + (uint32_t)(slot * STAGE + A_T);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) smmaN<BN>(kt == 0 && ks == 0, d, desc128(a0 + ks * 32), desc128(b0 + ks * 32));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      if (kt >= 1) {
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (lead) barArrive(empty + (slot == 0 ? NST - 1 : slot - 1));
      }
      slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
    }
    if constexpr (LAST_KS < 4) {
      barWait(full + slot, (uint32_t)(lap & 1));
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(smem) + (uint32_t)(slot * STAGE) + (uint32_t)(aRowW * 64 * 128), b0 = su(smem) + (uint32_t)(slot * STAGE + A_T);
#pragma unroll
      for (int ks = 0; ks < LAST_KS; ++ks) smmaN<BN>(ktFull == 0 && ks == 0, d, desc128(a0 + ks * 32), desc128(b0 + ks * 32));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      if (ktFull >= 1) {
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (lead) barArrive(empty + (slot == 0 ? NST - 1 : slot - 1));
      }
      slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (lead) barArrive(empty + (slot == 0 ? NST - 1 : slot - 1));
#pragma unroll
    for (int i = 0; i < BN / 2; ++i) { asm volatile("" : "+f"(d[i]) :: "memory"); }
    if (stored && lead) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      uint32_t* row = reinterpret_cast<uint32_t*>(stg + (16 * wiw + g + 8 * hr) * (BN * 2) + 4 * q);
#pragma unroll
      for (int j = 0; j < BN / 8; ++j) {
        const float v0 = d[4 * j + 2 * hr], v1 = d[4 * j + 2 * hr + 1];
        row[4 * j] = (al == 1.f) ? packB(v0, v1) : packB(al * v0, al * v1);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
    if (lead) {
      asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                   :: "l"(&p.mp), "r"(su(stg)), "r"(nt * BN), "r"(mt * BM + 64 * aRowW), "r"(c) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
    stored = true;
  }
  if (lead) { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
}
#else
template <int LAST_KS = 4>
__global__ void contract4sK(const __grid_constant__ Params p) {}
#endif
// P[r][s] = alpha sum_k x[r][k] y[s][k] per channel on 400/416-row planes (rows np apart, p apart from x and y); false elsewhere
inline bool contract(int np, int m, size_t cs, int C, float alpha, const __nv_bfloat16* x, const __nv_bfloat16* y, __nv_bfloat16* p, int trig) {
  if (!ON || !applies(np, m)) return false;
  const int n = np;
  Params q;
  const std::array<uint64_t, 3> dims = { (uint64_t)n, (uint64_t)n, (uint64_t)C };
  const std::array<uint64_t, 2> str = { (uint64_t)np * 2, (uint64_t)cs * 2 };
  const auto T = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
  q.ma = tc5a::map3(T, x, dims, str, { 64, (uint32_t)BM, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  q.mb = tc5a::map3(T, y, dims, str, { 64, (uint32_t)BN, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  q.mp = tc5a::map3(T, p, dims, str, { (uint32_t)BN, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  q.MT = (n + BM - 1) / BM; q.NT = (n + BN - 1) / BN; q.tiles = C * q.MT * q.NT; q.kt = (n + 63) / 64;
  q.trig = trig; q.alpha = alpha;
  static const int sms = [] { int dev = 0, k = 114; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&k, cudaDevAttrMultiProcessorCount, dev)); return k; }();
  if (n == 400) {
    static LF_TLS bool attr400 = false;
    if (!attr400) { smemAttrNamed(contract4sK<1>, (size_t)SMEM, "ctr4s::contract4sK<1>"); attr400 = true; }
    pdlLaunch(contract4sK<1>, dim3((unsigned)std::min(q.tiles, sms)), dim3(384), (size_t)SMEM, q);
  } else if (n == 416) {
    static LF_TLS bool attr416 = false;
    if (!attr416) { smemAttrNamed(contract4sK<2>, (size_t)SMEM, "ctr4s::contract4sK<2>"); attr416 = true; }
    pdlLaunch(contract4sK<2>, dim3((unsigned)std::min(q.tiles, sms)), dim3(384), (size_t)SMEM, q);
  } else {
    static LF_TLS bool attr4 = false;
    if (!attr4) { smemAttrNamed(contract4sK<4>, (size_t)SMEM, "ctr4s::contract4sK<4>"); attr4 = true; }
    pdlLaunch(contract4sK<4>, dim3((unsigned)std::min(q.tiles, sms)), dim3(384), (size_t)SMEM, q);
  }
  return true;
}
}  // namespace ctr4s
