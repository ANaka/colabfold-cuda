// gout90.cuh - the grid attention's output projection and residual on Hopper (sm_90a), gridOutK's contract (fusedtriangle.cuh) at
// 128 channels for a bf16 pair: pair[(a, b)] (rows) or pair[(b, a)] (columns) += gathered[(a, b)] Wout (+ ob), whole grid rows.
// Persistent blocks of three warpgroups, each streaming tiles of 64 positions of one grid row through a ring of two stages of its
// own: the gathered tile (f16, the K-major A operand as TMA lays it) and the pair tile it updates (a 3-d map, so the column
// direction's 64 pair rows come and go as one box), the weight resident (K-major, 32 KB), one m64n128 product a tile, the residual
// formed in the pair tile in shared memory and stored by TMA.
#pragma once
#include <cuda/annotated_ptr>
#include "gin90.cuh"

namespace gout90 {
inline int goutL2Mask() {
  static const int m = getenv("AF3_GOUT_L2") ? atoi(getenv("AF3_GOUT_L2")) : 2;
  return m;
}
inline uint64_t goutL2Prop(int mode) {
  using A = cuda::access_property;
  if (mode == 1) return static_cast<uint64_t>(A{A::streaming{}});
  if (mode == 2) return static_cast<uint64_t>(A{A::persisting{}});
  return static_cast<uint64_t>(A{});
}
inline float goutPairOutFrac() {
  const int f = (goutL2Mask() >> 1) & 3;
  return f == 1 ? 1.f : (f == 2 ? 0.5f : (f == 3 ? 0.25f : 0.f));
}
#if LF_GIN90
TR90_DEVI uint64_t goutL2Pol(uint64_t prop) {
  uint64_t pol;
  asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(pol) : "l"(prop));
  return pol;
}
TR90_DEVI uint64_t goutPairOutPol(uint64_t prop, float frac) {
  uint64_t pol = goutL2Pol(prop);
  if (frac > 0.f) asm("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(pol) : "f"(frac));
  return pol;
}
TR90_DEVI void tma3LoadHint(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(dst), "l"(m), "r"(tr90::su(bar)), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
TR90_DEVI void tma3StoreHint(const CUtensorMap* m, uint32_t src, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4}], [%1], %5;\n"
               :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
#endif
constexpr int C = 128, R = 3, NTHR = R * 128, TILE = 32768;           // a stage: the gathered tile (2 slabs of 8 KB), the pair tile likewise
constexpr int W_O = R * 2 * TILE, OB_O = W_O + 32768, BAR_O = OB_O + C * 4, SMEM = BAR_O + (R * 2 + 1) * 8 + 1024;
static_assert(SMEM <= 232448, "gout90 shared memory");

struct Params {
  CUtensorMap mx;            // gathered f16 [rows][C]: dims {C, rows, 1}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mp;            // the pair bf16 [n][n][C]: dims {C, n, n}, box {64, 64, 1} (rows) or {64, 1, 64} (columns), 128B swizzle
  CUtensorMap mw;            // Wout K-major f16 [C (n)][C (k)]: dims {C, C, 1}, box {64, 128, 1}, 128B swizzle
  const float* ob;
  int n, a0, tilesRow, tiles; bool tr;
};

__global__ void __launch_bounds__(NTHR, 1) gout90K(const __grid_constant__ Params p) {
#if LF_GIN90
  using namespace tr90;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sW = smem + W_O;
  float* sOb = reinterpret_cast<float*>(smem + OB_O);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + BAR_O);       // [warpgroup][stage]
  uint64_t* wBar = full + R * 2;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  for (int i = tid; i < gout90::C; i += NTHR) sOb[i] = p.ob ? p.ob[i] : 0.f;
  if (tid == 0) {
    for (int s = 0; s < R * 2; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 32768);
    tma3(su(sW), &p.mw, wBar, 0, 0); tma3(su(sW) + 16384, &p.mw, wBar, 64, 0);
  }
  __syncthreads();
  // this warpgroup's tiles: (blockIdx.x R + wg), + gridDim.x R, ...; tile t is grid row a0 + t / tilesRow, positions 64 (t % tilesRow) ..
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x * R + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto issue = [&](int k) {
    const int t = first + k * stride, s = wg * 2 + (k & 1), ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * TILE;
    barExpect(full + s, TILE);
    tma3(st, &p.mx, full + s, 0, ar * p.n + b0); tma3(st + 8192, &p.mx, full + s, 64, ar * p.n + b0);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl)
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                   :: "r"(st + 16384 + sl * 8192), "l"(&p.mp), "r"(su(full + s)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
  };
  if (issuer) { if (nIter > 0) issue(0); if (nIter > 1) issue(1); }
  barWait(wBar, 0);
  const uint64_t dw = desc(su(sW));
  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride, s = wg * 2 + (k & 1), ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * TILE;
    float acc[64];
    barWait(full + s, (k >> 1) & 1);
    wgFence();
    {
      const uint64_t dx = desc(st);
      const uint32_t alo = (uint32_t)dx, ahi = (uint32_t)(dx >> 32), blo = (uint32_t)dw, bhi = (uint32_t)(dw >> 32);
      gin90::mmaSS<0, 0, 0>(acc, alo, ahi, blo, bhi); gin90::mmaSS<32, 32>(acc, alo, ahi, blo, bhi);
      gin90::mmaSS<64, 64>(acc, alo, ahi, blo, bhi); gin90::mmaSS<96, 96>(acc, alo, ahi, blo, bhi);
      gin90::mmaSS<8192, 16384>(acc, alo, ahi, blo, bhi); gin90::mmaSS<8192 + 32, 16384 + 32>(acc, alo, ahi, blo, bhi);
      gin90::mmaSS<8192 + 64, 16384 + 64>(acc, alo, ahi, blo, bhi); gin90::mmaSS<8192 + 96, 16384 + 96>(acc, alo, ahi, blo, bhi);
    }
    wgCommit();
    wgWait0();
    fenceF(acc);
    // the residual in the pair tile (this thread rows g and g + 8 of the warp's 16, columns 8 nb + 2 q and one more)
    uint8_t* sP = smem + s * TILE + 16384;
    const uint32_t rl = 16 * wiw + g;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 b = *reinterpret_cast<const float2*>(sOb + 8 * nb + 2 * q);
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      *r0 = packB(bflo(x0) + (acc[4 * nb] + b.x), bfhi(x0) + (acc[4 * nb + 1] + b.y));
      *r1 = packB(bflo(x1) + (acc[4 * nb + 2] + b.x), bfhi(x1) + (acc[4 * nb + 3] + b.y));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sP) + sl * 8192), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (k + 2 < nIter) {                 // (the stage's next tile once this one's store has read it)
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issue(k + 2);
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

// The gated form (fl90::GATE_OUT): `gathered` comes UNGATED and the gate is made here, gate = sigmoid(LN(pair) Wg + qb) at the very
// positions of the pair tile this kernel loads for the residual - LayerNormed in registers (a thread's two rows are a quad's: sums by
// two shuffles) into the A fragments of a product with the gate's weight (resident beside Wout), the gathered tile then gated in
// place in shared memory ahead of the output product. gin90 writes a quarter less and flash90 reads a quarter less for it.
// RG warpgroups share ONE ring of NS stages: the block's tiles in turn, tile j in stage j % NS and warpgroup j % RG's - so the tiles in
// flight are what the shared memory holds beside the two weights (five), not a whole number a warpgroup.
template <int RG, int NS> struct LayG {
  static constexpr int W_O = NS * TILE, WG_O = W_O + 32768, F_O = WG_O + 32768, BAR_O = F_O + 4 * C * 4;
  static constexpr int ISS_O = BAR_O + (NS + 1) * 8, SMEM = ISS_O + NS * 4, NTHR = RG * 128;      // (no slack: the kernel's only shared memory, aligned by its declaration)
};
struct ParamsG {
  CUtensorMap mx, mp, mw;    // as Params
  CUtensorMap mwg;           // the attention's input weight K-major f16 [512 (n)][C (k)]: the gate's 128 columns from row 384
  const float* ob; const float* qb; const float* gamma; const float* beta;
  int n, a0, tilesRow, tiles; bool tr;
};
template <int RG, int NS>
__global__ void __launch_bounds__(RG * 128, 1) goutg90K(const __grid_constant__ ParamsG p) {
#if LF_GIN90
  using namespace tr90;
  using L = LayG<RG, NS>;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem + L::W_O;
  uint8_t* sWg = smem + L::WG_O;
  float* sOb = reinterpret_cast<float*>(smem + L::F_O);
  float* sQb = sOb + gout90::C; float* sGm = sQb + gout90::C; float* sBt = sGm + gout90::C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR_O);       // [stage]
  uint64_t* wBar = full + NS;
  volatile int* issued = reinterpret_cast<volatile int*>(smem + L::ISS_O);     // [stage]: the tile whose loads are in it (see the wait)
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if (tid < NS) issued[tid] = -1;
  for (int i = tid; i < gout90::C; i += L::NTHR) {
    sOb[i] = p.ob ? p.ob[i] : 0.f; sQb[i] = p.qb ? p.qb[384 + i] : 0.f; sGm[i] = p.gamma[i]; sBt[i] = p.beta[i];
  }
  if (tid == 0) {
    for (int s = 0; s < NS; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 65536);
    tma3(su(sW), &p.mw, wBar, 0, 0); tma3(su(sW) + 16384, &p.mw, wBar, 64, 0);
    tma3(su(sWg), &p.mwg, wBar, 0, 384); tma3(su(sWg) + 16384, &p.mwg, wBar, 64, 384);
  }
  __syncthreads();
  // the block's tiles: blockIdx.x, + gridDim.x, ...; tile j of them in stage j % NS, worked by warpgroup j % RG
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto issue = [&](int k) {
    const int t = first + k * stride, s = k % NS, ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * TILE;
    barExpect(full + s, TILE);
    tma3(st, &p.mx, full + s, 0, ar * p.n + b0); tma3(st + 8192, &p.mx, full + s, 64, ar * p.n + b0);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl)
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                   :: "r"(st + 16384 + sl * 8192), "l"(&p.mp), "r"(su(full + s)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
    issued[s] = k;
  };
  if (tid == 0) { for (int k = 0; k < NS && k < nIter; ++k) issue(k); }
  barWait(wBar, 0);
  const uint64_t dw = desc(su(sW)), dwg = desc(su(sWg));
  const uint32_t rl = 16 * wiw + g;
  for (int k = wg; k < nIter; k += RG) {
    const int t = first + k * stride, s = k % NS, ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * TILE;
    uint8_t* sX = smem + s * TILE;
    uint8_t* sP = sX + 16384;
    // 🔴 a stage's phases belong to DIFFERENT warpgroups here, and an mbarrier wait knows a phase by its parity alone: a warpgroup
    // that arrives before the tile one phase back has even landed would read that phase's parity as 'done'. So it first waits
    // until its own tile's loads have been issued into the stage - from then the parity is this phase's.
    while (issued[s] != k) {}
    barWait(full + s, (k / NS) & 1);
    // ---- LN of this thread's two pair rows (rl and rl + 8: columns 8 nb + 2 q and one more), into the gate product's A fragments
    uint32_t af[8][4];
    {
      uint32_t x0[16], x1[16];
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sP + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        x0[nb] = r0[0]; x1[nb] = r0[8 * 128 / 4];
        s0 += bflo(x0[nb]) + bfhi(x0[nb]); s1 += bflo(x1[nb]) + bfhi(x1[nb]);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = bflo(x0[nb]) - m0, b = bfhi(x0[nb]) - m0, c = bflo(x1[nb]) - m1, d = bfhi(x1[nb]) - m1;
        v0 = fmaf(a, a, v0); v0 = fmaf(b, b, v0); v1 = fmaf(c, c, v1); v1 = fmaf(d, d, v1);
      }
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float i0 = rsqrtf(v0 * (1.f / gout90::C) + 1e-5f), i1 = rsqrtf(v1 * (1.f / gout90::C) + 1e-5f);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = *reinterpret_cast<const float2*>(sGm + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBt + 8 * nb + 2 * q);
        af[nb >> 1][(nb & 1) * 2] = packH(fmaf((bflo(x0[nb]) - m0) * i0, gm.x, bt.x), fmaf((bfhi(x0[nb]) - m0) * i0, gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf((bflo(x1[nb]) - m1) * i1, gm.x, bt.x), fmaf((bfhi(x1[nb]) - m1) * i1, gm.y, bt.y));
      }
    }
    float acc[64];
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
      mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    // ---- the gathered tile gated directly into af[8][4] registers (no sX write-back, fence or barSync), then mmaRS with Wout
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 qb = *reinterpret_cast<const float2*>(sQb + 8 * nb + 2 * q);
      const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sX + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(r0));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(r0 + 8 * 128 / 4));
      af[nb >> 1][(nb & 1) * 2] = packH(a.x * sg(acc[4 * nb] + qb.x), a.y * sg(acc[4 * nb + 1] + qb.y));
      af[nb >> 1][(nb & 1) * 2 + 1] = packH(b.x * sg(acc[4 * nb + 2] + qb.x), b.y * sg(acc[4 * nb + 3] + qb.y));
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
      mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 b = *reinterpret_cast<const float2*>(sOb + 8 * nb + 2 * q);
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      *r0 = packB(bflo(x0) + (acc[4 * nb] + b.x), bfhi(x0) + (acc[4 * nb + 1] + b.y));
      *r1 = packB(bflo(x1) + (acc[4 * nb + 2] + b.x), bfhi(x1) + (acc[4 * nb + 3] + b.y));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sP) + sl * 8192), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (k + NS < nIter) {                // (the stage's next tile once this one's store has read it)
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issue(k + NS);
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}
template <int RG, int NS>
inline void runGate(const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr) {
  using L = LayG<RG, NS>;
  static_assert(L::SMEM <= 232448, "gout90 (gated) shared memory");
  const fl90::GateOut& go = fl90::GATE_OUT;
  ParamsG p;
  p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                    tr ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(go.Wq, C, gin90::NQ), { (uint64_t)C, (uint64_t)gin90::NQ, 1 },
                     { (uint64_t)C * 2, (uint64_t)gin90::NQ * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ob = ob; p.qb = go.qb; p.gamma = go.gamma; p.beta = go.beta;
  p.n = n; p.a0 = (int)(q0 / n); p.tilesRow = (n + 63) / 64; p.tiles = (int)(rows / n) * p.tilesRow; p.tr = tr;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute((goutg90K<RG, NS>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::SMEM)); attr = true; }
  goutg90K<RG, NS><<<(unsigned)std::min(p.tiles, sms), L::NTHR, L::SMEM, STREAM>>>(p);
}

// ---------------------------------------------------------------- fused column goutg90K + pairTransition (goutTrans90K)
// Eliminates the full bf16 pair write + read between column triangle attention and pair transition (128 ch, hidden 512):
//   Phase 1: ping-pong 2*sP (64 KB), sX gathered (32 KB), resident Wout (32 KB) + Wg (32 KB); register-gated mmaRS -> updates sP
//   Phase 2: quad-lane LN2 straight from updated pair registers into af[8][4] -> mmaRS64 against 4-slot W1/W2 ring (64 KB) -> TMA store sP.
//   0 spills, 168 regs, SMEM 231,560 <= 232,448. RELU=false: AF3 SwiGLU; RELU=true: AF2 ReLU + biases.
// (GT_ALU=1: goutTrans90K's tensor-idle phases on fewer instructions - one-pass LayerNorm statistics, the normalise as two
// FMAs, E8's x16 in the affine, the gate in f16x2; -DGT_ALU=0 for the earlier forms)
#ifndef GT_ALU
#define GT_ALU 1
#endif
#ifndef GT_HALF
#define GT_HALF 1
#endif
// OPUS 442ee0d4 / 8c0b26c6: consumer warpgroup ping-pong (named barriers 3/4) so one WG's tanh/e4m3 pack overlaps the other's WGMMA.
#ifndef GT_PP
#define GT_PP 1
#endif
#ifndef GT_PP16
#define GT_PP16 1
#endif
struct FuseTrans {
  bool want = false, active = false, relu = false;
  size_t doneRows = 0;
  const float *gmT = nullptr, *btT = nullptr, *b1 = nullptr, *b2 = nullptr;
  const half *W1 = nullptr, *W2 = nullptr;
  int edgePack = 1;
};
inline LF_TLS FuseTrans FUSE_TRANS;

struct LayT {
  static constexpr int NCWG = 2, NTHR = (1 + NCWG) * 128, HTILE = 16384, NSLOT = 4;
  static constexpr int X_O = 0, P_O = NCWG * HTILE, WOUT_O = P_O + 2 * NCWG * HTILE, WG_O = WOUT_O + 32768;
  static constexpr int WR_O = WG_O + 32768, F_O = WR_O + NSLOT * 16384, BAR_O = F_O + 4 * C * 4;
  static constexpr int SMEM = BAR_O + (2 + 4 + 2 * NSLOT + 1) * 8 + 16;
  static_assert(SMEM <= 232448, "goutTrans90K shared memory");
};
struct ParamsT {
  CUtensorMap mx, mp, mw, mwg, m1, m2;
  const float *ob, *qb, *gmG, *btG, *gmT, *btT, *b1, *b2;
  int n, a0, tilesRow, tiles, pairs;
  float eps;
  bool tr;
  CUtensorMap m1e, m2e;      // (E8: W1 and W2 as e4m3, their k axes in the register fragment's order - packE8K)
  float inv1 = 0.f, inv2 = 0.f;
  bool pk = false;           // (packed f16x2 silu(a)*b in 16-bit SwiGLU path, AF3_TR_PK=0 off)
  bool prePair = false;      // (preload sP + sW ring + Phase 1a before PDL_WAIT(), AF3_PRE_PAIR=0 off)
  uint64_t xProp = 0, pOutProp = 0;
  float pOutFrac = 0.f;
};
struct ParamsTE : ParamsT {
  CUtensorMap mxEdge, mpEdge;
  int bodyTiles;
};

#if LF_GIN90
template <int OFFB>
TR90_DEVI void mmaRS64(float (&d)[32], const uint32_t (&a)[4], uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %36, %38;\nmov.b64 db, {lb, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, db, 1, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo), "r"(bhi), "n"(OFFB >> 4));
}
// Start fused W2 from slice 0 via predicate scale-d, skipping acc zeroing (H100A fe1ae67 + E8 form).
template <int OFF>
TR90_DEVI void downFirst(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi, int j) {
  asm volatile(
    "{\n.reg .pred keep;\nsetp.ne.s32 keep, %71, 0;\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, keep, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4), "r"(j));
}
template <int OFF>
TR90_DEVI void downFirstE8(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi, int j) {
  asm volatile(
    "{\n.reg .pred keep;\nsetp.ne.s32 keep, %71, 0;\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, keep, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4), "r"(j));
}
template <int OFFB>
TR90_DEVI void mmaRS64_0(float (&d)[32], const uint32_t (&a)[4], uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %36, %38;\nmov.b64 db, {lb, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, db, 0, 1, 1, 0;\n}\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo), "r"(bhi), "n"(OFFB >> 4));
}
TR90_DEVI void chainRS64(float (&acc)[32], const uint32_t (&af)[8][4], uint64_t db) {
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mmaRS64_0<0>(acc, af[0], blo, bhi);       mmaRS64<32>(acc, af[1], blo, bhi);
  mmaRS64<64>(acc, af[2], blo, bhi);        mmaRS64<96>(acc, af[3], blo, bhi);
  mmaRS64<8192>(acc, af[4], blo, bhi);      mmaRS64<8192 + 32>(acc, af[5], blo, bhi);
  mmaRS64<8192 + 64>(acc, af[6], blo, bhi); mmaRS64<8192 + 96>(acc, af[7], blo, bhi);
}
#endif

// (dev/kbench, KB_ABL == 9: the kernel's own clock a phase - thread 0 of the first consumer warpgroup's... the block's thread
// that is `elect` in warpgroup cw == 0 - summed over its tiles)
// (dev/kbench, KB_ABL == 8: the E8 transition's two register operands' bytes at e4m3's ceiling - they are never in memory,
// so LF_E8_SAT's scan cannot see them: [0] LayerNorm bytes, [1] of them at the ceiling, [2] gated-activation bytes, [3] at the ceiling)
#if defined(KB_ABL) && KB_ABL == 8
__device__ unsigned long long GT_SAT[4];
__global__ void gtSatReadK(unsigned long long* out) { for (int i = 0; i < 4; ++i) { out[i] = GT_SAT[i]; GT_SAT[i] = 0; } }
__device__ __forceinline__ int gtCeil(uint32_t u) { int c = 0; for (int k = 0; k < 4; ++k) c += ((u >> (8 * k)) & 0x7Fu) == 0x7Eu; return c; }
#endif
#if defined(KB_ABL) && KB_ABL == 9
__device__ unsigned long long GT_CLK[8];
__global__ void gtClkReadK(unsigned long long* out) { for (int i = 0; i < 8; ++i) { out[i] = GT_CLK[i]; GT_CLK[i] = 0; } }
#define GT_CLK_DECL unsigned long long gt_t = 0
#define GT_CLK_START gt_t = clock64()
#define GT_CLK_MARK(i) do { const unsigned long long gt_n = clock64(); if (elect && cw == 0) atomicAdd(&GT_CLK[i], gt_n - gt_t); gt_t = gt_n; } while (0)
#else
#define GT_CLK_DECL
#define GT_CLK_START
#define GT_CLK_MARK(i)
#endif
// ---- E8 (the default where the card's 8-bit forms are on; AF3_GT_E8=0): the pair transition's three products on e4m3 operands - the LayerNormed pair at x16
// and the gated activation at x4 in registers, W1 and W2 e4m3 at one scale a tensor - where the f16 form runs at 46% of the
// f16 tensor rate (dev/af3.md, 2026-12-13). An e4m3 register fragment holds four k a register: this thread's channels
// 8 nb + 2 q (+1) land at hardware k = 32 s + 16 h + 4 q + j <- channel 32 s + 16 h + 8 (j >> 1) + 2 q + (j & 1), so the
// weights' k axis is packed in that order (a dot product does not care).
#if LF_GIN90
template <int OFF>
TR90_DEVI void mma64e8(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mma64e8z(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 0, 1, 1;\n}\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF, int SD = 1>
TR90_DEVI void mma128e8(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 0, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
TR90_DEVI uint32_t e8x2(float lo, float hi) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi)); return (uint32_t)r; }
TR90_DEVI uint32_t e8x2h(uint32_t h) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(r) : "r"(h)); return (uint32_t)r; }
TR90_DEVI void ldTile128(uint32_t (&a0)[16], uint32_t (&a1)[16], uint32_t base, int wiw, int lane) {
  const uint32_t row = (uint32_t)(16 * wiw + (lane & 15));
  const uint32_t rsw = row & 7u, hi16 = (uint32_t)(lane >> 4), rb = base + row * 128u;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t ch = (uint32_t)(2 * (k & 3)) + hi16;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0[2 * k]), "=r"(a1[2 * k]), "=r"(a0[2 * k + 1]), "=r"(a1[2 * k + 1])
                 : "r"(rb + (uint32_t)(k >> 2) * 8192u + ((ch ^ rsw) << 4)) : "memory");
  }
}
TR90_DEVI void stTile128(uint32_t base, const uint32_t (&a0)[16], const uint32_t (&a1)[16], int wiw, int lane) {
  const uint32_t row = (uint32_t)(16 * wiw + (lane & 15));
  const uint32_t rsw = row & 7u, hi16 = (uint32_t)(lane >> 4), rb = base + row * 128u;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t ch = (uint32_t)(2 * (k & 3)) + hi16;
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                 :: "r"(rb + (uint32_t)(k >> 2) * 8192u + ((ch ^ rsw) << 4)),
                    "r"(a0[2 * k]), "r"(a1[2 * k]), "r"(a0[2 * k + 1]), "r"(a1[2 * k + 1]) : "memory");
  }
}
#endif
// Zero-sum LayerNorm fold (c = 0.25, OPUS bfc3bc67): folds gamma and beta into K-major [N][C] half weight rows n0..n0+N-1.
__global__ void foldZeroSumRowsK(const half* __restrict__ src, int ldN, int n0,
                                 const float* __restrict__ g, const float* __restrict__ b, half* __restrict__ dst) {
  const int n = (int)blockIdx.x, k = (int)threadIdx.x;
  const float w = __half2float(src[(size_t)k * ldN + (size_t)(n0 + n)]);
  const float a = g[k] * w;
  float sA = a, sB = b[k] * w;
#pragma unroll
  for (int o = 16; o; o >>= 1) { sA += __shfl_xor_sync(~0u, sA, o); sB += __shfl_xor_sync(~0u, sB, o); }
  __shared__ float pA[4], pB[4];
  if ((k & 31) == 0) { pA[k >> 5] = sA; pB[k >> 5] = sB; }
  __syncthreads();
  const float delta = (4.f * (pB[0] + pB[1] + pB[2] + pB[3]) - (pA[0] + pA[1] + pA[2] + pA[3])) * (1.f / C);
  dst[(size_t)n * C + k] = __float2half_rn(a + delta);
}
inline const half* foldZeroSumRows(const half* src, int ldN, int n0, int N, const float* g, const float* b) {
  struct Key {
    const half* w; int ldN, n0, N; const float *g, *b;
    bool operator<(const Key& o) const { return std::tie(w, ldN, n0, N, g, b) < std::tie(o.w, o.ldN, o.n0, o.N, o.g, o.b); }
  };
  static LF_TLS std::map<Key, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& e : made) CK(cudaFreeAsync(e.second, STREAM)); made.clear(); }); hooked = true; }
  const Key key{ src, ldN, n0, N, g, b };
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  half* d; CK(cudaMalloc(&d, (size_t)N * C * 2));
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) foldZeroSumRowsK<<<N, C, 0, STREAM>>>(src, ldN, n0, g, b, d);
  else {
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreate(&side));
    foldZeroSumRowsK<<<N, C, 0, side>>>(src, ldN, n0, g, b, d);
    CK(cudaStreamSynchronize(side));
  }
  return made[key] = d;
}
// Prepack F16 SwiGLU W1 [128][1024] + W2 [512][128] into one contiguous half[24][128][64] in ring order
__global__ void packF16RingK(const half* __restrict__ w1, const half* __restrict__ w2, half* __restrict__ dst) {
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= 24 * 128 * 64) return;
  const int slot = idx >> 13, rem = idx & 8191, r = rem >> 6, c = rem & 63;
  const int j = slot / 3, h = slot - 3 * j;
  if (h < 2) {
    dst[idx] = w1[(size_t)(64 * (r >> 6) + c) * 1024 + (size_t)(h * 512 + 64 * j + (r & 63))];
  } else {
    dst[idx] = w2[(size_t)(64 * j + c) * 128 + (size_t)r];
  }
}
// Direct zero-sum shifted-LN (c = 0.25) pack for F16 SwiGLU ring (OPUS bac02831): folds gmT/btT into W1 with zero extra allocation.
// Launch <<<1536, 128>>>: blocks 0..1023 fold W1 column n across k=0..127; blocks 1024..1535 copy W2 unchanged.
__global__ void packF16RingFoldK(const half* __restrict__ w1, const half* __restrict__ w2,
                                 const float* __restrict__ gmT, const float* __restrict__ btT, half* __restrict__ dst) {
  const int blk = (int)blockIdx.x, t = (int)threadIdx.x;
  if (blk < 1024) {
    const int n = blk, k = t;
    const float w = __half2float(w1[(size_t)k * 1024 + n]);
    const float a = gmT[k] * w;
    float sA = a, sB = btT[k] * w;
#pragma unroll
    for (int o = 16; o; o >>= 1) { sA += __shfl_xor_sync(~0u, sA, o); sB += __shfl_xor_sync(~0u, sB, o); }
    __shared__ float pA[4], pB[4];
    if ((k & 31) == 0) { pA[k >> 5] = sA; pB[k >> 5] = sB; }
    __syncthreads();
    const float delta = (4.f * (pB[0] + pB[1] + pB[2] + pB[3]) - (pA[0] + pA[1] + pA[2] + pA[3])) * (1.f / 128.f);
    dst[(size_t)(3 * ((n >> 6) & 7) + (n >> 9)) * 8192 + (size_t)((k >> 6) * 64 + (n & 63)) * 64 + (k & 63)] = __float2half_rn(a + delta);
  } else {
    const int k = blk - 1024, r = t;
    dst[(size_t)(3 * (k >> 6) + 2) * 8192 + (size_t)64 * r + (k & 63)] = w2[(size_t)k * 128 + r];
  }
}
// w [N][K] f16 (kMajor) -> out [rows of rowBytes]: row (n0 + n) holds K e4m3 bytes of w[n][k0 + perm(k)] x scale, zero-padded
__global__ void packE8K(const half* w, uint8_t* out, float scale, int N, int K, int ldK, int k0, int rowBytes) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N * rowBytes) return;
  const int n = i / rowBytes, k = i % rowBytes;
  uint8_t v = 0;
  if (k < K) {
    const int ch = (k & ~15) + 8 * ((k & 3) >> 1) + 2 * ((k >> 2) & 3) + (k & 1);
    const __nv_fp8_e4m3 e(__half2float(w[(size_t)n * ldK + k0 + ch]) * scale);
    v = *reinterpret_cast<const uint8_t*>(&e);
  }
  out[i] = v;
}
__global__ void absMaxBitsK(const half* w, size_t n, int* out) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { const float a = fabsf(__half2float(w[i])); atomicMax(out, __float_as_int(a)); }
}
template <bool RELU, typename PT = ParamsT, bool E8 = false, int PACK = 4, bool OPT = false, bool WPACK = false, bool FOLD = false>
__global__ void __launch_bounds__(LayT::NTHR, 1) goutTrans90K(const __grid_constant__ PT p) {
#if LF_GIN90
  using namespace tr90;
  using L = LayT;
  constexpr bool EDGE = std::is_same_v<PT, ParamsTE>;
  constexpr int NHC = tr90::I / tr90::BH, PER = RELU ? 2 : 3;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem + L::X_O;
  uint8_t* sP = smem + L::P_O;
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg = smem + L::WG_O;
  uint8_t* sW = smem + L::WR_O;
  float* sGmG = reinterpret_cast<float*>(smem + L::F_O);
  float* sBtG = sGmG + gout90::C;
  float* sGmT = sBtG + gout90::C;
  float* sBtT = sGmT + gout90::C;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *xEmpty = bars + 1;
  uint64_t *pFull = bars + 2, *pEmpty = bars + 4;
  uint64_t *wFull = bars + 6, *wEmpty = bars + 6 + L::NSLOT;
  uint64_t *wRes = bars + 6 + 2 * L::NSLOT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nIter = first < p.pairs ? (p.pairs - first + stride - 1) / stride : 0;

  if constexpr (!FOLD) {
    if (tid < gout90::C) {
      // (GT_ALU: E8's x16 into the transition LayerNorm's affine - exact)
      const float t16 = (GT_ALU && E8) ? 16.f : 1.f;
      sGmG[tid] = p.gmG[tid]; sBtG[tid] = p.btG[tid]; sGmT[tid] = t16 * p.gmT[tid]; sBtT[tid] = t16 * p.btT[tid];
    }
  }
  if (tid == 0) {
    barInit(xFull, 1); barInit(xEmpty, 4 * L::NCWG);
    for (int s = 0; s < 2; ++s) { barInit(pFull + s, 1); barInit(pEmpty + s, L::NCWG); }
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wRes, 65536);
    tma3(su(sWout), &p.mw, wRes, 0, 0); tma3(su(sWout) + 16384, &p.mw, wRes, 64, 0);
    tma3(su(sWg), &p.mwg, wRes, 0, FOLD ? 0 : 384); tma3(su(sWg) + 16384, &p.mwg, wRes, 64, FOLD ? 0 : 384);
  }
  __syncthreads();
  if (!p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        const int ps = it & 1;
        if (it >= 2) barWait(pEmpty + ps, ((it - 2) >> 1) & 1);
        const int pr = first + it * stride;
        barExpect(pFull + ps, L::NCWG * L::HTILE);
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          const int t = min(2 * pr + c, p.tiles - 1);
          const uint32_t dst = su(sP) + (uint32_t)((ps * L::NCWG + c) * L::HTILE);
          bool isEdge = false;
          int ar = 0, b0 = 0;
          if constexpr (EDGE) {
            if (t >= p.bodyTiles) { isEdge = true; ar = (t - p.bodyTiles) * PACK; b0 = p.tilesRow * 64; }
            else { ar = t / p.tilesRow; b0 = (t % p.tilesRow) * 64; }
          } else {
            ar = t / p.tilesRow; b0 = (t % p.tilesRow) * 64;
          }
          if constexpr (EDGE) {
            if (isEdge) {
              if (p.tr) {
#pragma unroll
                for (int r = 0; r < PACK; ++r) {
#pragma unroll
                  for (int sl = 0; sl < 2; ++sl)
                    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                                 :: "r"(dst + sl * 8192 + r * (8192 / PACK)), "l"(&p.mpEdge), "r"(su(pFull + ps)), "r"(64 * sl), "r"(p.a0 + ar + r), "r"(b0) : "memory");
                }
              } else {
#pragma unroll
                for (int sl = 0; sl < 2; ++sl)
                  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                               :: "r"(dst + sl * 8192), "l"(&p.mpEdge), "r"(su(pFull + ps)), "r"(64 * sl), "r"(b0), "r"(p.a0 + ar) : "memory");
              }
              continue;
            }
          }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                         :: "r"(dst + sl * 8192), "l"(&p.mp), "r"(su(pFull + ps)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
        }
      }
    } else if (warp == 1) {
      if (p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }
      if (lane == 0) {
      const uint64_t xPol = goutL2Pol(p.xProp);
      for (int it = 0; it < nIter; ++it) {
        if (it > 0) barWait(xEmpty, (it - 1) & 1);
        const int pr = first + it * stride;
        barExpect(xFull, L::NCWG * L::HTILE);
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          const int t = min(2 * pr + c, p.tiles - 1);
          const uint32_t dst = su(sX) + (uint32_t)(c * L::HTILE);
          if constexpr (EDGE) {
            if (t >= p.bodyTiles) {
              const int ar = (t - p.bodyTiles) * PACK, b0 = p.tilesRow * 64;
#pragma unroll
              for (int sl = 0; sl < 2; ++sl) {
                tma3LoadHint(dst + sl * 8192, &p.mxEdge, xFull, 64 * sl, b0, ar, xPol);
              }
              continue;
            }
          }
          const int ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
          tma3LoadHint(dst, &p.mx, xFull, 0, ar * p.n + b0, 0, xPol);
          tma3LoadHint(dst + 8192, &p.mx, xFull, 64, ar * p.n + b0, 0, xPol);
        }
      }
      }
    } else if (warp == 2 && lane == 0) {
      constexpr int NHW = E8 ? NHC / 2 : NHC;              // (E8: two hidden slices a step - 128 wide)
      const uint32_t total = (uint32_t)nIter * NHW * PER;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = w % L::NSLOT; const uint32_t u = w / L::NSLOT;
        if (u > 0) barWait(wEmpty + s, (u - 1) & 1);
        const int j = (w / PER) % NHW, h = w % PER;
        const uint32_t dst = su(sW) + s * 16384;
        if constexpr (E8) {
          barExpect(wFull + s, 16384);
          if (h < PER - 1) tma3(dst, &p.m1e, wFull + s, 0, h * tr90::I + 128 * j);
          else tma3(dst, &p.m2e, wFull + s, 0, 128 * j);
          continue;
        }
        if constexpr (WPACK) {
          barExpect(wFull + s, 16384);
          tma3(dst, &p.m1, wFull + s, 0, (int)(w % 24u) * 128);
          continue;
        }
        barExpect(wFull + s, 16384);
        if (h < PER - 1) {
          tma3(dst, &p.m1, wFull + s, 0, h * tr90::I + tr90::BH * j);
          tma3(dst + 8192, &p.m1, wFull + s, 64, h * tr90::I + tr90::BH * j);
        } else {
          tma3(dst, &p.m2, wFull + s, tr90::BH * j, 0);
        }
      }
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint32_t rl = 16 * wiw + g;
  uint8_t* sXw = sX + cw * L::HTILE;
  const uint64_t dw = desc(su(sWout)), dwg = desc(su(sWg));
  const uint32_t sWu = su(sW);
  const bool elect = wiw == 0 && lane == 0;

  const uint64_t pOutPol = goutPairOutPol(p.pOutProp, p.pOutFrac);
  barWait(wRes, 0);
  GT_CLK_DECL;
  for (int it = 0; it < nIter; ++it) {
    GT_CLK_START;
    const int ps = it & 1, pr = first + it * stride, tIdx = 2 * pr + cw;
    const bool valid = tIdx < p.tiles;
    const int tUse = valid ? tIdx : (p.tiles - 1);
    bool isEdge = false;
    int ar = 0, b0 = 0;
    if constexpr (EDGE) {
      if (tUse >= p.bodyTiles) { isEdge = true; ar = (tUse - p.bodyTiles) * PACK; b0 = p.tilesRow * 64; }
      else { ar = tUse / p.tilesRow; b0 = (tUse % p.tilesRow) * 64; }
    } else {
      ar = tUse / p.tilesRow; b0 = (tUse % p.tilesRow) * 64;
    }
    uint8_t* sPw = sP + (ps * L::NCWG + cw) * L::HTILE;

    barWait(pFull + ps, (it >> 1) & 1);
    GT_CLK_MARK(0);
    if (it > 0 && elect) {
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      barArrive(pEmpty + (ps ^ 1));
    }

    // ---- Phase 1a: LN(pair) via ldmatrix.x4 -> gate = LN(pair) @ Wg
    const uint32_t sPwu = su(sPw), sXwu = su(sXw);
    uint32_t af[8][4];
    uint32_t x0[16], x1[16];
    uint32_t y0[16], y1[16];
    if constexpr (GT_ALU) {
      // (one pass: the sums and the squares together, the normalise as two FMAs)
      ldTile128(x0, x1, sPwu, wiw, lane);
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = bflo(x0[nb]), b = bfhi(x0[nb]), c = bflo(x1[nb]), d = bfhi(x1[nb]);
        s0 += a + b; s1 += c + d;
        q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
      q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      if constexpr (FOLD) {
        const float n0 = fmaf(-m0, i0, 0.25f), n1 = fmaf(-m1, i1, 0.25f);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          af[nb >> 1][(nb & 1) * 2]     = packH(fmaf(bflo(x0[nb]), i0, n0), fmaf(bfhi(x0[nb]), i0, n0));
          af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(bflo(x1[nb]), i1, n1), fmaf(bfhi(x1[nb]), i1, n1));
        }
      } else {
        const float n0 = -m0 * i0, n1 = -m1 * i1;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float2 gm = *reinterpret_cast<const float2*>(sGmG + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBtG + 8 * nb + 2 * q);
          af[nb >> 1][(nb & 1) * 2] = packH(fmaf(fmaf(bflo(x0[nb]), i0, n0), gm.x, bt.x), fmaf(fmaf(bfhi(x0[nb]), i0, n0), gm.y, bt.y));
          af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(fmaf(bflo(x1[nb]), i1, n1), gm.x, bt.x), fmaf(fmaf(bfhi(x1[nb]), i1, n1), gm.y, bt.y));
        }
      }
    } else {
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sPw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        x0[nb] = r0[0]; x1[nb] = r0[8 * 128 / 4];
        s0 += bflo(x0[nb]) + bfhi(x0[nb]); s1 += bflo(x1[nb]) + bfhi(x1[nb]);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = bflo(x0[nb]) - m0, b = bfhi(x0[nb]) - m0, c = bflo(x1[nb]) - m1, d = bfhi(x1[nb]) - m1;
        v0 = fmaf(a, a, v0); v0 = fmaf(b, b, v0); v1 = fmaf(c, c, v1); v1 = fmaf(d, d, v1);
      }
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float i0 = rsqrtf(v0 * (1.f / gout90::C) + p.eps), i1 = rsqrtf(v1 * (1.f / gout90::C) + p.eps);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = *reinterpret_cast<const float2*>(sGmG + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBtG + 8 * nb + 2 * q);
        af[nb >> 1][(nb & 1) * 2] = packH(fmaf((bflo(x0[nb]) - m0) * i0, gm.x, bt.x), fmaf((bfhi(x0[nb]) - m0) * i0, gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf((bflo(x1[nb]) - m1) * i1, gm.x, bt.x), fmaf((bfhi(x1[nb]) - m1) * i1, gm.y, bt.y));
      }
    }
    float acc[64];
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
      mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
    // H100A e32a628 + ldmatrix.x4: load gathered attention tile while Wg WGMMA runs
    barWait(xFull, it & 1);
    uint32_t pxu[16], pyu[16];
    ldTile128(pxu, pyu, sXwu, wiw, lane);
    if constexpr (!OPT) {
      __syncwarp();
      if (lane == 0) barArrive(xEmpty);
    }
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);

    GT_CLK_MARK(1);
    // ---- Phase 1b: apply gate to staged tile and project with Wout
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
    if constexpr (GT_ALU) {
      // (the gate in f16x2: a * sigmoid(v) = h + h * tanh(v / 2), h = a / 2)
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        uint32_t v0, v1;
        if constexpr (OPT && !RELU) {
          v0 = packH(0.5f * acc[4 * nb], 0.5f * acc[4 * nb + 1]);
          v1 = packH(0.5f * acc[4 * nb + 2], 0.5f * acc[4 * nb + 3]);
        } else {
          float2 qh = p.qb ? __ldg(reinterpret_cast<const float2*>(p.qb + 384 + 8 * nb + 2 * q)) : make_float2(0.f, 0.f);
          qh.x *= 0.5f; qh.y *= 0.5f;
          v0 = packH(fmaf(0.5f, acc[4 * nb], qh.x), fmaf(0.5f, acc[4 * nb + 1], qh.y));
          v1 = packH(fmaf(0.5f, acc[4 * nb + 2], qh.x), fmaf(0.5f, acc[4 * nb + 3], qh.y));
        }
        uint32_t t0, t1, h0, h1, g0, g1;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(v0));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(v1));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0) : "r"(pxu[nb]), "r"(0x38003800u));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1) : "r"(pyu[nb]), "r"(0x38003800u));
        asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g0) : "r"(h0), "r"(t0));
        asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g1) : "r"(h1), "r"(t1));
        af[nb >> 1][(nb & 1) * 2] = g0;
        af[nb >> 1][(nb & 1) * 2 + 1] = g1;
      }
    } else {
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 qb = p.qb ? __ldg(reinterpret_cast<const float2*>(p.qb + 384 + 8 * nb + 2 * q)) : make_float2(0.f, 0.f);
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&pxu[nb]));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&pyu[nb]));
      af[nb >> 1][(nb & 1) * 2] = packH(a.x * sg(acc[4 * nb] + qb.x), a.y * sg(acc[4 * nb + 1] + qb.y));
      af[nb >> 1][(nb & 1) * 2 + 1] = packH(b.x * sg(acc[4 * nb + 2] + qb.x), b.y * sg(acc[4 * nb + 3] + qb.y));
    }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
      mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
    if constexpr (OPT) {
      __syncwarp();
      if (lane == 0) barArrive(xEmpty);
    }
    // On !E8/!OPT overlap sPw residual read via ldmatrix.x4 behind Wout WGMMA; on OPT&&E8&&GT_ALU keep x0/x1 in regs!
    if constexpr (!(OPT && E8 && GT_ALU)) {
      ldTile128(y0, y1, sPwu, wiw, lane);
    }
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);

    GT_CLK_MARK(2);
    // ---- Fused residual + quad-lane LN2 straight into af/af8 registers (E8+OPT keeps y0/y1 in regs with 0 sPw reads/writes!)
    uint32_t af8[4][4] = {};
    {
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
      if constexpr (OPT && E8 && GT_ALU) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t v0 = packB(bflo(x0[nb]) + acc[4 * nb],     bfhi(x0[nb]) + acc[4 * nb + 1]);
          const uint32_t v1 = packB(bflo(x1[nb]) + acc[4 * nb + 2], bfhi(x1[nb]) + acc[4 * nb + 3]);
          y0[nb] = v0; y1[nb] = v1;
          s0 += bflo(v0) + bfhi(v0); s1 += bflo(v1) + bfhi(v1);
          q0 = fmaf(bflo(v0), bflo(v0), q0); q0 = fmaf(bfhi(v0), bfhi(v0), q0);
          q1 = fmaf(bflo(v1), bflo(v1), q1); q1 = fmaf(bfhi(v1), bfhi(v1), q1);
        }
      } else if constexpr (OPT && !E8 && !RELU) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t v0 = packB(bflo(y0[nb]) + acc[4 * nb],     bfhi(y0[nb]) + acc[4 * nb + 1]);
          const uint32_t v1 = packB(bflo(y1[nb]) + acc[4 * nb + 2], bfhi(y1[nb]) + acc[4 * nb + 3]);
          y0[nb] = v0; y1[nb] = v1;
          s0 += bflo(v0) + bfhi(v0); s1 += bflo(v1) + bfhi(v1);
          if constexpr (GT_ALU) {
            q0 = fmaf(bflo(v0), bflo(v0), q0); q0 = fmaf(bfhi(v0), bfhi(v0), q0);
            q1 = fmaf(bflo(v1), bflo(v1), q1); q1 = fmaf(bfhi(v1), bfhi(v1), q1);
          }
        }
        stTile128(sPwu, y0, y1, wiw, lane);
      } else {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float2 b = p.ob ? __ldg(reinterpret_cast<const float2*>(p.ob + 8 * nb + 2 * q)) : make_float2(0.f, 0.f);
          const uint32_t rx0 = y0[nb], rx1 = y1[nb];
          const uint32_t v0 = packB(bflo(rx0) + (acc[4 * nb] + b.x), bfhi(rx0) + (acc[4 * nb + 1] + b.y));
          const uint32_t v1 = packB(bflo(rx1) + (acc[4 * nb + 2] + b.x), bfhi(rx1) + (acc[4 * nb + 3] + b.y));
          y0[nb] = v0; y1[nb] = v1;
          s0 += bflo(v0) + bfhi(v0); s1 += bflo(v1) + bfhi(v1);
          if constexpr (GT_ALU) {
            q0 = fmaf(bflo(v0), bflo(v0), q0); q0 = fmaf(bfhi(v0), bfhi(v0), q0);
            q1 = fmaf(bflo(v1), bflo(v1), q1); q1 = fmaf(bfhi(v1), bfhi(v1), q1);
          }
        }
        stTile128(sPwu, y0, y1, wiw, lane);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      if constexpr (GT_ALU) {
        q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
        q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
        const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
        if constexpr (FOLD) {
          const float s16 = E8 ? 16.f : 1.f;
          const float si0 = s16 * i0, si1 = s16 * i1;
          const float n0 = s16 * fmaf(-m0, i0, 0.25f), n1 = s16 * fmaf(-m1, i1, 0.25f);
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const float a0 = fmaf(bflo(y0[nb]), si0, n0), a1 = fmaf(bfhi(y0[nb]), si0, n0);
            const float c0 = fmaf(bflo(y1[nb]), si1, n1), c1 = fmaf(bfhi(y1[nb]), si1, n1);
            if constexpr (E8) {
              const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
              af8[st][2 * hh] |= e8x2(a0, a1) << sh;
              af8[st][2 * hh + 1] |= e8x2(c0, c1) << sh;
            } else {
              af[nb >> 1][(nb & 1) * 2] = packH(a0, a1);
              af[nb >> 1][(nb & 1) * 2 + 1] = packH(c0, c1);
            }
          }
        } else {
          const float n0 = -m0 * i0, n1 = -m1 * i1;
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const float2 gm = *reinterpret_cast<const float2*>(sGmT + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBtT + 8 * nb + 2 * q);
            const float a0 = fmaf(fmaf(bflo(y0[nb]), i0, n0), gm.x, bt.x), a1 = fmaf(fmaf(bfhi(y0[nb]), i0, n0), gm.y, bt.y);
            const float c0 = fmaf(fmaf(bflo(y1[nb]), i1, n1), gm.x, bt.x), c1 = fmaf(fmaf(bfhi(y1[nb]), i1, n1), gm.y, bt.y);
            if constexpr (E8) {
              const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
              af8[st][2 * hh] |= e8x2(a0, a1) << sh;
              af8[st][2 * hh + 1] |= e8x2(c0, c1) << sh;
            } else {
              af[nb >> 1][(nb & 1) * 2] = packH(a0, a1);
              af[nb >> 1][(nb & 1) * 2 + 1] = packH(c0, c1);
            }
          }
        }
      } else {
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = bflo(y0[nb]) - m0, b = bfhi(y0[nb]) - m0, c = bflo(y1[nb]) - m1, d = bfhi(y1[nb]) - m1;
        v0 = fmaf(a, a, v0); v0 = fmaf(b, b, v0); v1 = fmaf(c, c, v1); v1 = fmaf(d, d, v1);
      }
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float i0 = rsqrtf(v0 * (1.f / gout90::C) + p.eps), i1 = rsqrtf(v1 * (1.f / gout90::C) + p.eps);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = *reinterpret_cast<const float2*>(sGmT + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBtT + 8 * nb + 2 * q);
        if constexpr (E8) {
          const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
          af8[st][2 * hh] |= e8x2(16.f * fmaf((bflo(y0[nb]) - m0) * i0, gm.x, bt.x), 16.f * fmaf((bfhi(y0[nb]) - m0) * i0, gm.y, bt.y)) << sh;
          af8[st][2 * hh + 1] |= e8x2(16.f * fmaf((bflo(y1[nb]) - m1) * i1, gm.x, bt.x), 16.f * fmaf((bfhi(y1[nb]) - m1) * i1, gm.y, bt.y)) << sh;
        } else {
        af[nb >> 1][(nb & 1) * 2] = packH(fmaf((bflo(y0[nb]) - m0) * i0, gm.x, bt.x), fmaf((bfhi(y0[nb]) - m0) * i0, gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf((bflo(y1[nb]) - m1) * i1, gm.x, bt.x), fmaf((bfhi(y1[nb]) - m1) * i1, gm.y, bt.y));
        }
      }
      }
    }

    GT_CLK_MARK(3);
    // ---- Phase 2: pairTransition off register A (af[8][4])
    float a[32], b[32];
    fenceF(acc);
    if constexpr (!E8) {                // (E8 never reads af again: fenced here and after the transition it held 32 dead
#pragma unroll                          // registers live through it - ptxas C7512, the wgmma chains serialised)
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }
    uint32_t w = (uint32_t)(it * (E8 ? (NHC / 2) : NHC) * PER);
    if constexpr (E8) {
      static_assert(!RELU, "the e4m3 transition is the SwiGLU form's");
      // Two hidden slices a step (128 wide): W1's halves are m64n128k32 chains off the LayerNormed pair's e4m3 registers,
      // the gated activation goes back to e4m3 registers at x4, W2 is one m64n128k32 chain over 128 hidden - four steps a
      // tile where the f16 form takes eight, every weight stage a full 16 KB
      const float hinv1 = 0.5f * p.inv1, hsi1 = 2.f * p.inv1 * p.inv1, inv4 = 4.f * p.inv1;
#if defined(KB_ABL) && KB_ABL == 8
      if (valid) { int c = 0; for (int e = 0; e < 4; ++e) for (int k = 0; k < 4; ++k) c += gtCeil(af8[e][k]); atomicAdd(&GT_SAT[0], 64ull); atomicAdd(&GT_SAT[1], (unsigned long long)c); }
#endif
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(af8[e]);
      constexpr bool SPLIT_W2 = GT_HALF && EDGE;
      uint32_t hf8[SPLIT_W2 ? 2 : 4][4];
#pragma unroll 1
      for (int j = 0; GT_HALF && j < NHC / 2; ++j, w += 3) {
        // (GT_HALF: each 128-wide hidden step as two 64-wide halves, m64n64k32 - a2/b2 at 32 registers each, so the step's
        // live set fits under setmaxnreg's 240; on the EDGE specialization, split W2 overlaps W2_lo behind half(1)'s W1 + tanh)
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT, s3 = (w + 2) % L::NSLOT;
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        const uint64_t d1 = desc(sWu + s1 * 16384), d2 = desc(sWu + s2 * 16384), d3 = desc(sWu + s3 * 16384);
        const uint32_t lo1 = (uint32_t)d1, hi1 = (uint32_t)(d1 >> 32), lo2 = (uint32_t)d2, hi2 = (uint32_t)(d2 >> 32);
        const uint32_t lo3 = (uint32_t)d3, hi3 = (uint32_t)(d3 >> 32);
        auto half = [&](auto HF) {
          constexpr int H = decltype(HF)::value, O = H * 8192;
          float a2[32], b2[32];
          if constexpr (GT_PP) {
            if (cw || j || H) { asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(3 + cw) : "memory"); }
          }
          wgFence();
          mma64e8z<O>(a2, af8[0], lo1, hi1); mma64e8<O + 32>(a2, af8[1], lo1, hi1); mma64e8<O + 64>(a2, af8[2], lo1, hi1); mma64e8<O + 96>(a2, af8[3], lo1, hi1);
          wgCommit();
          wgFence();
          mma64e8z<O>(b2, af8[0], lo2, hi2); mma64e8<O + 32>(b2, af8[1], lo2, hi2); mma64e8<O + 64>(b2, af8[2], lo2, hi2); mma64e8<O + 96>(b2, af8[3], lo2, hi2);
          wgCommit();
          if constexpr (GT_PP) {
            if (!cw || j + 1 < NHC / 2 || H == 0) { asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 - cw) : "memory"); }
          }
          wgWait1();
          fenceF(a2);
          if constexpr (SPLIT_W2) {
            if (H == 1 || j > 0) { fenceR4(hf8[0]); fenceR4(hf8[1]); }
          }
          if constexpr (H == 0) { __syncwarp(); if (lane == 0 && j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
          if constexpr (OPT && H == 1) { __syncwarp(); if (lane == 0) barArrive(wEmpty + s1); }
          constexpr int dstSl = SPLIT_W2 ? 0 : (2 * H);
          if constexpr (OPT && FOLD) {
            // f16x2 SiLU + f16x2 mul + cvt.e4m3x2.f16x2: halves MUFU.TANH (32->16) and live regs across wgWait0 (32->16)
            uint32_t sh[16];
#pragma unroll
            for (int e = 0; e < 16; ++e) {
              uint32_t v = packH(a2[2 * e] * hinv1, a2[2 * e + 1] * hinv1), t;
              asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(v));
              asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sh[e]) : "r"(v), "r"(t));
            }
            wgWait0();
            fenceF(b2);
            if constexpr (H == 1) { __syncwarp(); if (lane == 0) barArrive(wEmpty + s2); }
#pragma unroll
            for (int sl = 0; sl < 2; ++sl) {
#pragma unroll
              for (int hh = 0; hh < 2; ++hh) {
                const int c0 = 4 * sl + 2 * hh, c1 = c0 + 1;
                uint32_t m0, m1, m2, m3;
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(m0) : "r"(sh[2 * c0]),     "r"(packH(b2[4 * c0 + 0] * inv4, b2[4 * c0 + 1] * inv4)));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(m1) : "r"(sh[2 * c1]),     "r"(packH(b2[4 * c1 + 0] * inv4, b2[4 * c1 + 1] * inv4)));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(m2) : "r"(sh[2 * c0 + 1]), "r"(packH(b2[4 * c0 + 2] * inv4, b2[4 * c0 + 3] * inv4)));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(m3) : "r"(sh[2 * c1 + 1]), "r"(packH(b2[4 * c1 + 2] * inv4, b2[4 * c1 + 3] * inv4)));
                hf8[dstSl + sl][2 * hh]     = e8x2h(m0) | (e8x2h(m1) << 16);
                hf8[dstSl + sl][2 * hh + 1] = e8x2h(m2) | (e8x2h(m3) << 16);
              }
            }
          } else {
#pragma unroll
            for (int e = 0; e < 32; ++e) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(a2[e] * hinv1)); a2[e] = a2[e] * fmaf(hsi1, th, hsi1); }
            wgWait0();
            fenceF(b2);
            if constexpr (H == 1) { __syncwarp(); if (lane == 0) { if constexpr (!OPT) barArrive(wEmpty + s1); barArrive(wEmpty + s2); } }
#pragma unroll
            for (int sl = 0; sl < 2; ++sl) {
#pragma unroll
              for (int hh = 0; hh < 2; ++hh) {
                const int c0 = 4 * sl + 2 * hh, c1 = c0 + 1;
                hf8[dstSl + sl][2 * hh] = e8x2(a2[4 * c0 + 0] * b2[4 * c0 + 0], a2[4 * c0 + 1] * b2[4 * c0 + 1]) |
                                          (e8x2(a2[4 * c1 + 0] * b2[4 * c1 + 0], a2[4 * c1 + 1] * b2[4 * c1 + 1]) << 16);
                hf8[dstSl + sl][2 * hh + 1] = e8x2(a2[4 * c0 + 2] * b2[4 * c0 + 2], a2[4 * c0 + 3] * b2[4 * c0 + 3]) |
                                              (e8x2(a2[4 * c1 + 2] * b2[4 * c1 + 2], a2[4 * c1 + 3] * b2[4 * c1 + 3]) << 16);
              }
            }
          }
          if constexpr (SPLIT_W2) {
            fenceR4(hf8[0]); fenceR4(hf8[1]);
            if constexpr (H == 0) {
              barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
              wgFence();
              downFirstE8<0>(acc, hf8[0], lo3, hi3, j); mma128e8<32, 1>(acc, hf8[1], lo3, hi3);
              wgCommit();
            } else {
              wgFence();
              mma128e8<64, 1>(acc, hf8[0], lo3, hi3); mma128e8<96, 1>(acc, hf8[1], lo3, hi3);
              wgCommit();
            }
          }
        };
        half(std::integral_constant<int, 0>{});
        half(std::integral_constant<int, 1>{});
        if constexpr (!SPLIT_W2) {
          barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
          wgFence();
          downFirstE8<0>(acc, hf8[0], lo3, hi3, j); mma128e8<32, 1>(acc, hf8[1], lo3, hi3);
          mma128e8<64, 1>(acc, hf8[2], lo3, hi3); mma128e8<96, 1>(acc, hf8[3], lo3, hi3);
          wgCommit();
#pragma unroll
          for (int st = 0; st < 4; ++st) fenceR4(hf8[st]);
        }
      }
#pragma unroll 1
      for (int j = 0; !GT_HALF && j < NHC / 2; ++j, w += 3) {
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT, s3 = (w + 2) % L::NSLOT;
        float a2[64], b2[64];
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        wgFence();
        { const uint64_t d1 = desc(sWu + s1 * 16384); const uint32_t lo = (uint32_t)d1, hi = (uint32_t)(d1 >> 32);
          mma128e8<0, 0>(a2, af8[0], lo, hi); mma128e8<32, 1>(a2, af8[1], lo, hi); mma128e8<64, 1>(a2, af8[2], lo, hi); mma128e8<96, 1>(a2, af8[3], lo, hi); }
        wgCommit();
        wgWait1();                      // (the last step's down chain retired: its hf8 registers free before b2's 64 land)
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        wgFence();
        { const uint64_t d2 = desc(sWu + s2 * 16384); const uint32_t lo = (uint32_t)d2, hi = (uint32_t)(d2 >> 32);
          mma128e8<0, 0>(b2, af8[0], lo, hi); mma128e8<32, 1>(b2, af8[1], lo, hi); mma128e8<64, 1>(b2, af8[2], lo, hi); mma128e8<96, 1>(b2, af8[3], lo, hi); }
        wgCommit();
        wgWait1();
        fenceF(a2);
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); if (j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
#pragma unroll
        for (int e = 0; e < 64; ++e) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(a2[e] * hinv1)); a2[e] = a2[e] * fmaf(hsi1, th, hsi1); }
        wgWait0();
        fenceF(b2);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + s2);
        uint32_t hf8[4][4];                                  // (the gated activation at x4, e4m3, in the fragment's order)
#pragma unroll
        for (int st = 0; st < 4; ++st) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int c0 = 4 * st + 2 * hh, c1 = c0 + 1;
            hf8[st][2 * hh] = e8x2(a2[4 * c0 + 0] * b2[4 * c0 + 0], a2[4 * c0 + 1] * b2[4 * c0 + 1]) |
                              (e8x2(a2[4 * c1 + 0] * b2[4 * c1 + 0], a2[4 * c1 + 1] * b2[4 * c1 + 1]) << 16);
            hf8[st][2 * hh + 1] = e8x2(a2[4 * c0 + 2] * b2[4 * c0 + 2], a2[4 * c0 + 3] * b2[4 * c0 + 3]) |
                                  (e8x2(a2[4 * c1 + 2] * b2[4 * c1 + 2], a2[4 * c1 + 3] * b2[4 * c1 + 3]) << 16);
          }
        }
#if defined(KB_ABL) && KB_ABL == 8
        if (valid) { int c = 0; for (int e = 0; e < 4; ++e) for (int k = 0; k < 4; ++k) c += gtCeil(hf8[e][k]); atomicAdd(&GT_SAT[2], 64ull); atomicAdd(&GT_SAT[3], (unsigned long long)c); }
#endif
        barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
        wgFence();
        { const uint64_t d3 = desc(sWu + s3 * 16384); const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          downFirstE8<0>(acc, hf8[0], lo, hi, j); mma128e8<32, 1>(acc, hf8[1], lo, hi); mma128e8<64, 1>(acc, hf8[2], lo, hi); mma128e8<96, 1>(acc, hf8[3], lo, hi); }
        wgCommit();
#pragma unroll
        for (int st = 0; st < 4; ++st) fenceR4(hf8[st]);
      }
      wgWait0();
      fenceF(acc);
      if constexpr (SPLIT_W2) { fenceR4(hf8[0]); fenceR4(hf8[1]); }
#pragma unroll
      for (int e = 0; e < 64; ++e) acc[e] *= p.inv2;
    } else if constexpr (RELU) {
#pragma unroll 1
      for (int j = 0; j < NHC; ++j, w += 2) {
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT;
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        wgFence();
        chainRS64(a, af, desc(sWu + s1 * 16384));
        wgCommit();
        wgWait0();
        fenceF(a);
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); if (j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
        uint32_t hf[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int c0 = 2 * s, c1 = 2 * s + 1;
          const float2 u0 = __ldg(reinterpret_cast<const float2*>(p.b1 + tr90::BH * j + 8 * c0 + 2 * q));
          const float2 u1 = __ldg(reinterpret_cast<const float2*>(p.b1 + tr90::BH * j + 8 * c1 + 2 * q));
          hf[s][0] = packH(fmaxf(a[4 * c0 + 0] + u0.x, 0.f), fmaxf(a[4 * c0 + 1] + u0.y, 0.f));
          hf[s][1] = packH(fmaxf(a[4 * c0 + 2] + u0.x, 0.f), fmaxf(a[4 * c0 + 3] + u0.y, 0.f));
          hf[s][2] = packH(fmaxf(a[4 * c1 + 0] + u1.x, 0.f), fmaxf(a[4 * c1 + 1] + u1.y, 0.f));
          hf[s][3] = packH(fmaxf(a[4 * c1 + 2] + u1.x, 0.f), fmaxf(a[4 * c1 + 3] + u1.y, 0.f));
        }
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s2 * 16384);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          downFirst<0>(acc, hf[0], lo, hi, j); mmaRS<32>(acc, hf[1], lo, hi); mmaRS<64>(acc, hf[2], lo, hi); mmaRS<96>(acc, hf[3], lo, hi);
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
      }
    } else {
      // Four hidden slices consume twelve weight tiles, exactly three
      // turns of the ring. Each unrolled step has a fixed slot (H100A 7615d8e).
#pragma unroll 4
      for (int j = 0; j < NHC; ++j, w += 3) {
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT, s3 = (w + 2) % L::NSLOT;
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        if constexpr (GT_PP16 && !RELU) {
          if (cw || j) { asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(3 + cw) : "memory"); }
        }
        wgFence();
        chainRS64(a, af, desc(sWu + s1 * 16384));
        wgCommit();
        if constexpr (OPT) {
          if (j > 0) {
            wgWait1();
            __syncwarp();
            if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
          }
        }
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        wgFence();
        chainRS64(b, af, desc(sWu + s2 * 16384));
        wgCommit();
        if constexpr (GT_PP16 && !RELU) {
          if (!cw || j + 1 < NHC) { asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 - cw) : "memory"); }
        }
        wgWait1();
        fenceF(a);
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); if constexpr (!OPT) { if (j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); } }
        float sl[32];
        uint32_t sh[16];
        if (OPT || p.pk) {
#pragma unroll
          for (int e = 0; e < 16; ++e) {
            uint32_t h = packH(0.5f * a[2 * e], 0.5f * a[2 * e + 1]), t;
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sh[e]) : "r"(h), "r"(t));
          }
        } else {
#pragma unroll
          for (int e = 0; e < 32; ++e) sl[e] = silu(a[e]);
        }
        wgWait0();
        fenceF(b);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + s2);
        uint32_t hf[4][4];
        if (OPT || p.pk) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const int e2 = 2 * (2 * s + (r >> 1)) + (r & 1);
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hf[s][r]) : "r"(sh[e2]), "r"(packH(b[2 * e2], b[2 * e2 + 1])));
            }
          }
        } else {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const int c0 = 2 * s, c1 = 2 * s + 1;
            hf[s][0] = packH(sl[4 * c0 + 0] * b[4 * c0 + 0], sl[4 * c0 + 1] * b[4 * c0 + 1]);
            hf[s][1] = packH(sl[4 * c0 + 2] * b[4 * c0 + 2], sl[4 * c0 + 3] * b[4 * c0 + 3]);
            hf[s][2] = packH(sl[4 * c1 + 0] * b[4 * c1 + 0], sl[4 * c1 + 1] * b[4 * c1 + 1]);
            hf[s][3] = packH(sl[4 * c1 + 2] * b[4 * c1 + 2], sl[4 * c1 + 3] * b[4 * c1 + 3]);
          }
        }
        barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s3 * 16384);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          downFirst<0>(acc, hf[0], lo, hi, j); mmaRS<32>(acc, hf[1], lo, hi); mmaRS<64>(acc, hf[2], lo, hi); mmaRS<96>(acc, hf[3], lo, hi);
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
      }
    }
    // On !E8/!OPT overlap final sPw residual read via ldmatrix.x4 behind last W2 WGMMA; on OPT&&E8&&GT_ALU y0/y1 stay in regs!
    uint32_t fx0[16], fx1[16];
    if constexpr (!(OPT && E8 && GT_ALU)) {
      ldTile128(fx0, fx1, sPwu, wiw, lane);
    }
    wgWait0();
    fenceF(acc);
    if constexpr (!E8) {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }
    __syncwarp();
    if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
    GT_CLK_MARK(4);
    if constexpr (OPT && E8 && GT_ALU) {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        y0[nb] = packB(bflo(y0[nb]) + acc[4 * nb],     bfhi(y0[nb]) + acc[4 * nb + 1]);
        y1[nb] = packB(bflo(y1[nb]) + acc[4 * nb + 2], bfhi(y1[nb]) + acc[4 * nb + 3]);
      }
      stTile128(sPwu, y0, y1, wiw, lane);
    } else if constexpr (OPT && !E8 && !RELU) {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        fx0[nb] = packB(bflo(fx0[nb]) + acc[4 * nb],     bfhi(fx0[nb]) + acc[4 * nb + 1]);
        fx1[nb] = packB(bflo(fx1[nb]) + acc[4 * nb + 2], bfhi(fx1[nb]) + acc[4 * nb + 3]);
      }
      stTile128(sPwu, fx0, fx1, wiw, lane);
    } else {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        float2 b2 = make_float2(0.f, 0.f);
        if constexpr (RELU) b2 = __ldg(reinterpret_cast<const float2*>(p.b2 + 8 * nb + 2 * q));
        fx0[nb] = packB(bflo(fx0[nb]) + (acc[4 * nb] + b2.x),     bfhi(fx0[nb]) + (acc[4 * nb + 1] + b2.y));
        fx1[nb] = packB(bflo(fx1[nb]) + (acc[4 * nb + 2] + b2.x), bfhi(fx1[nb]) + (acc[4 * nb + 3] + b2.y));
      }
      stTile128(sPwu, fx0, fx1, wiw, lane);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (elect && valid) {
      if constexpr (EDGE) {
        if (isEdge) {
          if (p.tr) {
#pragma unroll
            for (int r = 0; r < PACK; ++r) {
#pragma unroll
              for (int sl = 0; sl < 2; ++sl) {
                tma3StoreHint(&p.mpEdge, su(sPw) + sl * 8192 + r * (8192 / PACK), 64 * sl, p.a0 + ar + r, b0, pOutPol);
              }
            }
          } else {
#pragma unroll
            for (int sl = 0; sl < 2; ++sl) {
              tma3StoreHint(&p.mpEdge, su(sPw) + sl * 8192, 64 * sl, b0, p.a0 + ar, pOutPol);
            }
          }
        } else {
#pragma unroll
          for (int sl = 0; sl < 2; ++sl) {
            tma3StoreHint(&p.mp, su(sPw) + sl * 8192, 64 * sl, p.tr ? p.a0 + ar : b0, p.tr ? b0 : p.a0 + ar, pOutPol);
          }
        }
      } else {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl) {
          tma3StoreHint(&p.mp, su(sPw) + sl * 8192, 64 * sl, p.tr ? p.a0 + ar : b0, p.tr ? b0 : p.a0 + ar, pOutPol);
        }
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
    GT_CLK_MARK(5);
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}

inline bool runGateTrans(const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr) {
  static const bool enabled = !getenv("AF3_FUSE_GOUT_TRANS") || atoi(getenv("AF3_FUSE_GOUT_TRANS")) != 0;
  static const bool edgeEnabled = !getenv("AF3_GOUT_TRANS_EDGE") || atoi(getenv("AF3_GOUT_TRANS_EDGE")) != 0;
  if (!enabled) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int rowCount = (int)(rows / n), rem = n & 63, bodyTilesRow = n / 64;
  const int tilesRow = (n + 63) / 64;
  if (q0 == 0) {
    const size_t chunkR = rows / n, remR = (size_t)n % chunkR;
    if (remR != 0 && (remR < 64 || remR * (size_t)n < (size_t)h90Min() * h90Min())) return false;
    const int fullPairs = (n * tilesRow + 1) / 2;
    const int transTiles = (int)(((size_t)n * n + tr90::BM - 1) / tr90::BM);
    const int fWaves = (fullPairs + sms - 1) / sms, tWaves = (transTiles + sms - 1) / sms;
    const int candPack = (edgeEnabled && n >= 64 && rem > 0 && rem <= 32) ? (rem <= 16 ? 4 : 2) : 1;
    const int fullEdgePairs = (candPack > 1) ? ((n * bodyTilesRow + (n + candPack - 1) / candPack + 1) / 2) : fullPairs;
    const int edgeWaves = (fullEdgePairs + sms - 1) / sms;
    // OPUS 52adb320 & 43b1c71b: on wave-count ties at n >= 256 the edge form still wins (1,110 vs 1,305 tiles at 261),
    // and where the 110% wave test would otherwise fall back to the unfused two-kernel path (e.g. 129, 257-259, 385-389),
    // take the edge form instead of incurring a full pair round trip (AF3_GT_EDGE_UNF=0: wave ratio alone).
    static const bool edgeOverUnfused = !(getenv("AF3_GT_EDGE_UNF") && !atoi(getenv("AF3_GT_EDGE_UNF")));
    const int edgePack = (candPack > 1 && (((edgeWaves < fWaves || (edgeWaves == fWaves && n >= 256)) && edgeWaves * 100 <= tWaves * 110) ||
                                           (edgeOverUnfused && fWaves * 100 > tWaves * 110))) ? candPack : 1;
    if (edgePack == 1 && fWaves * 100 > tWaves * 110) return false;
    FUSE_TRANS.active = true;
    FUSE_TRANS.edgePack = edgePack;
  } else if (!FUSE_TRANS.active) return false;
  const fl90::GateOut& go = fl90::GATE_OUT;
  const FuseTrans& ft = FUSE_TRANS;
  // The SwiGLU transition's products on e4m3 (goutTrans90K's E8) wherever the card's 8-bit forms are on; AF3_GT_E8=0 for
  // the f16 products, --no-fp8 as ever. (Not Helico: its contact table marks it.)
  static const bool e8On = fp8TriHopper() && !(getenv("AF3_GT_E8") && !atoi(getenv("AF3_GT_E8")));
  const bool e8Model = !hasW("trunk.embedder.helicoContact");
  const bool e8 = e8On && e8Model && !ft.relu && !ft.b1 && !ft.b2;
  static const bool pkOn = !(getenv("AF3_TR_PK") && !atoi(getenv("AF3_TR_PK")));
  static const bool gtOptEnv = !(getenv("AF3_GT_OPT") && !atoi(getenv("AF3_GT_OPT")));
  static const bool gtWpackEnv = !(getenv("AF3_GT_WPACK") && !atoi(getenv("AF3_GT_WPACK")));
  static const bool gtFoldEnv = !(getenv("AF3_GT_FOLD") && !atoi(getenv("AF3_GT_FOLD")));
  const bool gtOpt = gtOptEnv && !ft.relu && !go.qb && !ob && pkOn && (ft.edgePack != 2 || e8 || gtWpackEnv);
  const bool gtWpack = gtOpt && !e8 && gtWpackEnv;
  const bool gtFold = gtFoldEnv && gtOpt && (e8 || gtWpack);
  static LF_TLS std::map<std::tuple<const half*, const half*, const float*, const float*, bool>, half*> f16RingMade;
  static LF_TLS bool f16RingHook = false;
  static LF_TLS cudaStream_t f16RingSide = nullptr;
  if (!f16RingHook) { FORGET_HOOKS.push_back([] { for (auto& kv : f16RingMade) CK(cudaFreeAsync(kv.second, STREAM)); f16RingMade.clear(); }); f16RingHook = true; }
  half* f16Ring = nullptr;
  if (gtWpack) {
    auto key = std::make_tuple(ft.W1, ft.W2, gtFold ? ft.gmT : nullptr, gtFold ? ft.btT : nullptr, gtFold);
    half*& d = f16RingMade[key];
    if (!d) {
      CK(cudaMalloc(&d, (size_t)24 * 128 * 64 * sizeof(half)));
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      CK(cudaStreamIsCapturing(STREAM, &cap));
      auto launchPack = [&](cudaStream_t st) {
        if (gtFold) packF16RingFoldK<<<1536, 128, 0, st>>>(ft.W1, ft.W2, ft.gmT, ft.btT, d);
        else        packF16RingK<<<(24 * 128 * 64 + 255) / 256, 256, 0, st>>>(ft.W1, ft.W2, d);
      };
      if (cap == cudaStreamCaptureStatusNone) {
        launchPack(STREAM);
      } else {
        if (!f16RingSide) CK(cudaStreamCreate(&f16RingSide));
        launchPack(f16RingSide);
        CK(cudaStreamSynchronize(f16RingSide));
      }
    }
    f16Ring = d;
  }
  auto fillBase = [&](ParamsT& p, int tRow, int nTiles) {
    p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                      tr ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                      { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    if (gtFold) {
      const half* wgF = foldZeroSumRows(go.Wq, gin90::NQ, 384, 128, go.gamma, go.beta);
      p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wgF, { (uint64_t)C, 128, 1 },
                         { (uint64_t)C * 2, (uint64_t)128 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    } else {
      p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(go.Wq, C, gin90::NQ), { (uint64_t)C, (uint64_t)gin90::NQ, 1 },
                         { (uint64_t)C * 2, (uint64_t)gin90::NQ * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    if (gtWpack) {
      p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, f16Ring, { 64, 3072, 1 }, { 128, 393216 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    } else if (!e8) {
      const int n1 = ft.relu ? tr90::I : 2 * tr90::I;
      p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(ft.W1, C, n1), { (uint64_t)C, (uint64_t)n1, 1 },
                        { (uint64_t)C * 2, (uint64_t)n1 * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.m2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(ft.W2, tr90::I, C), { (uint64_t)tr90::I, (uint64_t)C, 1 },
                        { (uint64_t)tr90::I * 2, (uint64_t)C * tr90::I * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    p.ob = ob; p.qb = go.qb; p.gmG = go.gamma; p.btG = go.beta;
    p.gmT = ft.gmT; p.btT = ft.btT; p.b1 = ft.b1; p.b2 = ft.b2;
    p.n = n; p.a0 = (int)(q0 / n); p.tilesRow = tRow; p.tiles = nTiles; p.pairs = (nTiles + 1) / 2; p.eps = 1e-5f; p.tr = tr;
    p.pk = pkOn;
    static const bool prePairOn = !(getenv("AF3_PRE_PAIR") && !atoi(getenv("AF3_PRE_PAIR")));
    p.prePair = prePairOn;
    p.xProp = goutL2Prop((goutL2Mask() & 1) ? 1 : 0);
    p.pOutProp = goutL2Prop(0);
    p.pOutFrac = goutPairOutFrac();
  };
  struct W8 { uint8_t* w1 = nullptr; uint8_t* w2 = nullptr; float s1 = 1.f, s2 = 1.f; };
  static LF_TLS std::map<std::tuple<const half*, const float*, const float*, bool>, W8> w8made;
  static LF_TLS bool w8hook = false;
  if (!w8hook) { FORGET_HOOKS.push_back([] { for (auto& kv : w8made) { CK(cudaFreeAsync(kv.second.w1, STREAM)); CK(cudaFreeAsync(kv.second.w2, STREAM)); } w8made.clear(); }); w8hook = true; }
  W8 w8;
  if (e8) {
    W8& m = w8made[std::make_tuple(ft.W1, gtFold ? ft.gmT : nullptr, gtFold ? ft.btT : nullptr, gtFold)];
    if (!m.w1) {
      const int n1 = 2 * tr90::I, NH = tr90::I / tr90::BH;
      const half* k1 = gtFold ? foldZeroSumRows(ft.W1, n1, 0, n1, ft.gmT, ft.btT) : ptc::kMajor(ft.W1, C, n1);
      const half* k2 = ptc::kMajor(ft.W2, tr90::I, C);
      auto scaleOf = [&](const half* w, size_t cnt) {
        static LF_TLS int* mx = nullptr; if (!mx) CK(cudaMalloc(&mx, 4));
        CK(cudaMemsetAsync(mx, 0, 4, STREAM));
        absMaxBitsK<<<(unsigned)((cnt + 255) / 256), 256, 0, STREAM>>>(w, cnt, mx);
        int bits = 0; CK(cudaMemcpyAsync(&bits, mx, 4, cudaMemcpyDeviceToHost, STREAM)); CK(cudaStreamSynchronize(STREAM));
        float v; memcpy(&v, &bits, 4);
        return v > 0.f ? exp2f(floorf(log2f(448.f / v))) : 1.f;
      };
      m.s1 = scaleOf(k1, (size_t)n1 * C); m.s2 = scaleOf(k2, (size_t)C * tr90::I);
      CK(cudaMalloc(&m.w1, (size_t)n1 * C)); CK(cudaMalloc(&m.w2, (size_t)(NH / 2) * C * 128));
      packE8K<<<(unsigned)(((size_t)n1 * C + 255) / 256), 256, 0, STREAM>>>(k1, m.w1, m.s1, n1, C, C, 0, C);
      for (int j = 0; j < NH / 2; ++j)      // (step j: [C outputs][the step's 128 hidden])
        packE8K<<<(unsigned)(((size_t)C * 128 + 255) / 256), 256, 0, STREAM>>>(k2, m.w2 + (size_t)j * C * 128, m.s2, C, 128, tr90::I, 128 * j, 128);
    }
    w8 = m;
  }
  auto fillE8 = [&](ParamsT& p) {
    if (!e8) return;
    const int n1 = 2 * tr90::I, NH = tr90::I / tr90::BH;
    p.m1e = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.w1, { (uint64_t)C, (uint64_t)n1, 1 }, { (uint64_t)C, (uint64_t)n1 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.m2e = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.w2, { 128, (uint64_t)(NH / 2) * C, 1 }, { 128, (uint64_t)(NH / 2) * C * 128 }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.inv1 = 1.f / (16.f * w8.s1); p.inv2 = 1.f / (4.f * w8.s2);
  };
  if (ft.edgePack > 1) {
    const int pack = ft.edgePack;
    const uint32_t col = (uint32_t)(64 / pack);
    ParamsTE p{};
    const int bodyTiles = rowCount * bodyTilesRow, edgeTiles = (rowCount + pack - 1) / pack;
    fillBase(p, bodyTilesRow, bodyTiles + edgeTiles);
    fillE8(p);
    p.bodyTiles = bodyTiles;
    p.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered,
                          { (uint64_t)C, (uint64_t)n, (uint64_t)rowCount },
                          { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, col, (uint32_t)pack }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mpEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair,
                          tr ? std::array<uint64_t, 3>{ (uint64_t)C, (uint64_t)(p.a0 + rowCount), (uint64_t)n }
                             : std::array<uint64_t, 3>{ (uint64_t)C, (uint64_t)n, (uint64_t)(p.a0 + rowCount) },
                          { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                          tr ? std::array<uint32_t, 3>{ 64, 1, col } : std::array<uint32_t, 3>{ 64, col, (uint32_t)pack }, CU_TENSOR_MAP_SWIZZLE_128B);
    auto launchE = [&](auto kern, bool& attr) {
      if (!attr) { smemAttrNamed(kern, (size_t)LayT::SMEM, "gout90::goutTrans90K<edge>"); attr = true; }
      trunkPdlLaunch<5>(kern, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT::NTHR), (size_t)LayT::SMEM, p);
    };
    if (pack == 4) {
      static LF_TLS bool attrSE4 = false, attrRE4 = false, attrE8E4 = false, attrE8E4O = false, attrE8E4F = false, attrSE4O = false, attrSE4W = false, attrSE4WF = false;
      if (e8) {
        if (gtFold)     launchE(goutTrans90K<false, ParamsTE, true, 4, true, false, true>, attrE8E4F);
        else if (gtOpt) launchE(goutTrans90K<false, ParamsTE, true, 4, true, false, false>, attrE8E4O);
        else            launchE(goutTrans90K<false, ParamsTE, true, 4, false, false, false>, attrE8E4);
      } else if (ft.relu) {
        launchE(goutTrans90K<true, ParamsTE, false, 4>, attrRE4);
      } else if (gtWpack) {
        if (gtFold) launchE(goutTrans90K<false, ParamsTE, false, 4, true, true, true>, attrSE4WF);
        else        launchE(goutTrans90K<false, ParamsTE, false, 4, true, true, false>, attrSE4W);
      } else if (gtOpt) {
        launchE(goutTrans90K<false, ParamsTE, false, 4, true, false>, attrSE4O);
      } else {
        launchE(goutTrans90K<false, ParamsTE, false, 4>, attrSE4);
      }
    } else {
      static LF_TLS bool attrSE2 = false, attrRE2 = false, attrE8E2 = false, attrE8E2O = false, attrE8E2F = false, attrSE2W = false, attrSE2WF = false;
      if (e8) {
        if (gtFold)     launchE(goutTrans90K<false, ParamsTE, true, 2, true, false, true>, attrE8E2F);
        else if (gtOpt) launchE(goutTrans90K<false, ParamsTE, true, 2, true, false, false>, attrE8E2O);
        else            launchE(goutTrans90K<false, ParamsTE, true, 2, false, false, false>, attrE8E2);
      } else if (ft.relu) {
        launchE(goutTrans90K<true, ParamsTE, false, 2>, attrRE2);
      } else if (gtWpack) {
        if (gtFold) launchE(goutTrans90K<false, ParamsTE, false, 2, true, true, true>, attrSE2WF);
        else        launchE(goutTrans90K<false, ParamsTE, false, 2, true, true, false>, attrSE2W);
      } else {
        launchE(goutTrans90K<false, ParamsTE, false, 2>, attrSE2);
      }
    }
    FUSE_TRANS.doneRows += rows;
    return true;
  }
  ParamsT p{};
  fillBase(p, tilesRow, rowCount * tilesRow);
  fillE8(p);
  auto launch = [&](auto kern, bool& attr) {
    if (!attr) { smemAttrNamed(kern, (size_t)LayT::SMEM, "gout90::goutTrans90K"); attr = true; }
    trunkPdlLaunch<5>(kern, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT::NTHR), (size_t)LayT::SMEM, p);
  };
  static LF_TLS bool attrS = false, attrR = false, attrE8 = false, attrE8O = false, attrE8F = false, attrSO = false, attrSW = false, attrSWF = false;
  if (e8) {
    if (gtFold)     launch(goutTrans90K<false, ParamsT, true, 4, true, false, true>, attrE8F);
    else if (gtOpt) launch(goutTrans90K<false, ParamsT, true, 4, true, false, false>, attrE8O);
    else            launch(goutTrans90K<false, ParamsT, true, 4, false, false, false>, attrE8);
  } else if (ft.relu) {
    launch(goutTrans90K<true, ParamsT>, attrR);
  } else if (gtWpack) {
    if (gtFold) launch(goutTrans90K<false, ParamsT, false, 4, true, true, true>, attrSWF);
    else        launch(goutTrans90K<false, ParamsT, false, 4, true, true, false>, attrSW);
  } else if (gtOpt) {
    launch(goutTrans90K<false, ParamsT, false, 4, true, false>, attrSO);
  } else {
    launch(goutTrans90K<false, ParamsT>, attrS);
  }
  FUSE_TRANS.doneRows += rows;
  return true;
}

#include "goutggin90.cuh"

// where it runs: a Hopper card in a build that holds the kernel, a bf16 pair, whole grid rows of at least 64 positions, enough of
// them to fill the persistent blocks. (A tile's positions past the row's end are the next row's in `gathered` and outside the pair's
// map: computed, never stored.)
inline bool run(bool pair16, const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr) {
  static const bool hopper = hopperKernels();
  if (!hopper || !pair16 || n < 64 || q0 % n || rows % n || rows < (size_t)h90Min() * h90Min()) return false;
  if (fl90::GATE_OUT.att) {            // (the gathered rows came ungated: the gate is made here)
    if (FUSE_GIN.want && runGateGin(gathered, Wout, ob, pair, n, q0, rows, tr)) {
      fl90::GATE_OUT.out = true;
      return true;
    }
    if (FUSE_TRANS.want && runGateTrans(gathered, Wout, ob, pair, n, q0, rows, tr)) {
      fl90::GATE_OUT.out = true;
      return true;
    }
    runGate<3, 5>(gathered, Wout, ob, pair, n, q0, rows, tr);
    fl90::GATE_OUT.out = true;
    return true;
  }
  Params p;
  p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                    tr ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ob = ob; p.n = n; p.a0 = (int)(q0 / n); p.tilesRow = (n + 63) / 64; p.tiles = (int)(rows / n) * p.tilesRow; p.tr = tr;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(gout90K, (size_t)SMEM, "gout90::gout90K"); attr = true; }
  gout90K<<<(unsigned)std::min((p.tiles + R - 1) / R, sms), NTHR, SMEM, STREAM>>>(p);
  return true;
}
}  // namespace gout90
