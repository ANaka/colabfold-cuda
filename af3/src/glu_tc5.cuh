// glu_tc5.cuh - glu80.cuh's folded widening (gated = silu(LN(x) W1a) * (LN(x) W1b), x a bf16 pair of any width a multiple of 64) on the
// B200's tcgen05 tensor cores (sm_100a), where it ran on mma.sync: the same operands (gamma W1 in bf16, glu80::folded's column order),
// sums in f32, statistics and epilogue.
//
// Two blocks are one tensor core (cta_group::2): a tile is 256 rows x 256 weight columns (128 of W1a's and the matching 128 of
// W1b's), each block holding 128 of the rows and 128 of the columns. So a wide pair's weight tile (128 columns x C, 80 KB at 320
// channels, 128 KB at 512) fits beside the ring, and it is HELD while the pair streams past in 64-channel chunks (glu90res.cuh's
// form and its division of the work: q pairs of blocks a column group sweeping the rows in step, the rest sharing every group's
// last rows). The even block issues the products; the results are double buffered in tensor memory (256 columns each), each
// block's four epilogue warps taking its own 128 rows.
#pragma once

namespace glutc {
using namespace tc5a;
constexpr int NS_MAX = 8, NTHR = 192;     // (warps 0-3 the epilogue, 4 the loads, 5 the products)
struct Params {
  CUtensorMap mx, mw;                       // the pair and the weights, boxes of 64 channels x 128 rows
  const float2* st; const float *cs, *bs;   // the rows' (mean, 1 / deviation); the columns' sums and beta W1
  __nv_bfloat16* out;
  long long rows;
  int I, kch, ns, groups, tilesM, q, left, R1;
};
// shared memory: the weights [kch][128 columns][128 B], the ring [ns][128 rows][128 B], this group's columns' sums and betas, barriers
__host__ __device__ constexpr uint32_t wBytes(int kch) { return (uint32_t)kch * 16384; }
__host__ __device__ constexpr uint32_t smemBytes(int kch, int ns) { return (uint32_t)(kch + ns) * 16384 + 2048 + 512; }
__host__ __device__ constexpr uint32_t idescB(int M, int N) { return (1u << 7) | (1u << 10) | idesc(M, N); }   // (both operands bf16)

#if LF_TC5A
__device__ __forceinline__ void mma2(uint32_t d, uint64_t a, uint64_t b, uint32_t id, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t}\n"
               :: "r"(d), "l"(a), "l"(b), "r"(id), "r"((uint32_t)acc));
}
// the products so far, arriving on m's offset in both blocks
__device__ __forceinline__ void commit2(uint64_t* m) {
  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;" :: "r"(sa(m)), "h"((uint16_t)3) : "memory");
}
__device__ __forceinline__ void arriveEven(uint64_t* m) {
  asm volatile("{\n\t.reg .b32 a;\n\tmapa.shared::cluster.u32 a, %0, 0;\n\tmbarrier.arrive.release.cluster.shared::cluster.b64 _, [a];\n\t}\n" :: "r"(sa(m)) : "memory");
}
#endif
__device__ __forceinline__ float sigm(float g) { return 1.f / (1.f + __expf(-g)); }

__global__ void __launch_bounds__(NTHR, 1) gluTc(const __grid_constant__ Params p) {
#if LF_TC5A
  extern __shared__ __align__(1024) unsigned char sm[];
  const int KCH = p.kch, NS = p.ns;
  unsigned char *Wm = sm, *X = sm + wBytes(KCH);
  float* col = reinterpret_cast<float*>(X + (uint32_t)NS * 16384);       // [256] sums, [256] betas
  uint64_t* bar = reinterpret_cast<uint64_t*>(col + 512);
  uint64_t *xFull = bar, *xFree = bar + NS_MAX, *xBoth = bar + 2 * NS_MAX, *wFull = bar + 3 * NS_MAX, *wBoth = wFull + 1,
           *dFull = wFull + 2, *dFree = dFull + 2;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(bar + 40);      // (in the dynamic part: a static variable counts against the same 227 KB)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = blockIdx.x & 1, id = blockIdx.x >> 1;
  if (warp == 5) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(sa(&tmBase)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
  }
  if (tid == 0) {
    for (int i = 0; i < NS; ++i) { barInit(xFull + i, 1); barInit(xFree + i, 1); barInit(xBoth + i, 2); }
    barInit(wFull, 1); barInit(wBoth, 2);
    for (int i = 0; i < 2; ++i) { barInit(dFull + i, 1); barInit(dFree + i, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  fenceBefore();
  __syncthreads();
  ptc::clusterSync();
  fenceAfter();
  const uint32_t tm = tmBase, base = sa(sm);
  // this pair of blocks' segments (a column group, its first row tile, the stride, the count): one, or a stretch of the groups' tails
  const int own = p.q * p.groups, tail = p.tilesM - p.R1;
  long long lo = 0, hi = 1;
  if (id >= own) { const long long tot = (long long)p.groups * tail; lo = tot * (id - own) / p.left; hi = tot * (id - own + 1) / p.left; }
  int tl = 0, seg = 0;            // tiles and segments so far: the barriers' phases run on across the segments
  while (lo < hi) {
    int g, m0, step, cnt;
    if (id < own) { g = id % p.groups; m0 = id / p.groups; step = p.q; cnt = m0 < p.R1 ? (p.R1 - m0 + p.q - 1) / p.q : 0; lo = hi; }
    else {
      g = (int)(lo / tail); const int r = (int)(lo % tail);
      cnt = (int)(hi - lo < tail - r ? hi - lo : tail - r); m0 = p.R1 + r; step = 1; lo += cnt;
    }
    if (warp == 4) {
      if (lane == 0) {
        int seq = tl * KCH;
        // (the last chunk's products are the last to read the held weights)
        if (seg) barWait(xFree + (seq - 1) % NS, ((seq - 1) / NS) & 1);
        barExpect(wFull, wBytes(KCH));
        for (int k = 0; k < KCH; ++k) tma3(Wm + k * 16384, &p.mw, 64 * k, 256 * g + 128 * rank, 0, wFull);
        for (int i = 0; i < cnt; ++i)
          for (int k = 0; k < KCH; ++k, ++seq) {
            const int s = seq % NS;
            if (seq >= NS) barWait(xFree + s, (seq / NS - 1) & 1);
            barExpect(xFull + s, 16384);
            tma3(X + s * 16384, &p.mx, 64 * k, (m0 + i * step) * 256 + 128 * rank, 0, xFull + s);
          }
      }
    } else if (warp == 5) {
      if (lane == 0 && rank == 1) {       // (the odd block tells the even one what it holds)
        barWait(wFull, seg & 1); arriveEven(wBoth);
        for (int seq = tl * KCH; seq < (tl + cnt) * KCH; ++seq) { barWait(xFull + seq % NS, (seq / NS) & 1); arriveEven(xBoth + seq % NS); }
      }
      if (lane == 0 && rank == 0) {
        constexpr uint32_t ID = idescB(256, 256);
        barWait(wFull, seg & 1); arriveEven(wBoth); barWait(wBoth, seg & 1);
        int seq = tl * KCH;
        for (int i = 0; i < cnt; ++i) {
          const int t = tl + i, b = t & 1;
          if (t >= 2) barWait(dFree + b, ((t - 2) >> 1) & 1);
          for (int k = 0; k < KCH; ++k, ++seq) {
            const int s = seq % NS;
            barWait(xFull + s, (seq / NS) & 1); arriveEven(xBoth + s); barWait(xBoth + s, (seq / NS) & 1);
            fenceAfter();
            const uint32_t xa = base + wBytes(KCH) + s * 16384, wa = base + k * 16384;
#pragma unroll
            for (int j = 0; j < 4; ++j)
              mma2(tm + 256 * b, sdesc(xa + 32 * j, 16, 1024, SW128), sdesc(wa + 32 * j, 16, 1024, SW128), ID, k + j > 0);
            commit2(xFree + s);
          }
          commit2(dFull + b);
        }
      }
    } else {
      // (warps 0-3: a warp reads the tensor-memory lanes of its own quarter of the SM, warp % 4's)
      const int rl = tid;
      const uint32_t lane0 = (uint32_t)(warp * 32) << 16;
      for (int c = tid; c < 256; c += 128) { col[c] = p.cs[256 * g + c]; col[256 + c] = p.bs[256 * g + c]; }
      asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
      for (int i = 0; i < cnt; ++i) {
        const int t = tl + i, b = t & 1;
        const long long row = (long long)(m0 + i * step) * 256 + 128 * rank + rl;
        const bool in = row < p.rows;
        const float2 s = in ? p.st[row] : make_float2(0.f, 0.f);
        __nv_bfloat16* o = p.out + row * p.I + 128 * g;
        barWait(dFull + b, (t >> 1) & 1);
        fenceAfter();
        for (int j = 0; j < 4; ++j) {
          uint32_t av[32], bv[32];
          ld32(tm + 256 * b + 64 * j + lane0, av); ld32(tm + 256 * b + 64 * j + 32 + lane0, bv);
          ldWait();
          if (j == 3) { fenceBefore(); __syncwarp(); if (lane == 0) arriveEven(dFree + b); }
          uint32_t w[16];
#pragma unroll
          for (int e = 0; e < 32; e += 2) {
            const float2 ca = *reinterpret_cast<const float2*>(col + 64 * j + e), cb = *reinterpret_cast<const float2*>(col + 64 * j + 32 + e);
            const float2 ba = *reinterpret_cast<const float2*>(col + 256 + 64 * j + e), bb = *reinterpret_cast<const float2*>(col + 256 + 64 * j + 32 + e);
            const float a0 = fmaf(s.y, __uint_as_float(av[e]) - s.x * ca.x, ba.x), a1 = fmaf(s.y, __uint_as_float(av[e + 1]) - s.x * ca.y, ba.y);
            const float b0 = fmaf(s.y, __uint_as_float(bv[e]) - s.x * cb.x, bb.x), b1 = fmaf(s.y, __uint_as_float(bv[e + 1]) - s.x * cb.y, bb.y);
            const __nv_bfloat162 h = __floats2bfloat162_rn(a0 * sigm(a0) * b0, a1 * sigm(a1) * b1);
            w[e / 2] = *reinterpret_cast<const uint32_t*>(&h);
          }
          if (in)
#pragma unroll
            for (int u = 0; u < 4; ++u) reinterpret_cast<uint4*>(o + 32 * j)[u] = make_uint4(w[4 * u], w[4 * u + 1], w[4 * u + 2], w[4 * u + 3]);
        }
      }
      asm volatile("barrier.cta.sync 1, 128;" ::: "memory");     // (the sums and betas are the next group's from here)
    }
    tl += cnt; ++seg;
  }
  fenceBefore();
  __syncthreads();
  ptc::clusterSync();
  if (warp == 5) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(tm));
  }
#endif
}

// where the pair transition takes this in place of the kernels built for one width (fused256.cuh's transitionUpK): 1.7 to 1.9 times
// glu80::upK's speed at 192 to 512 channels, 200,000 rows to a million
inline bool use(int C, int I, size_t rows) { return ready() && C >= 256 && C <= 512 && C % 64 == 0 && I % 128 == 0 && rows >= 16384; }

// f: glu80::folded's weight, sums and betas; st: rowStatsK's. False: not this card's, or a call too small for every column group's pair
inline bool run(const __nv_bfloat16* x, size_t rows, int C, int I, const __nv_bfloat16* w, const float* cs, const float* bs, const float2* st,
                __nv_bfloat16* out) {
  if (!ready() || C % 64 || C > 512 || I % 128 || !rows) return false;
  static LF_TLS int sms = 0;
  if (!sms) { int dev; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev)); }
  Params a;
  a.st = st; a.cs = cs; a.bs = bs; a.out = out; a.rows = (long long)rows; a.I = I; a.kch = C / 64;
  a.ns = std::min(NS_MAX, (int)((232448 - smemBytes(0, 0)) / 16384) - a.kch);
  const int pairs = sms / 2;
  a.groups = 2 * I / 256; a.tilesM = (int)((rows + 255) / 256); a.q = pairs / a.groups;
  if (!a.q || a.tilesM < 4 * a.q) return false;
  a.left = pairs - a.q * a.groups;
  a.R1 = a.left ? (int)((long long)a.tilesM * (a.q * a.groups) / pairs) : a.tilesM;
  a.R1 = std::min(a.tilesM, (a.R1 + a.q - 1) / a.q * a.q);
  if (a.R1 == a.tilesM) a.left = 0;
  a.mx = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  a.mw = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, w, { (uint64_t)C, (uint64_t)2 * I, 1 }, { (uint64_t)C * 2, (uint64_t)2 * I * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(gluTc, (size_t)smemBytes(8, 6), "glutc::gluTc"); attr = true; }
  cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3((unsigned)(2 * (a.q * a.groups + a.left))); cfg.blockDim = dim3(NTHR);
  cfg.dynamicSmemBytes = smemBytes(a.kch, a.ns); cfg.stream = STREAM;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  CK(cudaLaunchKernelEx(&cfg, gluTc, a));
  CK(cudaGetLastError());
  return true;
}
}  // namespace glutc
