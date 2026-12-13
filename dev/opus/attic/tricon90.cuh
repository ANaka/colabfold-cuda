// tricon90.cuh - the triangle multiplication's contraction by hand on Hopper (sm_90a), the 16-bit path (opus-55-opt-h100).
// P[c][j][i] = alpha sum_k A[c][j][k] B[c][i][k], bf16 planes [C][272][272] in and out, f32 accumulation - what
// triContractTN's cuBLAS call does (nvjet 272x64 tiles: 640 CTAs, 5.6 waves on 114 SMs, ~30% of the tensor pipe, 33 us at 261
// tokens). Here: 1,280 units of 64 rows x 136 columns x K 272 (a channel's two column halves, five 64-row tiles - rows 272..319
// zero by TMA's bounds and never stored) dealt to persistent CTAs as contiguous ranges (11.2 a CTA on 114 SMs). A column
// half's B (136 x 272, 87 KB) stays resident for its five row tiles and the next one loads behind it (two buffers); the
// row tiles stream through a three-slot ring a consumer warpgroup. Two consumer warpgroups take alternate units, one's
// epilogue under the other's products. K's last chunk holds 16 live columns (256..271): one k16 product, not four.
#pragma once

namespace tc90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_TC90 1
#else
#define LF_TC90 0
#endif
constexpr int NP = 272, BN = 136, MT = 5, NT = 2, KC = 5, AST = 3, NTHR = 384;
constexpr int ABYTES = 64 * 64 * 2, BCH = BN * 64 * 2, BBYTES = KC * BCH;
constexpr int O_A = 2 * BBYTES, O_BAR = O_A + 2 * AST * ABYTES, SMEM = O_BAR + 256;
static_assert(SMEM <= 232448, "tricon90 shared memory");

struct P { CUtensorMap ma, mb; __nv_bfloat16* p; float alpha; int units; long long cs; };

#define TC90_DEVI __device__ __forceinline__
#if LF_TC90
TC90_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
TC90_DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
TC90_DEVI void barArrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory"); }
TC90_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
TC90_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
TC90_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
TC90_DEVI uint64_t desc(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
template <int N> TC90_DEVI void fenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
template <int OFFA, int OFFB>
TC90_DEVI void mma136(float (&d)[68], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %68, %72;\nadd.u32 lb, %70, %73;\n"
    "mov.b64 da, {la, %69};\nmov.b64 db, {lb, %71};\n"
    "wgmma.mma_async.sync.aligned.m64n136k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67}, da, db, 1, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
}
// one 64-wide K chunk: four k16 products (or the first only, K's last chunk)
template <bool FULL>
TC90_DEVI void chunk(float (&d)[68], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma136<0, 0>(d, alo, ahi, blo, bhi);
  if constexpr (FULL) {
    mma136<32, 32>(d, alo, ahi, blo, bhi);
    mma136<64, 64>(d, alo, ahi, blo, bhi);
    mma136<96, 96>(d, alo, ahi, blo, bhi);
  }
}
#endif

__global__ void __launch_bounds__(NTHR, 1) triCon90K(const __grid_constant__ P p) {
#if LF_TC90
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* bFull = reinterpret_cast<uint64_t*>(smem + O_BAR);
  uint64_t* bEmpty = bFull + 2;
  uint64_t* aFull = bEmpty + 2;            // [2 WG][AST]
  uint64_t* aEmpty = aFull + 2 * AST;
  const int tid = threadIdx.x, wg = tid >> 7;
  const int u0 = (int)((long long)p.units * blockIdx.x / gridDim.x), u1 = (int)((long long)p.units * (blockIdx.x + 1) / gridDim.x);
  if (tid == 0) {
    for (int i = 0; i < 2; ++i) { barInit(bFull + i, 1); barInit(bEmpty + i, 2); }
    for (int i = 0; i < 2 * AST; ++i) { barInit(aFull + i, 1); barInit(aEmpty + i, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (u1 <= u0) return;
  const int t0 = u0 / MT, t1 = (u1 - 1) / MT;
  if (wg == 0) {
    if (tid != 0) return;
    int aCnt[2] = { 0, 0 };
    auto loadB = [&](int t) {
      const int li = t - t0, buf = li & 1;
      if (li >= 2) barWait(bEmpty + buf, ((li - 2) >> 1) & 1);
      barExpect(bFull + buf, BBYTES);
      const uint32_t sb = su(smem + buf * BBYTES);
#pragma unroll
      for (int kc = 0; kc < KC; ++kc) tma3(sb + kc * BCH, &p.mb, bFull + buf, kc * 64, (t % NT) * BN, t / NT);
    };
    loadB(t0);
    for (int t = t0; t <= t1; ++t) {
      const int ub = u0 > t * MT ? u0 : t * MT, ue = u1 < (t + 1) * MT ? u1 : (t + 1) * MT;
      for (int u = ub; u < ue; ++u) {
        if (u == ub + 2 && t < t1) loadB(t + 1);          // (the next half's B behind this one's first row tiles)
        const int w = (u - u0) & 1, mt = u % MT, c = t / NT;
#pragma unroll 1
        for (int kc = 0; kc < KC; ++kc) {
          const int s = aCnt[w] % AST, n = aCnt[w] / AST;
          if (n > 0) barWait(aEmpty + w * AST + s, (n - 1) & 1);
          barExpect(aFull + w * AST + s, ABYTES);
          tma3(su(smem + O_A + (w * AST + s) * ABYTES), &p.ma, aFull + w * AST + s, kc * 64, mt * 64, c);
          ++aCnt[w];
        }
      }
      if (ue - ub <= 2 && t < t1) loadB(t + 1);
    }
    return;
  }
  const int w = wg - 1, lt = tid & 127, wiw = lt >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  int aCnt = 0;
  for (int t = t0; t <= t1; ++t) {
    const int li = t - t0, buf = li & 1, c = t / NT, nt = t % NT;
    int ub = u0 > t * MT ? u0 : t * MT;
    const int ue = u1 < (t + 1) * MT ? u1 : (t + 1) * MT;
    if (((ub - u0) & 1) != w) ++ub;
    if (ub < ue) {
      barWait(bFull + buf, (li >> 1) & 1);
      const uint32_t sb = su(smem + buf * BBYTES);
      for (int u = ub; u < ue; u += 2) {
        const int mt = u % MT;
        float acc[68];
#pragma unroll
        for (int i = 0; i < 68; ++i) acc[i] = 0.f;
        int prev = -1;
#pragma unroll
        for (int kc = 0; kc < KC; ++kc) {
          const int s = aCnt % AST;
          barWait(aFull + w * AST + s, (aCnt / AST) & 1);
          fenceF(acc);
          asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
          const uint64_t da = desc(su(smem + O_A + (w * AST + s) * ABYTES)), db = desc(sb + kc * BCH);
          if (kc < KC - 1) chunk<true>(acc, da, db); else chunk<false>(acc, da, db);
          asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
          if (prev >= 0) {
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            if (lt == 0) barArrive(aEmpty + w * AST + prev);
          }
          prev = s; ++aCnt;
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fenceF(acc);
        if (lt == 0) barArrive(aEmpty + w * AST + prev);
        __nv_bfloat16* out = p.p + (size_t)c * p.cs + (size_t)nt * BN;
        const int rA = mt * 64 + wiw * 16 + g, rB = rA + 8;
#pragma unroll
        for (int j = 0; j < BN / 8; ++j) {
          const int col = j * 8 + q * 2;
          if (rA < NP) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)rA * NP + col) = __floats2bfloat162_rn(acc[4 * j] * p.alpha, acc[4 * j + 1] * p.alpha);
          if (rB < NP) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)rB * NP + col) = __floats2bfloat162_rn(acc[4 * j + 2] * p.alpha, acc[4 * j + 3] * p.alpha);
        }
      }
    }
    if (lt == 0) barArrive(bEmpty + buf);     // (this warpgroup is past the half; its products of it are complete)
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// P = alpha A B^T a plane, both K-major [C][np][np] bf16: where it runs - a Hopper card, np 272 (AF3 at 257-272 tokens).
// AF3_TC90=0: cuBLAS
inline bool run(int np, size_t cs, int C, float alpha, const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* p) {
  static const bool on = hopperKernels() && !(getenv("AF3_TC90") && !atoi(getenv("AF3_TC90")));
  if (!on || np != NP || cs != (size_t)NP * NP) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(triCon90K, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM)); attr = true; }
  P prm;
  prm.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, a, { (uint64_t)NP, (uint64_t)NP, (uint64_t)C }, { (uint64_t)NP * 2, (uint64_t)cs * 2 },
                      { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  prm.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, b, { (uint64_t)NP, (uint64_t)NP, (uint64_t)C }, { (uint64_t)NP * 2, (uint64_t)cs * 2 },
                      { 64, (uint32_t)BN, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  prm.p = p; prm.alpha = alpha; prm.units = C * NT * MT; prm.cs = (long long)cs;
  triCon90K<<<(unsigned)sms, NTHR, SMEM, STREAM>>>(prm);
  return true;
}
}  // namespace tc90
