#pragma once
#include "pair90.cuh"

namespace tri90 {
struct FEdgeParams : FParams {
  CUtensorMap tm_xe, tm_ze, tm_oe;
  int body_tiles;
};

// ---------------------------------------------------------------- FP16 fused incoming triOutG<0> + pairTransition
// Avoids three full bf16 pair DRAM passes per block (triOutG write + transIn LN read + transIn residual reload)
// using a 3-slot 96 KB weight ring (sX 64 KB + sZ 64 KB + sW 96 KB + bars 256 B = 229,632 B <= 232,448 B).
// Supports plain 2x64 (EDGE=false) and 8x16 right-edge (EDGE=true), TIK=1024 (EF2).
constexpr int F16_SMEM = 2 * 64 * CZ * 2 + BMT * CZ * 2 + 3 * 32768 + 256;
static_assert(F16_SMEM <= 232448, "triOutTrans90F16K shared memory over sm_90's 227 KB");

#if LF_TRI90
template <int OFFA, int OFFB, int SD = 1>
T90_DEVI void mma64s_sd(float (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}
template <int... Is>
T90_DEVI void chainSS0_(float (&acc)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, std::integer_sequence<int, Is...>) {
  (mma64s_sd<(Is >> 2) * 16384 + (Is & 3) * 32, (Is >> 2) * 8192 + (Is & 3) * 32, Is ? 1 : 0>(acc, alo, ahi, blo, bhi), ...);
}
T90_DEVI void chainSS0(float (&acc)[32], uint64_t da, uint64_t db) {
  chainSS0_(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32), std::make_integer_sequence<int, KS>{});
}
template <int OFF, int SD = 1>
T90_DEVI void mma256r_sd(float (&d)[128], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %132, %134;\nmov.b64 ds, {l, %133};\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63]), "=f"(d[64]), "=f"(d[65]), "=f"(d[66]), "=f"(d[67]), "=f"(d[68]), "=f"(d[69]), "=f"(d[70]), "=f"(d[71]), "=f"(d[72]), "=f"(d[73]), "=f"(d[74]), "=f"(d[75]), "=f"(d[76]), "=f"(d[77]), "=f"(d[78]), "=f"(d[79]), "=f"(d[80]), "=f"(d[81]), "=f"(d[82]), "=f"(d[83]), "=f"(d[84]), "=f"(d[85]), "=f"(d[86]), "=f"(d[87]), "=f"(d[88]), "=f"(d[89]), "=f"(d[90]), "=f"(d[91]), "=f"(d[92]), "=f"(d[93]), "=f"(d[94]), "=f"(d[95]), "=f"(d[96]), "=f"(d[97]), "=f"(d[98]), "=f"(d[99]), "=f"(d[100]), "=f"(d[101]), "=f"(d[102]), "=f"(d[103]), "=f"(d[104]), "=f"(d[105]), "=f"(d[106]), "=f"(d[107]), "=f"(d[108]), "=f"(d[109]), "=f"(d[110]), "=f"(d[111]), "=f"(d[112]), "=f"(d[113]), "=f"(d[114]), "=f"(d[115]), "=f"(d[116]), "=f"(d[117]), "=f"(d[118]), "=f"(d[119]), "=f"(d[120]), "=f"(d[121]), "=f"(d[122]), "=f"(d[123]), "=f"(d[124]), "=f"(d[125]), "=f"(d[126]), "=f"(d[127])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    mma256r<OFF>(d, a, lo, hi);
  }
}
template <int OFF, int SD = 1>
T90_DEVI void mma32r_sd(float (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    mma32r<OFF, 1>(d, a, lo, hi);
  }
}
template <int... Is>
T90_DEVI void chain32_0_(float (&acc)[16], const uint32_t (&f)[KS][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (mma32r_sd<(Is >> 2) * 4096 + (Is & 3) * 32, Is ? 1 : 0>(acc, f[Is], lo, hi), ...);
}
T90_DEVI void chain32_0(float (&acc)[16], const uint32_t (&f)[KS][4], uint64_t d) {
  chain32_0_(acc, f, (uint32_t)d, (uint32_t)(d >> 32), std::make_integer_sequence<int, KS>{});
}
T90_DEVI void ln_regs_ldg(uint32_t (&fa)[KS][4], const float* g, const float* b, int lane, float eps) {
  const int q = lane & 3;
  float sa = 0.f, sb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
    sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
  }
  const float mA = quad_sum(sa) * (1.f / CZ), mB = quad_sum(sb) * (1.f / CZ);
  float va = 0.f, vb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    float d;
    d = bflo(fa[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - mA; va = fmaf(d, d, va);
    d = bflo(fa[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - mA; va = fmaf(d, d, va);
    d = bflo(fa[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - mB; vb = fmaf(d, d, vb);
    d = bflo(fa[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - mB; vb = fmaf(d, d, vb);
  }
  const float rA = rsqrtf_(quad_sum(va) * (1.f / CZ) + eps), rB = rsqrtf_(quad_sum(vb) * (1.f / CZ) + eps);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k0 = 16 * ks + 2 * q;
    const float2 g0 = __ldg(reinterpret_cast<const float2*>(g + k0)),     c0 = __ldg(reinterpret_cast<const float2*>(b + k0));
    const float2 g1 = __ldg(reinterpret_cast<const float2*>(g + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(b + k0 + 8));
    fa[ks][0] = pack_h2(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
    fa[ks][1] = pack_h2(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
    fa[ks][2] = pack_h2(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
    fa[ks][3] = pack_h2(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
  }
}
T90_DEVI void ln_frag_ldg(uint32_t (&fa)[KS][4], uint32_t sA, int rho0, const float* g, const float* b, int lane, float eps) {
  const int mat = lane >> 3, r8 = lane & 7, row = rho0 + r8 + ((mat & 1) ? 8 : 0);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
    ldsm_x4(fa[ks], sA + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((mat & 2) ? 8 : 0)) * 2)));
  ln_regs_ldg(fa, g, b, lane, eps);
}
#endif

template <class P, int TIK = TI>
__global__ void __launch_bounds__(NTHR, 1) triOutTrans90F16K(const __grid_constant__ P p) {
#if LF_TRI90
  constexpr bool EDGE = std::is_same_v<P, FEdgeParams>;
  constexpr int NHC = TIK / BH;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                       // 64 KB: bf16 prod in Phase 1; f16 LN(z) in Phase 2
  uint8_t* sZ = sX + 2 * 64 * CZ * 2;                       // 64 KB: bf16 pair updated in-place in Phase 1, residual in Phase 2
  uint8_t* sW = sZ + BMT * CZ * 2;                          // 96 KB: 3 x 32 KB weight ring; epilogue TMA store uses [0..64KB]
  uint64_t* bars = reinterpret_cast<uint64_t*>(sW + 3 * 32768);
  uint64_t *xFull = bars, *xEmpty = bars + 1, *zFull = bars + 2, *zEmpty = bars + 3;
  uint64_t *p1Full = bars + 4, *p1Empty = bars + 7;
  uint64_t *wFull = bars + 10, *wEmpty = bars + 13;
  uint64_t *m1Done = bars + 16, *m2Done = bars + 17, *xRead = bars + 18;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid == 0) {
    mbar_init(xFull, 1); mbar_init(xEmpty, 4 * NCWG); mbar_init(xRead, 1);
    mbar_init(zFull, 1); mbar_init(zEmpty, NCWG);
    for (int s = 0; s < 3; ++s) {
      mbar_init(p1Full + s, 1); mbar_init(p1Empty + s, 4 * NCWG);
      mbar_init(wFull + s, 1);  mbar_init(wEmpty + s, 4 * NCWG);
    }
    mbar_init(m1Done, 4 * NCWG); mbar_init(m2Done, NCWG);
    fence_barrier_init();
    prefetch_map(&p.tm_x); prefetch_map(&p.tm_z); prefetch_map(&p.tm_w);
    prefetch_map(&p.tm_w1); prefetch_map(&p.tm_w2); prefetch_map(&p.tm_o);
    if constexpr (EDGE) { prefetch_map(&p.tm_xe); prefetch_map(&p.tm_ze); prefetch_map(&p.tm_oe); }
  }
  __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 2 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        if (it > 0) mbar_wait(xEmpty, (it - 1) & 1);
        if constexpr (EDGE) {
          if (tile >= p.body_tiles) {
            const int i0 = (tile - p.body_tiles) * 8, j0 = p.tiles_j * BJ;
            for (int c = 0; c < NCWG; ++c) {
              uint64_t* ready = c ? xRead : xFull;
              mbar_expect(ready, 32768);
              for (int cb = 0; cb < 4; ++cb) tma_load_3d(sX + c * 32768 + cb * 8192, &p.tm_xe, ready, j0, i0 + 4 * c, 64 * cb);
            }
            continue;
          }
        }
        const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
        for (int c = 0; c < NCWG; ++c) {
          uint64_t* ready = c ? xRead : xFull;
          mbar_expect(ready, 32768);
          for (int cb = 0; cb < 4; ++cb) tma_load_3d(sX + c * 32768 + cb * 8192, &p.tm_x, ready, j0, i0 + c, 64 * cb);
        }
      }
    } else if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        if (it > 0) mbar_wait(zEmpty, (it - 1) & 1);
        mbar_expect(zFull, 65536);
        if constexpr (EDGE) {
          if (tile >= p.body_tiles) {
            const int i0 = (tile - p.body_tiles) * 8, j0 = p.tiles_j * BJ;
#pragma unroll
            for (int kc = 0; kc < 4; ++kc) tma_load_3d(sZ + kc * CHUNK_BYTES, &p.tm_ze, zFull, 64 * kc, j0, i0);
            continue;
          }
        }
        const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) tma_load_3d(sZ + kc * CHUNK_BYTES, &p.tm_z, zFull, 64 * kc, j0, i0);
      }
    } else if (warp == 1 && lane == 0) {
      uint32_t p1c = 0;
      for (int it = 0; it < nIter; ++it) {
        if (it > 0) mbar_wait(m2Done, (it - 1) & 1);
        // Alternate gate and output weights in the three 32 KiB slots.
        for (int b = 0; b < 4; ++b) {
          {
            const int s = p1c % 3; const uint32_t u = p1c / 3;
            if (u > 0) mbar_wait(p1Empty + s, (u - 1) & 1);
            uint8_t* dst = sW + s * 32768;
            mbar_expect(p1Full + s, 32768);
#pragma unroll
            for (int kc = 0; kc < 4; ++kc) tma_load_3d(dst + kc * 8192, &p.tm_w, p1Full + s, 64 * kc, 64 * b, 0);
            ++p1c;
          }
          {
            const int s = p1c % 3; const uint32_t u = p1c / 3;
            if (u > 0) mbar_wait(p1Empty + s, (u - 1) & 1);
            uint8_t* dst = sW + s * 32768;
            mbar_expect(p1Full + s, 32768);
#pragma unroll
            for (int kc = 0; kc < 4; ++kc) tma_load_3d(dst + kc * 8192, &p.tm_w, p1Full + s, 64 * kc, CZ + 64 * b, 0);
            ++p1c;
          }
        }
        mbar_wait(m1Done, it & 1);
        for (int j = 0; j < NHC; ++j) {
          const uint32_t u = (uint32_t)it * NHC + (uint32_t)j;
          if (u > 0) mbar_wait(wEmpty + 0, (u - 1) & 1);
          mbar_expect(wFull + 0, 32768);
#pragma unroll
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(sW + kc * 8192, &p.tm_w1, wFull + 0, 64 * kc, 64 * j, 0);
          if (u > 0) mbar_wait(wEmpty + 1, (u - 1) & 1);
          mbar_expect(wFull + 1, 32768);
#pragma unroll
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(sW + 32768 + kc * 8192, &p.tm_w1, wFull + 1, 64 * kc, TIK + 64 * j, 0);
          if (u > 0) mbar_wait(wEmpty + 2, (u - 1) & 1);
          mbar_expect(wFull + 2, 32768);
          tma_load_3d(sW + 65536, &p.tm_w2, wFull + 2, 64 * j, 0, 0);
        }
      }
    }
    __syncwarp();
    return;
  }

  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, m = lane >> 3, r8 = lane & 7;
  const uint32_t xb = smem_u32(sX) + (uint32_t)(cw * 32768), sX_u = smem_u32(sX), sZ_u = smem_u32(sZ), sW_u = smem_u32(sW);
  const uint64_t dxa = smem_desc(sX_u + (uint32_t)(cw * 8192));
  const int rho0 = 64 * cw + 16 * wiw, bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  uint32_t p1c = 0;

  for (int t = 0; t < nIter; ++t) {
    const int tile = (int)blockIdx.x + t * (int)gridDim.x;
    bool isEdge = false;
    int i0, j0;
    if constexpr (EDGE) {
      isEdge = tile >= p.body_tiles;
      i0 = isEdge ? (tile - p.body_tiles) * 8 : (tile / p.tiles_j) * BI;
      j0 = isEdge ? p.tiles_j * BJ : (tile % p.tiles_j) * BJ;
    } else {
      i0 = (tile / p.tiles_j) * BI;
      j0 = (tile % p.tiles_j) * BJ;
    }
    // ---- Phase 1: Each consumer starts on its half of sX and updates sZ in 64-column groups.
    {
      mbar_wait(cw ? xRead : xFull, t & 1);
      uint32_t fx[KS][4];
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int ch = 16 * ks + 8 * (m >> 1) + r8;
        const uint32_t col = (uint32_t)((2 * wiw + (m & 1)) * 16);
        const uint32_t offset = isEdge ? (uint32_t)(ch & 63) * 128u + col : swz128((uint32_t)(ch & 63), col);
        ldsm_x4_t(fx[ks], xb + (uint32_t)(ch >> 6) * 8192u + offset);
      }
      ln_regs_ldg(fx, p.go, p.bo, lane, p.eps);
      if (t > 0 && elect) {
        tma_wait_read0();
        mbar_arrive(m2Done);
      }
      mbar_wait(zFull, t & 1);
      uint32_t fz[KS][4];
      ln_frag_ldg(fz, sZ_u, rho0, p.gi, p.bi, lane, p.eps);

#pragma unroll 1
      for (int b = 0; b < 4; ++b) {
        float ag[32], ap[32];
        const int sg = p1c % 3; const uint32_t ug = p1c / 3; ++p1c;
        mbar_wait(p1Full + sg, ug & 1);
        wgmma_fence();
        chain64<0, KS, true>(ag, fz, smem_desc(sW_u + sg * 32768));
        wgmma_commit();
        const int sp = p1c % 3; const uint32_t up = p1c / 3; ++p1c;
        mbar_wait(p1Full + sp, up & 1);
        wgmma_fence();
        chain64<0, KS, true>(ap, fx, smem_desc(sW_u + sp * 32768));
        wgmma_commit();
        uint32_t r[4][4];
        const uint32_t row = (uint32_t)(rho0 + r8 + 8 * (m & 1));
        const uint32_t base = sZ_u + (uint32_t)b * CHUNK_BYTES;
#pragma unroll
        for (int h = 0; h < 4; ++h)
          ldsm_x4(r[h], base + swz128(row, (uint32_t)(32 * h + 16 * (m >> 1))));
        wgmma_wait1();
        fence_regs(ag);
        __syncwarp();
        if (lane == 0) mbar_arrive(p1Empty + sg);
#pragma unroll
        for (int e = 0; e < 32; ++e) ag[e] = fmaf(0.5f, tanhf_(ag[e] * 0.5f), 0.5f);
        wgmma_wait0();
        fence_regs(ap);
        __syncwarp();
        if (lane == 0) mbar_arrive(p1Empty + sp);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int u = 8 * h + 2 * j;
            r[h][j] = pack_bf16(bflo(r[h][j]) + ap[u] * ag[u], bfhi(r[h][j]) + ap[u + 1] * ag[u + 1]);
          }
          stsm_x4(base + swz128(row, (uint32_t)(32 * h + 16 * (m >> 1))), r[h][0], r[h][1], r[h][2], r[h][3]);
        }
      }
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) { fence_regs(fz[ks]); fence_regs(fx[ks]); }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(m1Done);
    named_bar_sync(3, 256);

    // ---- Phase 2a: 16-lane half-warp LayerNorm(sZ) -> f16 sX (same reduction order)
    {
      constexpr int LANES = 16, ROWS = 2, CHANNELS = 16;
      float gm[CHANNELS], bt[CHANNELS];
#pragma unroll
      for (int e = 0; e < CHANNELS; ++e) {
        const int c = 8 * (lane % LANES) + (e % 8) + (e / 8) * (8 * LANES);
        gm[e] = __ldg(p.gt + c); bt[e] = __ldg(p.bt + c);
      }
#pragma unroll
      for (int u4 = 0; u4 < 16; u4 += 4) {
        float v[4][8], s[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int trow = rho0 + u4 + (k % ROWS) * 2 + lane / LANES;
          const int col = (lane % LANES) + (k / ROWS) * LANES;
          const uint4 x = lds128(sZ_u + (uint32_t)(col >> 3) * 16384u + swz128((uint32_t)trow, (uint32_t)((col & 7) * 16)));
          v[k][0] = bflo(x.x); v[k][1] = bfhi(x.x); v[k][2] = bflo(x.y); v[k][3] = bfhi(x.y);
          v[k][4] = bflo(x.z); v[k][5] = bfhi(x.z); v[k][6] = bflo(x.w); v[k][7] = bfhi(x.w);
          s[k] = 0.f;
#pragma unroll
          for (int e = 0; e < 8; ++e) s[k] += v[k][e];
        }
        s[0] += s[2]; s[1] += s[3];
#pragma unroll
        for (int o = 8; o; o >>= 1) {
          s[0] += __shfl_xor_sync(0xffffffffu, s[0], o);
          s[1] += __shfl_xor_sync(0xffffffffu, s[1], o);
        }
        float mean[4], ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          mean[k] = s[k & 1] * (1.f / CZ);
#pragma unroll
          for (int e = 0; e < 8; ++e) { const float d = v[k][e] - mean[k]; ss[k] = fmaf(d, d, ss[k]); }
        }
        ss[0] += ss[2]; ss[1] += ss[3];
#pragma unroll
        for (int o = 8; o; o >>= 1) {
          ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o);
          ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o);
        }
        float r[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) r[k] = rsqrtf_(ss[k & 1] * (1.f / CZ) + p.eps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int trow = rho0 + u4 + (k % ROWS) * 2 + lane / LANES;
          const int col = (lane % LANES) + (k / ROWS) * LANES;
          const int off = (k / ROWS) * 8;
          uint4 h;
          h.x = pack_h2(fmaf((v[k][0] - mean[k]) * r[k], gm[off + 0], bt[off + 0]), fmaf((v[k][1] - mean[k]) * r[k], gm[off + 1], bt[off + 1]));
          h.y = pack_h2(fmaf((v[k][2] - mean[k]) * r[k], gm[off + 2], bt[off + 2]), fmaf((v[k][3] - mean[k]) * r[k], gm[off + 3], bt[off + 3]));
          h.z = pack_h2(fmaf((v[k][4] - mean[k]) * r[k], gm[off + 4], bt[off + 4]), fmaf((v[k][5] - mean[k]) * r[k], gm[off + 5], bt[off + 5]));
          h.w = pack_h2(fmaf((v[k][6] - mean[k]) * r[k], gm[off + 6], bt[off + 6]), fmaf((v[k][7] - mean[k]) * r[k], gm[off + 7], bt[off + 7]));
          sts128(sX_u + (uint32_t)(col >> 3) * 16384u + swz128((uint32_t)trow, (uint32_t)((col & 7) * 16)), h);
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);

    // ---- Phase 2b: 16-bit SwiGLU W1a/W1b/W2 + residual add from sZ -> sW -> TMA store
    // Uses SD=0 ("=f") on W1a/W1b and peeled j=0 on W2 -> zero non-wgmma accumulator defs (0 C7515/C7511).
    {
      float out[128];
      auto step = [&](int j, bool first) {
        const uint32_t u = (uint32_t)t * NHC + (uint32_t)j;
        float a[32], b[32];
        // Alternate the two warpgroups' up projections (H100A e80f5de) so SiLU+pack overlaps the peer's MMAs.
        if (cw || !first) named_bar_sync(4 + cw, 256);
        mbar_wait(wFull + 0, u & 1);
        wgmma_fence();
        chainSS0(a, dxa, smem_desc(sW_u));
        wgmma_commit();
        if (!first) {
          wgmma_wait1();                                   // W2[j-1] retired while W1a[j] runs -> overlap W2[j] TMA with W1a+W1b
          __syncwarp();
          if (lane == 0) mbar_arrive(wEmpty + 2);
        }
        mbar_wait(wFull + 1, u & 1);
        wgmma_fence();
        chainSS0(b, dxa, smem_desc(sW_u + 32768));
        wgmma_commit();
        if (!cw || j + 1 < NHC) asm volatile("bar.arrive %0, 256;" :: "r"(5 - cw) : "memory");
        wgmma_wait1();
        fence_regs(a);
        __syncwarp();
        if (lane == 0) mbar_arrive(wEmpty + 0);
#pragma unroll
        for (int e = 0; e < 32; ++e) a[e] = silu(a[e]);    // overlap 32 MUFU tanhf_ ops under W1b[j] with 0 extra regs
        wgmma_wait0();
        fence_regs(b);
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(wEmpty + 1);
          if (j == NHC - 1) mbar_arrive(xEmpty);           // sX dead -> prefetch next tile's prod under last W2 & epilogue
        }
        uint32_t hf[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int c0 = 2 * s, c1 = 2 * s + 1;
          hf[s][0] = pack_h2(a[4 * c0 + 0] * b[4 * c0 + 0], a[4 * c0 + 1] * b[4 * c0 + 1]);
          hf[s][1] = pack_h2(a[4 * c0 + 2] * b[4 * c0 + 2], a[4 * c0 + 3] * b[4 * c0 + 3]);
          hf[s][2] = pack_h2(a[4 * c1 + 0] * b[4 * c1 + 0], a[4 * c1 + 1] * b[4 * c1 + 1]);
          hf[s][3] = pack_h2(a[4 * c1 + 2] * b[4 * c1 + 2], a[4 * c1 + 3] * b[4 * c1 + 3]);
        }
        mbar_wait(wFull + 2, u & 1);
        wgmma_fence();
        {
          const uint64_t d3 = smem_desc(sW_u + 65536);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          if (first) { mma256r_sd<0, 0>(out, hf[0], lo, hi); } else { mma256r_sd<0, 1>(out, hf[0], lo, hi); }
          mma256r<32>(out, hf[1], lo, hi);
          mma256r<64>(out, hf[2], lo, hi);
          mma256r<96>(out, hf[3], lo, hi);
        }
        wgmma_commit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fence_regs(hf[s]);
      };
      step(0, true);
#pragma unroll 1
      for (int j = 1; j < NHC; ++j) step(j, false);
      wgmma_wait0();
      fence_regs(out);
      __syncwarp();
      if (lane == 0) mbar_arrive(wEmpty + 2);
      named_bar_sync(3, 256);
      const uint32_t row = (uint32_t)(rho0 + r8 + 8 * (m & 1));
#pragma unroll
      for (int h = 0; h < 16; ++h) {
        const uint32_t col = (uint32_t)(16 * (h & 3) + 8 * (m >> 1));
        const uint32_t off = (uint32_t)(h >> 2) * CHUNK_BYTES + swz128(row, 2u * col);
        uint32_t r[4];
        ldsm_x4(r, sZ_u + off);
#pragma unroll
        for (int j = 0; j < 4; ++j)
          r[j] = pack_bf16(bflo(r[j]) + out[8 * h + 2 * j], bfhi(r[j]) + out[8 * h + 2 * j + 1]);
        stsm_x4(sW_u + off, r[0], r[1], r[2], r[3]);
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect) {
        mbar_arrive(zEmpty);
        if constexpr (EDGE) {
          if (isEdge) {
#pragma unroll
            for (int sl = 0; sl < 4; ++sl) tma_store_3d(&p.tm_oe, sW + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + 4 * cw);
          } else {
#pragma unroll
            for (int sl = 0; sl < 4; ++sl) tma_store_3d(&p.tm_o, sW + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw);
          }
        } else {
#pragma unroll
          for (int sl = 0; sl < 4; ++sl) tma_store_3d(&p.tm_o, sW + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw);
        }
        tma_commit();
      }
    }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}

inline bool triOutTrans16(const __nv_bfloat16* prod, float* pair, int L, int Lp,
                          const std::string& TriN, const std::string& TransN) {
  constexpr int TI_in = tri90::TI;
  static const bool enabled = !(getenv("EF2_FUSE_OUT_TRANS_F16") && !atoi(getenv("EF2_FUSE_OUT_TRANS_F16")));
  if (!(enabled && PAIR16 && L >= 256 && use(L) && smCount() == 114 && !fp8TriHopper())) return false;
  if (!useTrans((size_t)L * L, (int)dimOf("f/" + TransN + "transition2", 0))) return false;
  const Grid gd = grid(L, Lp);
  const int tiles_j = (int)((gd.nc + BJ - 1) / BJ);
  const int f_tiles = (int)((gd.nr + BI - 1) / BI) * tiles_j;
  const int sms = smCount();
  const int rem = L & 63;
  const int edge_body = ((L + 1) / 2) * (L / BJ);
  const int edge_tiles = edge_body + (L + 7) / 8;
  const int f_waves = (f_tiles + sms - 1) / sms, edge_waves = (edge_tiles + sms - 1) / sms;
  static const bool edgeOtOn = !(getenv("EF2_EDGE_OT") && !atoi(getenv("EF2_EDGE_OT")));
  const bool useEdge = (edgeOtOn && L > 192 && rem > 0 && rem <= 16 && Lp >= (L / BJ) * BJ + 16 && edge_waves < f_waves);
  const TriOutW& ow = getTriOutW(TriN, false);
  const TransW& tw = getTransW(TransN, TI_in, false);
  using tc5a::map3;
  auto fillBase = [&](FParams& p) {
    p.tm_x  = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, {gd.pc, gd.pr, (uint64_t)CZ}, {gd.pc * 2, gd.pc * gd.pr * 2}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_z  = map3p(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, BJ, BI},
                    CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    p.tm_w  = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ow.wp, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_w1 = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tw.w1, {(uint64_t)CZ, (uint64_t)2 * TI_in, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * TI_in * CZ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_w2 = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tw.w2, {(uint64_t)TI_in, (uint64_t)CZ, 1}, {(uint64_t)TI_in * 2, (uint64_t)CZ * TI_in * 2}, {64, 256, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_o  = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, BJ, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.gi = TRI90_F(TriN + "leftNormInputScale");     p.bi = TRI90_F(TriN + "leftNormInputOffset");
    p.go = TRI90_F(TriN + "centerNormScale");        p.bo = TRI90_F(TriN + "centerNormOffset");
    p.gt = TRI90_F(TransN + "inputLayerNormScale");  p.bt = TRI90_F(TransN + "inputLayerNormOffset");
    p.nr = (int)gd.nr; p.nc = (int)gd.nc; p.eps = 1e-5f;
  };
  if (useEdge) {
    FEdgeParams p{};
    fillBase(p);
    p.tm_xe = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, {gd.pc, gd.pr, (uint64_t)CZ}, {gd.pc * 2, gd.pc * gd.pr * 2}, {16, 4, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.tm_ze = map3p(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, 16, 8},
                    CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    p.tm_oe = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, 16, 4}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tiles_j = L / BJ; p.body_tiles = edge_body; p.num_tiles = edge_tiles;
    static LF_TLS bool a1 = false; if (!a1) { smemAttrNamed((triOutTrans90F16K<FEdgeParams, tri90::TI>), (size_t)F16_SMEM, "tri90::triOutTrans90F16K<e>"); a1 = true; }
    triOutTrans90F16K<FEdgeParams, tri90::TI><<<(unsigned)std::min(p.num_tiles, sms), NTHR, F16_SMEM, STREAM>>>(p);
    return true;
  }
  FParams p{};
  fillBase(p);
  p.tiles_j = tiles_j; p.num_tiles = f_tiles;
  static LF_TLS bool a1 = false; if (!a1) { smemAttrNamed((triOutTrans90F16K<FParams, tri90::TI>), (size_t)F16_SMEM, "tri90::triOutTrans90F16K"); a1 = true; }
  triOutTrans90F16K<FParams, tri90::TI><<<(unsigned)std::min(p.num_tiles, sms), NTHR, F16_SMEM, STREAM>>>(p);
  return true;
}

}  // namespace tri90
