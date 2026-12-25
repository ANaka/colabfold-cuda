// atomffn90t.cuh - atomFfn90LnK with the atoms as the wgmma N (opus/claude, 2026-12-14).
// atomFfn90LnK tiles the atoms by 64 (they are its wgmma M), so 10,560 atoms (5 samples x 2,112) are 165 tiles: on a
// 132-SM H100 two waves, the second a quarter full (the in-fold probe: 23.1 us a call against 13.4 at 132 tiles). Here
// every product is transposed - out^T = W^T x^T: the weights are the A operand (64 rows of hidden or output channels,
// straight from the same TMA stages), the atoms the B operand at N = 80 (K-major [atom][ch], as sX already is) - so
// 80-atom tiles make 132 tiles, one wave. The SwiGLU stays elementwise; h^T goes to shared memory by stmatrix .trans as
// the down projection's B operand. Same arithmetic (f32 accumulation, f16 operands); only the order of the MMAs' sums
// differs. AF3_AFFNT=0: the 64-row kernel.
#pragma once
// (included inside namespace affn90 by atomffn90ln.cuh, after atomFfn90LnK)

#define AFT_DEVI __device__ __forceinline__
AFT_DEVI int fastMod(int row, int q1, unsigned invQ) {
  const unsigned q1u = (unsigned)q1;
  const unsigned u = (unsigned)row - __umulhi((unsigned)row, invQ) * q1u;
  return (int)(u >= q1u ? u - q1u : u);
}
#if LF_TRI90
template <int SD>
AFT_DEVI void mmaSST80(float (&d)[40], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, %42, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39])
    : "l"(da), "l"(db), "n"(SD));
}

// four 8x8 f16 matrices, stored transposed: lane L names row (L & 7) of matrix (L >> 3)
AFT_DEVI void stmT4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
#endif

template <int NA, bool HAS_TR2, bool SACT = false, bool REG_ACT = false> struct TLay {
  static constexpr int NST = 3;
  static constexpr int XS = NA * 128;                         // one 64-channel k-slab of [NA atoms][128 ch] f16
  static constexpr int O_X = NST * STG_B;                      // 147,456
  static constexpr int ACT_B = (SACT && !REG_ACT) ? (NA * 128 * 4) : 0;  // 40,960 B f32 sAct[NA][128] (0 when REG_ACT keeps a10 in regs -> <=196 KiB)
  static constexpr int O_ACT = O_X + 2 * XS;                   // 167,936
  static constexpr int O_H = O_ACT + ACT_B;                    // h^T [NA][64 hidden] f16, one a consumer warpgroup (% 1024 == 0)
  static constexpr int ATT_STR = 272;                          // bytes a row of att [NA][128 ch] f16 (+16 B pad)
  // When SACT=true, sAtt overlays sH: sAtt dies before bar.sync 1,256 at the end of prologue, sH begins after.
  static constexpr int O_ATT = SACT ? O_H : (O_H + 2 * XS);
  static constexpr int H_ATT_B = SACT ? ((HAS_TR2 && NA * ATT_STR > 2 * XS) ? (NA * ATT_STR) : (2 * XS))
                                      : (2 * XS + (HAS_TR2 ? NA * ATT_STR : 0));
  static constexpr int O_BARS = O_H + H_ATT_B;
  static constexpr int SMEM = O_BARS + 256;
  static constexpr int OSTR = 132;                             // epilogue f32 [NA][132] a warpgroup, over the stages
  static_assert(NA % 16 == 0 && XS % 1024 == 0 && O_X % 1024 == 0 && O_H % 1024 == 0, "atomFfn90LnTK tiles");
  static_assert(SMEM + 1024 <= 232448, "atomFfn90LnTK shared memory + 1KB align");
  static_assert(!REG_ACT || SMEM + 1024 <= 200704, "atomFfn90LnTK REG_ACT fits 196 KiB carveout");
  static_assert(2 * NA * OSTR * 4 <= O_X, "atomFfn90LnTK epilogue scratch");
};

// S5 (fable, 2026-12-15): five samples of q1 = 16 x grid atoms. A block's 80 rows are then 16 atom POSITIONS in all five samples
// rather than 80 consecutive rows - consumer warp w's row r is sample r >> 1 at position 16 b + 2 w + (r & 1) - so its ten rows
// share two rows of each step-invariant conditioning (gate, scale, shift, tg, postMask): 8 loads a warp where FULL makes 40, and
// 24 conditioning registers a thread for 120. Every row sees the same instructions on the same operands (an atom is a column of
// the wgmma N, and columns do not mix), so the same bytes. AF3_ATOM_S5=0: off
template <bool HAS_TR2, int NA, bool SACT = false, bool FULL = false, bool REG_ACT = false, bool S5 = false>
__global__ void __launch_bounds__(384, 1) atomFfn90LnTK(const __grid_constant__ LnParams p) {
#if LF_TRI90
  static_assert(NA == 80, "mmaSST80 only");
  static_assert(!FULL || SACT, "atomFfn90LnTK FULL requires SACT");
  static_assert(!REG_ACT || FULL, "atomFfn90LnTK REG_ACT requires FULL");
  static_assert(!S5 || REG_ACT, "atomFfn90LnTK S5 requires REG_ACT");
  using L = TLay<NA, HAS_TR2, SACT, REG_ACT>;
  constexpr int NST = L::NST, XS = L::XS, RW = NA / 8;   // RW: atom rows a consumer warp in the prologue / epilogue
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sStg = smem;
  uint8_t* sX = smem + L::O_X;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::O_BARS);
  uint64_t* empty = full + NST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg_all = tid >> 7;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tm_up), "l"(&p.tm_dn));
#pragma unroll
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 4); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg_all == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      if constexpr (HAS_TR2) {
        const uint32_t st = su(sStg);
        barExpect(full, WUP_B);
        tma3(st, &p.tm_up, full, 0, 0, 0);
        tma3(st + 16384u, &p.tm_up, full, 64, 0, 0);
      }
      for (int h = 0; h < p.nChunks; ++h) {
        const int hi = h + (HAS_TR2 ? 1 : 0);
        const int s = hi % NST, u = hi / NST;
        if (u > 0) barWait(empty + s, (u - 1) & 1);
        const uint32_t st = su(sStg + s * STG_B);
        barExpect(full + s, STG_B);
        tma3(st, &p.tm_up, full + s, 0, 0, hi);
        tma3(st + 16384u, &p.tm_up, full + s, 64, 0, hi);
        tma3(st + WUP_B, &p.tm_dn, full + s, 0, 0, h);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  const int wg = __shfl_sync(~0u, wg_all - 1, 0), cwarp = warp - 4, w4 = cwarp & 3;
  const int a0 = (int)blockIdx.x * NA;
  float* sAct = reinterpret_cast<float*>(smem + L::O_ACT);
  // Preload p.act -> sAct before PDL_WAIT(): preceding atomAttentionMMA never writes p.act and issues PDL_TRIGGER()
  // strictly after its own PDL_WAIT(), ordering this read after any earlier writer of p.act.
  // When FULL (A % 80 == 0 && q1 >= 10), also preload step-invariant gate/scale/shift via __ldca before PDL_WAIT().
  constexpr int NC = S5 ? 2 : RW;                    // distinct conditioning rows a consumer warp
  const int pos5 = 16 * (int)blockIdx.x + 2 * cwarp;      // (S5) the warp's first atom position
  auto rowOf = [&](int r) { return S5 ? (r >> 1) * p.q1 + pos5 + (r & 1) : a0 + cwarp * RW + r; };   // the global row of its row r
  auto ci = [](int r) { return S5 ? (r & 1) : r; };
  float4 gPre[NC], scPre[NC], shPre[NC];
  float4 aReg[REG_ACT ? RW : 1];
  const int p0 = FULL ? fastMod(a0 + cwarp * RW, p.q1, p.invQ) : 0;
  if constexpr (SACT) {
    if constexpr (REG_ACT) {
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int row = rowOf(r);
        aReg[r] = __ldca(reinterpret_cast<const float4*>(p.act + (size_t)row * 128) + lane);
      }
    } else {
      float4 a10[RW];
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int row = a0 + cwarp * RW + r;
        a10[r] = (FULL || row < p.A) ? __ldca(reinterpret_cast<const float4*>(p.act + (size_t)row * 128) + lane) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int srow = cwarp * RW + r;
        reinterpret_cast<float4*>(sAct + srow * 128)[lane] = a10[r];
      }
    }
    if constexpr (FULL) {
      const int Q = p.q1;
#pragma unroll
      for (int r = 0; r < NC; ++r) {
        const int pr = S5 ? pos5 + r : ((p0 + r >= Q) ? (p0 + r - Q) : (p0 + r));
        gPre[r]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
        scPre[r] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
        shPre[r] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
      }
    }
  }
  PDL_WAIT();       // (pdlLaunch: the producer's weight loads - constants - and consumer sAct preload already under way)
  PDL_TRIGGER();
  const uint32_t sX_u = su(sX);
  const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
  const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;
  auto xoff = [&](int srow) { return slab * (uint32_t)XS + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub; };
  // stmatrix .trans addressing: lane L stores row (L & 7) of matrix (L >> 3); matrices 2i / 2i+1 are the accumulator's
  // rows 16 w4 + 0..7 / + 8..15 of 8-column block (2 j + i)
  const int mi = lane >> 3, mj = lane & 7;
  auto rowsT = [&](float (&d)[NA / 2], int j, auto&& store) {         // block pair j: columns 16 j .. 16 j + 15
    const int c0 = 2 * j;
    const uint32_t r0 = pack2h(d[4 * c0 + 0], d[4 * c0 + 1]), r1 = pack2h(d[4 * c0 + 2], d[4 * c0 + 3]);
    const uint32_t r2 = pack2h(d[4 * c0 + 4], d[4 * c0 + 5]), r3 = pack2h(d[4 * c0 + 6], d[4 * c0 + 7]);
    const int atom = 8 * (c0 + (mi >> 1)) + mj, row0 = 16 * w4 + 8 * (mi & 1);
    store(atom, row0, r0, r1, r2, r3);
  };

  // ---- the residual, the adaptive LayerNorm -> sX (and, HAS_TR2, the attention's output projection first)
  if constexpr (HAS_TR2) {
    uint8_t* sAtt = smem + L::O_ATT;
    if constexpr (SACT) {
      uint2 y10[RW];
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int row = rowOf(r);
        y10[r] = (FULL || row < p.A) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane) : make_uint2(0u, 0u);
      }
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        *reinterpret_cast<uint2*>(sX + xoff(cwarp * RW + r)) = y10[r];
      }
    } else {
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int srow = cwarp * RW + r, row = a0 + srow;
        const uint2 y = (row < p.A) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane) : make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(sX + xoff(srow)) = y;
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
    barWait(full, 0);
    const uint32_t st = su(sStg) + (uint32_t)wg * 8192u;              // W_tr2^T rows 64 wg .. 64 wg + 63 (output channels)
    const uint64_t dSt = desc128(st), dSx = desc128(sX_u);
    float att[NA / 2];
    fenceF(att);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaSST80<0>(att, dSt + 0u,             dSx + 0u);
    mmaSST80<1>(att, dSt + 2u,             dSx + 2u);
    mmaSST80<1>(att, dSt + 4u,             dSx + 4u);
    mmaSST80<1>(att, dSt + 6u,             dSx + 6u);
    mmaSST80<1>(att, dSt + 1024u + 0u,     dSx + (uint64_t)(XS >> 4) + 0u);
    mmaSST80<1>(att, dSt + 1024u + 2u,     dSx + (uint64_t)(XS >> 4) + 2u);
    mmaSST80<1>(att, dSt + 1024u + 4u,     dSx + (uint64_t)(XS >> 4) + 4u);
    mmaSST80<1>(att, dSt + 1024u + 6u,     dSx + (uint64_t)(XS >> 4) + 6u);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    if constexpr (SACT) {
      if constexpr (!FULL) {
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          const int row = a0 + cwarp * RW + r;
          if (row < p.A) {
            const int pr = fastMod(row, p.q1, p.invQ);
            gPre[r]  = __ldg(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
            scPre[r] = __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
            shPre[r] = __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
          } else {
            gPre[r] = scPre[r] = shPre[r] = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fenceF(att);
      const uint32_t sAtt_u = su(sAtt);
#pragma unroll
      for (int j = 0; j < NA / 16; ++j) {
        rowsT(att, j, [&](int atom, int row0, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
          stmT4(sAtt_u + (uint32_t)(atom * L::ATT_STR + (64 * wg + row0) * 2), r0, r1, r2, r3);
        });
      }
      asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
      if (wg == 0 && lane == 0) barArrive(empty);
      if (FULL && (p.lnI & 1)) {
        // (AF3_ATOM_LNI) the ten rows' two reductions LEVEL BY LEVEL - ten independent shuffle chains in flight where the
        // loop below runs one row's ten shuffles, then the next row's: the same operations on the same operands
        float4 vc[RW];
        float red[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          const int srow = cwarp * RW + r, row = rowOf(r);
          float4 v = REG_ACT ? aReg[r] : reinterpret_cast<const float4*>(sAct + srow * 128)[lane];
          const float4 dv = u2f4(*reinterpret_cast<const uint2*>(sAtt + srow * L::ATT_STR + lane * 8));
          const float4 gv = gPre[ci(r)];
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          if (p.out) reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
          else if constexpr (REG_ACT) aReg[r] = v;
          else       reinterpret_cast<float4*>(sAct + srow * 128)[lane] = v;
          vc[r] = v;
          red[r] = (v.x + v.y) + (v.z + v.w);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
          for (int r = 0; r < RW; ++r) { red[r] += __shfl_xor_sync(~0u, red[r], o); }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          float4 v = vc[r];
          const float mean = red[r] * (1.f / 128.f);
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          vc[r] = v;
          red[r] = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
          for (int r = 0; r < RW; ++r) { red[r] += __shfl_xor_sync(~0u, red[r], o); }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          const int srow = cwarp * RW + r;
          const float4 v = vc[r], sc = scPre[ci(r)], sh = shPre[ci(r)];
          const float inv = rsqrtf(red[r] * (1.f / 128.f) + p.eps);
          const uint2 h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                                      pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
          *reinterpret_cast<uint2*>(sX + xoff(srow)) = h2;
        }
      } else {
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int srow = cwarp * RW + r, row = rowOf(r);
        uint2 h2 = make_uint2(0u, 0u);
        if (FULL || row < p.A) {
          float4 v = REG_ACT ? aReg[r] : reinterpret_cast<const float4*>(sAct + srow * 128)[lane];
          const float4 dv = u2f4(*reinterpret_cast<const uint2*>(sAtt + srow * L::ATT_STR + lane * 8));
          const float4 gv = gPre[ci(r)], sc = scPre[ci(r)], sh = shPre[ci(r)];
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          if (p.out) reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
          else if constexpr (REG_ACT) aReg[r] = v;
          else       reinterpret_cast<float4*>(sAct + srow * 128)[lane] = v;
          float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
          const float mean = sum * (1.f / 128.f);
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
          const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
          h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                          pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
        }
        *reinterpret_cast<uint2*>(sX + xoff(srow)) = h2;
      }
      }
    } else {
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fenceF(att);
      const uint32_t sAtt_u = su(sAtt);
#pragma unroll
      for (int j = 0; j < NA / 16; ++j) {
        rowsT(att, j, [&](int atom, int row0, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
          stmT4(sAtt_u + (uint32_t)(atom * L::ATT_STR + (64 * wg + row0) * 2), r0, r1, r2, r3);
        });
      }
      asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");                 // (both halves of att; both warpgroups done with stage 0 and sX)
      if (wg == 0 && lane == 0) barArrive(empty);
#pragma unroll 2
      for (int r = 0; r < RW; ++r) {
        const int srow = cwarp * RW + r, row = a0 + srow;
        uint2 h2 = make_uint2(0u, 0u);
        if (row < p.A) {
          const int pr = fastMod(row, p.q1, p.invQ);
          float4 v = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
          const float4 gv = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)pr * 128) + lane);
          const float4 sc = __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
          const float4 sh = __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
          const float4 dv = u2f4(*reinterpret_cast<const uint2*>(sAtt + srow * L::ATT_STR + lane * 8));
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
          float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
          const float mean = sum * (1.f / 128.f);
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
          const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
          h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                          pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
        }
        *reinterpret_cast<uint2*>(sX + xoff(srow)) = h2;
      }
    }
  } else {
    if constexpr (SACT) {
      uint2 y10[RW];
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int row = rowOf(r);
        if (FULL || row < p.A) {
          y10[r]  = __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane);
          if constexpr (!FULL) {
            const int pr = fastMod(row, p.q1, p.invQ);
            gPre[r]  = __ldg(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
            scPre[r] = __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
            shPre[r] = __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
          }
        } else {
          y10[r] = make_uint2(0u, 0u);
          if constexpr (!FULL) gPre[r] = scPre[r] = shPre[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
      if (FULL && (p.lnI & 1)) {
        // (AF3_ATOM_LNI) the ten rows' two reductions LEVEL BY LEVEL - ten independent shuffle chains in flight where the
        // loop below runs one row's ten shuffles, then the next row's: the same operations on the same operands
        float4 vc[RW];
        float red[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          const int srow = cwarp * RW + r, row = rowOf(r);
          float4 v = REG_ACT ? aReg[r] : reinterpret_cast<const float4*>(sAct + srow * 128)[lane];
          const float4 dv = u2f4(y10[r]);
          const float4 gv = gPre[ci(r)];
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          if (p.out) reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
          else if constexpr (REG_ACT) aReg[r] = v;
          else       reinterpret_cast<float4*>(sAct + srow * 128)[lane] = v;
          vc[r] = v;
          red[r] = (v.x + v.y) + (v.z + v.w);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
          for (int r = 0; r < RW; ++r) { red[r] += __shfl_xor_sync(~0u, red[r], o); }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          float4 v = vc[r];
          const float mean = red[r] * (1.f / 128.f);
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          vc[r] = v;
          red[r] = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
          for (int r = 0; r < RW; ++r) { red[r] += __shfl_xor_sync(~0u, red[r], o); }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          const int srow = cwarp * RW + r;
          const float4 v = vc[r], sc = scPre[ci(r)], sh = shPre[ci(r)];
          const float inv = rsqrtf(red[r] * (1.f / 128.f) + p.eps);
          const uint2 h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                                      pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
          *reinterpret_cast<uint2*>(sX + xoff(srow)) = h2;
        }
      } else {
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int srow = cwarp * RW + r, row = rowOf(r);
        uint2 h2 = make_uint2(0u, 0u);
        if (FULL || row < p.A) {
          float4 v = REG_ACT ? aReg[r] : reinterpret_cast<const float4*>(sAct + srow * 128)[lane];
          const float4 dv = u2f4(y10[r]), gv = gPre[ci(r)], sc = scPre[ci(r)], sh = shPre[ci(r)];
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          if (p.out) reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
          else if constexpr (REG_ACT) aReg[r] = v;
          else       reinterpret_cast<float4*>(sAct + srow * 128)[lane] = v;
          float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
          const float mean = sum * (1.f / 128.f);
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
          const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
          h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                          pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
        }
        *reinterpret_cast<uint2*>(sX + xoff(srow)) = h2;
      }
      }
    } else {
#pragma unroll 2
      for (int r = 0; r < RW; ++r) {
        const int srow = cwarp * RW + r, row = a0 + srow;
        uint2 h2 = make_uint2(0u, 0u);
        if (row < p.A) {
          const int pr = fastMod(row, p.q1, p.invQ);
          float4 v = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
          const uint2 y = __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane);
          const float4 gv = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)pr * 128) + lane);
          const float4 sc = __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
          const float4 sh = __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
          const float4 dv = u2f4(y);
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
          float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
          const float mean = sum * (1.f / 128.f);
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
          const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
          h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                          pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
        }
        *reinterpret_cast<uint2*>(sX + xoff(srow)) = h2;
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");

  // ---- the hidden chunks, alternating between the two consumer warpgroups: g^T, v^T [64 hidden][NA] -> h^T -> o^T += W_dn^T h^T
  float o0[NA / 2], o1[NA / 2];
  if (p.nChunks <= wg) {
#pragma unroll
    for (int i = 0; i < NA / 2; ++i) { o0[i] = 0.f; o1[i] = 0.f; }
  }
  uint8_t* sH = smem + L::O_H + wg * XS;
  const uint32_t sH_u = su(sH);
  const uint64_t dSx0 = desc128(sX_u), dSh0 = desc128(sH_u);
  int prevS = -1;
  for (int h = wg; h < p.nChunks; h += 2) {
    const int hi = h + (HAS_TR2 ? 1 : 0), s = hi % NST;
    barWait(full + s, (hi / NST) & 1);
    const uint32_t st = su(sStg + s * STG_B);
    const uint64_t dSt = desc128(st);
    float gv[NA / 2], vv[NA / 2];
#if !defined(AF3_AFFNT_FAST) || AF3_AFFNT_FAST
    // Split gv and vv into separate WGMMA groups so f16x2 SiLU(gv) overlaps 100% behind vv WGMMA!
    fenceF(gv);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint64_t da = dSt + (uint64_t)(ks * 1024 + kk * 2), db = dSx0 + (uint64_t)(ks * (XS >> 4) + kk * 2);
        if (ks == 0 && kk == 0) mmaSST80<0>(gv, da, db);
        else                    mmaSST80<1>(gv, da, db);
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    fenceF(vv);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint64_t da = dSt + 512u + (uint64_t)(ks * 1024 + kk * 2), db = dSx0 + (uint64_t)(ks * (XS >> 4) + kk * 2);
        if (ks == 0 && kk == 0) mmaSST80<0>(vv, da, db);
        else                    mmaSST80<1>(vv, da, db);
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");   // retires prev down + gv while vv executes!
    fenceF(gv);
    if (prevS >= 0) {
      fenceF(o0); fenceF(o1);
      if (lane == 0) barArrive(empty + prevS);
    }
    uint32_t sl[NA / 4];
#pragma unroll
    for (int i = 0; i < NA / 4; ++i) {
      uint32_t g2 = pack2h(0.5f * gv[2 * i], 0.5f * gv[2 * i + 1]), th;
      asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(g2));
      asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl[i]) : "r"(g2), "r"(th));
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceF(vv);
#pragma unroll
    for (int j = 0; j < NA / 16; ++j) {
      const int c0 = 2 * j;
      uint32_t r0, r1, r2, r3;
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r0) : "r"(sl[2 * c0 + 0]), "r"(pack2h(vv[4 * c0 + 0], vv[4 * c0 + 1])));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r1) : "r"(sl[2 * c0 + 1]), "r"(pack2h(vv[4 * c0 + 2], vv[4 * c0 + 3])));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r2) : "r"(sl[2 * c0 + 2]), "r"(pack2h(vv[4 * c0 + 4], vv[4 * c0 + 5])));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r3) : "r"(sl[2 * c0 + 3]), "r"(pack2h(vv[4 * c0 + 6], vv[4 * c0 + 7])));
      const int atom = 8 * (c0 + (mi >> 1)) + mj, row0 = 16 * w4 + 8 * (mi & 1);
      stmT4(sH_u + (uint32_t)(atom * 128 + ((((row0 >> 3) ^ (atom & 7))) << 4)), r0, r1, r2, r3);
    }
#else
    fenceF(gv); fenceF(vv);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint32_t wa = st + (uint32_t)(ks * 16384 + kk * 32), xb = sX_u + (uint32_t)(ks * XS + kk * 32);
        if (ks == 0 && kk == 0) {
          mmaSST80<0>(gv, desc128(wa), desc128(xb));
          mmaSST80<0>(vv, desc128(wa + 8192u), desc128(xb));
        } else {
          mmaSST80<1>(gv, desc128(wa), desc128(xb));
          mmaSST80<1>(vv, desc128(wa + 8192u), desc128(xb));
        }
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");   // (this chunk's up, and the previous chunk's down)
    fenceF(gv); fenceF(vv);
    if (prevS >= 0) {
      fenceF(o0); fenceF(o1);
      if (lane == 0) barArrive(empty + prevS);
    }
#pragma unroll
    for (int i = 0; i < NA / 2; ++i) { const float g = gv[i]; gv[i] = g * sigm(g) * vv[i]; }
#pragma unroll
    for (int j = 0; j < NA / 16; ++j) {
      rowsT(gv, j, [&](int atom, int row0, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
        stmT4(sH_u + (uint32_t)(atom * 128 + ((((row0 >> 3) ^ (atom & 7))) << 4)), r0, r1, r2, r3);
      });
    }
#endif
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
    const uint64_t dWd = dSt + (uint64_t)(WUP_B >> 4);
    if (prevS < 0) { fenceF(o0); fenceF(o1); }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    if (prevS < 0) {
      mmaSST80<0>(o0, dWd, dSh0);
      mmaSST80<0>(o1, dWd + 512u, dSh0);
    } else {
      mmaSST80<1>(o0, dWd, dSh0);
      mmaSST80<1>(o1, dWd + 512u, dSh0);
    }
#pragma unroll
    for (int kk = 1; kk < 4; ++kk) {
      mmaSST80<1>(o0, dWd + (uint64_t)(kk * 2), dSh0 + (uint64_t)(kk * 2));
      mmaSST80<1>(o1, dWd + 512u + (uint64_t)(kk * 2), dSh0 + (uint64_t)(kk * 2));
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    prevS = s;
  }
  // Overlap epilogue tg + postMask global loads behind the final W_dn WGMMA!
  float4 tg10[NC];
  float pm10[NC];
#if !defined(AF3_AFFNT_FAST) || AF3_AFFNT_FAST
  if constexpr (SACT) {
    if (!p.out) {
      const int Q = p.q1;
#pragma unroll
      for (int r = 0; r < NC; ++r) {
        const int row = S5 ? pos5 + r : a0 + cwarp * RW + r;
        if (FULL || row < p.A) {
          const int pr = S5 ? pos5 + r : FULL ? ((p0 + r >= Q) ? (p0 + r - Q) : (p0 + r)) : fastMod(row, p.q1, p.invQ);
          tg10[r] = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
          pm10[r] = p.postMask ? __ldg(p.postMask + pr) : 1.f;
        } else {
          tg10[r] = make_float4(0.f, 0.f, 0.f, 0.f); pm10[r] = 1.f;
        }
      }
    }
  }
#endif
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fenceF(o0); fenceF(o1);
  if (prevS >= 0 && lane == 0) barArrive(empty + prevS);

  // ---- epilogue: both warpgroups' o^T -> f32 [NA][OSTR] over the stages, summed a row at a time
  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
  constexpr int OSTR = L::OSTR;
  float* sO0 = reinterpret_cast<float*>(smem);
  float* sO1 = sO0 + NA * OSTR;
  float* myO = wg ? sO1 : sO0;
  {
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int c = 0; c < NA / 8; ++c) {
      const int at = 8 * c + 2 * q, ch = 16 * w4 + g;
      myO[at * OSTR + ch] = o0[4 * c + 0];            myO[(at + 1) * OSTR + ch] = o0[4 * c + 1];
      myO[at * OSTR + ch + 8] = o0[4 * c + 2];        myO[(at + 1) * OSTR + ch + 8] = o0[4 * c + 3];
      myO[at * OSTR + ch + 64] = o1[4 * c + 0];       myO[(at + 1) * OSTR + ch + 64] = o1[4 * c + 1];
      myO[at * OSTR + ch + 72] = o1[4 * c + 2];       myO[(at + 1) * OSTR + ch + 72] = o1[4 * c + 3];
    }
  }
  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
  if constexpr (SACT) {
    if (!p.out) {
#if defined(AF3_AFFNT_FAST) && !AF3_AFFNT_FAST
#pragma unroll
      for (int r = 0; r < NC; ++r) {
        const int row = S5 ? pos5 + r : a0 + cwarp * RW + r;
        if (row < p.A) {
          const int pr = S5 ? pos5 + r : fastMod(row, p.q1, p.invQ);
          tg10[r] = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
          pm10[r] = p.postMask ? __ldg(p.postMask + pr) : 1.f;
        } else {
          tg10[r] = make_float4(0.f, 0.f, 0.f, 0.f); pm10[r] = 1.f;
        }
      }
#endif
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int srow = cwarp * RW + r, row = rowOf(r);
        if (FULL || row < p.A) {
          const float4 v0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
          const float4 v1 = reinterpret_cast<const float4*>(sO1 + srow * OSTR)[lane];
          float4 xv = REG_ACT ? aReg[r] : reinterpret_cast<const float4*>(sAct + srow * 128)[lane];
          const float4 tgv = tg10[ci(r)];
          if (p.roundOut) {
            const __half2 q0 = __floats2half2_rn(v0.x + v1.x, v0.y + v1.y), q1 = __floats2half2_rn(v0.z + v1.z, v0.w + v1.w);
            const float2 f0 = __half22float2(q0), f1 = __half22float2(q1);
            xv.x += f0.x * tgv.x; xv.y += f0.y * tgv.y; xv.z += f1.x * tgv.z; xv.w += f1.y * tgv.w;
          } else {
            xv.x += (v0.x + v1.x) * tgv.x; xv.y += (v0.y + v1.y) * tgv.y;
            xv.z += (v0.z + v1.z) * tgv.z; xv.w += (v0.w + v1.w) * tgv.w;
          }
          if (p.postMask) {
            const float m = pm10[ci(r)];
            xv.x *= m; xv.y *= m; xv.z *= m; xv.w *= m;
          }
          reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
          if (p.act16Out) {
            const __half2 h0 = __floats2half2_rn(xv.x, xv.y), h1 = __floats2half2_rn(xv.z, xv.w);
            reinterpret_cast<uint2*>(p.act16Out + (size_t)row * 128)[lane] =
                make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
          }
        }
      }
    } else {
#pragma unroll 2
      for (int r = 0; r < RW; ++r) {
        const int srow = cwarp * RW + r, row = rowOf(r);
        if (FULL || row < p.A) {
          const float4 v0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
          const float4 v1 = reinterpret_cast<const float4*>(sO1 + srow * OSTR)[lane];
          const __half2 q0 = __floats2half2_rn(v0.x + v1.x, v0.y + v1.y), q1 = __floats2half2_rn(v0.z + v1.z, v0.w + v1.w);
          reinterpret_cast<uint2*>(p.out + (size_t)row * 128)[lane] =
              make_uint2(*reinterpret_cast<const unsigned*>(&q0), *reinterpret_cast<const unsigned*>(&q1));
        }
      }
    }
  } else {
#pragma unroll 2
    for (int r = 0; r < RW; ++r) {
      const int srow = cwarp * RW + r, row = a0 + srow;
      if (row < p.A) {
        const float4 v0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
        const float4 v1 = reinterpret_cast<const float4*>(sO1 + srow * OSTR)[lane];
        if (p.out) {
          const __half2 q0 = __floats2half2_rn(v0.x + v1.x, v0.y + v1.y), q1 = __floats2half2_rn(v0.z + v1.z, v0.w + v1.w);
          reinterpret_cast<uint2*>(p.out + (size_t)row * 128)[lane] =
              make_uint2(*reinterpret_cast<const unsigned*>(&q0), *reinterpret_cast<const unsigned*>(&q1));
        } else {
          const int pr = fastMod(row, p.q1, p.invQ);
          float4 xv = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
          const float4 tgv = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
          if (p.roundOut) {
            const __half2 q0 = __floats2half2_rn(v0.x + v1.x, v0.y + v1.y), q1 = __floats2half2_rn(v0.z + v1.z, v0.w + v1.w);
            const float2 f0 = __half22float2(q0), f1 = __half22float2(q1);
            xv.x += f0.x * tgv.x; xv.y += f0.y * tgv.y; xv.z += f1.x * tgv.z; xv.w += f1.y * tgv.w;
          } else {
            xv.x += (v0.x + v1.x) * tgv.x; xv.y += (v0.y + v1.y) * tgv.y;
            xv.z += (v0.z + v1.z) * tgv.z; xv.w += (v0.w + v1.w) * tgv.w;
          }
          if (p.postMask) {
            const float m = __ldg(p.postMask + pr);
            xv.x *= m; xv.y *= m; xv.z *= m; xv.w *= m;
          }
          reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
          if (p.act16Out) {
            const __half2 h0 = __floats2half2_rn(xv.x, xv.y), h1 = __floats2half2_rn(xv.z, xv.w);
            reinterpret_cast<uint2*>(p.act16Out + (size_t)row * 128)[lane] =
                make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
          }
        }
      }
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// atomQkv90LnK transposed the same way: q|g from the q-normed atoms, k|v from the k-normed, each warpgroup one 128-channel
// slice as two m64nNA products (channels 0-63 / 64-127 of W^T), stmatrix .trans back to [atom][channel], 80-atom tiles.
// S5 (as atomFfn90LnTK's): warp w's five rows are atom position 16 b + w in the five samples, so one row of each conditioning
// (the q and k scales and shifts, the previous block's gate and mask) serves all five - 4 loads a warp for 20
template <bool PRE_NORMED, int NA, bool QKV_PRE = false, bool FULL = false, bool S5 = false>
__global__ void __launch_bounds__(512, 1) atomQkv90LnTK(const __grid_constant__ QkvLnParams p) {
#if LF_TRI90
  static_assert(NA == 80, "mmaSST80 only");
  static_assert(!FULL || QKV_PRE, "atomQkv90LnTK FULL requires QKV_PRE");
  static_assert(!S5 || (FULL && !PRE_NORMED), "atomQkv90LnTK S5 requires FULL and its own LayerNorm");
  constexpr int XS = NA * 128, RW = NA / 16, OST = 272;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sXq = smem;
  uint8_t* sXk = smem + 2 * XS;
  uint8_t* sW = smem + 4 * XS;
  uint64_t* full = reinterpret_cast<uint64_t*>(sW + 4 * WUP_B);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = __shfl_sync(~0u, tid >> 7, 0);
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.tm_w));
#pragma unroll
    for (int s = 0; s < 4; ++s) { barInit(full + s, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t st = su(sW + s * WUP_B);
      barExpect(full + s, WUP_B);
      tma3(st, &p.tm_w, full + s, 0, 0, s);
      tma3(st + 16384u, &p.tm_w, full + s, 64, 0, s);
    }
  }
  const int a0 = (int)blockIdx.x * NA;
  if constexpr (QKV_PRE) {
    const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
    const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;
    if constexpr (PRE_NORMED) {
      PDL_WAIT();
      PDL_TRIGGER();
      uint2 xq5[RW], xk5[RW];
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int row = a0 + warp * RW + r;
        if (FULL || row < p.A) {
          xq5[r] = __ldg(reinterpret_cast<const uint2*>(p.xqIn + (size_t)row * 128) + lane);
          xk5[r] = __ldg(reinterpret_cast<const uint2*>(p.xkIn + (size_t)row * 128) + lane);
        } else {
          xq5[r] = make_uint2(0u, 0u); xk5[r] = make_uint2(0u, 0u);
        }
      }
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int srow = warp * RW + r;
        const uint32_t off = slab * (uint32_t)XS + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sXq + off) = xq5[r];
        *reinterpret_cast<uint2*>(sXk + off) = xk5[r];
      }
    } else {
      // qScale/qShift/kScale/kShift are step-invariant: preload all RW=5 rows (80 regs, disjoint from acc0/acc1) before PDL_WAIT().
      // Under FULL, use __ldca so ptxas does not sink unpredicated loads past ACQBULK.
      constexpr int NC = S5 ? 1 : RW;                     // distinct conditioning rows a warp
      const int pos5 = 16 * (int)blockIdx.x + warp;       // (S5) the warp's atom position
      auto rowOf = [&](int r) { return S5 ? r * p.q1 + pos5 : a0 + warp * RW + r; };
      auto ci = [](int r) { return S5 ? 0 : r; };
      float4 qs5[NC], qh5[NC], ks5[NC], kh5[NC];
      const int p0 = FULL ? fastMod(a0 + warp * RW, p.q1, p.invQ) : 0;
      const int Q = p.q1;
#pragma unroll
      for (int r = 0; r < NC; ++r) {
        const int row = S5 ? pos5 : a0 + warp * RW + r;
        if (FULL || row < p.A) {
          const int pr = S5 ? pos5 : FULL ? ((p0 + r >= Q) ? (p0 + r - Q) : (p0 + r)) : fastMod(row, p.q1, p.invQ);
          if constexpr (FULL) {
            qs5[r] = __ldca(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
            qh5[r] = __ldca(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
            ks5[r] = __ldca(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
            kh5[r] = __ldca(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
          } else {
            qs5[r] = __ldg(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
            qh5[r] = __ldg(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
            ks5[r] = __ldg(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
            kh5[r] = __ldg(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
          }
        } else {
          qs5[r] = qh5[r] = ks5[r] = kh5[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
      PDL_WAIT();
      PDL_TRIGGER();
      float4 v5[RW];
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int row = rowOf(r);
        v5[r] = (FULL || row < p.A) ? reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      if (p.prevY) {
        // (S5: the gate and mask of the warp's one position, read once - the stores to act below would have each row re-read them)
        float4 pg1 = make_float4(0.f, 0.f, 0.f, 0.f); float pm1 = 1.f;
        if constexpr (S5) {
          pg1 = __ldg(reinterpret_cast<const float4*>(p.prevGate + (size_t)pos5 * 128) + lane);
          if (p.prevMask) { pm1 = __ldg(p.prevMask + pos5); }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          const int row = rowOf(r);
          if (FULL || row < p.A) {
            const int pr = S5 ? pos5 : FULL ? ((p0 + r >= Q) ? (p0 + r - Q) : (p0 + r)) : fastMod(row, p.q1, p.invQ);
            float4 v = v5[r];
            const float4 yy = u2f4(__ldg(reinterpret_cast<const uint2*>(p.prevY + (size_t)row * 128) + lane));
            const float4 pg = S5 ? pg1 : __ldg(reinterpret_cast<const float4*>(p.prevGate + (size_t)pr * 128) + lane);
            v.x += yy.x * pg.x; v.y += yy.y * pg.y; v.z += yy.z * pg.z; v.w += yy.w * pg.w;
            if (p.prevMask) {
              const float pm = S5 ? pm1 : __ldg(p.prevMask + pr);
              v.x *= pm; v.y *= pm; v.z *= pm; v.w *= pm;
            }
            reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
            v5[r] = v;
          }
        }
      }
#if !defined(AF3_AQKV_FAST) || AF3_AQKV_FAST
      if (FULL && (p.lnI & 1)) {
        // (AF3_ATOM_LNI) the five rows' reductions level by level (see atomFfn90LnTK): the same operations, in flight together
        float sm[RW], sq[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          const float4 v = v5[r];
          sm[r] = (v.x + v.y) + (v.z + v.w);
          sq[r] = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
          for (int r = 0; r < RW; ++r) { sm[r] += __shfl_xor_sync(~0u, sm[r], o); sq[r] += __shfl_xor_sync(~0u, sq[r], o); }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          const int srow = warp * RW + r;
          const float4 v = v5[r];
          const float mean = sm[r] * (1.f / 128.f);
          const float inv = rsqrtf(fmaxf(fmaf(-mean, mean, sq[r] * (1.f / 128.f)), 0.f) + p.eps);
          const float mi = -mean * inv;
          const float n0 = fmaf(v.x, inv, mi), n1 = fmaf(v.y, inv, mi), n2 = fmaf(v.z, inv, mi), n3 = fmaf(v.w, inv, mi);
          const uint2 hq = make_uint2(pack2h(fmaf(qs5[ci(r)].x, n0, qh5[ci(r)].x), fmaf(qs5[ci(r)].y, n1, qh5[ci(r)].y)),
                                      pack2h(fmaf(qs5[ci(r)].z, n2, qh5[ci(r)].z), fmaf(qs5[ci(r)].w, n3, qh5[ci(r)].w)));
          const uint2 hk = make_uint2(pack2h(fmaf(ks5[ci(r)].x, n0, kh5[ci(r)].x), fmaf(ks5[ci(r)].y, n1, kh5[ci(r)].y)),
                                      pack2h(fmaf(ks5[ci(r)].z, n2, kh5[ci(r)].z), fmaf(ks5[ci(r)].w, n3, kh5[ci(r)].w)));
          const uint32_t off = slab * (uint32_t)XS + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
          *reinterpret_cast<uint2*>(sXq + off) = hq;
          *reinterpret_cast<uint2*>(sXk + off) = hk;
        }
      } else
#endif
      {
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int srow = warp * RW + r, row = rowOf(r);
        uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
        if (FULL || row < p.A) {
          float4 v = v5[r];
#if !defined(AF3_AQKV_FAST) || AF3_AQKV_FAST
          float sum = (v.x + v.y) + (v.z + v.w);
          float ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
#pragma unroll
          for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); ss += __shfl_xor_sync(~0u, ss, o); }
          const float mean = sum * (1.f / 128.f);
          const float inv = rsqrtf(fmaxf(fmaf(-mean, mean, ss * (1.f / 128.f)), 0.f) + p.eps);
          const float mi = -mean * inv;
          const float n0 = fmaf(v.x, inv, mi), n1 = fmaf(v.y, inv, mi), n2 = fmaf(v.z, inv, mi), n3 = fmaf(v.w, inv, mi);
          hq = make_uint2(pack2h(fmaf(qs5[ci(r)].x, n0, qh5[ci(r)].x), fmaf(qs5[ci(r)].y, n1, qh5[ci(r)].y)),
                          pack2h(fmaf(qs5[ci(r)].z, n2, qh5[ci(r)].z), fmaf(qs5[ci(r)].w, n3, qh5[ci(r)].w)));
          hk = make_uint2(pack2h(fmaf(ks5[ci(r)].x, n0, kh5[ci(r)].x), fmaf(ks5[ci(r)].y, n1, kh5[ci(r)].y)),
                          pack2h(fmaf(ks5[ci(r)].z, n2, kh5[ci(r)].z), fmaf(ks5[ci(r)].w, n3, kh5[ci(r)].w)));
#else
          float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
          const float mean = sum * (1.f / 128.f);
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
          const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
          v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
          hq = make_uint2(pack2h(qs5[ci(r)].x * v.x + qh5[ci(r)].x, qs5[ci(r)].y * v.y + qh5[ci(r)].y),
                          pack2h(qs5[ci(r)].z * v.z + qh5[ci(r)].z, qs5[ci(r)].w * v.w + qh5[ci(r)].w));
          hk = make_uint2(pack2h(ks5[ci(r)].x * v.x + kh5[ci(r)].x, ks5[ci(r)].y * v.y + kh5[ci(r)].y),
                          pack2h(ks5[ci(r)].z * v.z + kh5[ci(r)].z, ks5[ci(r)].w * v.w + kh5[ci(r)].w));
#endif
        }
        const uint32_t off = slab * (uint32_t)XS + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sXq + off) = hq;
        *reinterpret_cast<uint2*>(sXk + off) = hk;
      }
      }
    }
  } else {
  PDL_WAIT();       // (pdlLaunch: the weight loads - constants - already under way)
  PDL_TRIGGER();
  {
    const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
    const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int srow = warp * RW + r, row = a0 + srow;
      uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
      if (row < p.A) {
        if constexpr (PRE_NORMED) {
          hq = __ldg(reinterpret_cast<const uint2*>(p.xqIn + (size_t)row * 128) + lane);
          hk = __ldg(reinterpret_cast<const uint2*>(p.xkIn + (size_t)row * 128) + lane);
        } else {
          const int pr = fastMod(row, p.q1, p.invQ);
          float4 v = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
          if (p.prevY) {
            const float4 yy = u2f4(__ldg(reinterpret_cast<const uint2*>(p.prevY + (size_t)row * 128) + lane));
            const float4 pg = __ldg(reinterpret_cast<const float4*>(p.prevGate + (size_t)pr * 128) + lane);
            v.x += yy.x * pg.x; v.y += yy.y * pg.y; v.z += yy.z * pg.z; v.w += yy.w * pg.w;
            if (p.prevMask) {
              const float pm = __ldg(p.prevMask + pr);
              v.x *= pm; v.y *= pm; v.z *= pm; v.w *= pm;
            }
            reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
          }
          float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
          const float mean = sum * (1.f / 128.f);
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
          const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
          v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
          const float4 qs = __ldg(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
          const float4 qh = __ldg(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
          const float4 ks = __ldg(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
          const float4 kh = __ldg(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
          hq = make_uint2(pack2h(qs.x * v.x + qh.x, qs.y * v.y + qh.y), pack2h(qs.z * v.z + qh.z, qs.w * v.w + qh.w));
          hk = make_uint2(pack2h(ks.x * v.x + kh.x, ks.y * v.y + kh.y), pack2h(ks.z * v.z + kh.z, ks.w * v.w + kh.w));
        }
      }
      const uint32_t off = slab * (uint32_t)XS + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sXq + off) = hq;
      *reinterpret_cast<uint2*>(sXk + off) = hk;
    }
  }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  barWait(full + wg, 0);
  const uint32_t sX_u = su(wg < 2 ? sXq : sXk);
  const uint32_t st = su(sW + wg * WUP_B);
  const uint64_t dSt = desc128(st), dSx = desc128(sX_u);
  float acc0[NA / 2], acc1[NA / 2];
  fenceF(acc0); fenceF(acc1);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint64_t da = dSt + (uint64_t)(ks * 1024 + kk * 2), db = dSx + (uint64_t)(ks * (XS >> 4) + kk * 2);
      if (ks == 0 && kk == 0) {
        mmaSST80<0>(acc0, da, db);
        mmaSST80<0>(acc1, da + 512u, db);
      } else {
        mmaSST80<1>(acc0, da, db);
        mmaSST80<1>(acc1, da + 512u, db);
      }
    }
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fenceF(acc0); fenceF(acc1);
#if !defined(AF3_AQKV_FAST) || AF3_AQKV_FAST
  // Each warpgroup stages output into its own WUP_B (32 KB >= NA*OST = 21,760 B) slice: warpgroup-local barrier only!
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
  const int w4 = warp & 3, mi = lane >> 3, mj = lane & 7;
  const uint32_t sO_u = su(sW) + (uint32_t)(wg * WUP_B);
#else
  __syncthreads();  // every warpgroup done with sW: it becomes the [atom][channel] staging

  const int w4 = warp & 3, mi = lane >> 3, mj = lane & 7;
  const uint32_t sO_u = su(sW) + (uint32_t)(wg * NA * OST);
#endif
#pragma unroll
  for (int j = 0; j < NA / 16; ++j) {
    const int c0 = 2 * j;
    const int atom = 8 * (c0 + (mi >> 1)) + mj, row0 = 16 * w4 + 8 * (mi & 1);
    stmT4(sO_u + (uint32_t)(atom * OST + row0 * 2),
          pack2h(acc0[4 * c0 + 0], acc0[4 * c0 + 1]), pack2h(acc0[4 * c0 + 2], acc0[4 * c0 + 3]),
          pack2h(acc0[4 * c0 + 4], acc0[4 * c0 + 5]), pack2h(acc0[4 * c0 + 6], acc0[4 * c0 + 7]));
    stmT4(sO_u + (uint32_t)(atom * OST + (64 + row0) * 2),
          pack2h(acc1[4 * c0 + 0], acc1[4 * c0 + 1]), pack2h(acc1[4 * c0 + 2], acc1[4 * c0 + 3]),
          pack2h(acc1[4 * c0 + 4], acc1[4 * c0 + 5]), pack2h(acc1[4 * c0 + 6], acc1[4 * c0 + 7]));
  }
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
#if !defined(AF3_AQKV_FAST) || AF3_AQKV_FAST
  const uint8_t* sO = sW + wg * WUP_B;
#else
  const uint8_t* sO = sW + wg * NA * OST;
#endif
  half* dstBase = (wg < 2) ? p.qg : p.kv;
  const int colOff = (wg & 1) * 128;
  if constexpr (FULL) {
    const int col16 = (lane & 15) * 16;
    const int col8 = (lane & 15) * 8;
    const int sub = lane >> 4;
#pragma unroll
    for (int j = 0; j < NA / 8; ++j) {
      const int srow = w4 * (NA / 4) + 2 * j + sub;
      // (S5: staging row 5 w + r is sample r at position 16 b + w, as the prologue filled it)
      const int row = S5 ? (srow % 5) * p.q1 + 16 * (int)blockIdx.x + srow / 5 : a0 + srow;
      *reinterpret_cast<uint4*>(dstBase + (size_t)row * 256 + colOff + col8) =
          *reinterpret_cast<const uint4*>(sO + srow * OST + col16);
    }
  } else {
#pragma unroll 4
    for (int r = 0; r < NA / 4; ++r) {
      const int srow = w4 * (NA / 4) + r, row = a0 + srow;
      if (row < p.A) {
        reinterpret_cast<uint2*>(dstBase + (size_t)row * 256 + colOff)[lane] = *reinterpret_cast<const uint2*>(sO + srow * OST + lane * 8);
      }
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}
static constexpr int Q4LNT_SMEM = 4 * 80 * 128 + 4 * WUP_B + 256;   // 172,288
static_assert(4 * 80 * 272 <= 4 * WUP_B, "atomQkv90LnTK staging");

// the 80-atom kernels when they shorten the critical path: rows a busiest SM runs, (waves x tile rows), fewer than at 64
// (10,560 atoms on 132 SMs: 1 x 80 against 2 x 64; on 114 SMs both are two waves, 160 against 128, so the 64-row kernel)
inline bool atomsAsN(size_t A) {
  static const int sms = [] { int d, n; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d)); return n; }();
  const size_t w64 = ((A + 63) / 64 + sms - 1) / sms, w80 = ((A + 79) / 80 + sms - 1) / sms;
  return w80 * 80 < w64 * 64;
}
