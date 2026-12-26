// One instance per lane. The caller owns shared-memory lifetime and visibility.
// Run with a full warp for queries 192..207, including the padded second octet.
#if LF_FL90
struct ThreeTail {
  uint32_t qa[2][4], bFold, ovfBad;
  float o[16], l[4];
  __half2 threshold;

  FL90_DEVI void load(const Params& p, uint32_t qAddr, int h) {
    const int lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const float qs = p.scale * LOG2E;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int r = g + 8 * (j & 1), e = ks * 16 + tig * 2 + 8 * (j >> 1);
        const uint32_t addr = qAddr + (r * 32 + e) * 2;
        uint32_t q;
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(q) : "r"(addr) : "memory");
        if (!p.qPre) {
          float2 f = __half22float2(asH2(q));
          if (p.qBias) { f.x += p.qBias[h * 32 + e]; f.y += p.qBias[h * 32 + e + 1]; }
          q = pack2(f.x * qs, f.y * qs);
        }
        qa[ks][j] = q;
      }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) o[j] = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) l[j] = 0.f;
    threshold = __float2half2_rn(0.f);
    bFold = 0u;
    ovfBad = 0u;
  }

  // In order, (64,true), (64,false), (64,false), (16,false).
  // Bias is resident SW128, with keys 200..207 masked before the last step.
  template <int N, bool First>
  FL90_DEVI void step(uint32_t kAddr, uint32_t bAddr) {
    static_assert(N == 64 || (N == 16 && !First));
    const int lane = threadIdx.x & 31, r = lane & 15, col = lane >> 4;
    uint32_t S[N / 4];
#pragma unroll
    for (int nb = 0; nb < N / 8; nb += 2) {
      uint32_t b[4];
      ldsm4x(b, bAddr + r * 128u + (((nb + col) ^ (r & 7)) << 4));
#pragma unroll
      for (int j = 0; j < 4; ++j) S[2 * nb + j] = b[j];
    }
#pragma unroll
    for (int nb = 0; nb < N / 8; nb += 2) {
      const int kr = nb * 8 + r, sw = (kr >> 1) & 3;
      uint32_t k0[4], k1[4];
      ldsm4x(k0, kAddr + kr * 64u + ((col ^ sw) << 4));
      ldsm4x(k1, kAddr + kr * 64u + (((2 + col) ^ sw) << 4));
      // Match the stock FP16 QK accumulation, channels 0..15 then 16..31.
      auto mma16h = [](uint32_t& d0, uint32_t& d1, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                     : "+r"(d0), "+r"(d1) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      };
      mma16h(S[2 * nb],     S[2 * nb + 1], qa[0][0], qa[0][1], qa[0][2], qa[0][3], k0[0], k0[2]);
      mma16h(S[2 * nb],     S[2 * nb + 1], qa[1][0], qa[1][1], qa[1][2], qa[1][3], k1[0], k1[2]);
      mma16h(S[2 * nb + 2], S[2 * nb + 3], qa[0][0], qa[0][1], qa[0][2], qa[0][3], k0[1], k0[3]);
      mma16h(S[2 * nb + 2], S[2 * nb + 3], qa[1][0], qa[1][1], qa[1][2], qa[1][3], k1[1], k1[3]);
    }
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < N / 8; ++nb) {
      x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
      x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
    }
    if (First || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) |
                                  __hgtu2_mask(x1, __high2half2(threshold)))) {
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      const __half2 kOff = __float2half2_rn(9.5f), kLow = __float2half2_rn(-1025.f);
      __half2 cOld = kLow;
      if constexpr (!First) {
        cOld = __hsub2(threshold, kOff);
        both = __hmax2_nan(both, cOld);
      }
      const float2 nf = __half22float2(both);
      if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
      if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
      const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
      if constexpr (!First) {
        const float2 of = __half22float2(__hmax2(cOld, kLow));
        const float2 cf = __half22float2(__hmax2(cNew, kLow));
        const float c0 = exp2f(of.x - cf.x), c1 = exp2f(of.y - cf.y);
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          o[4 * et] *= c0; o[4 * et + 1] *= c0;
          o[4 * et + 2] *= c1; o[4 * et + 3] *= c1;
        }
        l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
      }
      threshold = __hadd2(cNew, kOff);
      bFold = foldB192s(asU32(__hmax2(cNew, kLow)));
    }
    const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
#pragma unroll
    for (int nb = 0; nb < N / 8; ++nb) {
      S[2 * nb] = ex2h2Fold192s(S[2 * nb], b0);
      S[2 * nb + 1] = ex2h2Fold192s(S[2 * nb + 1], b1);
    }
    warpPV16<N>(o, l, S, kAddr + 4096u, lane);
  }

  FL90_DEVI void store(const Params& p, int row, int h) {
    const int lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int i0 = 192 + g, i1 = i0 + 8;
    const bool live = row >= 0 && row < p.rows;
    if (live && ((i0 < p.n && (ovfBad & 0x00008000u)) || (i1 < p.n && (ovfBad & 0x80000000u))))
      atomicExch(&LF_FL_PVOVF, 1u);
    const float inv0 = 1.f / l[0], inv1 = 1.f / l[2];
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const float inv = side ? inv1 : inv0;
      const int i = i0 + 8 * side;
      uint32_t r[4];
#pragma unroll
      for (int e4 = 0; e4 < 4; ++e4) {
        const int pos = 4 * e4 + 2 * side;
        const half2 h2 = __floats2half2_rn(o[pos] * inv, o[pos + 1] * inv);
        r[e4] = asU32(h2);
      }
      const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
      const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
      const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
      const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
      const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
      const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
      if (live && i < p.n) {
        const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
        *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)row * p.outRowStride
                                  + (size_t)i * p.outPosStride + h * 32 + tig * 8) = out4;
      }
    }
  }
};
#endif
