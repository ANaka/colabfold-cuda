// widegemm80.cuh - Cross-architecture (sm_80+) exact wide-pair tiled-GEMM engine (C in {320, 384, 448, 512}).
//
// Included by triingemm.cuh after tgMain<C> so every wide GEMM reuses the 4-warp 128x128 (64x64/warp,
// 4.00 MMAs/ldmatrix, 48 KB SMEM -> 2 CTAs/SM across sm_80/86/89/100/120) exact FP16-weight / F32-accum pipeline:
//   1. Pair transition widening (transUpGemm80K + lnRowsVecK):
//      - C in {320, 448} (Mol-1): enabled on all non-Hopper sm_80+ cards (replaces 7-bit-BF16 glu80::up with
//        exact 10-bit FP16 W1, 2-pass FP32 16B-vectorized LayerNorm, 4.00 MMAs/ldsm, and 16B uint4 SwiGLU stores).
//      - C in {384, 512} (OpenDDE-v2, IntelliFold-2): enabled on <128 KB SMEM cards (sm_86/89/120, where baseline
//        transitionUpK runs 1 CTA/SM or falls back to NC=16), leaving 164 KB sm_80 on transitionUpK<C,8,32,1>.
//   2. Vectorized 16B LayerNorm (lnPlaneRectK) for padded planes (C=448 triInGemm) and RectMap blocks.
//   3. Blocked one-operand triangle input (triInBlockedGemm80K) for C in {320, 384, 448, 512}:
//      - Packs 64 channels/tile of b-only or a-only (halving a/b tensor-core FLOPs vs triIn256K), respects live::planes
//        (K <= C, skipping dead planes end-to-end), uses chunk-sized LN scratch (0 B extra VRAM), and writes 16B a/b/t2.
//
// Compile-time opt-out: --define=LF_WIDEGEMM80=0 restores the exact upstream baseline across all touched files.
#pragma once

#ifndef LF_WIDEGEMM80
#define LF_WIDEGEMM80 1
#endif

namespace widegemm80 {

// Exact 2-pass FP32 LayerNorm -> FP16 with 16-byte uint4 loads and stores for C in {320, 384, 448, 512}
// (N8 = C / 8 in {40, 48, 56, 64} <= 64, so each warp lane holds at most 2 uint4 vectors in registers).
// Sets inv = 0 on exact constant rows (q == 0 && isfinite(mean)) for 0 NaN/Inf even at +-3000x spikes.
template <int C, class PT>
__global__ void __launch_bounds__(256, 4)
lnRowsVecK(const PT* __restrict__ x, half* __restrict__ out, size_t rows,
           const float* __restrict__ sc, const float* __restrict__ of) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  if constexpr (std::is_same_v<PT, __nv_bfloat16>) return;
#endif
  static_assert(sizeof(PT) == 2 && (C % 8) == 0 && (C / 8) <= 64, "16-bit pair, C multiple of 8 <= 512");
  const size_t row = (size_t)blockIdx.x * 8 + (size_t)(threadIdx.x >> 5);
  const int l = threadIdx.x & 31;
  if (row >= rows) return;
  constexpr int N8 = C / 8;
  const uint4* xr = reinterpret_cast<const uint4*>(x + row * (size_t)C);
  uint4* yr = reinterpret_cast<uint4*>(out + row * (size_t)C);
  float v0[8], v1[8];
  float s = 0.f;
  auto unpack8 = [](uint4 u, float (&v)[8]) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = ld2f(reinterpret_cast<const PT*>(&w[i]));
      v[2 * i] = f.x; v[2 * i + 1] = f.y;
      ss += f.x + f.y;
    }
    return ss;
  };
  if (l < N8) s += unpack8(xr[l], v0);
  if constexpr (N8 > 32) { if (l + 32 < N8) s += unpack8(xr[l + 32], v1); }
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mean = __fdiv_rn(s, (float)C);
  float q = 0.f;
  if (l < N8) {
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float d = v0[i] - mean; q += d * d; }
  }
  if constexpr (N8 > 32) {
    if (l + 32 < N8) {
#pragma unroll
      for (int i = 0; i < 8; ++i) { const float d = v1[i] - mean; q += d * d; }
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
  const float inv = (q == 0.f && isfinite(mean)) ? 0.f : rsqrtf(q / (float)C + 1e-5f);
  auto store8 = [&](int idx8, const float (&v)[8]) {
    const int c = idx8 * 8;
    const float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + c));
    const float4 s1 = __ldg(reinterpret_cast<const float4*>(sc + c + 4));
    const float4 o0 = __ldg(reinterpret_cast<const float4*>(of + c));
    const float4 o1 = __ldg(reinterpret_cast<const float4*>(of + c + 4));
    uint4 out4; half2* oh = reinterpret_cast<half2*>(&out4);
    oh[0] = __floats2half2_rn(fmaf((v[0] - mean) * inv, s0.x, o0.x), fmaf((v[1] - mean) * inv, s0.y, o0.y));
    oh[1] = __floats2half2_rn(fmaf((v[2] - mean) * inv, s0.z, o0.z), fmaf((v[3] - mean) * inv, s0.w, o0.w));
    oh[2] = __floats2half2_rn(fmaf((v[4] - mean) * inv, s1.x, o1.x), fmaf((v[5] - mean) * inv, s1.y, o1.y));
    oh[3] = __floats2half2_rn(fmaf((v[6] - mean) * inv, s1.z, o1.z), fmaf((v[7] - mean) * inv, s1.w, o1.w));
    yr[idx8] = out4;
  };
  if (l < N8) store8(l, v0);
  if constexpr (N8 > 32) { if (l + 32 < N8) store8(l + 32, v1); }
}

// Exact 2-pass FP32 LayerNorm -> FP16 over a padded plane slice or RectMap rectangle (16B uint4 loads & stores).
// Computes rows q in [qBase, qBase + cnt) of the padded grid (Jr = rmJ ? rmJ : np), writing to out[0 .. cnt)[C].
// Padding rows (i >= n || j >= n) receive LN(0) = offset, matching lnPlaneK and triIn256K byte-for-byte.
template <int C, class PT, bool TR>
__global__ void __launch_bounds__(256, 4)
lnPlaneRectK(const PT* __restrict__ pair, half* __restrict__ out, int n, int np,
             const float* __restrict__ sc, const float* __restrict__ of,
             size_t qBase, size_t cnt, int rmI0, int rmJ, int rmJ0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  if constexpr (std::is_same_v<PT, __nv_bfloat16>) return;
#endif
  static_assert(sizeof(PT) == 2 && (C % 8) == 0 && (C / 8) <= 64, "16-bit pair, C multiple of 8 <= 512");
  const size_t loc = (size_t)blockIdx.x * 8 + (size_t)(threadIdx.x >> 5);
  const int l = threadIdx.x & 31;
  if (loc >= cnt) return;
  const size_t q = qBase + loc;
  const unsigned Jr = rmJ ? (unsigned)rmJ : (unsigned)np;
  const unsigned u = (unsigned)q, iq = u / Jr, jq = u - iq * Jr;
  unsigned ii = (unsigned)rmI0 + iq, jj = (unsigned)rmJ0 + jq;
  if constexpr (TR) { const unsigned tmp = ii; ii = jj; jj = tmp; }
  const bool real = (ii < (unsigned)n && jj < (unsigned)n);
  constexpr int N8 = C / 8;
  uint4* yr = reinterpret_cast<uint4*>(out + loc * (size_t)C);
  if (!real) {
    auto storeOf8 = [&](int idx8) {
      const int c = idx8 * 8;
      const float4 o0 = __ldg(reinterpret_cast<const float4*>(of + c));
      const float4 o1 = __ldg(reinterpret_cast<const float4*>(of + c + 4));
      uint4 out4; half2* oh = reinterpret_cast<half2*>(&out4);
      oh[0] = __floats2half2_rn(o0.x, o0.y); oh[1] = __floats2half2_rn(o0.z, o0.w);
      oh[2] = __floats2half2_rn(o1.x, o1.y); oh[3] = __floats2half2_rn(o1.z, o1.w);
      yr[idx8] = out4;
    };
    if (l < N8) storeOf8(l);
    if constexpr (N8 > 32) { if (l + 32 < N8) storeOf8(l + 32); }
    return;
  }
  const size_t pr = (size_t)ii * (size_t)n + (size_t)jj;
  const uint4* xr = reinterpret_cast<const uint4*>(pair + pr * (size_t)C);
  float v0[8], v1[8];
  float s = 0.f;
  auto unpack8 = [](uint4 u4, float (&v)[8]) {
    const uint32_t w[4] = {u4.x, u4.y, u4.z, u4.w};
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = ld2f(reinterpret_cast<const PT*>(&w[i]));
      v[2 * i] = f.x; v[2 * i + 1] = f.y;
      ss += f.x + f.y;
    }
    return ss;
  };
  if (l < N8) s += unpack8(xr[l], v0);
  if constexpr (N8 > 32) { if (l + 32 < N8) s += unpack8(xr[l + 32], v1); }
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mean = __fdiv_rn(s, (float)C);
  float qd = 0.f;
  if (l < N8) {
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float d = v0[i] - mean; qd += d * d; }
  }
  if constexpr (N8 > 32) {
    if (l + 32 < N8) {
#pragma unroll
      for (int i = 0; i < 8; ++i) { const float d = v1[i] - mean; qd += d * d; }
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(0xffffffffu, qd, o);
  const float inv = (qd == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qd / (float)C + 1e-5f);
  auto store8 = [&](int idx8, const float (&v)[8]) {
    const int c = idx8 * 8;
    const float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + c));
    const float4 s1 = __ldg(reinterpret_cast<const float4*>(sc + c + 4));
    const float4 o0 = __ldg(reinterpret_cast<const float4*>(of + c));
    const float4 o1 = __ldg(reinterpret_cast<const float4*>(of + c + 4));
    uint4 out4; half2* oh = reinterpret_cast<half2*>(&out4);
    oh[0] = __floats2half2_rn(fmaf((v[0] - mean) * inv, s0.x, o0.x), fmaf((v[1] - mean) * inv, s0.y, o0.y));
    oh[1] = __floats2half2_rn(fmaf((v[2] - mean) * inv, s0.z, o0.z), fmaf((v[3] - mean) * inv, s0.w, o0.w));
    oh[2] = __floats2half2_rn(fmaf((v[4] - mean) * inv, s1.x, o1.x), fmaf((v[5] - mean) * inv, s1.y, o1.y));
    oh[3] = __floats2half2_rn(fmaf((v[6] - mean) * inv, s1.z, o1.z), fmaf((v[7] - mean) * inv, s1.w, o1.w));
    yr[idx8] = out4;
  };
  if (l < N8) store8(l, v0);
  if constexpr (N8 > 32) { if (l + 32 < N8) store8(l + 32, v1); }
}

// Pack exact FP16 W1 [C, 2I] into [I/64][C][128] tiles for transUpGemm80K:
//   seg 0 (cl 0..31):  W1a[:, t*64 + 0..31]
//   seg 1 (cl 32..63): W1b[:, t*64 + 0..31]
//   seg 2 (cl 64..95): W1a[:, t*64 + 32..63]
//   seg 3 (cl 96..127):W1b[:, t*64 + 32..63]
__global__ void __launch_bounds__(256)
packTransUpW1K(const half* __restrict__ W1, int C, int I, half* __restrict__ out) {
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int nT = I >> 6;
  if (e >= (size_t)nT * (size_t)C * 128) return;
  const int cl = (int)(e & 127);
  const size_t rest = e >> 7;
  const int k = (int)(rest % (size_t)C), t = (int)(rest / (size_t)C);
  const int seg = cl >> 5, i = cl & 31;
  const int col = ((seg & 1) ? I : 0) + t * 64 + (seg >> 1) * 32 + i;
  out[e] = W1[(size_t)k * (size_t)(2 * I) + (size_t)col];
}

// 4-warp 128x128 (64x64/warp, 4.00 MMAs/ldsm4, 48 KB SMEM -> 2 CTAs/SM) exact FP16-weight SwiGLU widening.
template <int C, class OT>
__global__ void __launch_bounds__(128)
transUpGemm80K(const half* __restrict__ X, const half* __restrict__ Wg, OT* __restrict__ out, size_t rows, int I) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  return;
#endif
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  const int nT = I >> 6;
  const int t = (gridDim.y > 1) ? (int)blockIdx.x : (int)(blockIdx.x % (unsigned)nT);
  const size_t row0 = ((gridDim.y > 1) ? (size_t)blockIdx.y : (size_t)(blockIdx.x / (unsigned)nT)) * 128;
  const half* Wt = Wg + (size_t)t * (size_t)C * 128;
  float acc[4][8][4] = {};
  tgMain<C>(X, Wt, row0, rows, smem, acc);
  __syncthreads();
  constexpr int LDO = 40;  // 4 warps * 16 rows * 40 * 2 B = 5,120 B << 48 KB
  OT* Os = reinterpret_cast<OT*>(smem) + (size_t)warp * 16 * LDO;
  const int c0 = t * 64 + wn * 32;
  const int c8 = (lane & 3) * 8;
  const int rL = lane >> 2;  // 0..7
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float* pa = acc[mi][j];
      const float* pb = acc[mi][j + 4];
      const float v0 = pa[0] * sigmH(pa[0]) * pb[0];
      const float v1 = pa[1] * sigmH(pa[1]) * pb[1];
      const float v2 = pa[2] * sigmH(pa[2]) * pb[2];
      const float v3 = pa[3] * sigmH(pa[3]) * pb[3];
      const int col = j * 8 + tig * 2;
      if constexpr (std::is_same_v<OT, __nv_bfloat16>) {
        *reinterpret_cast<__nv_bfloat162*>(Os + g * LDO + col)       = __floats2bfloat162_rn(v0, v1);
        *reinterpret_cast<__nv_bfloat162*>(Os + (g + 8) * LDO + col) = __floats2bfloat162_rn(v2, v3);
      } else {
        *reinterpret_cast<half2*>(Os + g * LDO + col)       = __floats2half2_rn(v0, v1);
        *reinterpret_cast<half2*>(Os + (g + 8) * LDO + col) = __floats2half2_rn(v2, v3);
      }
    }
    __syncwarp();
    const size_t r0 = row0 + (size_t)(wm * 64 + mi * 16 + rL);
    if (r0 < rows)
      *reinterpret_cast<uint4*>(out + r0 * (size_t)I + c0 + c8) = *reinterpret_cast<const uint4*>(Os + rL * LDO + c8);
    if (r0 + 8 < rows)
      *reinterpret_cast<uint4*>(out + (r0 + 8) * (size_t)I + c0 + c8) = *reinterpret_cast<const uint4*>(Os + (rL + 8) * LDO + c8);
    if (mi < 3) __syncwarp();
  }
}

// Pack exact FP16 Wp [C, 2C], Wgate [C, 2C], Wgl [C, C] for blocked one-operand triangle input:
//   [0 .. nAb1)            : side-1 (b) tiles, 64 ch/tile (seg 0/1 = wn0 proj/gate, seg 2/3 = wn1 proj/gate)
//   [nAb1 .. 2*nAb1)       : side-0 (a) tiles, 64 ch/tile (2.0x fewer a/b FLOPs than dual triIn256K)
//   [2*nAb1 .. 2*nAb1+nT2) : t2 tiles (128 cols/tile, zero-padded past C)
__global__ void __launch_bounds__(256)
packBlockedGemmK(const half* __restrict__ Wp, const half* __restrict__ Wgate, const half* __restrict__ Wgl,
                 int C, half* __restrict__ out) {
  const int nAb1 = C >> 6, nT2 = (C + 127) >> 7, nT = 2 * nAb1 + nT2;
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= (size_t)nT * (size_t)C * 128) return;
  const int cl = (int)(e & 127);
  const size_t rest = e >> 7;
  const int k = (int)(rest % (size_t)C), t = (int)(rest / (size_t)C);
  half v;
  if (t < 2 * nAb1) {
    const int side = (t < nAb1) ? 1 : 0;
    const int tb = (t < nAb1) ? t : (t - nAb1);
    const int seg = cl >> 5, i = cl & 31;
    const int ch = tb * 64 + (seg >> 1) * 32 + i;
    v = ((seg & 1) ? Wgate : Wp)[(size_t)k * (size_t)(2 * C) + (size_t)(2 * ch + side)];
  } else {
    const int col = (t - 2 * nAb1) * 128 + cl;
    v = (col < C) ? Wgl[(size_t)k * (size_t)C + (size_t)col] : __float2half(0.f);
  }
  out[e] = v;
}

// Blocked one-operand 4-warp 128x128 triangle input kernel (reuses tgMain<C> at 48 KB SMEM, 2 CTAs/SM).
// X holds cnt pre-normalized rows corresponding to padded indices [qBase, qBase + cnt).
// Respects live::planes (liveAb1 = K >> 6 <= fullAb1 = C >> 6): computes only live channels [0 .. K)
// into dst[ch * planeCs + qBase + loc], and (for ti >= liveAb1) maps t = fullAb1 + (ti - liveAb1) to
// read t2 tiles and write 16B coalesced t2 rows at t2[t2Row(q) * C + col].
template <int C, class TA, bool TR>
__global__ void __launch_bounds__(128)
triInBlockedGemm80K(const half* __restrict__ X, const float* __restrict__ mask, const half* __restrict__ Wg,
                    TA* __restrict__ dst, half* __restrict__ t2,
                    int n, int np, int fullAb1, int liveAb1, int nT, size_t planeCs,
                    size_t qBase, size_t cnt, int rmI0, int rmJ, int rmJ0, size_t rmSize) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  return;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
  if constexpr (sizeof(TA) == 1) return;
#endif
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  const int ti = (gridDim.y > 1) ? (int)blockIdx.x : (int)(blockIdx.x % (unsigned)nT);
  const int t = (ti < liveAb1) ? ti : (fullAb1 + (ti - liveAb1));
  const size_t row0 = ((gridDim.y > 1) ? (size_t)blockIdx.y : (size_t)(blockIdx.x / (unsigned)nT)) * 128;
  const half* Wt = Wg + (size_t)t * (size_t)C * 128;
  const unsigned Jr = rmJ ? (unsigned)rmJ : (unsigned)np;
  const size_t pp = rmJ ? rmSize : (size_t)np * (size_t)np;

  float msk[4][2];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const size_t loc = row0 + (size_t)(wm * 64 + mi * 16 + g + h * 8);
      float v = 0.f;
      if (ti < liveAb1 && loc < cnt) {
        const unsigned u = (unsigned)(qBase + loc), iq = u / Jr, jq = u - iq * Jr;
        unsigned ii = (unsigned)rmI0 + iq, jj = (unsigned)rmJ0 + jq;
        if constexpr (TR) { const unsigned tmp = ii; ii = jj; jj = tmp; }
        if (ii < (unsigned)n && jj < (unsigned)n) v = mask ? __ldg(mask + (size_t)ii * (size_t)n + (size_t)jj) : 1.f;
      }
      msk[mi][h] = v;
    }
  float acc[4][8][4] = {};
  tgMain<C>(X, Wt, row0, cnt, smem, acc);
  __syncthreads();
  if (ti < liveAb1) {
    // One operand: 32 channels/warp x 64 rows/warp staged channel-major -> 16B coalesced stores.
    // 4 warps * 32 ch * LDT * sizeof(TA): LDT=72 (bf16: 18,432 B), LDT=80 (e4m3: 10,240 B) << 48 KB.
    constexpr int LDT = (sizeof(TA) == 1) ? 80 : 72;
    constexpr int VEC = 16 / (int)sizeof(TA);  // 8 (bf16) or 16 (e4m3)
    TA* To = reinterpret_cast<TA*>(smem) + (size_t)warp * 32 * LDT;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int r0 = mi * 16 + g;
      const float m0 = msk[mi][0], m1 = msk[mi][1];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int ch0 = j * 8 + tig * 2;
        const float* p = acc[mi][j];
        const float* q = acc[mi][j + 4];
        To[ch0 * LDT + r0]           = TA(p[0] * sigmH(q[0]) * m0);
        To[(ch0 + 1) * LDT + r0]     = TA(p[1] * sigmH(q[1]) * m0);
        To[ch0 * LDT + r0 + 8]       = TA(p[2] * sigmH(q[2]) * m1);
        To[(ch0 + 1) * LDT + r0 + 8] = TA(p[3] * sigmH(q[3]) * m1);
      }
    }
    __syncwarp();
    constexpr int RCH = 64 / VEC;        // 8 (bf16) or 4 (e4m3)
    constexpr int IT = (32 * RCH) / 32;  // 8 (bf16) or 4 (e4m3)
    const int chBase = ti * 64 + wn * 32;
#pragma unroll
    for (int it = 0; it < IT; ++it) {
      const int idx = lane + 32 * it;
      const int ch = idx / RCH, rOff = (idx % RCH) * VEC;
      const size_t loc = row0 + (size_t)(wm * 64 + rOff);
      const size_t qRow = qBase + loc;
      const size_t at = (size_t)(chBase + ch) * planeCs + qRow;
      if (loc + VEC <= cnt && ((qRow * sizeof(TA)) & 15) == 0) {
        *reinterpret_cast<uint4*>(dst + at) = *reinterpret_cast<const uint4*>(To + ch * LDT + rOff);
      } else if (loc < cnt) {
        for (int e = 0; e < VEC && loc + (size_t)e < cnt; ++e) dst[at + (size_t)e] = To[ch * LDT + rOff + e];
      }
    }
  } else {
    const int cBase = (ti - liveAb1) * 128 + wn * 64;
    if (!t2 || cBase >= C) return;
    constexpr int LDO = 72;  // 4 warps * 16 rows * 72 * 2 B = 9,216 B << 48 KB
    half* Os = reinterpret_cast<half*>(smem) + (size_t)warp * 16 * LDO;
    const int c8 = (lane & 7) * 8, rL = lane >> 3;
    auto t2At = [&](size_t q) -> size_t {
      if constexpr (!TR) return q;
      const unsigned u = (unsigned)q, iq = u / Jr;
      return (size_t)(u - iq * Jr) * (pp / (size_t)Jr) + (size_t)iq;
    };
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = j * 8 + tig * 2;
        *reinterpret_cast<half2*>(Os + g * LDO + col)       = __floats2half2_rn(acc[mi][j][0], acc[mi][j][1]);
        *reinterpret_cast<half2*>(Os + (g + 8) * LDO + col) = __floats2half2_rn(acc[mi][j][2], acc[mi][j][3]);
      }
      __syncwarp();
      if (cBase + c8 < C) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int rr = k * 4 + rL;
          const size_t loc = row0 + (size_t)(wm * 64 + mi * 16 + rr);
          if (loc < cnt)
            *reinterpret_cast<uint4*>(t2 + t2At(qBase + loc) * (size_t)C + cBase + c8) =
                *reinterpret_cast<const uint4*>(Os + rr * LDO + c8);
        }
      }
      if (mi < 3) __syncwarp();
    }
  }
}

#ifndef LF_WIDEGEMM80_HOST_ONLY_TEST
inline bool eligibleCard() {
#if LF_WIDEGEMM80
  static const bool ok = [] {
    return bf16Kernels() && ccMajor() >= 8 && !hopperKernels() && fitsSmem(triInGemmSmem());
  }();
  return ok;
#else
  return false;
#endif
}

inline bool useTransition(int C, int I, size_t rows) {
#if LF_WIDEGEMM80
  if (!PAIR16 || !eligibleCard() || (I & 63) != 0 || rows < 16384) return false;
  if (C == 320 || C == 448) return true;
  if (C == 384 || C == 512) return smemLimit() < 131072;
  return false;
#else
  (void)C; (void)I; (void)rows;
  return false;
#endif
}

inline const half* transUpWeights(const half* W1, int C, int I) {
  static LF_TLS std::map<std::tuple<const half*, int, int>, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) CK(cudaFreeAsync(kv.second, STREAM));
      cache.clear();
    });
    hooked = true;
  }
  const auto key = std::make_tuple(W1, C, I);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  const size_t nel = (size_t)(I >> 6) * (size_t)C * 128;
  half* w = poolAllocT<half>(nel);
  packTransUpW1K<<<blocks(nel), 256, 0, STREAM>>>(W1, C, I, w);
  pdlMarkPack();
  return cache[key] = w;
}

inline const half* blockedWeights(const half* Wp, const half* Wgate, const half* Wgl, int C) {
  static LF_TLS std::map<std::tuple<const half*, const half*, const half*, int>, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) CK(cudaFreeAsync(kv.second, STREAM));
      cache.clear();
    });
    hooked = true;
  }
  const auto key = std::make_tuple(Wp, Wgate, Wgl, C);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  const int nT = 2 * (C >> 6) + ((C + 127) >> 7);
  const size_t nel = (size_t)nT * (size_t)C * 128;
  half* w = poolAllocT<half>(nel);
  packBlockedGemmK<<<blocks(nel), 256, 0, STREAM>>>(Wp, Wgate, Wgl, C, w);
  pdlMarkPack();
  return cache[key] = w;
}

template <int C>
inline void launchTransUpChunk(const float* xRow, const float* sc, const float* of, const half* Wg,
                               half* xLn, P16* gated, size_t r, int I) {
  constexpr size_t smem = triInGemmSmem();
  const unsigned lnBlk = (unsigned)((r + 7) / 8);
#if LF_PAIR_FP16
  lnRowsVecK<C, half><<<lnBlk, 256, 0, STREAM>>>(reinterpret_cast<const half*>(xRow), xLn, r, sc, of);
#else
  lnRowsVecK<C, __nv_bfloat16><<<lnBlk, 256, 0, STREAM>>>(reinterpret_cast<const __nv_bfloat16*>(xRow), xLn, r, sc, of);
#endif
  const int nT = I >> 6;
  const size_t rowTiles = (r + 127) / 128;
  const dim3 grid = (rowTiles <= 65535) ? dim3((unsigned)nT, (unsigned)rowTiles) : dim3((unsigned)(rowTiles * (size_t)nT), 1u);
  static LF_TLS bool attr = false;
#if LF_PAIR_FP16
  if (!attr) { smemAttr((transUpGemm80K<C, half>), (int)smem); attr = true; }
  transUpGemm80K<C, half><<<grid, 128, smem, STREAM>>>(xLn, Wg, gated, r, I);
#else
  if (!attr) { smemAttr((transUpGemm80K<C, __nv_bfloat16>), (int)smem); attr = true; }
  transUpGemm80K<C, __nv_bfloat16><<<grid, 128, smem, STREAM>>>(xLn, Wg, gated, r, I);
#endif
}

// Wide pair transition (C in {320, 448} on all non-Hopper sm_80+; C in {384, 512} on <128 KB SMEM cards).
inline bool runTransition(const float* x, float* dst, size_t rows, int C, int I, const std::string& pre,
                          bool neverWhole, size_t rowsMost) {
#if LF_WIDEGEMM80
  if (!useTransition(C, I, rows)) return false;
  const half* Wg = transUpWeights(Wh(pre + ".transition1"), C, I);
  // Budget accounts for BOTH gated [r, I] and xLn [r, C] (C = I/4 -> +25% of gated).
  const size_t full = std::min<size_t>(std::max(rows, rowsMost) * (size_t)(I + C), (size_t)1 << 29);
  const size_t budget = (!neverWhole && !shortPair(rows, C) && lever(rowsMost ? "tr.upWhole.msa" : "tr.upWhole", full * 2, {"tr.gated", "tr.gatedbf", "tr.wg80ln"}))
                      ? full : CHUNK / 2;
  const size_t rowsPer = std::max<size_t>(128, (budget / (size_t)(I + C)) / 128 * 128);
  const size_t allocRows = std::min(rowsPer, rows);
  P16* gated = scratch<P16>("tr.gatedbf", allocRows * (size_t)I);
  half* xLn = scratch<half>("tr.wg80ln", allocRows * (size_t)C);
  const float* sc = W(pre + ".inputLayerNormScale");
  const float* of = W(pre + ".inputLayerNormOffset");
  for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
    const size_t r = std::min(rowsPer, rows - r0);
    const float* xRow = pairRow(x, r0, C);
    if (C == 320)      launchTransUpChunk<320>(xRow, sc, of, Wg, xLn, gated, r, I);
    else if (C == 384) launchTransUpChunk<384>(xRow, sc, of, Wg, xLn, gated, r, I);
    else if (C == 448) launchTransUpChunk<448>(xRow, sc, of, Wg, xLn, gated, r, I);
    else               launchTransUpChunk<512>(xRow, sc, of, Wg, xLn, gated, r, I);
    linear<P16, P16>(gated, reinterpret_cast<P16*>(pairRow(dst, r0, C)), r, I, C, pre + ".transition2", false, 1.f);
  }
  return true;
#else
  (void)x; (void)dst; (void)rows; (void)C; (void)I; (void)pre; (void)neverWhole; (void)rowsMost;
  return false;
#endif
}

template <int C, bool TR>
inline void launchLnPlane(const float* pair, half* out, int n, int np, const float* sc, const float* of,
                          size_t qBase, size_t cnt, int rmI0, int rmJ, int rmJ0) {
  const unsigned nb = (unsigned)((cnt + 7) / 8);
#if LF_PAIR_FP16
  lnPlaneRectK<C, half, TR><<<nb, 256, 0, STREAM>>>(reinterpret_cast<const half*>(pair), out, n, np, sc, of, qBase, cnt, rmI0, rmJ, rmJ0);
#else
  lnPlaneRectK<C, __nv_bfloat16, TR><<<nb, 256, 0, STREAM>>>(reinterpret_cast<const __nv_bfloat16*>(pair), out, n, np, sc, of, qBase, cnt, rmI0, rmJ, rmJ0);
#endif
}

template <class TA>
inline bool canRunBlocked(int C, int K) {
#if LF_WIDEGEMM80
  if (!PAIR16 || !eligibleCard()) return false;
  if (C != 320 && C != 384 && C != 448 && C != 512) return false;
  if (K <= 0 || K > C || (K & 63) != 0) return false;
  if constexpr (sizeof(TA) == 1) { if (!fp8Tensor()) return false; }
  return true;
#else
  (void)C; (void)K; return false;
#endif
}

template <int C, class TA, bool TR>
inline void launchBlocked(const float* pair, const float* mask, const float* sc, const float* of,
                          const half* Wt, half* xLn, TA* dst, half* t2,
                          int n, int np, int fullAb1, int liveAb1, int nT, size_t planeCs,
                          size_t qBase, size_t cnt, int rmI0, int rmJ, int rmJ0, size_t rmSize) {
  constexpr size_t smem = triInGemmSmem();
  launchLnPlane<C, TR>(pair, xLn, n, np, sc, of, qBase, cnt, rmI0, rmJ, rmJ0);
  const size_t rowTiles = (cnt + 127) / 128;
  const dim3 grid = (rowTiles <= 65535) ? dim3((unsigned)nT, (unsigned)rowTiles) : dim3((unsigned)(rowTiles * (size_t)nT), 1u);
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((triInBlockedGemm80K<C, TA, TR>), (int)smem); attr = true; }
  triInBlockedGemm80K<C, TA, TR><<<grid, 128, smem, STREAM>>>(
      xLn, mask, Wt, dst, t2, n, np, fullAb1, liveAb1, nT, planeCs, qBase, cnt, rmI0, rmJ, rmJ0, rmSize);
}

// Compute whole b operand (K live planes) in chunks of <= chunkRows (aligned to 16 so uint4 stores are 16B-aligned).
template <int C, class TA>
inline void runBlockedB(const float* pair, const float* mask, const float* sc, const float* of,
                        const half* wBlk, half* xLn, size_t chunkRows, TA* b, int n, int np, size_t cs, bool tr, int K = C) {
  const int fullAb1 = C >> 6, liveAb1 = K >> 6;
  const size_t step = (chunkRows >= cs) ? cs : ((chunkRows >= 128) ? (chunkRows / 128 * 128) : (chunkRows >= 16 ? (chunkRows / 16 * 16) : std::max<size_t>(1, chunkRows)));
  for (size_t q0 = 0; q0 < cs; q0 += step) {
    const size_t cnt = std::min(step, cs - q0);
    if (tr) launchBlocked<C, TA, true>(pair, mask, sc, of, wBlk, xLn, b, nullptr, n, np, fullAb1, liveAb1, liveAb1, cs, q0, cnt, 0, 0, 0, 0);
    else    launchBlocked<C, TA, false>(pair, mask, sc, of, wBlk, xLn, b, nullptr, n, np, fullAb1, liveAb1, liveAb1, cs, q0, cnt, 0, 0, 0, 0);
  }
}

// Compute a (K live planes) and t2 (all C channels) for a RectMap block, reusing prod as chunked xLn (<= xLnRows).
template <int C, class TA>
inline void runBlockedAT2(const float* pair, const float* mask, const float* sc, const float* of,
                          const half* wBlk, half* xLn, size_t xLnRows, TA* a, half* t2, int n, int np, bool tr,
                          int rmI0, int rmJ, int rmJ0, size_t rmSize, int K = C) {
  const int fullAb1 = C >> 6, liveAb1 = K >> 6, nT2 = (C + 127) >> 7;
  const half* wAT2 = wBlk + (size_t)fullAb1 * (size_t)C * 128;
  const size_t step = (xLnRows >= rmSize) ? rmSize : ((xLnRows >= 128) ? (xLnRows / 128 * 128) : (xLnRows >= 16 ? (xLnRows / 16 * 16) : std::max<size_t>(1, xLnRows)));
  for (size_t q0 = 0; q0 < rmSize; q0 += step) {
    const size_t cnt = std::min(step, rmSize - q0);
    if (tr) launchBlocked<C, TA, true>(pair, mask, sc, of, wAT2, xLn, a, t2, n, np, fullAb1, liveAb1, liveAb1 + nT2, rmSize, q0, cnt, rmI0, rmJ, rmJ0, rmSize);
    else    launchBlocked<C, TA, false>(pair, mask, sc, of, wAT2, xLn, a, t2, n, np, fullAb1, liveAb1, liveAb1 + nT2, rmSize, q0, cnt, rmI0, rmJ, rmJ0, rmSize);
  }
}
#endif  // LF_WIDEGEMM80_HOST_ONLY_TEST

}  // namespace widegemm80
