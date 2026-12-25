// atom80.cuh - fused cross-architecture (sm_80+) atom-block QKV & FFN kernels on mma.sync:
//   1. atomQkvLn80K<PRE_NORMED, RAW>: coalesced 8-warp AdaLN (with optional deferred residual/mask fold)
//      + double-buffered 4-matrix [Wq, Wg, Wk, Wv] GEMM producing qg/kv [A, 256] f16 in 42 KB SMEM
//      (0 B stack/spills across sm_75..sm_120, 3 blk/SM on A100/A30, 2 blk/SM on 100 KB cards).
//   2. atomFfnLn80K<UP, HAS_TR2, NO_RES, RAW, SACT>: optional Transition2 (gathered @ W_tr2) + coalesced
//      8-warp gatedAddAdaLn + 4x2 Split-N Up/SwiGLU (+ Boltz-2 UP gate) + register-partner exchange
//      (overlaid on dead W1a stage) + Down + folded residual/postMask/act16Out epilogue in ONE kernel.
//      Fits 48 KB SMEM (!UP, !SACT -> 2 blk/SM = 16 warps/SM on 100 KB cards) and 80 KB SMEM
//      (!UP, SACT -> 2 blk/SM = 16 warps/SM on A100/A30 with zero intermediate act HBM traffic).
//      Setting *didFold = true also unlocks DEC_FUSE_LN (eulerMaskLnStepK) on sm_80+.
//   Toggleable via -DLF_ATOM80=0.
#pragma once
#include <map>
#include <set>
#include <tuple>

#ifndef LF_ATOM80
#define LF_ATOM80 1
#endif

namespace atom80 {

static constexpr int QKV80_SMEM = 32768 + 8 * 16 * 40 * 2; // 43,008 B (42.0 KB)

template <bool UP, bool HAS_TR2, bool NO_RES, bool SACT>
__host__ __device__ constexpr int ffn80Smem() {
  constexpr int prefix = (SACT && !NO_RES) ? 32768 : ((NO_RES && HAS_TR2) ? 16384 : 0);
  constexpr int stages = UP ? 32768 : 49152;
  constexpr int epilog = 8 * 16 * 68 * 4; // 34,816 B
  constexpr int work = stages > epilog ? stages : epilog;
  return prefix + work;
}

__device__ __forceinline__ int xSw128(int r, int c) {
  return r * 128 + (c ^ ((r & 7) << 3));
}
__device__ __forceinline__ float4 u2f4(uint2 u) {
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ uint2 f4u2(float a, float b, float c, float d) {
  const __half2 h0 = __floats2half2_rn(a, b), h1 = __floats2half2_rn(c, d);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}
__device__ __forceinline__ float4 ld4h(const half* p) {
  return u2f4(__ldg(reinterpret_cast<const uint2*>(p)));
}
template <bool RAW>
__device__ __forceinline__ float adaEps() { return RAW ? 0.1f : 1e-5f; }

// Pack W_q, W_g, W_k, W_v [128 K][128 N] -> [8 chunks][2 sides][128 K][32 N]
// ch=0..3: side 0 = Wq[:, ch*32..+31], side 1 = Wk[:, ch*32..+31]
// ch=4..7: side 0 = Wg[:, (ch-4)*32..+31], side 1 = Wv[:, (ch-4)*32..+31]
__global__ void packAtomQkv80K(const half* __restrict__ wq, const half* __restrict__ wg,
                               const half* __restrict__ wk, const half* __restrict__ wv,
                               half* __restrict__ out) {
  const size_t e8 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e8 >= 8192) return;
  const int ch = (int)(e8 >> 10);
  const int loc = (int)(e8 & 1023);
  const int side = loc >> 9;
  const int rem = loc & 511;
  const int k = rem >> 2;
  const int c = (rem & 3) * 8;
  const int part = ch >> 2;
  const int col = ((ch & 3) << 5) + c;
  const half* src = (side == 0) ? (part == 0 ? wq : wg) : (part == 0 ? wk : wv);
  reinterpret_cast<uint4*>(out)[e8] = *reinterpret_cast<const uint4*>(src + (size_t)k * 128 + col);
}

template <bool PRE_NORMED, bool RAW>
__global__ void __launch_bounds__(256, fitBlocks(3, QKV80_SMEM))
atomQkvLn80K(float* __restrict__ act, const half* __restrict__ prevY, const float* __restrict__ prevGate,
             const half* __restrict__ prevAtt, const float* __restrict__ prevAttGate,
             const float* __restrict__ prevMask,
             const float* __restrict__ qScale, const float* __restrict__ qShift,
             const float* __restrict__ kScale, const float* __restrict__ kShift,
             const half* __restrict__ xqIn, const half* __restrict__ xkIn,
             const half* __restrict__ wQkv,
             half* __restrict__ qg, half* __restrict__ kv,
             int A, int q1) {
  extern __shared__ __align__(16) uint8_t smem[];
  half* sXq = reinterpret_cast<half*>(smem);
  half* sXk = sXq + 64 * 128;
  half* sOutAll = reinterpret_cast<half*>(smem + 32768);

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int row0 = (int)blockIdx.x * 64;
  const int c4 = lane << 2;

  // Phase 1: 8 warps x 8 rows/warp (1 warp per row, coalesced float4 / uint2)
  PDL_WAIT();
  PDL_TRIGGER();
  if constexpr (PRE_NORMED) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int srow = warp * 8 + i;
      const int row = row0 + srow;
      uint2 uq = make_uint2(0u, 0u), uk = make_uint2(0u, 0u);
      if (row < A) {
        uq = __ldg(reinterpret_cast<const uint2*>(xqIn + (size_t)row * 128 + c4));
        uk = __ldg(reinterpret_cast<const uint2*>(xkIn + (size_t)row * 128 + c4));
      }
      *reinterpret_cast<uint2*>(sXq + xSw128(srow, c4)) = uq;
      *reinterpret_cast<uint2*>(sXk + xSw128(srow, c4)) = uk;
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int srow = warp * 8 + i;
      const int row = row0 + srow;
      uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
      if (row < A) {
        const int pr = (row < q1) ? row : (int)((unsigned)row % (unsigned)q1);
        float4 v = *reinterpret_cast<const float4*>(act + (size_t)row * 128 + c4);
        if (prevAtt) {
          const float4 ya = ld4h(prevAtt + (size_t)row * 128 + c4);
          const float4 ga = __ldg(reinterpret_cast<const float4*>(prevAttGate + (size_t)pr * 128 + c4));
          v.x += ya.x * ga.x; v.y += ya.y * ga.y; v.z += ya.z * ga.z; v.w += ya.w * ga.w;
        }
        if (prevY) {
          const float4 yy = ld4h(prevY + (size_t)row * 128 + c4);
          const float4 gy = __ldg(reinterpret_cast<const float4*>(prevGate + (size_t)pr * 128 + c4));
          v.x += yy.x * gy.x; v.y += yy.y * gy.y; v.z += yy.z * gy.z; v.w += yy.w * gy.w;
        }
        if (prevAtt || prevY) {
          if (prevMask) {
            const float m = __ldg(prevMask + pr);
            v.x *= m; v.y *= m; v.z *= m; v.w *= m;
          }
          *reinterpret_cast<float4*>(act + (size_t)row * 128 + c4) = v;
        }
        float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
        const float mean = sum * (1.f / 128.f);
        const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
        float qv = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
        for (int o = 16; o; o >>= 1) qv += __shfl_xor_sync(~0u, qv, o);
        const float inv = rsqrtf(qv * (1.f / 128.f) + adaEps<RAW>());
        const float n0 = d0 * inv, n1 = d1 * inv, n2 = d2 * inv, n3 = d3 * inv;
        const float4 qs = __ldg(reinterpret_cast<const float4*>(qScale + (size_t)pr * 128 + c4));
        const float4 qh = __ldg(reinterpret_cast<const float4*>(qShift + (size_t)pr * 128 + c4));
        hq = f4u2(qs.x * n0 + qh.x, qs.y * n1 + qh.y, qs.z * n2 + qh.z, qs.w * n3 + qh.w);
        const float4 ks = __ldg(reinterpret_cast<const float4*>(kScale + (size_t)pr * 128 + c4));
        const float4 kh = __ldg(reinterpret_cast<const float4*>(kShift + (size_t)pr * 128 + c4));
        hk = f4u2(ks.x * n0 + kh.x, ks.y * n1 + kh.y, ks.z * n2 + kh.z, ks.w * n3 + kh.w);
      }
      *reinterpret_cast<uint2*>(sXq + xSw128(srow, c4)) = hq;
      *reinterpret_cast<uint2*>(sXk + xSw128(srow, c4)) = hk;
    }
  }
  __syncthreads();

  // Phase 2: Load each warp's 16x128 A-fragments into registers, freeing all 32 KB of sXq+sXk.
  const int side = warp >> 2;
  const int mw = warp & 3;
  const half* myX = side ? sXk : sXq;
  uint32_t xa[8][4];
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    ldsm4(xa[ks], myX + xSw128(mw * 16 + (lane & 15), ks * 16 + ((lane >> 4) << 3)));
  }
  __syncthreads();

  // Phase 3: Double-buffered GEMM over 8 chunks of 32 output columns (sW[2][2][128*32] overlaid on smem[0..32KB)).
  auto sW = [&](int st, int sd) -> half* { return reinterpret_cast<half*>(smem) + (st * 2 + sd) * (128 * 32); };
  auto issue = [&](int ch, int st) {
    const half* srcBase = wQkv + (size_t)ch * 8192;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = it * 256 + tid;
      const int sd = idx >> 9, rem = idx & 511;
      const int k = rem >> 2, c = (rem & 3) * 8;
      cpAsync16(sW(st, sd) + stageSw<32>(k, c), srcBase + (size_t)idx * 8, true);
    }
    cpCommit();
  };

  issue(0, 0);
  issue(1, 1);

  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl8 = (lane >> 4) * 8;
  half* myOut = sOutAll + warp * 16 * 40;
  half* dstBase = side ? kv : qg;
  const int rl0 = lane >> 2;
  const int col8 = (lane & 3) * 8;

#pragma unroll 1
  for (int ch = 0; ch < 8; ++ch) {
    const int st = ch & 1;
    if (ch < 7) cpWait<1>(); else cpWait<0>();
    __syncthreads();
    const half* wSide = sW(st, side);
    float acc[4][4] = {};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t kb[4];
      ldsm4t(kb, wSide + stageSw<32>(ks * 16 + kl, cl8));
      mma16816(acc[0], xa[ks], kb[0], kb[1]);
      mma16816(acc[1], xa[ks], kb[2], kb[3]);
      ldsm4t(kb, wSide + stageSw<32>(ks * 16 + kl, 16 + cl8));
      mma16816(acc[2], xa[ks], kb[0], kb[1]);
      mma16816(acc[3], xa[ks], kb[2], kb[3]);
    }
    if (ch + 2 < 8) {
      __syncthreads();
      issue(ch + 2, st);
    }
    // Coalesced 64-byte uint4 store through per-warp 16x40 half staging buffer (80 B/row, 16B aligned, 0 bank conflicts).
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c2 = nt * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(myOut + g * 40 + c2)       = pack2(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<uint32_t*>(myOut + (g + 8) * 40 + c2) = pack2(acc[nt][2], acc[nt][3]);
    }
    __syncwarp();
    const int outOff = ch * 32 + col8;
    const int rA = row0 + mw * 16 + rl0;
    const int rB = rA + 8;
    if (rA < A) *reinterpret_cast<uint4*>(dstBase + (size_t)rA * 256 + outOff) = *reinterpret_cast<const uint4*>(myOut + rl0 * 40 + col8);
    if (rB < A) *reinterpret_cast<uint4*>(dstBase + (size_t)rB * 256 + outOff) = *reinterpret_cast<const uint4*>(myOut + (rl0 + 8) * 40 + col8);
    __syncwarp();
  }
}

template <bool UP, bool HAS_TR2, bool NO_RES, bool RAW, bool SACT>
__global__ void __launch_bounds__(256, fitBlocks(2, ffn80Smem<UP, HAS_TR2, NO_RES, SACT>()))
atomFfnLn80K(float* __restrict__ act, const half* __restrict__ y,
             const float* __restrict__ gate, const float* __restrict__ scale, const float* __restrict__ shift,
             const half* __restrict__ wTr2, const half* __restrict__ w1t, const half* __restrict__ w2,
             half* __restrict__ out, half* __restrict__ attOut,
             const float* __restrict__ tg, const float* __restrict__ postMask,
             half* __restrict__ act16Out,
             int A, int q1, int I, int roundOut) {
  static_assert(!(SACT && NO_RES), "SACT only for !NO_RES");
  constexpr int NC = UP ? 16 : 32;
  constexpr int WORK_OFF = SACT ? 32768 : ((NO_RES && HAS_TR2) ? 16384 : 0);
  constexpr int STG_B = UP ? 16384 : 24576;

  extern __shared__ __align__(16) uint8_t smem[];
  float* sAct = SACT ? reinterpret_cast<float*>(smem) : nullptr;
  uint8_t* work = smem + WORK_OFF;
  half* sX = reinterpret_cast<half*>(work);
  half* sAtt = (NO_RES && HAS_TR2) ? reinterpret_cast<half*>(smem) : (sX + 64 * 128);

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int mw = warp >> 1, nw = warp & 1;
  const int row0 = (int)blockIdx.x * 64;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl8 = (lane >> 4) * 8;
  const int c4 = lane << 2;

  PDL_WAIT();
  PDL_TRIGGER();

  // Phase 1 (optional): Transition2 = y [64, 128] @ wTr2 [128, 128] -> sAtt [64, 128]
  if constexpr (HAS_TR2) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int piece = it * 256 + tid;
      const int r = piece >> 4, c = (piece & 15) * 8, row = row0 + r;
      cpAsync16(sX + xSw128(r, c), y + (size_t)(row < A ? row : 0) * 128 + c, row < A);
    }
    cpCommit();
    cpWait<0>();
    __syncthreads();
    uint32_t ga[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      ldsm4(ga[ks], sX + xSw128(mw * 16 + (lane & 15), ks * 16 + ((lane >> 4) << 3)));
    }
    __syncthreads();

    half* sW0 = reinterpret_cast<half*>(work);
    half* sW1 = sW0 + 64 * 128;
    auto loadTr2 = [&](half* dst, int kBase) {
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = it * 256 + tid;
        const int k = idx >> 4, c = (idx & 15) * 8;
        cpAsync16(dst + w2Sw<128>(k, c), wTr2 + (size_t)(kBase + k) * 128 + c, true);
      }
      cpCommit();
    };
    loadTr2(sW0, 0);
    loadTr2(sW1, 64);

    float att[8][4] = {};
    const int nCol = nw * 64;
    cpWait<1>();
    __syncthreads();
    {
      uint32_t wb[2][4];
      ldsm4t(wb[0], sW0 + w2Sw<128>(kl, nCol + cl8));
#pragma unroll
      for (int step = 0; step < 16; ++step) {
        const int cur = step & 1, ks = step >> 2, e2 = step & 3;
        if (step + 1 < 16) {
          const int nks = (step + 1) >> 2, ne2 = (step + 1) & 3;
          ldsm4t(wb[cur ^ 1], sW0 + w2Sw<128>(nks * 16 + kl, nCol + ne2 * 16 + cl8));
        }
        mma16816(att[2 * e2],     ga[ks], wb[cur][0], wb[cur][1]);
        mma16816(att[2 * e2 + 1], ga[ks], wb[cur][2], wb[cur][3]);
      }
    }
    cpWait<0>();
    __syncthreads();
    {
      uint32_t wb[2][4];
      ldsm4t(wb[0], sW1 + w2Sw<128>(kl, nCol + cl8));
#pragma unroll
      for (int step = 0; step < 16; ++step) {
        const int cur = step & 1, ks = 4 + (step >> 2), e2 = step & 3;
        if (step + 1 < 16) {
          const int nks = (step + 1) >> 2, ne2 = (step + 1) & 3;
          ldsm4t(wb[cur ^ 1], sW1 + w2Sw<128>(nks * 16 + kl, nCol + ne2 * 16 + cl8));
        }
        mma16816(att[2 * e2],     ga[ks], wb[cur][0], wb[cur][1]);
        mma16816(att[2 * e2 + 1], ga[ks], wb[cur][2], wb[cur][3]);
      }
    }
    __syncthreads();
    const int rA = mw * 16 + g, rB = rA + 8;
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      const int c2 = nCol + et * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(sAtt + xSw128(rA, c2)) = pack2(att[et][0], att[et][1]);
      *reinterpret_cast<uint32_t*>(sAtt + xSw128(rB, c2)) = pack2(att[et][2], att[et][3]);
    }
    __syncthreads();
  }

  // Phase 2: gatedAddAdaLn (8 warps x 8 rows/warp, 1 warp/row coalesced float4) -> tn in sX
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int srow = warp * 8 + i;
    const int row = row0 + srow;
    uint2 htn = make_uint2(0u, 0u);
    if (row < A) {
      const int pr = (row < q1) ? row : (int)((unsigned)row % (unsigned)q1);
      float4 v = *reinterpret_cast<const float4*>(act + (size_t)row * 128 + c4);
      if constexpr (NO_RES) {
        if constexpr (HAS_TR2) {
          if (attOut) *reinterpret_cast<uint2*>(attOut + (size_t)row * 128 + c4) = *reinterpret_cast<const uint2*>(sAtt + xSw128(srow, c4));
        }
      } else {
        const uint2 ay = HAS_TR2 ? *reinterpret_cast<const uint2*>(sAtt + xSw128(srow, c4))
                                 : __ldg(reinterpret_cast<const uint2*>(y + (size_t)row * 128 + c4));
        const float4 dv = u2f4(ay);
        const float4 gv = __ldg(reinterpret_cast<const float4*>(gate + (size_t)pr * 128 + c4));
        v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
        if constexpr (SACT) {
          *reinterpret_cast<float4*>(sAct + (size_t)srow * 128 + c4) = v;
        } else {
          *reinterpret_cast<float4*>(act + (size_t)row * 128 + c4) = v;
        }
      }
      float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / 128.f);
      const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
      float qv = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
      for (int o = 16; o; o >>= 1) qv += __shfl_xor_sync(~0u, qv, o);
      const float inv = rsqrtf(qv * (1.f / 128.f) + adaEps<RAW>());
      const float4 sc = __ldg(reinterpret_cast<const float4*>(scale + (size_t)pr * 128 + c4));
      const float4 sh = __ldg(reinterpret_cast<const float4*>(shift + (size_t)pr * 128 + c4));
      htn = f4u2(sc.x * (d0 * inv) + sh.x, sc.y * (d1 * inv) + sh.y, sc.z * (d2 * inv) + sh.z, sc.w * (d3 * inv) + sh.w);
    }
    *reinterpret_cast<uint2*>(sX + xSw128(srow, c4)) = htn;
  }
  __syncthreads();

  // Load tn into registers xa[8][4] -> frees all of work[]
  uint32_t xa[8][4];
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    ldsm4(xa[ks], sX + xSw128(mw * 16 + (lane & 15), ks * 16 + ((lane >> 4) << 3)));
  }
  __syncthreads();

  // Phase 3: Double-buffered FFN (Up + SwiGLU + sExch + Down) overlaid on work[]
  auto W1a = [&](int st) -> half* { return reinterpret_cast<half*>(work + st * STG_B); };
  auto W1b = [&](int st) -> half* { return W1a(st) + 128 * NC; };
  auto W1u = [&](int st) -> half* { return W1b(st) + 128 * NC; };
  auto W2s = [&](int st) -> half* { return W1b(st) + (UP ? 2 : 1) * 128 * NC; };

  const int chunks = I / NC;
  auto issue = [&](int j, int st) {
    half *a = W1a(st), *b = W1b(st), *u = W1u(st), *w2p = W2s(st);
    const size_t base1 = (size_t)j * 128 * NC;
    const size_t base2 = (size_t)j * NC * 128;
    if constexpr (UP) {
      const int k1 = tid >> 1, c1 = (tid & 1) * 8;
      const int sw1 = stageSw<16>(k1, c1);
      const size_t so = (size_t)tid * 8;
      cpAsync16(a + sw1, w1t + base1 + so, true);
      cpAsync16(b + sw1, w1t + (size_t)128 * I + base1 + so, true);
      cpAsync16(u + sw1, w1t + (size_t)2 * 128 * I + base1 + so, true);
      const int k2 = tid >> 4, c2 = (tid & 15) * 8;
      cpAsync16(w2p + w2Sw<128>(k2, c2), w2 + base2 + so, true);
    } else {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int idx = q * 256 + tid;
        const size_t so = (size_t)idx * 8;
        const int k1 = idx >> 2, c1 = (idx & 3) * 8;
        const int sw1 = stageSw<32>(k1, c1);
        cpAsync16(a + sw1, w1t + base1 + so, true);
        cpAsync16(b + sw1, w1t + (size_t)128 * I + base1 + so, true);
        const int k2 = idx >> 4, c2 = (idx & 15) * 8;
        cpAsync16(w2p + w2Sw<128>(k2, c2), w2 + base2 + so, true);
      }
    }
    cpCommit();
  };

  issue(0, 0);
  if (chunks > 1) issue(1, 1);

  float acc[8][4] = {};
  const int nCol = nw * 64;

  for (int j = 0; j < chunks; ++j) {
    const int st = j & 1;
    if (j + 1 < chunks) cpWait<1>(); else cpWait<0>();
    __syncthreads();
    half *a = W1a(st), *b = W1b(st), *u = W1u(st), *w2p = W2s(st);

    if constexpr (UP) {
      float ha[4] = {}, hb[4] = {}, hu[4] = {};
      uint32_t fa[2][4], fb[2][4], fu[2][4];
      ldsm4t(fa[0], a + stageSw<16>(kl, cl8));
      ldsm4t(fb[0], b + stageSw<16>(kl, cl8));
      ldsm4t(fu[0], u + stageSw<16>(kl, cl8));
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < 8) {
          ldsm4t(fa[cur ^ 1], a + stageSw<16>((ks + 1) * 16 + kl, cl8));
          ldsm4t(fb[cur ^ 1], b + stageSw<16>((ks + 1) * 16 + kl, cl8));
          ldsm4t(fu[cur ^ 1], u + stageSw<16>((ks + 1) * 16 + kl, cl8));
        }
        const uint32_t fa0 = nw ? fa[cur][2] : fa[cur][0], fa1 = nw ? fa[cur][3] : fa[cur][1];
        const uint32_t fb0 = nw ? fb[cur][2] : fb[cur][0], fb1 = nw ? fb[cur][3] : fb[cur][1];
        const uint32_t fu0 = nw ? fu[cur][2] : fu[cur][0], fu1 = nw ? fu[cur][3] : fu[cur][1];
        mma16816(ha, xa[ks], fa0, fa1);
        mma16816(hb, xa[ks], fb0, fb1);
        mma16816(hu, xa[ks], fu0, fu1);
      }
      auto gt = [&](int e) { const float v = ha[e]; return v * sigmH(v) * hb[e] * hu[e]; };
      const uint32_t p0 = pack2(gt(0), gt(1)), p1 = pack2(gt(2), gt(3));
      __syncthreads();
      uint32_t* exch = reinterpret_cast<uint32_t*>(a);
      exch[((mw * 2 + nw) * 2 + 0) * 32 + lane] = p0;
      exch[((mw * 2 + nw) * 2 + 1) * 32 + lane] = p1;
      __syncthreads();
      uint32_t pa[4];
      pa[0] = (nw == 0) ? p0 : exch[((mw * 2 + 0) * 2 + 0) * 32 + lane];
      pa[1] = (nw == 0) ? p1 : exch[((mw * 2 + 0) * 2 + 1) * 32 + lane];
      pa[2] = (nw == 1) ? p0 : exch[((mw * 2 + 1) * 2 + 0) * 32 + lane];
      pa[3] = (nw == 1) ? p1 : exch[((mw * 2 + 1) * 2 + 1) * 32 + lane];
      uint32_t vb[2][4];
      ldsm4t(vb[0], w2p + w2Sw<128>(kl, nCol + cl8));
#pragma unroll
      for (int e2 = 0; e2 < 4; ++e2) {
        const int cur = e2 & 1;
        if (e2 + 1 < 4) ldsm4t(vb[cur ^ 1], w2p + w2Sw<128>(kl, nCol + (e2 + 1) * 16 + cl8));
        mma16816(acc[2 * e2],     pa, vb[cur][0], vb[cur][1]);
        mma16816(acc[2 * e2 + 1], pa, vb[cur][2], vb[cur][3]);
      }
    } else {
      float ha[2][4] = {}, hb[2][4] = {};
      uint32_t fa[2][4], fb[2][4];
      const int upCol = nw * 16;
      ldsm4t(fa[0], a + stageSw<32>(kl, upCol + cl8));
      ldsm4t(fb[0], b + stageSw<32>(kl, upCol + cl8));
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < 8) {
          ldsm4t(fa[cur ^ 1], a + stageSw<32>((ks + 1) * 16 + kl, upCol + cl8));
          ldsm4t(fb[cur ^ 1], b + stageSw<32>((ks + 1) * 16 + kl, upCol + cl8));
        }
        mma16816(ha[0], xa[ks], fa[cur][0], fa[cur][1]);
        mma16816(ha[1], xa[ks], fa[cur][2], fa[cur][3]);
        mma16816(hb[0], xa[ks], fb[cur][0], fb[cur][1]);
        mma16816(hb[1], xa[ks], fb[cur][2], fb[cur][3]);
      }
      auto gt = [&](int nt, int e) { const float v = ha[nt][e]; return v * sigmH(v) * hb[nt][e]; };
      const uint32_t pm[4] = { pack2(gt(0, 0), gt(0, 1)), pack2(gt(0, 2), gt(0, 3)),
                               pack2(gt(1, 0), gt(1, 1)), pack2(gt(1, 2), gt(1, 3)) };
      __syncthreads();
      uint32_t* exch = reinterpret_cast<uint32_t*>(a);
#pragma unroll
      for (int r = 0; r < 4; ++r) exch[((mw * 2 + nw) * 4 + r) * 32 + lane] = pm[r];
      __syncthreads();
      uint32_t pa0[4], pa1[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        pa0[r] = (nw == 0) ? pm[r] : exch[((mw * 2 + 0) * 4 + r) * 32 + lane];
        pa1[r] = (nw == 1) ? pm[r] : exch[((mw * 2 + 1) * 4 + r) * 32 + lane];
      }
      uint32_t vb[2][4];
      ldsm4t(vb[0], w2p + w2Sw<128>(kl, nCol + cl8));
#pragma unroll
      for (int step = 0; step < 8; ++step) {
        const int cur = step & 1, t = step >> 2, e2 = step & 3;
        if (step + 1 < 8) {
          const int nt = (step + 1) >> 2, ne2 = (step + 1) & 3;
          ldsm4t(vb[cur ^ 1], w2p + w2Sw<128>(nt * 16 + kl, nCol + ne2 * 16 + cl8));
        }
        const uint32_t* pa = (t == 0) ? pa0 : pa1;
        mma16816(acc[2 * e2],     pa, vb[cur][0], vb[cur][1]);
        mma16816(acc[2 * e2 + 1], pa, vb[cur][2], vb[cur][3]);
      }
    }
    if (j + 2 < chunks) {
      __syncthreads();
      issue(j + 2, st);
    }
  }

  // Phase 4: Coalesced epilogue through Ys [8 warps][16 x 68 floats] = 34,816 B overlaid on work[]
  __syncthreads();
  float* Yw = reinterpret_cast<float*>(work) + warp * 16 * 68;
#pragma unroll
  for (int et = 0; et < 8; ++et) {
    const int c8 = et * 8 + tig * 2;
    *reinterpret_cast<float2*>(Yw + g * 68 + c8)       = make_float2(acc[et][0], acc[et][1]);
    *reinterpret_cast<float2*>(Yw + (g + 8) * 68 + c8) = make_float2(acc[et][2], acc[et][3]);
  }
  __syncwarp();
  const int rl0 = lane >> 4;
  const int cl = (lane & 15) * 4;
  const int c = nCol + cl;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int lr = rl0 + i * 2;
    const int srow = mw * 16 + lr;
    const int row = row0 + srow;
    if (row >= A) continue;
    float4 a4 = *reinterpret_cast<const float4*>(Yw + lr * 68 + cl);
    if (out) {
      *reinterpret_cast<uint2*>(out + (size_t)row * 128 + c) = f4u2(a4.x, a4.y, a4.z, a4.w);
    } else {
      const int pr = (row < q1) ? row : (int)((unsigned)row % (unsigned)q1);
      float4 xv;
      if constexpr (SACT) {
        xv = *reinterpret_cast<const float4*>(sAct + (size_t)srow * 128 + c);
      } else {
        xv = *reinterpret_cast<const float4*>(act + (size_t)row * 128 + c);
      }
      if constexpr (NO_RES) {
        const float4 gv = __ldg(reinterpret_cast<const float4*>(gate + (size_t)pr * 128 + c));
        const uint2 ay = HAS_TR2 ? *reinterpret_cast<const uint2*>(sAtt + xSw128(srow, c))
                                 : __ldg(reinterpret_cast<const uint2*>(y + (size_t)row * 128 + c));
        const float4 av = u2f4(ay);
        xv.x += av.x * gv.x; xv.y += av.y * gv.y; xv.z += av.z * gv.z; xv.w += av.w * gv.w;
      }
      const float4 tgv = __ldg(reinterpret_cast<const float4*>(tg + (size_t)pr * 128 + c));
      if (roundOut) {
        a4 = u2f4(f4u2(a4.x, a4.y, a4.z, a4.w));
      }
      xv.x += a4.x * tgv.x; xv.y += a4.y * tgv.y; xv.z += a4.z * tgv.z; xv.w += a4.w * tgv.w;
      if (postMask) {
        const float m = __ldg(postMask + pr);
        xv.x *= m; xv.y *= m; xv.z *= m; xv.w *= m;
      }
      *reinterpret_cast<float4*>(act + (size_t)row * 128 + c) = xv;
      if (act16Out) {
        *reinterpret_cast<uint2*>(act16Out + (size_t)row * 128 + c) = f4u2(xv.x, xv.y, xv.z, xv.w);
      }
    }
  }
}

// The cards these are for: sm_80 and up without Hopper's own kernels, and not a B200. Warm, 400 and 1,000 tokens, five models, the
// diffusion with them: A100 -1.0 to -3.4%, L40S -1.8 to -4.9%, RTX PRO 6000 -2.4 to -4.4%, B200 +0.1 to +5.0% (its atom kernels
// before them were fused already). Every card as far from --f32 with them as without.
inline bool onThisCard() { return !hopperKernels() && bf16Kernels() && ccMajor() >= 8 && ccMajor() != 10; }

inline bool useAggr16() {
#if !LF_ATOM80
  return false;
#else
  return onThisCard();
#endif
}

inline bool useQkvLn(int C, int Wd, size_t A, size_t q1, bool preNormed) {
#if !LF_ATOM80
  (void)C; (void)Wd; (void)A; (void)q1; (void)preNormed;
  return false;
#else
  if (!onThisCard()) return false;
  return C == 128 && Wd == 128 && q1 > 0 && (preNormed ? A >= 4096 : A >= 64) && fitsSmem(QKV80_SMEM);
#endif
}

inline bool useFfnLn(int C, int I, size_t A, size_t q1, bool up, bool hasTr2, bool noRes) {
#if !LF_ATOM80
  (void)C; (void)I; (void)A; (void)q1; (void)up; (void)hasTr2; (void)noRes;
  return false;
#else
  if (!onThisCard()) return false;
  if (C != 128 || q1 == 0 || A < 64) return false;
  const int nc = up ? 16 : 32;
  if (I < nc || (I % nc) != 0) return false;
  const int needSmem = noRes
      ? (hasTr2 ? (up ? ffn80Smem<true, true, true, false>() : ffn80Smem<false, true, true, false>())
                : (up ? ffn80Smem<true, false, true, false>() : ffn80Smem<false, false, true, false>()))
      : (up ? ffn80Smem<true, true, false, false>() : ffn80Smem<false, true, false, false>());
  return fitsSmem((size_t)needSmem);
#endif
}

inline const half* packQkvW(const half* wq, const half* wg, const half* wk, const half* wv, bool& fresh) {
  static LF_TLS std::map<std::tuple<const half*, const half*, const half*, const half*>, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) CK(cudaFreeAsync(kv.second, STREAM));
      cache.clear();
    });
    hooked = true;
  }
  const auto key = std::make_tuple(wq, wg, wk, wv);
  auto it = cache.find(key);
  if (it != cache.end()) { fresh = false; return it->second; }
  fresh = true;
  half* pw = poolAllocT<half>((size_t)4 * 128 * 128);
  packAtomQkv80K<<<32, 256, 0, STREAM>>>(wq, wg, wk, wv, pw);
  if (pdlOn()) pdlMarkPack();
  return cache[key] = pw;
}

template <bool PRE_NORMED, bool RAW>
inline void launchQkvLn(float* act, const half* prevY, const float* prevGate,
                        const half* prevAtt, const float* prevAttGate, const float* prevMask,
                        const float* qScale, const float* qShift, const float* kScale, const float* kShift,
                        const half* xqIn, const half* xkIn, const half* wQkv, half* qg, half* kv,
                        int A, int q1, bool fresh) {
  static LF_TLS bool attr = false;
  if (!attr) {
    smemAttr((atomQkvLn80K<PRE_NORMED, RAW>), QKV80_SMEM);
    attr = true;
  }
  const unsigned nb = (unsigned)((A + 63) / 64);
  if (!fresh && pdlOn()) {
    pdlLaunch(atomQkvLn80K<PRE_NORMED, RAW>, dim3(nb), dim3(256), (size_t)QKV80_SMEM,
              act, prevY, prevGate, prevAtt, prevAttGate, prevMask,
              qScale, qShift, kScale, kShift, xqIn, xkIn, wQkv, qg, kv, A, q1);
  } else {
    atomQkvLn80K<PRE_NORMED, RAW><<<nb, 256, QKV80_SMEM, STREAM>>>(
        act, prevY, prevGate, prevAtt, prevAttGate, prevMask,
        qScale, qShift, kScale, kShift, xqIn, xkIn, wQkv, qg, kv, A, q1);
  }
}

inline void runQkvLn(float* act, const half* prevY, const float* prevGate, const float* prevMask,
                     const float* qScale, const float* qShift, const float* kScale, const float* kShift,
                     const half* xqIn, const half* xkIn, half* qg, half* kv,
                     const half* wq, const half* wg, const half* wk, const half* wv,
                     int A, int q1, bool preNormed, bool raw,
                     const half* prevAtt = nullptr, const float* prevAttGate = nullptr) {
  bool fresh = false;
  const half* wQkv = packQkvW(wq, wg, wk, wv, fresh);
  if (preNormed) {
    launchQkvLn<true, false>(act, prevY, prevGate, prevAtt, prevAttGate, prevMask,
                             qScale, qShift, kScale, kShift, xqIn, xkIn, wQkv, qg, kv, A, q1, fresh);
  } else if (raw) {
    launchQkvLn<false, true>(act, prevY, prevGate, prevAtt, prevAttGate, prevMask,
                             qScale, qShift, kScale, kShift, xqIn, xkIn, wQkv, qg, kv, A, q1, fresh);
  } else {
    launchQkvLn<false, false>(act, prevY, prevGate, prevAtt, prevAttGate, prevMask,
                              qScale, qShift, kScale, kShift, xqIn, xkIn, wQkv, qg, kv, A, q1, fresh);
  }
}

template <bool UP, bool HAS_TR2, bool NO_RES, bool RAW, bool SACT>
inline void launchFfnLn(float* act, const half* y, const float* gate, const float* scale, const float* shift,
                        const half* wTr2, const half* w1t, const half* w2,
                        half* out, half* attOut, const float* tg, const float* postMask, half* act16Out,
                        int A, int q1, int I, int roundOut, bool fresh) {
  constexpr int SM = ffn80Smem<UP, HAS_TR2, NO_RES, SACT>();
  static LF_TLS bool attr = false;
  if (!attr) {
    smemAttr((atomFfnLn80K<UP, HAS_TR2, NO_RES, RAW, SACT>), SM);
    attr = true;
  }
  const unsigned nb = (unsigned)((A + 63) / 64);
  if (!fresh && pdlOn()) {
    pdlLaunch(atomFfnLn80K<UP, HAS_TR2, NO_RES, RAW, SACT>, dim3(nb), dim3(256), (size_t)SM,
              act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, roundOut);
  } else {
    atomFfnLn80K<UP, HAS_TR2, NO_RES, RAW, SACT><<<nb, 256, SM, STREAM>>>(
        act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, roundOut);
  }
}

inline void runFfnLn(float* act, const half* y, const float* gate, const float* scale, const float* shift,
                     half* out, const half* wTr2, const half* w1, const half* w2,
                     const float* tg, const float* postMask,
                     int A, int q1, int I, bool up, bool noRes, bool raw,
                     half* attOut = nullptr, bool roundOut = false, half* act16Out = nullptr) {
  static LF_TLS std::set<const half*> seenW1;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { seenW1.clear(); });
    hooked = true;
  }
  const bool fresh = seenW1.insert(w1).second;
  const half* w1t = up ? upW1Tiles(w1, 128, I, 16) : transitionW1Tiles<false>(w1, 128, I, 32);
  if (fresh && pdlOn()) pdlMarkPack();
  const bool hasTr2 = wTr2 != nullptr;
  const int ro = roundOut ? 1 : 0;

  if (noRes) {
    // NO_RES path (Chai-1 / RF3): SACT unused; UP always false here (guarded by caller)
    if (hasTr2) {
      if (raw) launchFfnLn<false, true, true, true, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
      else     launchFfnLn<false, true, true, false, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
    } else {
      if (raw) launchFfnLn<false, false, true, true, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
      else     launchFfnLn<false, false, true, false, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
    }
    return;
  }

  // Standard residual path: enable SACT when 2 CTAs/SM still fit (A100/A30 164 KB, B200 228 KB) and out == nullptr
  const bool useSact = (out == nullptr) && smHolds(2, (size_t)(up ? ffn80Smem<true, true, false, true>() : ffn80Smem<false, true, false, true>()));
  if (up) {
    if (hasTr2) {
      if (useSact) {
        if (raw) launchFfnLn<true, true, false, true, true>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
        else     launchFfnLn<true, true, false, false, true>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
      } else {
        if (raw) launchFfnLn<true, true, false, true, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
        else     launchFfnLn<true, true, false, false, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
      }
    } else {
      if (useSact) {
        if (raw) launchFfnLn<true, false, false, true, true>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
        else     launchFfnLn<true, false, false, false, true>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
      } else {
        if (raw) launchFfnLn<true, false, false, true, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
        else     launchFfnLn<true, false, false, false, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
      }
    }
  } else {
    if (hasTr2) {
      if (useSact) {
        if (raw) launchFfnLn<false, true, false, true, true>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
        else     launchFfnLn<false, true, false, false, true>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
      } else {
        if (raw) launchFfnLn<false, true, false, true, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
        else     launchFfnLn<false, true, false, false, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
      }
    } else {
      if (useSact) {
        if (raw) launchFfnLn<false, false, false, true, true>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
        else     launchFfnLn<false, false, false, false, true>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
      } else {
        if (raw) launchFfnLn<false, false, false, true, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
        else     launchFfnLn<false, false, false, false, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
      }
    }
  }
}

}  // namespace atom80
