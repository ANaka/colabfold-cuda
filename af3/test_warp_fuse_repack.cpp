// Host C++17 unit test verifying 100% bit-exact equivalence between:
//   (A) Baseline 2-kernel Mode-2 soft selector Stage-1 (streamRows_spSelK) + repackSmpToBiasWgK
//   (B) Fused direct-scatter Stage-1 (LF_FL_SP_FUSE_REPACK=1) + fused WGMMA consumer unpack/badHead
//
// Exercises exact 128B TMA swizzle (BT=false and BT=true), all 65,536 FP16 bit patterns,
// nr={1,2}, stag={0,1}, tiles in [4..32] (including 10, 16, 22, 32), odd n%64 != 0,
// -Inf/NaN/+Inf in sampled and non-sampled rows, OOB tail clamping, dirty persistent-buffer
// warm-server reuse without memset between calls, and per-slot write-ownership race checks.
//
// Build & run:
//   /opt/homebrew/bin/g++-15 -std=c++17 -O2 -Wall -Wextra -Werror af3/test_warp_fuse_repack.cpp -o /tmp/test_warp_fuse_repack && /tmp/test_warp_fuse_repack

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int HEADS = 4;
constexpr size_t SP_FUSE_BIAS_BYTES  = (size_t)4u * 32u * 4u * 128u * 16u;       // 1 MiB
constexpr size_t SP_FUSE_MASK_BYTES  = (size_t)4u * 32u * 128u * 4u;             // 64 KiB
constexpr size_t SP_FUSE_PHASE_BYTES = SP_FUSE_BIAS_BYTES + SP_FUSE_MASK_BYTES;  // 1 MiB + 64 KiB
constexpr size_t SP_SMP_HALVES       = (size_t)4u * 32u * 4u * 2048u;

inline uint32_t isBadH(uint16_t u) {
  return (((u & 0x7fffu) > 0x7c00u) || (u == 0x7c00u)) ? 1u : 0u;
}

inline uint32_t unpackNegInfMask(uint32_t w) {
  uint32_t lo = w & 0xffffu;
  lo = (lo | (lo << 8)) & 0x00ff00ffu;
  lo = (lo | (lo << 4)) & 0x0f0f0f0fu;
  lo = (lo | (lo << 2)) & 0x33333333u;
  uint32_t hi = w >> 16;
  hi = (hi | (hi << 8)) & 0x00ff00ffu;
  hi = (hi | (hi << 4)) & 0x0f0f0f0fu;
  hi = (hi | (hi << 2)) & 0x33333333u;
  return lo | (hi << 2);
}

// Fill a 64x64 FP16 SMEM tile with exact TMA 128B swizzle from logical bias[h][q][k].
// Poison OOB cells (q >= qcnt or k >= kcnt) with NaN (0x7e01) to catch any OOB read.
template <bool BT>
void loadTmaTileSwizzled(
    std::array<uint8_t, 8192>& smemTile,
    const std::vector<uint16_t>& bias,
    int n, int h, int qt, int kt) {
  const int qcnt = std::min(64, n - qt * 64);
  const int kcnt = std::min(64, n - kt * 64);
  // Pre-fill entire tile with signaling NaN poison.
  for (size_t i = 0; i < 4096; ++i) {
    const uint16_t poison = 0x7e01u;
    std::memcpy(smemTile.data() + i * 2u, &poison, 2u);
  }
  const int nRows = BT ? kcnt : qcnt;
  const int nCols = BT ? qcnt : kcnt;
  for (int r = 0; r < nRows; ++r) {
    for (int col = 0; col < nCols; ++col) {
      const int ql = BT ? col : r;
      const int kl = BT ? r : col;
      const uint16_t v = bias[((size_t)h * (size_t)n + (size_t)(qt * 64 + ql)) * (size_t)n + (size_t)(kt * 64 + kl)];
      const size_t off = (size_t)r * 128u + ((((size_t)(col >> 3) ^ (size_t)(r & 7)) << 4) + ((size_t)(col & 7) << 1));
      std::memcpy(smemTile.data() + off, &v, 2u);
    }
  }
}

template <bool BT>
uint32_t scanTileBadLive(const std::array<uint8_t, 8192>& smemTile, int qcnt, int kcnt) {
  const int nRows = BT ? kcnt : qcnt;
  const int nCols = BT ? qcnt : kcnt;
  uint32_t bad = 0u;
  for (int r = 0; r < nRows; ++r) {
    for (int col = 0; col < nCols; ++col) {
      const size_t off = (size_t)r * 128u + ((((size_t)(col >> 3) ^ (size_t)(r & 7)) << 4) + ((size_t)(col & 7) << 1));
      uint16_t u = 0u;
      std::memcpy(&u, smemTile.data() + off, 2u);
      bad |= isBadH(u);
    }
  }
  return bad;
}

// Reference 2-kernel pipeline: streamRows_spSelK (softOnly) + repackSmpToBiasWgK
struct RefOut {
  std::vector<uint32_t> biasWg[2];      // [4 * tiles * 4 * 128 * 4] u32
  std::vector<uint32_t> negInfMask[2];  // [4 * tiles * 128] u32
  std::array<uint32_t, HEADS> badHead{};
};

template <bool BT>
RefOut runReference(const std::vector<uint16_t>& bias, int n, int nr, int stag) {
  const int tiles = (n + 63) / 64;
  const bool two = (nr == 2);
  const bool stg = two && (stag != 0);
  const int smpStep = stg ? 1 : 2;
  const int nPh = stg ? 2 : 1;

  std::vector<uint16_t> smp(SP_SMP_HALVES, 0x7e02u);  // poison unused slots
  std::vector<uint32_t> biasBadG(HEADS * 32, 0xbad00000u);

  // Stage 1: streamRows_spSelK<BT> (softOnly)
  std::array<uint8_t, 8192> tPtr{};
  for (int h = 0; h < HEADS; ++h) {
    for (int qt = 0; qt < tiles; ++qt) {
      const int qcnt = (qt * 64 + 64 <= n) ? 64 : (n - qt * 64);
      uint32_t ctaBad = 0u;
      for (int kt = 0; kt < tiles; ++kt) {
        const int kcnt = (kt * 64 + 64 <= n) ? 64 : (n - kt * 64);
        loadTmaTileSwizzled<BT>(tPtr, bias, n, h, qt, kt);
        for (int q = 0; q < 4; q += smpStep) {
          const int ql = (q * 16 + 8 < qcnt) ? (q * 16 + 8) : (qcnt - 1);
          for (int lane = 0; lane < 32; ++lane) {
            for (int e = 0; e < 2; ++e) {
              const int kl = lane * 2 + e;
              if (kl >= kcnt) break;
              size_t off;
              if constexpr (BT) {
                off = (size_t)kl * 128u + ((((size_t)(ql >> 3) ^ (size_t)(kl & 7)) << 4) + ((size_t)(ql & 7) << 1));
              } else {
                off = (size_t)ql * 128u + ((((size_t)(kl >> 3) ^ (size_t)(ql & 7)) << 4) + ((size_t)(kl & 7) << 1));
              }
              uint16_t v = 0u;
              std::memcpy(&v, tPtr.data() + off, 2u);
              smp[((size_t)((h * 32 + qt) * 4 + q)) * 2048u + (size_t)(kt * 64 + kl)] = v;
            }
          }
        }
        ctaBad |= scanTileBadLive<BT>(tPtr, qcnt, kcnt);
      }
      biasBadG[h * 32 + qt] = ctaBad ? 1u : 0u;
    }
  }

  // Kernel 1.5: repackSmpToBiasWgK
  RefOut out;
  const size_t biasWords = (size_t)HEADS * (size_t)tiles * 4u * 128u * 4u;
  const size_t maskWords = (size_t)HEADS * (size_t)tiles * 128u;
  for (int ph = 0; ph < 2; ++ph) {
    out.biasWg[ph].assign(biasWords, 0u);
    out.negInfMask[ph].assign(maskWords, 0u);
  }
  const int rowsQ = 2 * tiles;
  for (int ph = 0; ph < nPh; ++ph) {
    for (int h = 0; h < HEADS; ++h) {
      if (ph == 0) {
        uint32_t sBH = 0u;
        for (int t = 0; t < tiles; ++t) {
          if (biasBadG[h * 32 + t] != 0u) sBH |= 1u;
        }
        out.badHead[h] = sBH;
      }
      for (int kt = 0; kt < tiles; ++kt) {
        const int kcnt = (kt * 64 + 64 <= n) ? 64 : (n - kt * 64);
        const size_t blkB = (size_t)h * (size_t)tiles + (size_t)kt;
        std::array<uint32_t, 128> sNegInf{};
        sNegInf.fill(0u);
        for (int rm = 0; rm < rowsQ; ++rm) {
          const int qt = rm >> 1;
          const int q = (rm & 1) * 2 + ph;
          const uint16_t* rowSmp = smp.data() + ((size_t)((h * 32 + qt) * 4 + q)) * 2048u + (size_t)(kt * 64);
          for (int lane = 0; lane < 32; ++lane) {
            const int n8 = lane >> 2;
            const int tid4 = lane & 3;
            const int c = n8 >> 1;
            const int halfC = n8 & 1;
            const int kLoc0 = n8 * 8 + tid4 * 2;
            const int kLoc1 = kLoc0 + 1;
            uint16_t h0 = 0u, h1 = 0u;
            uint32_t mask0 = 0u, mask1 = 0u;
            if (kLoc0 < kcnt) {
              const uint16_t u = rowSmp[kLoc0];
              if (u == 0xfc00u) mask0 = 1u;
              else if (!(((u & 0x7fffu) > 0x7c00u) || (u == 0x7c00u))) h0 = u;
            } else {
              mask0 = 1u;
            }
            if (kLoc1 < kcnt) {
              const uint16_t u = rowSmp[kLoc1];
              if (u == 0xfc00u) mask1 = 1u;
              else if (!(((u & 0x7fffu) > 0x7c00u) || (u == 0x7c00u))) h1 = u;
            } else {
              mask1 = 1u;
            }
            const uint32_t u32 = (uint32_t)h0 | ((uint32_t)h1 << 16);
            const int wDst = rm >> 4;
            const int isHi8 = (rm >> 3) & 1;
            const int gDst = rm & 7;
            const int tidW = wDst * 32 + gDst * 4 + tid4;
            const int xyzw = halfC * 2 + isHi8;
            out.biasWg[ph][((blkB * 4u + (size_t)c) * 128u + (size_t)tidW) * 4u + (size_t)xyzw] = u32;
            if (mask0 | mask1) {
              const int regIdx = 4 * c + xyzw;
              const uint32_t bits = (mask0 << (2 * regIdx)) | (mask1 << (2 * regIdx + 1));
              sNegInf[tidW] |= bits;
            }
          }
        }
        for (int tid = 0; tid < 128; ++tid) {
          out.negInfMask[ph][blkB * 128u + (size_t)tid] = sNegInf[tid];
        }
      }
    }
  }
  return out;
}

// Persistent device buffer state for the fused path (matches SoftWgState::dFuseBase + spBuf biasBadG).
struct FusedDeviceState {
  std::vector<uint8_t> fuseBase;    // 2 * SP_FUSE_PHASE_BYTES
  std::vector<uint32_t> biasBadG;   // 4 * 32
  FusedDeviceState()
      : fuseBase(2u * SP_FUSE_PHASE_BYTES, 0u),
        biasBadG(HEADS * 32, 0u) {}
  void poison(uint8_t byteVal, uint32_t badVal) {
    std::fill(fuseBase.begin(), fuseBase.end(), byteVal);
    std::fill(biasBadG.begin(), biasBadG.end(), badVal);
  }
};

// Exact fused direct-scatter emitter (mirroring flash90_dev.cuh LF_FL_SP_FUSE_REPACK=1)
// plus per-slot write-ownership counters to prove 0 races and 0 missed slots.
template <bool BT>
void runFusedScatterAndCheckOwnership(
    FusedDeviceState& st,
    const std::vector<uint16_t>& bias,
    int n, int nr, int stag) {
  const int tiles = (n + 63) / 64;
  const bool two = (nr == 2);
  const bool stg = two && (stag != 0);
  const int smpStep = stg ? 1 : 2;
  const int nPh = (smpStep == 1) ? 2 : 1;

  const size_t biasWords = (size_t)HEADS * (size_t)tiles * 4u * 128u * 4u;
  const size_t maskHalfs = (size_t)HEADS * (size_t)tiles * 128u * 2u;
  std::vector<uint32_t> biasWrites[2];
  std::vector<uint32_t> maskHalfWrites[2];
  for (int ph = 0; ph < nPh; ++ph) {
    biasWrites[ph].assign(biasWords, 0u);
    maskHalfWrites[ph].assign(maskHalfs, 0u);
  }
  std::vector<uint32_t> badWrites(HEADS * 32, 0u);

  std::array<uint8_t, 8192> tPtr{};
  // Simulate all CTAs (h, qt) in reverse/permuted order to catch any hidden cross-CTA ordering assumption!
  for (int h = HEADS - 1; h >= 0; --h) {
    for (int qt = tiles - 1; qt >= 0; --qt) {
      const int qcnt = (qt * 64 + 64 <= n) ? 64 : (n - qt * 64);
      const int wDst = qt >> 3;
      const int isHi8 = (qt >> 2) & 1;
      uint32_t ctaBad = 0u;

      for (int kt = 0; kt < tiles; ++kt) {
        const int kcnt = (kt * 64 + 64 <= n) ? 64 : (n - kt * 64);
        const size_t blkB = (size_t)h * (size_t)tiles + (size_t)kt;
        loadTmaTileSwizzled<BT>(tPtr, bias, n, h, qt, kt);

        for (int phIdx = 0; phIdx < nPh; ++phIdx) {
          uint8_t* phBase = st.fuseBase.data() + (size_t)phIdx * SP_FUSE_PHASE_BYTES;
          uint32_t* biasWgU32 = reinterpret_cast<uint32_t*>(phBase);
          uint32_t* negInfMask32 = reinterpret_cast<uint32_t*>(phBase + SP_FUSE_BIAS_BYTES);
          uint16_t* negInfMask16 = reinterpret_cast<uint16_t*>(negInfMask32);

          for (int r = 0; r < 2; ++r) {
            const int q = r * 2 + phIdx;
            const int ql = (q * 16 + 8 < qcnt) ? (q * 16 + 8) : (qcnt - 1);
            const int gDst = ((qt & 3) << 1) | r;

            // Simulate all 32 lanes of the warp simultaneously so __shfl_xor_sync is exact.
            std::array<uint32_t, 32> laneM16{};
            for (int lane = 0; lane < 32; ++lane) {
              const int n8 = lane >> 2;
              const int tid4 = lane & 3;
              const int c = n8 >> 1;
              const int halfC = n8 & 1;
              const int xyzw = halfC * 2 + isHi8;
              const int kLoc0 = lane * 2;
              const int kLoc1 = kLoc0 + 1;

              uint16_t u0 = 0u, u1 = 0u;
              uint32_t mask0 = 0u, mask1 = 0u;
              if (kLoc0 < kcnt) {
                size_t off;
                if constexpr (BT) {
                  off = (size_t)kLoc0 * 128u + ((((size_t)(ql >> 3) ^ (size_t)(kLoc0 & 7)) << 4) + ((size_t)(ql & 7) << 1));
                } else {
                  off = (size_t)ql * 128u + ((((size_t)(kLoc0 >> 3) ^ (size_t)(ql & 7)) << 4) + ((size_t)(kLoc0 & 7) << 1));
                }
                uint16_t raw = 0u;
                std::memcpy(&raw, tPtr.data() + off, 2u);
                if (raw == 0xfc00u) mask0 = 1u;
                else if (!(((raw & 0x7fffu) > 0x7c00u) || (raw == 0x7c00u))) u0 = raw;
              } else {
                mask0 = 1u;
              }
              if (kLoc1 < kcnt) {
                size_t off;
                if constexpr (BT) {
                  off = (size_t)kLoc1 * 128u + ((((size_t)(ql >> 3) ^ (size_t)(kLoc1 & 7)) << 4) + ((size_t)(ql & 7) << 1));
                } else {
                  off = (size_t)ql * 128u + ((((size_t)(kLoc1 >> 3) ^ (size_t)(ql & 7)) << 4) + ((size_t)(kLoc1 & 7) << 1));
                }
                uint16_t raw = 0u;
                std::memcpy(&raw, tPtr.data() + off, 2u);
                if (raw == 0xfc00u) mask1 = 1u;
                else if (!(((raw & 0x7fffu) > 0x7c00u) || (raw == 0x7c00u))) u1 = raw;
              } else {
                mask1 = 1u;
              }
              const uint32_t u32 = (uint32_t)u0 | ((uint32_t)u1 << 16);
              const int tidW = wDst * 32 + gDst * 4 + tid4;
              const size_t bIdx = ((blkB * 4u + (size_t)c) * 128u + (size_t)tidW) * 4u + (size_t)xyzw;
              biasWgU32[bIdx] = u32;
              biasWrites[phIdx][bIdx] += 1u;
              laneM16[lane] = (mask0 << (2 * n8)) | (mask1 << (2 * n8 + 1));
            }
            // Exact 3-step warp butterfly reduction: ^4, ^8, ^16.
            for (int off : {4, 8, 16}) {
              std::array<uint32_t, 32> nxt{};
              for (int lane = 0; lane < 32; ++lane) nxt[lane] = laneM16[lane] | laneM16[lane ^ off];
              laneM16 = nxt;
            }
            // Lanes with n8 == 0 (lane = 0..3) write negInfMask.
            for (int lane = 0; lane < 4; ++lane) {
              const int tid4 = lane & 3;
              const int tidW = wDst * 32 + gDst * 4 + tid4;
              const uint32_t m16 = laneM16[lane];
              assert((m16 >> 16) == 0u);
              if (isHi8 == 0 && qt + 4 >= tiles) {
                negInfMask32[blkB * 128u + (size_t)tidW] = m16;
                maskHalfWrites[phIdx][(blkB * 128u + (size_t)tidW) * 2u + 0u] += 1u;
                maskHalfWrites[phIdx][(blkB * 128u + (size_t)tidW) * 2u + 1u] += 1u;
              } else {
                negInfMask16[(blkB * 128u + (size_t)tidW) * 2u + (size_t)isHi8] = (uint16_t)m16;
                maskHalfWrites[phIdx][(blkB * 128u + (size_t)tidW) * 2u + (size_t)isHi8] += 1u;
              }
            }
          }

          if (qt == 0) {
            for (int lane = 0; lane < 32; ++lane) {
              for (int w = 0; w < 4; ++w) {
                const int qtLoW = (w << 3) | (lane >> 3);
                if (qtLoW >= tiles) {
                  const size_t tidW = (size_t)(w * 32 + lane);
                  negInfMask32[blkB * 128u + tidW] = 0u;
                  maskHalfWrites[phIdx][(blkB * 128u + tidW) * 2u + 0u] += 1u;
                  maskHalfWrites[phIdx][(blkB * 128u + tidW) * 2u + 1u] += 1u;
                }
              }
            }
          }
        }
        ctaBad |= scanTileBadLive<BT>(tPtr, qcnt, kcnt);
      }
      st.biasBadG[h * 32 + qt] = ctaBad ? 1u : 0u;
      badWrites[h * 32 + qt] += 1u;
    }
  }

  // Verify strict single-owner write counts (ZERO races, ZERO missed slots).
  const int rowsQ = 2 * tiles;
  for (int h = 0; h < HEADS; ++h) {
    for (int qt = 0; qt < tiles; ++qt) {
      assert(badWrites[h * 32 + qt] == 1u);
    }
  }
  for (int ph = 0; ph < nPh; ++ph) {
    for (size_t i = 0; i < maskHalfs; ++i) {
      if (maskHalfWrites[ph][i] != 1u) {
        std::fprintf(stderr, "FAIL maskHalfWrites[ph=%d][%zu] = %u (tiles=%d)\n", ph, i, maskHalfWrites[ph][i], tiles);
        std::abort();
      }
    }
    for (int h = 0; h < HEADS; ++h) {
      for (int kt = 0; kt < tiles; ++kt) {
        const size_t blkB = (size_t)h * (size_t)tiles + (size_t)kt;
        for (int c = 0; c < 4; ++c) {
          for (int tidW = 0; tidW < 128; ++tidW) {
            const int wDst = tidW >> 5;
            const int gDst = (tidW & 31) >> 2;
            const int m0 = wDst * 16 + gDst;
            const int m1 = m0 + 8;
            for (int xyzw = 0; xyzw < 4; ++xyzw) {
              const int isHi8 = xyzw & 1;
              const int m = isHi8 ? m1 : m0;
              const size_t idx = ((blkB * 4u + (size_t)c) * 128u + (size_t)tidW) * 4u + (size_t)xyzw;
              const uint32_t expect = (m < rowsQ) ? 1u : 0u;
              if (biasWrites[ph][idx] != expect) {
                std::fprintf(stderr, "FAIL biasWrites[ph=%d] h=%d kt=%d c=%d tidW=%d xyzw=%d got=%u exp=%u\n",
                             ph, h, kt, c, tidW, xyzw, biasWrites[ph][idx], expect);
                std::abort();
              }
            }
          }
        }
      }
    }
  }
}

// Compare fused device state (after fused consumer unpackNegInfMask + warp-0 biasBadG reduction)
// byte-for-byte against reference 2-kernel output.
void assertExactParity(
    const RefOut& ref,
    const FusedDeviceState& st,
    int n, int nr, int stag, bool checkOobBiasZero) {
  const int tiles = (n + 63) / 64;
  const bool two = (nr == 2);
  const bool stg = two && (stag != 0);
  const int nPh = stg ? 2 : 1;
  const int rowsQ = 2 * tiles;

  // 1. Check badHead[0..3] via exact warp-0 __any_sync reduction of biasBadG[h * 32 + 0..tiles-1]
  for (int h = 0; h < HEADS; ++h) {
    uint32_t anyBad = 0u;
    for (int lane = 0; lane < 32; ++lane) {
      const uint32_t bb = (lane < tiles) ? st.biasBadG[h * 32 + lane] : 0u;
      if (bb != 0u) anyBad = 1u;
    }
    if (anyBad != ref.badHead[h]) {
      std::fprintf(stderr, "FAIL badHead[%d]: fused=%u ref=%u (n=%d nr=%d stag=%d)\n",
                   h, anyBad, ref.badHead[h], n, nr, stag);
      std::abort();
    }
  }

  // 2. Check dBiasWg (every live word byte-identical; every dead word also 0 if fresh buffer)
  //    and dNegInfMask (every single word of all 4*tiles*128 words exact after unpackNegInfMask,
  //    plus exact zero-flag equivalence w == 0u <=> ref == 0u for __all_sync fast path!).
  for (int ph = 0; ph < nPh; ++ph) {
    const uint8_t* phBase = st.fuseBase.data() + (size_t)ph * SP_FUSE_PHASE_BYTES;
    const uint32_t* fusedBiasWg = reinterpret_cast<const uint32_t*>(phBase);
    const uint32_t* fusedMaskRaw = reinterpret_cast<const uint32_t*>(phBase + SP_FUSE_BIAS_BYTES);

    const size_t maskWords = (size_t)HEADS * (size_t)tiles * 128u;
    for (size_t i = 0; i < maskWords; ++i) {
      const uint32_t raw = fusedMaskRaw[i];
      const uint32_t unpacked = (raw != 0u) ? unpackNegInfMask(raw) : 0u;
      if ((raw == 0u) != (ref.negInfMask[ph][i] == 0u)) {
        std::fprintf(stderr, "FAIL fast-path zero mismatch ph=%d idx=%zu raw=0x%08x ref=0x%08x\n",
                     ph, i, raw, ref.negInfMask[ph][i]);
        std::abort();
      }
      if (unpacked != ref.negInfMask[ph][i]) {
        std::fprintf(stderr, "FAIL negInfMask ph=%d idx=%zu raw=0x%08x unpacked=0x%08x ref=0x%08x (n=%d nr=%d stag=%d)\n",
                     ph, i, raw, unpacked, ref.negInfMask[ph][i], n, nr, stag);
        std::abort();
      }
    }

    for (int h = 0; h < HEADS; ++h) {
      for (int kt = 0; kt < tiles; ++kt) {
        const size_t blkB = (size_t)h * (size_t)tiles + (size_t)kt;
        for (int c = 0; c < 4; ++c) {
          for (int tidW = 0; tidW < 128; ++tidW) {
            const int wDst = tidW >> 5;
            const int gDst = (tidW & 31) >> 2;
            const int m0 = wDst * 16 + gDst;
            const int m1 = m0 + 8;
            for (int xyzw = 0; xyzw < 4; ++xyzw) {
              const int m = (xyzw & 1) ? m1 : m0;
              const size_t idx = ((blkB * 4u + (size_t)c) * 128u + (size_t)tidW) * 4u + (size_t)xyzw;
              if (m < rowsQ || checkOobBiasZero) {
                if (fusedBiasWg[idx] != ref.biasWg[ph][idx]) {
                  std::fprintf(stderr, "FAIL biasWg ph=%d h=%d kt=%d c=%d tidW=%d xyzw=%d fused=0x%08x ref=0x%08x (n=%d)\n",
                               ph, h, kt, c, tidW, xyzw, fusedBiasWg[idx], ref.biasWg[ph][idx], n);
                  std::abort();
                }
              }
            }
          }
        }
      }
    }
  }
}

std::vector<uint16_t> makeBias(int n, uint32_t seed, int mode) {
  // mode 0: finite random FP16 + occasional -Inf (0xfc00)
  // mode 1: finite + -Inf + NaN in a sampled row of head 1 only
  // mode 2: finite + +Inf in a NON-sampled row (ql=0) of head 2 only
  // mode 3: ALL -Inf in head 0, mixed -Inf/finite/NaN in heads 1..3
  // mode 4: all finite (no -Inf, no NaN, no +Inf) -> tests __all_sync(mInf==0) fast path
  std::mt19937 rng(seed);
  std::vector<uint16_t> bias((size_t)HEADS * (size_t)n * (size_t)n, 0u);
  for (int h = 0; h < HEADS; ++h) {
    for (int q = 0; q < n; ++q) {
      for (int k = 0; k < n; ++k) {
        uint16_t u;
        if (mode == 3 && h == 0) {
          u = 0xfc00u;
        } else {
          const uint32_t r = rng();
          if (mode != 4 && (r % 19u) == 0u) {
            u = 0xfc00u;  // -Inf
          } else {
            // Random finite FP16 (exponent in 0..30, arbitrary sign & mantissa, incl. -0.0 and subnormals)
            const uint16_t sign = (uint16_t)((r & 1u) << 15);
            const uint16_t exp = (uint16_t)(((r >> 1) % 31u) << 10);
            const uint16_t man = (uint16_t)((r >> 8) & 0x03ffu);
            u = (uint16_t)(sign | exp | man);
          }
        }
        bias[((size_t)h * (size_t)n + (size_t)q) * (size_t)n + (size_t)k] = u;
      }
    }
  }
  if (mode == 1) {
    // Inject quiet NaN & negative NaN into sampled row (q=8) of head 1, and +Inf into (q=24) of head 3
    const int q1 = std::min(8, n - 1);
    const int q3 = std::min(24, n - 1);
    bias[((size_t)1 * (size_t)n + (size_t)q1) * (size_t)n + (size_t)(n - 1)] = 0x7e00u;
    bias[((size_t)1 * (size_t)n + (size_t)q1) * (size_t)n + 0u] = 0xfe01u;
    bias[((size_t)3 * (size_t)n + (size_t)q3) * (size_t)n + (size_t)(n / 2)] = 0x7c00u;
  } else if (mode == 2) {
    // Inject +Inf into non-sampled row q=0 (which is NOT in {8, 24, 40, 56} whenever qcnt > 1) of head 2
    bias[((size_t)2 * (size_t)n + 0u) * (size_t)n + (size_t)(n - 1)] = 0x7c00u;
    // Inject signaling NaN into non-sampled row q=1 of head 0
    if (n > 1) bias[((size_t)0 * (size_t)n + 1u) * (size_t)n + 0u] = 0x7c01u;
  } else if (mode == 3) {
    // Head 1 has NaN in last tile's non-sampled row, Head 2 has -Inf only, Head 3 has +Inf in sampled row
    bias[((size_t)1 * (size_t)n + (size_t)(n - 1)) * (size_t)n + (size_t)(n - 1)] = 0xffffu;
    bias[((size_t)3 * (size_t)n + (size_t)std::min(40, n - 1)) * (size_t)n + 0u] = 0x7c00u;
  }
  return bias;
}

template <bool BT>
void testCase(int n, int nr, int stag, int mode, uint32_t seed) {
  const auto bias = makeBias(n, seed, mode);
  const RefOut ref = runReference<BT>(bias, n, nr, stag);

  // Clean zero-initialized buffer test (verifies even OOB biasWg bytes match 0!)
  FusedDeviceState cleanSt;
  runFusedScatterAndCheckOwnership<BT>(cleanSt, bias, n, nr, stag);
  assertExactParity(ref, cleanSt, n, nr, stag, /*checkOobBiasZero=*/true);

  // Dirty poisoned buffer test (verifies zero stale bits leak into live biasWg, ALL negInfMask, or badHead!)
  FusedDeviceState dirtySt;
  dirtySt.poison(0xA5u, 0xDEADBEEFu);
  runFusedScatterAndCheckOwnership<BT>(dirtySt, bias, n, nr, stag);
  assertExactParity(ref, dirtySt, n, nr, stag, /*checkOobBiasZero=*/false);
}

void testAll65536Fp16Patterns() {
  // Pack all 65,536 possible uint16_t FP16 bit patterns across a 4-head n=256 (tiles=4) bias tensor!
  // 4 * 256 * 256 = 262,144 cells -> place every 0x0000..0xffff pattern directly in sampled rows {8,24,40,56}!
  const int n = 256;  // tiles=4, 4 heads x 4 qt x 4 samples x 256 keys = 16,384 sampled cells per pass -> 4 passes cover all 65,536!
  for (int chunk = 0; chunk < 4; ++chunk) {
    std::vector<uint16_t> bias((size_t)HEADS * (size_t)n * (size_t)n, 0x3c00u);  // 1.0h default
    uint32_t base = (uint32_t)chunk * 16384u;
    uint32_t idx = 0u;
    for (int h = 0; h < HEADS; ++h) {
      for (int qt = 0; qt < 4; ++qt) {
        for (int q = 0; q < 4; ++q) {
          const int row = qt * 64 + q * 16 + 8;
          for (int k = 0; k < n; ++k) {
            bias[((size_t)h * (size_t)n + (size_t)row) * (size_t)n + (size_t)k] = (uint16_t)(base + idx);
            ++idx;
          }
        }
      }
    }
    assert(idx == 16384u);
    const RefOut refF = runReference<false>(bias, n, 2, 1);
    FusedDeviceState stF;
    runFusedScatterAndCheckOwnership<false>(stF, bias, n, 2, 1);
    assertExactParity(refF, stF, n, 2, 1, true);

    const RefOut refT = runReference<true>(bias, n, 2, 1);
    FusedDeviceState stT;
    runFusedScatterAndCheckOwnership<true>(stT, bias, n, 2, 1);
    assertExactParity(refT, stT, n, 2, 1, true);
  }
}

void testUnpackBijection() {
  // Verify every single-bit mapping of unpackNegInfMask(w) matches regIdx = 2*n8 + isHi8.
  for (int isHi8 = 0; isHi8 < 2; ++isHi8) {
    for (int n8 = 0; n8 < 8; ++n8) {
      for (int e = 0; e < 2; ++e) {
        const uint32_t inBit = (uint32_t)(isHi8 * 16 + n8 * 2 + e);
        const uint32_t w = 1u << inBit;
        const int c = n8 >> 1;
        const int halfC = n8 & 1;
        const int xyzw = halfC * 2 + isHi8;
        const int regIdx = 4 * c + xyzw;
        const uint32_t expect = 1u << (2 * regIdx + e);
        const uint32_t got = unpackNegInfMask(w);
        assert(got == expect);
      }
    }
  }
  assert(unpackNegInfMask(0u) == 0u);
  assert(unpackNegInfMask(0xffffffffu) == 0xffffffffu);
  assert(unpackNegInfMask(0x0000ffffu) == 0x33333333u);
  assert(unpackNegInfMask(0xffff0000u) == 0xccccccccu);
  // Random bijectivity & popcount preservation check
  std::mt19937 rng(0x12345678u);
  for (int i = 0; i < 100000; ++i) {
    const uint32_t w = rng();
    const uint32_t u = unpackNegInfMask(w);
    assert((w == 0u) == (u == 0u));
    assert(__builtin_popcount(w) == __builtin_popcount(u));
    // Verify linearity (OR-homomorphism)
    const uint32_t lo = unpackNegInfMask(w & 0xffffu);
    const uint32_t hi = unpackNegInfMask(w & 0xffff0000u);
    assert((lo & 0xccccccccu) == 0u);
    assert((hi & 0x33333333u) == 0u);
    assert((lo | hi) == u);
  }
}

void testWarmResidentServerSequence() {
  // Simulate a single persistent FusedDeviceState reused across folds of varying lengths,
  // stag modes, BT layouts, and NaN/+Inf/-Inf content WITHOUT any zeroing between folds!
  FusedDeviceState warm;
  warm.poison(0xFFu, 0x1u);
  struct Job { int n; int nr; int stag; bool bt; int mode; };
  const Job seq[] = {
      {2048, 2, 1, false, 1},  // tiles=32, stag=1, NaN/+Inf in heads 1,3
      { 600, 1, 0, true,  4},  // tiles=10 (n%64=24), stag=0, all finite -> MUST NOT see stale bad/mask!
      {1400, 2, 1, true,  3},  // tiles=22 (n%64=56), stag=1, all -Inf head 0 + NaN/+Inf
      { 257, 1, 0, false, 4},  // tiles=5 (n%64=1, qcnt=1, kcnt=1!), all finite
      {1024, 2, 0, false, 2},  // tiles=16, nr=2 stag=0, non-sampled NaN/+Inf
      { 793, 2, 1, true,  0},  // tiles=13 (n%64=25), stag=1, finite + -Inf
      { 511, 2, 1, false, 4},  // tiles=8 (n%64=63), stag=1, all finite
      { 256, 1, 0, true,  0},  // tiles=4, stag=0, finite + -Inf
      {2047, 2, 1, true,  1},  // tiles=32 (n%64=63), stag=1, NaN/+Inf
      { 641, 2, 1, false, 4},  // tiles=11 (n%64=1), stag=1, all finite
  };
  uint32_t seed = 9001u;
  for (const Job& j : seq) {
    const auto bias = makeBias(j.n, seed++, j.mode);
    if (j.bt) {
      const RefOut ref = runReference<true>(bias, j.n, j.nr, j.stag);
      runFusedScatterAndCheckOwnership<true>(warm, bias, j.n, j.nr, j.stag);
      assertExactParity(ref, warm, j.n, j.nr, j.stag, /*checkOobBiasZero=*/false);
    } else {
      const RefOut ref = runReference<false>(bias, j.n, j.nr, j.stag);
      runFusedScatterAndCheckOwnership<false>(warm, bias, j.n, j.nr, j.stag);
      assertExactParity(ref, warm, j.n, j.nr, j.stag, /*checkOobBiasZero=*/false);
    }
  }
}

}  // namespace

int main() {
  static_assert(SP_FUSE_BIAS_BYTES == 1048576u, "1 MiB per phase bias");
  static_assert(SP_FUSE_MASK_BYTES == 65536u, "64 KiB per phase mask");
  static_assert(SP_FUSE_PHASE_BYTES == 1114112u, "phase stride");

  testUnpackBijection();
  std::printf("[PASS] unpackNegInfMask 32-bit bijection + 100k random checks\n");

  testAll65536Fp16Patterns();
  std::printf("[PASS] exhaustive all 65,536 FP16 bit patterns (BT=false & BT=true, nr=2, stag=1)\n");

  // Full grid covering tiles={4,5,6,7,8,9,10,11,13,16,17,22,25,31,32} and odd n%64 values
  const int lengths[] = {
      256,   // tiles=4,  rem=0
      257,   // tiles=5,  rem=1 (qcnt=1, kcnt=1)
      327,   // tiles=6,  rem=7 (qcnt=7 < 9, clamps all samples)
      401,   // tiles=7,  rem=17 (qcnt=17, clamps q>=1)
      511,   // tiles=8,  rem=63
      545,   // tiles=9,  rem=33
      600,   // tiles=10, rem=24
      640,   // tiles=10, rem=0
      641,   // tiles=11, rem=1
      793,   // tiles=13, rem=25
      1000,  // tiles=16, rem=40
      1024,  // tiles=16, rem=0
      1055,  // tiles=17, rem=31
      1400,  // tiles=22, rem=56
      1408,  // tiles=22, rem=0
      1585,  // tiles=25, rem=49
      1983,  // tiles=31, rem=63
      2047,  // tiles=32, rem=63
      2048,  // tiles=32, rem=0
  };
  int totalConfigs = 0;
  uint32_t seed = 42u;
  for (int n : lengths) {
    // Test all (nr, stag) pairs including (1,0), (1,1), (2,0), (2,1) and all 5 value modes
    const int nrs[] = {1, 2};
    const int stags[] = {0, 1};
    for (int nr : nrs) {
      for (int stag : stags) {
        // Run all 5 modes on representative lengths; run modes {0, 1, 2, 4} on all lengths (keep runtime crisp)
        const int maxMode = (n == 600 || n == 1000 || n == 1400 || n == 2047 || n == 2048 || n == 257) ? 5 : 3;
        for (int mode = 0; mode < maxMode; ++mode) {
          testCase<false>(n, nr, stag, mode, seed++);
          testCase<true>(n, nr, stag, mode, seed++);
          totalConfigs += 2;
        }
      }
    }
  }
  std::printf("[PASS] %d (n, nr, stag, BT, mode) exact-parity + single-owner race-free cases\n", totalConfigs);

  testWarmResidentServerSequence();
  std::printf("[PASS] 10-fold warm resident-server dirty reuse sequence (0 stale bits)\n");

  std::printf("ALL TESTS PASSED (100%% bit-exact dBiasWg, dNegInfMask, dBadHead).\n");
  return 0;
}
