// Hopper sm_90a 64-Tile (N = 2049..4096, tiles = 33..64) Block-Sparse TriAttn Extension for warp-hopper.
// Compile-time opt-in: LF_FL_SP_LONG64=0 default (0-byte preprocessed diff vs 5d6ce1b7 across all modified files).
// Runtime env gate:    LF_FL_SP_LONG64_ENV=0 default (0 std::getenv() calls); =1 enables AF3_FL_SP_LONG64 runtime gate.
// Invariants:
//   - N <= 2048 (tiles <= 32): 100% untouched (uses existing fast uint32_t path & buffers, zero 64-bit alloc).
//   - N in 2049..4096 (tiles 33..64) under --approx=2 --spatt (allowSpatt && allowApprox2 && allowApprox):
//     uses uint64_t masks, dedicated 64-tile scratch/slots, and SPARSE64 consumer kernel specializations.
//   - N > 4096 (tiles > 64) or LM64 > 0 at tiles > 32: safe dense fallback.
#pragma once

#ifndef LF_FL_SP_LONG64
#define LF_FL_SP_LONG64 0
#endif
#ifndef LF_FL_SP_LONG64_ENV
#define LF_FL_SP_LONG64_ENV 0
#endif

#if LF_FL_SP_LONG64 != 0

#include <cstddef>
#include <cstdint>
#include <cstring>
#if LF_FL_SP_LONG64_ENV != 0
#include <cstdlib>
#endif

#ifdef __CUDACC__
#define LF_SP64_HD __host__ __device__ __forceinline__
#else
#define LF_SP64_HD inline
#endif

namespace fl90 {
namespace sp64 {

constexpr int MIN_N          = 2049;
constexpr int MAX_N          = 4096;
constexpr int MIN_TILES      = 33;
constexpr int MAX_TILES      = 64;
constexpr int HEADS          = 4;
constexpr int MAX_RG4        = 1024;   // (4096 + 3) / 4
constexpr int HEADER_U32     = 16;
constexpr uint32_t MAGIC_W64 = 64u;

// Sampled bias buffer: [4 heads][64 qt][4 samples][4096 keys] half = 8,388,608 B (8 MiB).
constexpr size_t SMP_HALVES = (size_t)HEADS * (size_t)MAX_TILES * 4u * (size_t)MAX_N;

// Per-slot 64-bit mask buffer: 16 u32 header + 1024 rg4 * 4 heads * 64 qt * 2 u32 (uint64_t) = 524,304 u32 (2,097,216 B).
constexpr size_t SLOT_WORDS = (size_t)HEADER_U32 + (size_t)MAX_RG4 * (size_t)HEADS * (size_t)MAX_TILES * 2u;

// Shared Stage-1 -> Stage-2 auxiliary buffer (one per thread/device, never duplicated across SP_SLOTS):
//   [0 .. 16383]       : biasLse64G[h * 64 + qt][kt] (4 * 64 * 64 floats = 65,536 B)
//   [16384 .. 16639]   : biasBad64G[h * 64 + qt]     (4 * 64 u32         = 1,024 B)
constexpr size_t AUX_LSE_FLOATS = (size_t)HEADS * (size_t)MAX_TILES * (size_t)MAX_TILES;
constexpr size_t AUX_BAD_OFF    = AUX_LSE_FLOATS;
constexpr size_t AUX_WORDS      = AUX_LSE_FLOATS + (size_t)HEADS * (size_t)MAX_TILES;

// Soft WGMMA 64-tile per-worker/device scratch sizes (8.5 MiB + 16 B total):
//   dBiasWg (4 MiB) + dNegInfMask (256 KiB) + dBadHead (16 B) + dBiasWg2 (4 MiB) + dNegInfMask2 (256 KiB).
constexpr size_t SOFT_WG_BIAS_BYTES  = (size_t)HEADS * (size_t)MAX_TILES * 2u * 4u * 128u * 16u;
constexpr size_t SOFT_WG_MASK_BYTES  = (size_t)HEADS * (size_t)MAX_TILES * 2u * 128u * sizeof(uint32_t);
constexpr size_t SOFT_WG_BAD_BYTES   = (size_t)HEADS * sizeof(uint32_t);
constexpr size_t SOFT_WG_TOTAL_BYTES = 2u * SOFT_WG_BIAS_BYTES + 2u * SOFT_WG_MASK_BYTES + SOFT_WG_BAD_BYTES;

// Dynamic SMEM budgets for 64-tile selector kernels (all strictly <= 232,448 B Hopper max).
constexpr size_t SEL64_SMEM         = 65536u + 17408u;      // 82,944 B: 8x8KB bias TMA + sBar + sLse[64] + sMeta + sRowLse[64][65]
constexpr size_t WGMMA_LSE_BYTES    = 2u * 128u * 64u * 4u; // 65,536 B: sLse[2][128][64] (XOR-swizzled)
constexpr size_t WGMMA_ACC_BYTES    = 2u * 64u * 64u * 4u;  // 32,768 B: sAcc[2][64][64]
constexpr size_t WGMMA_TL_BYTES     = 2u * 64u * 4u;        //    512 B: sTl[2][64]
constexpr size_t WGMMA_TAIL_BYTES   = WGMMA_LSE_BYTES + WGMMA_ACC_BYTES + WGMMA_TL_BYTES + 256u; // 99,072 B (incl. sBad)
constexpr size_t WGMMA_SMEM_8_OPT   = 12288u + WGMMA_TAIL_BYTES; // 111,360 B (<= 116,224 -> 2 CTAs/SM = 4 WGs/SM)
constexpr size_t WGMMA_SMEM_8       = 8192u  + WGMMA_TAIL_BYTES; // 107,264 B (<= 116,224 -> 2 CTAs/SM = 4 WGs/SM)
constexpr size_t WGMMA_SMEM_16      = 16384u + WGMMA_TAIL_BYTES; // 115,456 B (<= 116,224 -> 2 CTAs/SM = 4 WGs/SM)
constexpr size_t QK64_SMEM          = 65536u;               // 65,536 B: sQ[2][64][32] + sK[2][64][32] + sW[2][64][64]
constexpr size_t SOFT64_PITCH       = 520u;                 // 512 + 8 halves (bank-conflict-free)
constexpr size_t SOFT64_SB_BYTES    = ((64u * SOFT64_PITCH * 2u) + 1023u) & ~size_t(1023u); // 67,584 B (one 64-row Q block)
constexpr size_t SOFT64_KB_OFF      = SOFT64_SB_BYTES;
constexpr size_t SOFT64_QB_OFF      = SOFT64_KB_OFF + 32768u;
constexpr size_t SOFT64_SL_OFF      = SOFT64_QB_OFF + 4096u;
constexpr size_t SOFT64_SW_OFF      = SOFT64_SL_OFF + 128u * 65u * 4u;
constexpr size_t SOFT64_STL_OFF     = SOFT64_SW_OFF + 2u * 64u * 64u * 4u;
constexpr size_t SOFT64_SMEM        = ((SOFT64_STL_OFF + 2u * 64u * 4u) + 255u) & ~size_t(255u); // 171,008 B <= 232,448 B

static_assert(SEL64_SMEM <= 232448u, "SEL64_SMEM exceeds Hopper limit");
static_assert(WGMMA_SMEM_8_OPT <= 116224u, "WGMMA_SMEM_8_OPT must fit 2 CTAs/SM");
static_assert(WGMMA_SMEM_16 <= 116224u, "WGMMA_SMEM_16 must fit 2 CTAs/SM");
static_assert(SOFT64_SMEM <= 232448u, "SOFT64_SMEM exceeds Hopper limit");
static_assert(QK64_SMEM <= 232448u, "QK64_SMEM exceeds Hopper limit");

// Runtime enable predicate: ZERO std::getenv() when LF_FL_SP_LONG64_ENV == 0.
inline bool enabled() {
#if LF_FL_SP_LONG64_ENV != 0
  static const bool v = [] {
    const char* s = std::getenv("AF3_FL_SP_LONG64");
    return !s || std::atoi(s) != 0;
  }();
  return v;
#else
  return true;
#endif
}

LF_SP64_HD uint64_t fullMask(int tiles) {
  if (tiles <= 0) return 0ull;
  return (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
}

LF_SP64_HD int popcount64(uint64_t m) {
#ifdef __CUDA_ARCH__
  return __popcll(m);
#else
  return __builtin_popcountll(m);
#endif
}

// 0-indexed lowest set bit (-1 if m == 0).
LF_SP64_HD int ffs0_64(uint64_t m) {
  if (m == 0ull) return -1;
#ifdef __CUDA_ARCH__
  return __ffsll((long long)m) - 1;
#else
  return __builtin_ffsll((long long)m) - 1;
#endif
}

// Consumer SMEM metadata packing (fits identically in uint32_t spMeta slot: bits [7:1] = count in 3..64, bit 0 = tail bit).
LF_SP64_HD uint32_t packMeta(uint64_t m, int tiles) {
  const uint32_t cnt = (uint32_t)popcount64(m);
  const uint32_t hasTail = (tiles > 0 && tiles <= 64) ? (uint32_t)((m >> (tiles - 1)) & 1ull) : 0u;
  return (cnt << 1) | hasTail;
}

LF_SP64_HD int metaCnt(uint32_t meta) { return (int)(meta >> 1); }
LF_SP64_HD bool metaHasTail(uint32_t meta) { return (meta & 1u) != 0u; }

// Bank-conflict-free XOR-swizzled index into sLse[2][128][64]:
//   - Fixed kt, varying r in 0..7 -> distinct banks (kt & 31) ^ {0,4,8,12,16,20,24,28} (0 conflicts on Phase-1 write)
//   - Fixed r, varying kt in 0..31 or 32..63 -> bijection on 0..31 / 32..63 (0 conflicts on Phase-2 warp read)
LF_SP64_HD int lseIdx(int wg, int row, int kt) {
  return ((wg * 128 + row) * 64) + (kt ^ ((row & 7) << 2));
}

// Shared item decomposition matching streamRows16_4x3K (kind 0), streamRows16/8_4x4K (kind 1), P8 (kind 2), P8T (kind 3).
LF_SP64_HD int itemCount(int tiles, int itemKind) {
  if (itemKind == 0) {
    const int nPair = (3 - (tiles % 3)) % 3;
    const int nTrip = (tiles - 2 * nPair) / 3;
    return nTrip + nPair;
  }
  if (itemKind == 1) {
    const int nPair = (4 - (tiles % 4)) % 4;
    const int nTrip = (tiles - 3 * nPair) / 4;
    return nTrip + nPair;
  }
  return (tiles / 4) + 1;
}

LF_SP64_HD void itemPartition(int tiles, int itemKind, int it, int& qt0, int& nq, bool& isP8) {
  qt0 = 0; nq = 0; isP8 = false;
  if (itemKind == 0) {
    const int nPair = (3 - (tiles % 3)) % 3;
    const int nTrip = (tiles - 2 * nPair) / 3;
    if (it < nTrip) { qt0 = it * 3; nq = 3; }
    else            { qt0 = nTrip * 3 + (it - nTrip) * 2; nq = 2; }
  } else if (itemKind == 1) {
    const int nPair = (4 - (tiles % 4)) % 4;
    const int nTrip = (tiles - 3 * nPair) / 4;
    if (it < nTrip) { qt0 = it * 4; nq = 4; }
    else            { qt0 = nTrip * 4 + (it - nTrip) * 3; nq = 3; }
  } else if (itemKind == 2) {
    const int nTrip = tiles / 4;
    if (it < nTrip) { qt0 = it * 4; nq = 4; }
    else            { qt0 = nTrip * 4; nq = tiles - qt0; isP8 = true; }
  } else {
    const int nTrip = tiles / 4;
    if (it < nTrip - 1)       { qt0 = it * 4; nq = 4; }
    else if (it == nTrip - 1) { qt0 = (nTrip - 1) * 4; nq = 2; isP8 = true; }
    else                      { qt0 = tiles - 3; nq = 3; }
  }
}

// Host-side eligibility predicate (single source of truth for host logic & unit tests).
inline bool eligibleN(int n, bool allowSpatt, bool allowApprox2, bool allowApprox, int spMode, int lm64) {
  if (!enabled() || !allowSpatt || !allowApprox2 || !allowApprox) return false;
  if (spMode != 1 && spMode != 2 && spMode != 9) return false;
  if (lm64 > 0) return false;
  const int tiles = (n + 63) / 64;
  return n >= MIN_N && n <= MAX_N && tiles >= MIN_TILES && tiles <= MAX_TILES;
}

// Host-side predicate: skip SoftWgState64 / spSmp64Dev preallocation for mode 1/9 or when soft selection is disabled.
inline bool softPreallocNeeded(int spMode, bool softOn, bool softWgmmaOn = true) {
  return spMode == 2 && softOn && softWgmmaOn;
}

inline uint64_t shortTilesFromAsym(const int* asym, int n, int shortLen) {
  uint64_t mask = 0ull;
  if (!asym || shortLen <= 0 || n <= 0 || n > MAX_N) return 0ull;
  constexpr int CAP = 8192;   // power-of-2 >= 2 * MAX_N -> load factor <= 0.5
  constexpr int MASK = CAP - 1;
  int keys[CAP];
  int cnts[CAP];
  uint8_t used[CAP] = {};
  auto findSlot = [&](int k) -> int {
    uint32_t h = (uint32_t)k * 2654435761u;
    int idx = (int)(h & (uint32_t)MASK);
    while (used[idx] && keys[idx] != k) idx = (idx + 1) & MASK;
    return idx;
  };
  for (int i = 0; i < n; ++i) {
    const int k = asym[i];
    const int idx = findSlot(k);
    if (!used[idx]) { used[idx] = 1; keys[idx] = k; cnts[idx] = 1; }
    else { ++cnts[idx]; }
  }
  for (int i = 0; i < n; ++i) {
    const int idx = findSlot(asym[i]);
    if (cnts[idx] < shortLen) mask |= (1ull << (i >> 6));
  }
  return mask;
}

// Host reference matching GPU pickMask64 (exact tie-breaking, float-bit ordering, floor/thr/minKeep/popc>=3).
inline uint64_t pickMaskRef(const float* rawP, int tiles, uint64_t fMask,
                            bool forceDense, bool all, float massFloor, int minKeep, int thrPct) {
  const uint64_t fm = fullMask(tiles);
  if (forceDense || all || massFloor >= 1.f) return fm;
  const int effMinKeep = (minKeep > 3) ? minKeep : 3;
  float p[64] = {};
  float pSum = 0.f;
  for (int t = 0; t < tiles; ++t) {
    uint32_t u = 0u;
    std::memcpy(&u, &rawP[t], sizeof(u));
    const bool fin = (u & 0x7f800000u) != 0x7f800000u;
    p[t] = (fin && rawP[t] > 0.f) ? rawP[t] : 0.f;
    pSum += p[t];
  }
  if (pSum > 0.f) {
    for (int t = 0; t < tiles; ++t) p[t] /= pSum;
  } else {
    for (int t = 0; t < tiles; ++t) p[t] = 1.f / (float)tiles;
  }
  uint64_t m = fMask & fm;
  float kept = 0.f;
  for (int t = 0; t < tiles; ++t) {
    if ((m >> t) & 1ull) kept += p[t];
  }
  const float thr = 0.01f * (float)thrPct;
  while ((kept < massFloor || popcount64(m) < effMinKeep || thrPct > 0) && m != fm) {
    uint32_t bestU = 0u;
    int bestT = -1;
    for (int t = 0; t < tiles; ++t) {
      if ((m >> t) & 1ull) continue;
      uint32_t cu = 0u;
      if (p[t] > 0.f) std::memcpy(&cu, &p[t], sizeof(cu));
      if (bestT < 0 || cu > bestU) {
        bestU = cu;
        bestT = t;
      }
    }
    if (bestT < 0) break;
    float bestV = 0.f;
    if (bestU > 0u) std::memcpy(&bestV, &bestU, sizeof(bestV));
    if (thrPct > 0 && kept >= massFloor && popcount64(m) >= effMinKeep && bestV * (float)tiles < thr) break;
    m |= (1ull << bestT);
    if (bestU > 0u) kept += bestV;
  }
  if (popcount64(m) < 3) m = (m | 7ull) & fm;
  return m & fm;
}

// Host reference matching Stage-1 Mode-1 / Mode-9 64-tile bias ranking + tau + diag + min-3 + bad fallback.
inline uint64_t biasRankMaskRef(const float* tileLse, int tiles, int qt, int spK, int spDiag,
                                float spTau, bool bad, int spMode) {
  const uint64_t fm = fullMask(tiles);
  if (spMode == 9 || bad) return fm;
  float gMax = -1e30f;
  for (int t = 0; t < tiles; ++t) {
    if (tileLse[t] > gMax) gMax = tileLse[t];
  }
  if (!(gMax > -1e20f)) return fm;
  const int effK = (spK > 0) ? spK : 3;
  uint64_t m = 0ull;
  for (int t = 0; t < tiles; ++t) {
    int rk = 0;
    for (int j = 0; j < tiles; ++j) {
      if ((tileLse[j] > tileLse[t]) || (tileLse[j] == tileLse[t] && j < t)) ++rk;
    }
    const float rel = (tileLse[t] > -1e20f) ? (tileLse[t] - gMax) : -1e30f;
    if ((spTau > 0.f && rel >= -spTau) || (rk < effK)) m |= (1ull << t);
  }
  if (spDiag & 1) m |= (1ull << qt);
  if (spDiag & 4) {
    if (qt > 0) m |= (1ull << (qt - 1));
    if (qt + 1 < tiles) m |= (1ull << (qt + 1));
  }
  m &= fm;
  if (popcount64(m) < 3) m = (m | 7ull) & fm;
  return m & fm;
}

// Host reference matching consumer getItemMask for SPARSE64 in streamRows8_4x4K and streamRows16_4x{3,4}K.
inline uint64_t consumerMaskRef(const uint32_t* buf, int n, int rows, int heads,
                                int q0, int row0, int h, int nq, bool isP8Pair,
                                int lastW, bool is8) {
  const int tiles = (n + 63) / 64;
  const int qt1 = tiles;
  const uint64_t fm = fullMask(tiles);
  if (row0 >= rows) {
    uint64_t mPad = 7ull;
    if (lastW < 64) mPad |= (1ull << (tiles - 1));
    return mPad & fm;
  }
  const bool isRg4 = (buf[0] == 2u);
  const int qt0 = q0 >> 6;
  const uint64_t* masks = reinterpret_cast<const uint64_t*>(buf + HEADER_U32);
  const uint64_t* base = masks + ((size_t)(isRg4 ? ((row0 >> 2) * heads) : 0) + (size_t)h) * 64u + (size_t)qt0;
  uint64_t m = base[0];
  if (qt0 + 1 < qt1) m |= base[1];
  if (nq > 2 && qt0 + 2 < qt1) m |= base[2];
  if (nq > 3 && qt0 + 3 < qt1) m |= base[3];
  if (isP8Pair && isRg4 && row0 + 4 < rows) {
    const uint64_t* base2 = base + (size_t)heads * 64u;
    m |= base2[0];
    if (qt0 + 1 < qt1) m |= base2[1];
  }
  const uint32_t spDiag = buf[1];
  if (spDiag & 2u) {
    const int rt = row0 >> 6;
    if (rt < tiles) m |= (1ull << rt);
    if (spDiag & 8u) {
      if (rt > 0) m |= (1ull << (rt - 1));
      if (rt + 1 < tiles) m |= (1ull << (rt + 1));
    }
    if (isP8Pair && row0 + 4 < rows) {
      const int rt2 = (row0 + 4) >> 6;
      if (rt2 < tiles) m |= (1ull << rt2);
      if (spDiag & 8u) {
        if (rt2 > 0) m |= (1ull << (rt2 - 1));
        if (rt2 + 1 < tiles) m |= (1ull << (rt2 + 1));
      }
    }
  }
  if (lastW < 64) {
    if (is8 || !(buf[1] & 32u)) m |= (1ull << (tiles - 1));
  }
  m &= fm;
  if (popcount64(m) < 3) m = (m | 7ull) & fm;
  return m;
}

}  // namespace sp64
}  // namespace fl90

#endif  // LF_FL_SP_LONG64 != 0
