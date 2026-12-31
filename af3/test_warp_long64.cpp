// Host C++17 unit test for the 64-tile (N = 2049..4096, tiles = 33..64) warp-hopper sparse TriAttn extension.
// Verifies:
//   - Default-OFF (LF_FL_SP_LONG64=0), compile-time ON (LF_FL_SP_LONG64=1, ENV=0), and runtime env gate (ENV=1)
//   - SMEM/buffer layout bounds & XOR bank-conflict-free sLse bijection
//   - 64-bit mask packing, __ffsll/__popcll bit iteration, and #1270 optional tail metadata
//   - 64-tile WGMMA softmax-mass selection (exact tie-breaking across lanes 0..31 and 32..63, floor, thr, minKeep, shKey/shAll)
//   - Mode-1 / Mode-9 bias ranking + tau + diag + bad fallback across 64 tiles
//   - Exact item partitioning and consumer getItemMask across N = 2049, 2560, 3000, 4095, 4096 (8-bit and 16-bit)
//   - N <= 2048 invariance and N > 4096 / LM64 > 0 safe dense fallback

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <unordered_map>
#include <vector>

#include "src/flash90_sp_long64.h"

#if LF_FL_SP_LONG64 != 0

using namespace fl90::sp64;

// Simulate exact GPU pickMask64 (32 lanes, each holding t0 = lane and t1 = lane + 32, redux.sync.max.u32 + tie0/tie1).
static uint64_t gpuSimPickMask64(const float* rawP, int tiles, uint64_t fMask,
                                 bool forceDense, bool all, float massFloor, int minKeep, int thrPct) {
  const uint64_t fullM = fullMask(tiles);
  if (forceDense || all || massFloor >= 1.f) return fullM;
  const int effMinKeep = (minKeep > 3) ? minKeep : 3;
  float myP0[32] = {}, myP1[32] = {};
  float pSum = 0.f;
  for (int lane = 0; lane < 32; ++lane) {
    if (lane < tiles && rawP[lane] > 0.f && std::isfinite(rawP[lane])) myP0[lane] = rawP[lane];
    if (lane + 32 < tiles && rawP[lane + 32] > 0.f && std::isfinite(rawP[lane + 32])) myP1[lane] = rawP[lane + 32];
    pSum += myP0[lane] + myP1[lane];
  }
  if (pSum > 0.f) {
    for (int lane = 0; lane < 32; ++lane) { myP0[lane] /= pSum; myP1[lane] /= pSum; }
  } else {
    const float invT = 1.f / (float)tiles;
    for (int lane = 0; lane < 32; ++lane) {
      myP0[lane] = (lane < tiles) ? invT : 0.f;
      myP1[lane] = (lane + 32 < tiles) ? invT : 0.f;
    }
  }
  uint64_t m = fMask & fullM;
  float kept = 0.f;
  for (int lane = 0; lane < 32; ++lane) {
    if (lane < tiles && ((m >> lane) & 1ull)) kept += myP0[lane];
    if (lane + 32 < tiles && ((m >> (lane + 32)) & 1ull)) kept += myP1[lane];
  }
  const float thr = 0.01f * (float)thrPct;
  while ((kept < massFloor || popcount64(m) < effMinKeep || thrPct > 0) && m != fullM) {
    uint32_t bu = 0u;
    uint32_t cu0[32] = {}, cu1[32] = {};
    bool av0[32] = {}, av1[32] = {};
    const uint32_t curLo = (uint32_t)m;
    const uint32_t curHi = (uint32_t)(m >> 32);
    for (int lane = 0; lane < 32; ++lane) {
      av0[lane] = (lane < tiles) && (((curLo >> lane) & 1u) == 0u);
      av1[lane] = (lane + 32 < tiles) && (((curHi >> lane) & 1u) == 0u);
      if (av0[lane] && myP0[lane] > 0.f) std::memcpy(&cu0[lane], &myP0[lane], 4);
      if (av1[lane] && myP1[lane] > 0.f) std::memcpy(&cu1[lane], &myP1[lane], 4);
      const uint32_t cm = (cu0[lane] >= cu1[lane]) ? cu0[lane] : cu1[lane];
      if (cm > bu) bu = cm;
    }
    uint32_t tie0 = 0u, tie1 = 0u;
    for (int lane = 0; lane < 32; ++lane) {
      if (av0[lane] && cu0[lane] == bu) tie0 |= (1u << lane);
      if (av1[lane] && cu1[lane] == bu) tie1 |= (1u << lane);
    }
    if ((tie0 | tie1) == 0u) break;
    float bestV = 0.f;
    if (bu > 0u) std::memcpy(&bestV, &bu, 4);
    if (thrPct > 0 && kept >= massFloor && popcount64(m) >= effMinKeep && bestV * (float)tiles < thr) break;
    const int bestT = tie0 ? (__builtin_ffs((int)tie0) - 1) : (32 + __builtin_ffs((int)tie1) - 1);
    m |= (1ull << bestT);
    if (bu > 0u) kept += bestV;
  }
  if (popcount64(m) < 3) m = (m | 7ull) & fullM;
  return m & fullM;
}

static void testSmemAndLseSwizzle() {
  assert(SEL64_SMEM <= 232448u);
  assert(WGMMA_SMEM_8_OPT <= 116224u);
  assert(WGMMA_SMEM_8 <= 116224u);
  assert(WGMMA_SMEM_16 <= 116224u);
  assert(SOFT64_SMEM <= 232448u);
  assert(QK64_SMEM <= 232448u);
  assert(SLOT_WORDS == 16u + 1024u * 4u * 64u * 2u);
  assert(AUX_WORDS == 4u * 64u * 64u + 4u * 64u);
  assert(SMP_HALVES == 4u * 64u * 4u * 4096u);

  // Verify lseIdx is a bijection onto [0, 2*128*64) and bank-conflict-free for both Phase-1 writes and Phase-2 reads.
  std::vector<int> seen(2 * 128 * 64, 0);
  for (int wg = 0; wg < 2; ++wg) {
    for (int r = 0; r < 128; ++r) {
      // Phase-2 warp read: fixed (wg, r), kt in 0..31 and 32..63 must hit 32 distinct banks each.
      uint32_t banksLo = 0u, banksHi = 0u;
      for (int lane = 0; lane < 32; ++lane) {
        const int idx0 = lseIdx(wg, r, lane);
        const int idx1 = lseIdx(wg, r, lane + 32);
        assert(idx0 >= 0 && idx0 < 2 * 128 * 64);
        assert(idx1 >= 0 && idx1 < 2 * 128 * 64);
        ++seen[idx0];
        ++seen[idx1];
        banksLo |= (1u << (idx0 & 31));
        banksHi |= (1u << (idx1 & 31));
      }
      assert(banksLo == 0xffffffffu);
      assert(banksHi == 0xffffffffu);
    }
    // Phase-1 write: fixed (wg, kt), 8 rows r0..r0+7 hit 8 distinct banks.
    for (int kt = 0; kt < 64; ++kt) {
      for (int r0 = 0; r0 < 128; r0 += 8) {
        uint32_t banks = 0u;
        for (int gid = 0; gid < 8; ++gid) {
          const int idx = lseIdx(wg, r0 + gid, kt);
          banks |= (1u << (idx & 31));
        }
        assert(__builtin_popcount(banks) == 8);
      }
    }
  }
  for (int c : seen) assert(c == 1);
  std::printf("[PASS] testSmemAndLseSwizzle\n");
}

static void testBitOpsAndMeta() {
  assert(fullMask(0) == 0ull);
  assert(fullMask(32) == 0x00000000ffffffffull);
  assert(fullMask(33) == 0x00000001ffffffffull);
  assert(fullMask(63) == 0x7fffffffffffffffull);
  assert(fullMask(64) == 0xffffffffffffffffull);

  // Verify bit iteration across low/high halves and bit 63.
  const uint64_t pat = (1ull << 0) | (1ull << 17) | (1ull << 31) | (1ull << 32) | (1ull << 47) | (1ull << 63);
  assert(popcount64(pat) == 6);
  std::vector<int> bits;
  for (uint64_t rem = pat; rem != 0ull; rem &= (rem - 1ull)) bits.push_back(ffs0_64(rem));
  assert((bits == std::vector<int>{0, 17, 31, 32, 47, 63}));
  assert(ffs0_64(0ull) == -1);

  // Verify packMeta / metaCnt / metaHasTail at tiles=33..64, including count=64 + tail=1.
  for (int tiles = 33; tiles <= 64; ++tiles) {
    const uint64_t fm = fullMask(tiles);
    const uint32_t metaFull = packMeta(fm, tiles);
    assert(metaCnt(metaFull) == tiles);
    assert(metaHasTail(metaFull) == true);

    const uint64_t noTail = fm & ~(1ull << (tiles - 1));
    const uint32_t metaNoTail = packMeta(noTail, tiles);
    assert(metaCnt(metaNoTail) == tiles - 1);
    assert(metaHasTail(metaNoTail) == false);

    const uint64_t min3 = 7ull;
    const uint32_t metaMin3 = packMeta(min3, tiles);
    assert(metaCnt(metaMin3) == 3);
    assert(metaHasTail(metaMin3) == false);
  }
  std::printf("[PASS] testBitOpsAndMeta\n");
}

static void testEligibilityAndFallbacks() {
  // N <= 2048 must NEVER activate 64-tile path (100% untouched).
  for (int n : {1, 64, 577, 768, 1000, 1400, 2047, 2048}) {
    assert(!eligibleN(n, true, true, true, 2, 0));
    assert(!eligibleN(n, true, true, true, 1, 0));
    assert(!eligibleN(n, true, true, true, 9, 0));
  }
  // N > 4096 must safely fall back to dense.
  for (int n : {4097, 4098, 5000, 8192}) {
    assert(!eligibleN(n, true, true, true, 2, 0));
  }
  // Required lengths N = 2049, 2560, 3000, 4033, 4095, 4096 under --approx=2 --spatt (modes 1, 2, 9).
  const bool expectOn = enabled();
  for (int n : {2049, 2560, 3000, 4033, 4095, 4096}) {
    assert(eligibleN(n, true, true, true, 2, 0) == expectOn);
    assert(eligibleN(n, true, true, true, 1, 0) == expectOn);
    assert(eligibleN(n, true, true, true, 9, 0) == expectOn);
    // Must be OFF when --spatt, --approx=2, or allowApprox is false, or spMode=0, or LM64 > 0.
    assert(!eligibleN(n, false, true, true, 2, 0));
    assert(!eligibleN(n, true, false, true, 2, 0));
    assert(!eligibleN(n, true, true, false, 2, 0));
    assert(!eligibleN(n, true, true, true, 0, 0));
    assert(!eligibleN(n, true, true, true, 2, 1));
    assert(!eligibleN(n, true, true, true, 1, 1));
  }
  std::printf("[PASS] testEligibilityAndFallbacks (enabled=%d)\n", (int)expectOn);
}

static void testPickMask64AndTies() {
  std::mt19937 rng(20261230u);
  std::uniform_real_distribution<float> dist(0.f, 1.f);

  for (int tiles : {33, 34, 40, 47, 63, 64}) {
    // 1. Random softmax distributions: exact bit-for-bit equality between host ref and GPU lane-pair sim.
    for (int trial = 0; trial < 200; ++trial) {
      float rawP[64] = {};
      for (int t = 0; t < tiles; ++t) {
        const float u = dist(rng);
        rawP[t] = (u < 0.15f) ? 0.f : std::exp2f(-8.f * u);
      }
      const uint64_t fMask = (trial % 3 == 0) ? ((1ull << (tiles - 1)) | (1ull << (trial % tiles))) : 0ull;
      const float floorVal = (trial % 2 == 0) ? 0.65f : 0.70f;
      const int thrPct = (trial % 4 == 0) ? 0 : ((trial % 2 == 0) ? 95 : 60);
      const int minKeep = 3 + (trial % 4);
      const uint64_t refM = pickMaskRef(rawP, tiles, fMask, false, false, floorVal, minKeep, thrPct);
      const uint64_t gpuM = gpuSimPickMask64(rawP, tiles, fMask, false, false, floorVal, minKeep, thrPct);
      assert(refM == gpuM);
      assert(popcount64(gpuM) >= std::min(tiles, minKeep));
      assert((gpuM & ~fullMask(tiles)) == 0ull);
      assert((gpuM & (fMask & fullMask(tiles))) == (fMask & fullMask(tiles)));
    }

    // 2. Exact cross-half tie-breaking: identical scores on tile 5 and tile hiTie (in 32..tiles-1) -> MUST pick tile 5 and stop!
    {
      const int hiTie = (tiles > 37) ? 37 : 32;
      float rawP[64] = {};
      rawP[1] = 0.30f;
      rawP[2] = 0.30f;
      rawP[5] = 0.20f;
      rawP[hiTie] = 0.20f;
      const uint64_t m1 = gpuSimPickMask64(rawP, tiles, 0ull, false, false, 0.75f, 3, 0);
      const uint64_t mRef = pickMaskRef(rawP, tiles, 0ull, false, false, 0.75f, 3, 0);
      assert(m1 == mRef);
      // 1 (0.30) + 2 (0.30) = 0.60 < 0.75; next tie is 5 vs hiTie (>=32) -> must pick 5 (0.80 >= 0.75, popc=3) and NOT hiTie!
      assert(m1 == ((1ull << 1) | (1ull << 2) | (1ull << 5)));
    }

    // 3. Pure upper-half selection (all mass in tiles 32..tiles-1, zero in 0..31).
    {
      float rawP[64] = {};
      rawP[32] = 0.45f;
      rawP[tiles - 1] = 0.45f;
      if (tiles > 34) rawP[33] = 0.10f;
      const uint64_t m = gpuSimPickMask64(rawP, tiles, 0ull, false, false, 0.85f, 3, 95);
      const uint64_t mRef = pickMaskRef(rawP, tiles, 0ull, false, false, 0.85f, 3, 95);
      assert(m == mRef);
      assert(((m >> 32) & 1ull) != 0ull);
      assert(((m >> (tiles - 1)) & 1ull) != 0ull);
      assert(popcount64(m) >= 3);
    }

    // 4. All-zero probabilities -> uniform fallback + lowest-index tie-breaking.
    {
      float rawP[64] = {};
      const uint64_t m = gpuSimPickMask64(rawP, tiles, 0ull, false, false, 0.05f, 4, 0);
      assert(m == pickMaskRef(rawP, tiles, 0ull, false, false, 0.05f, 4, 0));
      assert(m == 0xfull);
    }

    // 5. forceDense / shAll -> fullMask(tiles).
    {
      float rawP[64] = {};
      rawP[0] = 1.f;
      assert(gpuSimPickMask64(rawP, tiles, 0ull, true, false, 0.5f, 3, 0) == fullMask(tiles));
      assert(gpuSimPickMask64(rawP, tiles, 0ull, false, true, 0.5f, 3, 0) == fullMask(tiles));
      assert(gpuSimPickMask64(rawP, tiles, 0ull, false, false, 1.0f, 3, 0) == fullMask(tiles));
    }
  }
  std::printf("[PASS] testPickMask64AndTies\n");
}

static void testBiasRankMode1AndMode9() {
  for (int tiles : {33, 47, 64}) {
    float lse[64];
    for (int t = 0; t < tiles; ++t) lse[t] = -10.f;
    lse[3] = 5.0f;
    lse[32] = 4.0f;
    lse[tiles - 1] = 3.5f;  // within tau=2.6 of max 5.0
    lse[tiles - 2] = 2.0f;  // diff = -3.0 < -2.6

    // Mode 1: top-3 (3, 32, tiles-1) + diag qt=40 (when tiles > 40) + neighbors 39, 41.
    const int qt = (tiles > 40) ? 40 : (tiles - 1);
    const uint64_t m1 = biasRankMaskRef(lse, tiles, qt, 3, 5, 2.6f, false, 1);
    assert(((m1 >> 3) & 1ull) && ((m1 >> 32) & 1ull) && ((m1 >> (tiles - 1)) & 1ull));
    assert(((m1 >> qt) & 1ull));
    if (qt > 0) assert(((m1 >> (qt - 1)) & 1ull));
    if (qt + 1 < tiles) assert(((m1 >> (qt + 1)) & 1ull));
    assert(((m1 >> 0) & 1ull) == 0ull);
    assert((m1 & ~fullMask(tiles)) == 0ull);

    // Mode 9 (diagnostic all-ones) & bad flag -> fullMask(tiles).
    assert(biasRankMaskRef(lse, tiles, qt, 3, 0, 2.6f, false, 9) == fullMask(tiles));
    assert(biasRankMaskRef(lse, tiles, qt, 3, 0, 2.6f, true, 1) == fullMask(tiles));
  }
  std::printf("[PASS] testBiasRankMode1AndMode9\n");
}

static void testPartitionsAndBoundaryLengths() {
  // Verify exact partition coverage across ALL tiles in [33, 64] and all 4 itemKinds.
  for (int tiles = 33; tiles <= 64; ++tiles) {
    for (int kind = 0; kind < 4; ++kind) {
      if (kind == 2 && (tiles % 4) != 2) continue;
      if (kind == 3 && (tiles % 4) != 1) continue;
      const int nItems = itemCount(tiles, kind);
      uint64_t covered = 0ull;
      int p8Count = 0;
      for (int it = 0; it < nItems; ++it) {
        int qt0 = 0, nq = 0;
        bool isP8 = false;
        itemPartition(tiles, kind, it, qt0, nq, isP8);
        assert(qt0 >= 0 && nq >= 2 && nq <= 4 && qt0 + nq <= tiles);
        if (isP8) ++p8Count;
        for (int q = qt0; q < qt0 + nq; ++q) {
          assert(((covered >> q) & 1ull) == 0ull);
          covered |= (1ull << q);
        }
      }
      assert(covered == fullMask(tiles));
      if (kind == 2 || kind == 3) assert(p8Count == 1);
      else assert(p8Count == 0);
    }
  }

  // Test the required boundary lengths: N = 2049, 2560, 3000, 4033, 4095, 4096 (plus P8 length N = 2144).
  const int testLens[] = {2049, 2144, 2560, 3000, 4033, 4095, 4096};
  for (int n : testLens) {
    const int tiles = (n + 63) / 64;
    const int last = (n - 1) % 64 + 1;
    const int lastW = (last <= 16) ? 16 : (last <= 32) ? 32 : (last <= 48) ? 48 : 64;
    const int rg4 = (n + 3) / 4;

    // Build synthetic 64-tile Mode-2 mask buffer (fits cleanly in SLOT_WORDS).
    std::vector<uint32_t> spBuf(SLOT_WORDS, 0u);
    spBuf[0] = 2u;              // mode 2 (per-rg4)
    spBuf[1] = 2u | 32u;        // spDiag: own-row tile (bit 1) + #1270 optional tail (bit 5)
    spBuf[2] = (uint32_t)tiles;
    spBuf[3] = 4u;
    spBuf[6] = 0u;              // LM64 off
    spBuf[7] = MAGIC_W64;

    uint64_t* masks = reinterpret_cast<uint64_t*>(spBuf.data() + HEADER_U32);
    for (int rg = 0; rg < rg4; ++rg) {
      for (int h = 0; h < 4; ++h) {
        for (int qt = 0; qt < tiles; ++qt) {
          // Put bits in both lower 32 and upper 32 (avoid tail bit tiles-1 to test #1270 behavior!).
          uint64_t m = (1ull << (qt % 31)) | (1ull << 32) | (1ull << (32 + ((rg + h) % (tiles - 32))));
          if (tiles > 33) m &= ~(1ull << (tiles - 1));
          if (popcount64(m) < 3) m |= 7ull;
          masks[((size_t)rg * 4u + (size_t)h) * 64u + (size_t)qt] = m & fullMask(tiles);
        }
      }
    }

    // Check 8-bit and 16-bit consumer mask reconstruction on first, middle, last live row, and OOB padded row.
    const int checkRows[] = {0, (n / 2) & ~3, (rg4 - 1) * 4, rg4 * 4};
    for (int row0 : checkRows) {
      const bool is8 = true;
      const int itemKind8 = ((tiles % 4) == 2) ? 2 : (((tiles % 4) == 1 && lastW <= 32) ? 3 : 1);
      const int nIt8 = itemCount(tiles, itemKind8);
      for (int it = 0; it < nIt8; ++it) {
        int qt0 = 0, nq = 0; bool isP8 = false;
        itemPartition(tiles, itemKind8, it, qt0, nq, isP8);
        const uint64_t m8 = consumerMaskRef(spBuf.data(), n, n, 4, qt0 * 64, row0, 2, nq, isP8, lastW, is8);
        assert((m8 & ~fullMask(tiles)) == 0ull);
        assert(popcount64(m8) >= 3);
        if (lastW < 64) assert(((m8 >> (tiles - 1)) & 1ull) == 1ull);  // 8-bit forces narrow tail kept
        if (row0 < n) {
          const int rt = row0 >> 6;
          assert(((m8 >> rt) & 1ull) == 1ull);  // own-row tile bit (spDiag & 2) including rt >= 32!
        }
        const uint32_t meta8 = packMeta(m8, tiles);
        assert(metaCnt(meta8) == popcount64(m8));
        assert(metaHasTail(meta8) == (((m8 >> (tiles - 1)) & 1ull) != 0ull));
      }

      // 16-bit consumer: optional #1270 tail (bit 32 set in spBuf[1]) allows skipping narrow tail tile!
      const int itemKind16 = ((tiles % 4) == 1 && last <= 48) ? 0 : (((tiles % 4) == 2 && (lastW == 32 || lastW == 64)) ? 2 : 1);
      const int nIt16 = itemCount(tiles, itemKind16);
      for (int it = 0; it < nIt16; ++it) {
        int qt0 = 0, nq = 0; bool isP8 = false;
        itemPartition(tiles, itemKind16, it, qt0, nq, isP8);
        const uint64_t m16 = consumerMaskRef(spBuf.data(), n, n, 4, qt0 * 64, row0, 1, nq, isP8, lastW, false);
        assert((m16 & ~fullMask(tiles)) == 0ull);
        assert(popcount64(m16) >= 3);
        if (row0 < n && lastW < 64 && tiles > 33 && (row0 >> 6) != (tiles - 1)) {
          // Since we cleared bit (tiles-1) in synthetic masks and set spDiag bit 32, 16-bit MUST preserve tail=0!
          assert(((m16 >> (tiles - 1)) & 1ull) == 0ull);
          assert(metaHasTail(packMeta(m16, tiles)) == false);
        }
      }
    }

    // Verify shortTilesFromAsym sets upper-half bits (> 31) for a short peptide chain placed at the end of a long complex!
    std::vector<int> asym(n, 0);
    for (int i = n - 20; i < n; ++i) asym[i] = 1;  // 20-residue peptide at tail of complex
    const uint64_t sh = shortTilesFromAsym(asym.data(), n, 128);
    assert(((sh >> (tiles - 1)) & 1ull) == 1ull);
    assert(((sh >> 0) & 1ull) == 0ull);
    assert((sh & ~fullMask(tiles)) == 0ull);
  }
  std::printf("[PASS] testPartitionsAndBoundaryLengths (N=2049,2144,2560,3000,4033,4095,4096)\n");
}

static void testSoftWgState64Lifecycle() {
  // Verify exact SoftWgState64 allocation sizes (8.5 MiB + 16 B per worker/device).
  static_assert(SOFT_WG_BIAS_BYTES == 4u * 1024u * 1024u, "dBiasWg must be 4 MiB");
  static_assert(SOFT_WG_MASK_BYTES == 256u * 1024u, "dNegInfMask must be 256 KiB");
  static_assert(SOFT_WG_BAD_BYTES == 16u, "dBadHead must be 16 B");
  static_assert(SOFT_WG_TOTAL_BYTES == 8u * 1024u * 1024u + 512u * 1024u + 16u, "total must be 8.5 MiB + 16 B");

  // Verify preallocation gating predicate across all spMode / softOn / softWgmmaOn combinations.
  for (int spMode : {0, 1, 2, 9}) {
    for (bool softOn : {false, true}) {
      for (bool softWgmmaOn : {false, true}) {
        const bool expected = (spMode == 2) && softOn && softWgmmaOn;
        assert(softPreallocNeeded(spMode, softOn, softWgmmaOn) == expected);
      }
    }
  }

  // Mock CUDA runtime state mirroring fp8pair.cu SoftWgState64 + spSoftWgmmaPrealloc64 + spSoftWgmmaForget64 + FORGET_HOOKS.
  struct MockCuda {
    int curDev = 0;
    bool capturing = false;
    int failOnMallocIdx = -1;  // 0-based malloc counter at which to simulate OOM
    int mallocCalls = 0;
    int freeCalls = 0;
    int getDevCalls = 0;
    int setDevCalls = 0;
    uintptr_t nextAddr = 0x10000u;
    std::unordered_map<uintptr_t, std::pair<int, size_t>> live;  // ptr -> (dev, bytes)

    bool getDevice(int* d) { ++getDevCalls; *d = curDev; return true; }
    bool setDevice(int d) { ++setDevCalls; curDev = d; return true; }
    bool mallocBuf(void** out, size_t bytes) {
      const int idx = mallocCalls++;
      if (failOnMallocIdx == idx) { *out = nullptr; return false; }
      const uintptr_t addr = nextAddr;
      nextAddr += ((bytes + 255u) & ~size_t(255u));
      live[addr] = {curDev, bytes};
      *out = reinterpret_cast<void*>(addr);
      return true;
    }
    bool freeBuf(void* p) {
      ++freeCalls;
      const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
      auto it = live.find(addr);
      assert(it != live.end());
      assert(it->second.first == curDev);  // freed on the owning device!
      live.erase(it);
      return true;
    }
    size_t liveBytes() const {
      size_t sum = 0;
      for (const auto& kv : live) sum += kv.second.second;
      return sum;
    }
  };

  struct SimSoftWgState64 {
    bool inited = false;
    void* dBiasWg = nullptr;
    void* dNegInfMask = nullptr;
    void* dBiasWg2 = nullptr;
    void* dNegInfMask2 = nullptr;
    void* dBadHead = nullptr;

    bool hasAny() const {
      return inited || dBiasWg || dNegInfMask || dBadHead || dBiasWg2 || dNegInfMask2;
    }
    void reset(MockCuda& cu) {
      auto freePtr = [&](void*& p) {
        if (p) { (void)cu.freeBuf(p); p = nullptr; }
      };
      freePtr(dBiasWg);
      freePtr(dNegInfMask);
      freePtr(dBadHead);
      freePtr(dBiasWg2);
      freePtr(dNegInfMask2);
      inited = false;
    }
    bool ensureAlloc(MockCuda& cu) {
      if (inited) return true;
      if (cu.capturing) return false;
      auto fail = [&]() { reset(cu); return false; };
      if (!cu.mallocBuf(&dBiasWg, SOFT_WG_BIAS_BYTES)) return fail();
      if (!cu.mallocBuf(&dNegInfMask, SOFT_WG_MASK_BYTES)) return fail();
      if (!cu.mallocBuf(&dBadHead, SOFT_WG_BAD_BYTES)) return fail();
      if (!cu.mallocBuf(&dBiasWg2, SOFT_WG_BIAS_BYTES)) return fail();
      if (!cu.mallocBuf(&dNegInfMask2, SOFT_WG_MASK_BYTES)) return fail();
      inited = true;
      return true;
    }
  };

  MockCuda cu;
  SimSoftWgState64 st[16];
  std::vector<std::function<void()>> forgetHooks;
  bool hooked = false;

  auto spSoftWgmmaForget64Sim = [&]() {
    bool any = false;
    for (int d = 0; d < 16; ++d) {
      if (st[d].hasAny()) { any = true; break; }
    }
    if (!any) return;
    int curDev = -1;
    const bool haveCur = cu.getDevice(&curDev);
    int activeDev = curDev;
    for (int d = 0; d < 16; ++d) {
      if (!st[d].hasAny()) continue;
      if (haveCur && d != activeDev) {
        if (cu.setDevice(d)) activeDev = d;
      }
      st[d].reset(cu);
    }
    if (haveCur && activeDev != curDev) (void)cu.setDevice(curDev);
  };

  auto maybePrealloc = [&](int spMode, bool softOn, bool softWgmmaOn) -> bool {
    if (!softPreallocNeeded(spMode, softOn)) return false;
    if (!hooked) {
      forgetHooks.push_back([&]() { spSoftWgmmaForget64Sim(); });
      hooked = true;
    }
    if (!softWgmmaOn) return false;
    int dev = 0;
    if (!cu.getDevice(&dev) || dev < 0 || dev >= 16) return false;
    return st[dev].ensureAlloc(cu);
  };

  // 1. Uninitialized forget is a pure no-op (0 CUDA calls).
  spSoftWgmmaForget64Sim();
  assert(cu.getDevCalls == 0 && cu.setDevCalls == 0 && cu.freeCalls == 0 && cu.live.empty());

  // 2. Mode 1, Mode 9, soft disabled, or soft-WGMMA disabled -> zero allocations!
  assert(!maybePrealloc(1, true, true));
  assert(!maybePrealloc(9, true, true));
  assert(!maybePrealloc(2, false, true));
  assert(!maybePrealloc(2, true, false));
  assert(cu.mallocCalls == 0 && cu.live.empty() && !st[0].inited);

  // 3. Stream capture active -> zero allocations, inited stays false.
  cu.capturing = true;
  assert(!maybePrealloc(2, true, true));
  assert(cu.mallocCalls == 0 && cu.live.empty() && !st[0].inited);
  cu.capturing = false;

  // 4. OOM rollback at every single one of the 5 malloc steps -> 0 leaked allocations, all ptrs null, inited=false.
  for (int failStep = 0; failStep < 5; ++failStep) {
    cu.failOnMallocIdx = cu.mallocCalls + failStep;
    assert(!maybePrealloc(2, true, true));
    assert(cu.live.empty());
    assert(!st[0].hasAny());
  }
  cu.failOnMallocIdx = -1;

  // 5. Normal init on dev 0 -> allocates 5 buffers (8.5 MiB + 16 B) and registers hook once.
  assert(maybePrealloc(2, true, true));
  assert(st[0].inited);
  assert(st[0].dBiasWg && st[0].dNegInfMask && st[0].dBadHead && st[0].dBiasWg2 && st[0].dNegInfMask2);
  assert(cu.live.size() == 5u && cu.liveBytes() == SOFT_WG_TOTAL_BYTES);
  assert(forgetHooks.size() == 1u);

  // 6. Reuse on persistent worker -> 0 new allocations, same pointers, hook still registered once.
  const void* p0 = st[0].dBiasWg;
  const int mallocsAfterInit = cu.mallocCalls;
  assert(maybePrealloc(2, true, true));
  assert(cu.mallocCalls == mallocsAfterInit);
  assert(st[0].dBiasWg == p0);
  assert(forgetHooks.size() == 1u);

  // 7. Multi-device init on dev 2, then run FORGET_HOOKS while active device is dev 3 -> frees all 10 buffers & restores dev 3.
  cu.curDev = 2;
  assert(maybePrealloc(2, true, true));
  assert(st[2].inited && cu.live.size() == 10u && cu.liveBytes() == 2u * SOFT_WG_TOTAL_BYTES);
  cu.curDev = 3;
  for (auto& f : forgetHooks) f();
  assert(cu.curDev == 3);
  assert(cu.live.empty() && cu.liveBytes() == 0u);
  assert(!st[0].hasAny() && !st[2].hasAny());

  // 8. Redundant forget after cleanup -> pure no-op.
  const int getBefore = cu.getDevCalls, setBefore = cu.setDevCalls, freeBefore = cu.freeCalls;
  for (auto& f : forgetHooks) f();
  assert(cu.getDevCalls == getBefore && cu.setDevCalls == setBefore && cu.freeCalls == freeBefore);

  // 9. Clean re-init after forget + second cleanup cycle.
  cu.curDev = 0;
  assert(maybePrealloc(2, true, true));
  assert(st[0].inited && cu.live.size() == 5u && cu.liveBytes() == SOFT_WG_TOTAL_BYTES);
  assert(st[0].dBiasWg != p0);  // fresh allocation
  for (auto& f : forgetHooks) f();
  assert(cu.live.empty() && !st[0].hasAny());

  // 10. Verify spSlotBase64 (256 MiB slab) lifecycle: skipped for mode 1/9, OOM fallback, reset on FORGET_HOOKS.
  const size_t slabBytes = ((size_t)128u * SLOT_WORDS + 16u) * sizeof(uint32_t);
  assert(slabBytes > 256u * 1024u * 1024u && slabBytes < 257u * 1024u * 1024u);
  void* slabPtr = nullptr;
  bool slabTried = false;
  auto getSlab = [&](int spMode) -> void* {
    if (spMode != 2) return nullptr;  // spReuse() requires spMode == 2
    if (!slabPtr && !slabTried && !cu.capturing) {
      slabTried = true;
      if (!cu.mallocBuf(&slabPtr, slabBytes)) slabPtr = nullptr;
    }
    return slabPtr;
  };
  assert(getSlab(1) == nullptr && !slabTried);
  assert(getSlab(9) == nullptr && !slabTried);
  cu.failOnMallocIdx = cu.mallocCalls;
  assert(getSlab(2) == nullptr && slabTried && cu.live.empty());
  cu.failOnMallocIdx = -1;
  // Simulate FORGET_HOOKS resetting tried=false so next fold can allocate once room is available.
  if (slabPtr) { (void)cu.freeBuf(slabPtr); slabPtr = nullptr; }
  slabTried = false;
  assert(getSlab(2) != nullptr && cu.live.size() == 1u && cu.liveBytes() == slabBytes);
  (void)cu.freeBuf(slabPtr);
  slabPtr = nullptr;
  slabTried = false;
  assert(cu.live.empty());

  std::printf("[PASS] testSoftWgState64Lifecycle\n");
}

static void testHighBitN4033() {
  // High-bit corner case: N = 4033 -> tiles = 64 (bit 63 active!), 1-token partial last tile (last = 1, lastW = 16),
  // rg4 = 1009 (last live row 4032, padded rows 4033..4035, last RG4 slot = 1008 < MAX_RG4 = 1024).
  constexpr int N = 4033;
  constexpr int TILES = (N + 63) / 64;
  constexpr int LAST = (N - 1) % 64 + 1;
  constexpr int LAST_W = 16;
  constexpr int RG4 = (N + 3) / 4;
  static_assert(TILES == 64 && LAST == 1 && RG4 == 1009 && RG4 <= MAX_RG4, "N=4033 geometry");

  // 1. Exact item partitioning across all 64 tiles for 4x3 (kind 0) and 4x4 (kind 1), hitting tile 63.
  for (int kind : {0, 1}) {
    const int nItems = itemCount(TILES, kind);
    uint64_t cov = 0ull;
    int lastQtEnd = -1;
    for (int it = 0; it < nItems; ++it) {
      int qt0 = 0, nq = 0; bool isP8 = false;
      itemPartition(TILES, kind, it, qt0, nq, isP8);
      assert(!isP8);
      for (int q = qt0; q < qt0 + nq; ++q) {
        assert(((cov >> q) & 1ull) == 0ull);
        cov |= (1ull << q);
      }
      lastQtEnd = qt0 + nq;
    }
    assert(cov == ~0ull && lastQtEnd == 64);
  }

  // 2. Bit 63 selection, cross-half tie breaking (tile 31 vs tile 63), and packMeta at tiles=64.
  {
    float rawP[64] = {};
    rawP[0] = 0.30f;
    rawP[31] = 0.35f;
    rawP[63] = 0.35f;
    const uint64_t mTie = gpuSimPickMask64(rawP, TILES, 0ull, false, false, 0.30f, 1, 0);
    assert(mTie == pickMaskRef(rawP, TILES, 0ull, false, false, 0.30f, 1, 0));
    // Must pick 31 first, then 63, then 0 (minKeep=3).
    assert(mTie == ((1ull << 0) | (1ull << 31) | (1ull << 63)));
    const uint32_t meta = packMeta(mTie, TILES);
    assert(metaCnt(meta) == 3 && metaHasTail(meta));
  }
  {
    float rawP[64] = {};
    rawP[63] = 0.60f;
    rawP[62] = 0.25f;
    rawP[32] = 0.15f;
    const uint64_t mHi = gpuSimPickMask64(rawP, TILES, 0ull, false, false, 0.80f, 3, 60);
    assert(mHi == pickMaskRef(rawP, TILES, 0ull, false, false, 0.80f, 3, 60));
    assert(mHi == ((1ull << 32) | (1ull << 62) | (1ull << 63)));
    assert(metaCnt(packMeta(mHi, TILES)) == 3 && metaHasTail(packMeta(mHi, TILES)));
  }

  // 3. Mode-1 / Mode-9 bias ranking at qt = 63 (bit 63 diag + bit 62 neighbor, no shift-by-64 UB).
  {
    float lse[64];
    for (int t = 0; t < 64; ++t) lse[t] = -12.f;
    lse[5] = 4.0f;
    lse[33] = 3.5f;
    lse[63] = 3.0f;
    const uint64_t m1 = biasRankMaskRef(lse, 64, 63, 3, 5, 2.6f, false, 1);
    assert(m1 == ((1ull << 5) | (1ull << 33) | (1ull << 62) | (1ull << 63)));
    assert(biasRankMaskRef(lse, 64, 63, 3, 5, 2.6f, false, 9) == ~0ull);
  }

  // 4. Last RG4 slot (rg = 1008, row0 = 4032, rt = 63) layout bounds & consumer mask parity.
  const size_t maxSlotEndU32 = (size_t)HEADER_U32 + ((size_t)(RG4 - 1) * 4u + 3u) * 64u * 2u + 64u * 2u;
  assert(maxSlotEndU32 <= SLOT_WORDS);
  std::vector<uint32_t> spBuf(SLOT_WORDS, 0u);
  spBuf[0] = 2u;
  spBuf[1] = 2u | 32u;  // own-row tile (bit 1) + #1270 optional tail (bit 5)
  spBuf[2] = (uint32_t)TILES;
  spBuf[3] = 4u;
  spBuf[6] = 0u;
  spBuf[7] = MAGIC_W64;
  uint64_t* masks = reinterpret_cast<uint64_t*>(spBuf.data() + HEADER_U32);
  for (int rg = 0; rg < RG4; ++rg) {
    for (int h = 0; h < 4; ++h) {
      for (int qt = 0; qt < TILES; ++qt) {
        // Deliberately omit bit 63 in synthetic masks to verify 8-bit forced tail vs 16-bit optional tail & own-row bit 63!
        masks[((size_t)rg * 4u + (size_t)h) * 64u + (size_t)qt] = (1ull << 0) | (1ull << 31) | (1ull << 32);
      }
    }
  }
  // Row 0 (rt = 0): 8-bit MUST force bit 63 (lastW = 16 < 64); 16-bit (#1270 bit 32 set) MUST preserve bit 63 == 0.
  const uint64_t m8Row0 = consumerMaskRef(spBuf.data(), N, N, 4, 60 * 64, 0, 0, 4, false, LAST_W, true);
  assert(((m8Row0 >> 63) & 1ull) == 1ull);
  const uint64_t m16Row0 = consumerMaskRef(spBuf.data(), N, N, 4, 60 * 64, 0, 0, 4, false, LAST_W, false);
  assert(((m16Row0 >> 63) & 1ull) == 0ull);
  assert(!metaHasTail(packMeta(m16Row0, TILES)));
  // Last live RG4 slot (rg = 1008, row0 = 4032, rt = 63): BOTH 8-bit and 16-bit MUST set bit 63 via own-row tile (spDiag & 2)!
  const uint64_t m8LastRg = consumerMaskRef(spBuf.data(), N, N, 4, 60 * 64, (RG4 - 1) * 4, 3, 4, false, LAST_W, true);
  const uint64_t m16LastRg = consumerMaskRef(spBuf.data(), N, N, 4, 60 * 64, (RG4 - 1) * 4, 3, 4, false, LAST_W, false);
  assert(((m8LastRg >> 63) & 1ull) == 1ull);
  assert(((m16LastRg >> 63) & 1ull) == 1ull);
  assert(metaHasTail(packMeta(m16LastRg, TILES)));
  // OOB padded row (row0 = 4036 = RG4 * 4): safe pad mask 7ull | (1ull << 63).
  const uint64_t mPad = consumerMaskRef(spBuf.data(), N, N, 4, 60 * 64, RG4 * 4, 0, 4, false, LAST_W, false);
  assert(mPad == (7ull | (1ull << 63)));

  // 5. 1-token ligand placed at the very last residue i = 4032 sets ONLY bit 63.
  std::vector<int> asym(N, 0);
  asym[N - 1] = 1;
  assert(shortTilesFromAsym(asym.data(), N, 128) == (1ull << 63));

  // 6. End-to-end numerical softmax-mass selector parity at N = 4033 (1-token partial tile 63).
  {
    const int rowsQ = 2 * TILES;
    std::mt19937 rng(4033u);
    std::normal_distribution<float> nd(0.f, 0.25f);
    std::vector<float> Q((size_t)rowsQ * 32u), K((size_t)N * 32u), B((size_t)rowsQ * (size_t)N);
    for (float& x : Q) x = nd(rng);
    for (float& x : K) x = nd(rng);
    for (float& x : B) x = -8.f + 0.1f * nd(rng);
    for (int r = 0; r < rowsQ; ++r) {
      B[(size_t)r * (size_t)N + (size_t)(4 * 64)] = 5.5f;
      B[(size_t)r * (size_t)N + (size_t)(37 * 64)] = 5.0f;
      B[(size_t)r * (size_t)N + (size_t)(N - 1)] = 6.5f;  // single live key k = 4032 in tile 63!
    }
    std::vector<float> tileP((size_t)TILES, 0.f);
    for (int r = 0; r < rowsQ; ++r) {
      std::vector<float> lse((size_t)TILES, -1e30f);
      float gmx = -1e30f;
      for (int kt = 0; kt < TILES; ++kt) {
        const int k0 = kt * 64, k1 = std::min(N, k0 + 64);
        float mx = -1e30f;
        std::vector<float> sc((size_t)(k1 - k0));
        for (int k = k0; k < k1; ++k) {
          float dot = 0.f;
          for (int d = 0; d < 32; ++d) dot += Q[(size_t)r * 32u + (size_t)d] * K[(size_t)k * 32u + (size_t)d];
          sc[(size_t)(k - k0)] = dot + B[(size_t)r * (size_t)N + (size_t)k];
          mx = std::max(mx, sc[(size_t)(k - k0)]);
        }
        float z = 0.f;
        for (float v : sc) z += std::exp2f(v - mx);
        lse[(size_t)kt] = mx + std::log2f(z);
        gmx = std::max(gmx, lse[(size_t)kt]);
      }
      float zAll = 0.f;
      for (int kt = 0; kt < TILES; ++kt) zAll += std::exp2f(lse[(size_t)kt] - gmx);
      for (int kt = 0; kt < TILES; ++kt) tileP[(size_t)kt] += std::exp2f(lse[(size_t)kt] - gmx) / zAll;
    }
    const uint64_t m = gpuSimPickMask64(tileP.data(), TILES, 0ull, false, false, 0.70f, 3, 60);
    assert(m == pickMaskRef(tileP.data(), TILES, 0ull, false, false, 0.70f, 3, 60));
    assert(((m >> 4) & 1ull) && ((m >> 37) & 1ull) && ((m >> 63) & 1ull));
    assert(popcount64(m) < TILES);
  }

  std::printf("[PASS] testHighBitN4033 (tiles=64, bit 63, last=1, rg4=1009)\n");
}

static void testEndToEndSelectorReference() {
  // End-to-end numerical simulation of 64-tile softmax-mass selector at N=4095 (tiles=64, last=63) and N=2049 (tiles=33, last=1):
  // checks Q*K^T + bias with -Inf padding for k >= N, 2 queries/tile, pooling, and exact top-mass recovery.
  for (int n : {2049, 4095, 4096}) {
    const int tiles = (n + 63) / 64;
    const int rowsQ = 2 * tiles;
    std::mt19937 rng((uint32_t)n);
    std::normal_distribution<float> nd(0.f, 0.25f);
    std::vector<float> Q((size_t)rowsQ * 32u), K((size_t)n * 32u), B((size_t)rowsQ * (size_t)n);
    for (float& x : Q) x = nd(rng);
    for (float& x : K) x = nd(rng);
    for (float& x : B) x = -8.f + 0.1f * nd(rng);
    // Inject strong attention peaks into tiles 2, 33 (or 32), and tiles - 1 for every sampled query.
    const int hotA = 2, hotB = (tiles > 35) ? 45 : 32, hotC = tiles - 1;
    for (int r = 0; r < rowsQ; ++r) {
      B[(size_t)r * (size_t)n + (size_t)(hotA * 64)] = 6.0f;
      B[(size_t)r * (size_t)n + (size_t)(hotB * 64)] = 5.5f;
      B[(size_t)r * (size_t)n + (size_t)(hotC * 64)] = 5.0f;
    }
    // Compute per-tile log2 LSE then softmax tile masses across all 64 tiles.
    std::vector<float> tileP((size_t)tiles, 0.f);
    for (int r = 0; r < rowsQ; ++r) {
      std::vector<float> lse((size_t)tiles, -1e30f);
      float gmx = -1e30f;
      for (int kt = 0; kt < tiles; ++kt) {
        const int k0 = kt * 64, k1 = std::min(n, k0 + 64);
        float mx = -1e30f;
        std::vector<float> sc((size_t)(k1 - k0));
        for (int k = k0; k < k1; ++k) {
          float dot = 0.f;
          for (int d = 0; d < 32; ++d) dot += Q[(size_t)r * 32u + (size_t)d] * K[(size_t)k * 32u + (size_t)d];
          sc[(size_t)(k - k0)] = dot + B[(size_t)r * (size_t)n + (size_t)k];
          mx = std::max(mx, sc[(size_t)(k - k0)]);
        }
        float z = 0.f;
        for (float v : sc) z += std::exp2f(v - mx);
        lse[(size_t)kt] = mx + std::log2f(z);
        gmx = std::max(gmx, lse[(size_t)kt]);
      }
      float zAll = 0.f;
      for (int kt = 0; kt < tiles; ++kt) zAll += std::exp2f(lse[(size_t)kt] - gmx);
      for (int kt = 0; kt < tiles; ++kt) tileP[(size_t)kt] += std::exp2f(lse[(size_t)kt] - gmx) / zAll;
    }
    const uint64_t m = gpuSimPickMask64(tileP.data(), tiles, 0ull, false, false, 0.70f, 3, 60);
    assert(m == pickMaskRef(tileP.data(), tiles, 0ull, false, false, 0.70f, 3, 60));
    assert(((m >> hotA) & 1ull) && ((m >> hotB) & 1ull) && ((m >> hotC) & 1ull));
    assert(popcount64(m) < tiles);  // genuinely sparse!
  }
  std::printf("[PASS] testEndToEndSelectorReference\n");
}

#endif  // LF_FL_SP_LONG64 != 0

int main() {
#if LF_FL_SP_LONG64 == 0
  static_assert(LF_FL_SP_LONG64 == 0, "default OFF");
  static_assert(LF_FL_SP_LONG64_ENV == 0, "default ENV OFF");
  std::printf("[PASS] LF_FL_SP_LONG64=0 default-OFF build clean\n");
#else
  testSmemAndLseSwizzle();
  testBitOpsAndMeta();
  testEligibilityAndFallbacks();
  testPickMask64AndTies();
  testBiasRankMode1AndMode9();
  testPartitionsAndBoundaryLengths();
  testSoftWgState64Lifecycle();
  testHighBitN4033();
  testEndToEndSelectorReference();
  std::printf("[ALL PASS] warp-hopper 64-tile host test suite (LF_FL_SP_LONG64=%d, LF_FL_SP_LONG64_ENV=%d)\n",
              LF_FL_SP_LONG64, LF_FL_SP_LONG64_ENV);
#endif
  return 0;
}
