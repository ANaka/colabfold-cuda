// Host C++17 unit tests for bioemu2/src/toksp.h (no GPU required).
// Build & run:
//   /opt/homebrew/bin/g++-15 -std=c++17 -O2 -Wall -Wextra -Werror bioemu2/test_toksp.cpp -o /tmp/test_toksp && /tmp/test_toksp

#define LF_BE2_TOKSP_HOST_TEST 1
#include "src/toksp.h"
static_assert(LF_BE2_TOKEN_SP == 0, "LF_BE2_TOKEN_SP must default to 0");
static_assert(LF_BE2_TOKEN_SP_ENV == 0, "LF_BE2_TOKEN_SP_ENV must default to 0");

#include <cassert>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <vector>

namespace {

void testDormantAndPolicy() {
  be2_toksp::Policy pDef;
  pDef.enabled = false;
  assert(!be2_toksp::eligibleShape(1024, 16, 48, pDef));

  be2_toksp::Policy pOn;
  pOn.enabled = true;
  assert(!be2_toksp::eligibleShape(512, 16, 48, pOn));
  assert(be2_toksp::eligibleShape(513, 16, 48, pOn));
  assert(be2_toksp::eligibleShape(1024, 16, 48, pOn));
  assert(be2_toksp::eligibleShape(1025, 16, 48, pOn));
  assert(be2_toksp::eligibleShape(4096, 16, 48, pOn));
  assert(!be2_toksp::eligibleShape(4097, 16, 48, pOn));
  assert(!be2_toksp::eligibleShape(1024, 8, 48, pOn));
  assert(!be2_toksp::eligibleShape(1024, 16, 32, pOn));
  assert(be2_toksp::numQTiles(513) == 9);
  assert(be2_toksp::numKTiles(513) == 17);
  assert(be2_toksp::numQTiles(4096) == 64);
  assert(be2_toksp::numKTiles(4096) == 128);
}

void test64BitLayouts() {
  // Check 64-bit size_t layouts for large S and T without 32-bit overflow.
  const auto fl = be2_toksp::foldCacheLayout(16, 16, 4096);
  assert(fl.offKValidBits == 0);
  assert(fl.offKLiveCnt > fl.offKValidBits);
  assert(fl.offTotalLive > fl.offKLiveCnt);
  assert(fl.offBMax > fl.offTotalLive);
  assert(fl.offBRowMean > fl.offBMax);
  assert(fl.totalBytes > fl.offBRowMean);
  assert((fl.totalBytes & 255u) == 0u);

  const auto slLarge = be2_toksp::stepScratchLayout(65535, 4096);
  assert(slLarge.totalBytes > (size_t)INT_MAX);
  assert(slLarge.offCoarseList > slLarge.offCoarseCnt);
  assert(slLarge.totalBytes > slLarge.offCoarseList);
  assert((slLarge.totalBytes & 255u) == 0u);

  // S=1, 5, 8 stepScratchBytes checks across active T sizes (plus invalid bounds -> 0).
  assert(be2_toksp::stepScratchBytes(0, 600) == 0);
  assert(be2_toksp::stepScratchBytes(1, 0) == 0);
  assert(be2_toksp::stepScratchBytes(1, be2_toksp::MAX_T + 1) == 0);
  for (int T : {513, 515, 600, 777, 1200, 4096}) {
    const size_t b1 = be2_toksp::stepScratchBytes(1, T);
    const size_t b5 = be2_toksp::stepScratchBytes(5, T);
    const size_t b8 = be2_toksp::stepScratchBytes(8, T);
    assert(b1 > 0 && b5 > b1 && b8 > b5);
    assert((b1 & 255u) == 0u && (b5 & 255u) == 0u && (b8 & 255u) == 0u);
    const auto sl8 = be2_toksp::stepScratchLayout(8, T);
    assert(sl8.totalBytes == b8);
    assert(sl8.offFineList > sl8.offFineCnt && sl8.offCoarseList > sl8.offCoarseCnt);
  }
}

void testBiasPoolingWithPadMask() {
  const int layers = 2, heads = 4, T = 70;
  const int nq = be2_toksp::numQTiles(T);
  const int nk = be2_toksp::numKTiles(T);
  assert(nq == 2 && nk == 3);  // blocks: [0..31], [32..63], [64..69]

  std::vector<int> keyMask(T, 1);
  // Mask out the entire middle block kb=1 ([32..63]), and half of trailing block kb=2 ([67..69]).
  for (int k = 32; k < 64; ++k) keyMask[k] = 0;
  keyMask[67] = 0;
  keyMask[68] = 0;
  keyMask[69] = 0;

  std::vector<uint32_t> kValidBits(nk, 0u);
  std::vector<uint8_t> kLiveCnt(nk, 0u);
  const int totalLive = be2_toksp::buildKeyMaskHost(keyMask.data(), T, kValidBits.data(), kLiveCnt.data());
  assert(totalLive == 35);
  assert(kLiveCnt[0] == 32);
  assert(kLiveCnt[1] == 0);
  assert(kLiveCnt[2] == 3);
  assert(kValidBits[2] == 0x7u);

  std::vector<float> bias((size_t)layers * heads * T * T, 0.f);
  for (int l = 0; l < layers; ++l) {
    for (int h = 0; h < heads; ++h) {
      float* bh = bias.data() + ((size_t)l * heads + h) * T * T;
      for (int q = 0; q < T; ++q) {
        for (int k = 0; k < T; ++k) {
          if (keyMask[k] == 0) {
            // Put NaN and huge values in masked keys: pooling MUST ignore them completely!
            bh[(size_t)q * T + k] = (k % 2 == 0) ? std::numeric_limits<float>::quiet_NaN() : 1e9f;
          } else {
            bh[(size_t)q * T + k] = 10.0f + 0.1f * (float)(q % 7) + (float)(k / 32) * 2.0f + (float)l;
          }
        }
      }
    }
  }

  std::vector<float> bMax((size_t)layers * heads * nq * nk, 0.f);
  std::vector<float> bRowMean((size_t)layers * heads * T * nk, 0.f);
  be2_toksp::poolBiasHost(bias.data(), kValidBits.data(), kLiveCnt.data(),
                          layers, heads, T, bMax.data(), bRowMean.data());

  for (int l = 0; l < layers; ++l) {
    for (int h = 0; h < heads; ++h) {
      for (int q = 0; q < T; ++q) {
        const size_t base = (((size_t)l * heads + h) * T + q) * nk;
        const float expected0 = 10.0f + 0.1f * (float)(q % 7) + (float)l;
        const float expected2 = expected0 + 4.0f;
        assert(std::fabs(bRowMean[base + 0] - expected0) < 1e-4f);
        assert(bRowMean[base + 1] == 0.f);  // fully masked block must be 0
        assert(std::fabs(bRowMean[base + 2] - expected2) < 1e-4f);
      }
      for (int qt = 0; qt < nq; ++qt) {
        const size_t mbase = (((size_t)l * heads + h) * nq + qt) * nk;
        assert(std::isfinite(bMax[mbase + 0]));
        assert(std::isinf(bMax[mbase + 1]) && bMax[mbase + 1] < 0.f);  // -INFINITY
        assert(std::isfinite(bMax[mbase + 2]));
        assert(bMax[mbase + 2] <= 0.f && std::fabs(bMax[mbase + 2]) < 1e-5f);  // centered max is 0
      }
    }
  }

  // Now put a NaN on a LIVE key -> must taint bRowMean and bMax (fail-closed).
  bias[5 * T + 3] = std::numeric_limits<float>::quiet_NaN();
  be2_toksp::poolBiasHost(bias.data(), kValidBits.data(), kLiveCnt.data(),
                          layers, heads, T, bMax.data(), bRowMean.data());
  assert(std::isnan(bRowMean[5 * nk + 0]));
  assert(std::isnan(bMax[0]));

  // Live +Inf and -Inf bias values must also fail closed (non-finite bMax/bRowMean).
  for (float infVal : {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
    bias[5 * T + 3] = 10.0f;
    bias[2 * T + 1] = infVal;
    std::fill(bMax.begin(), bMax.end(), 0.f);
    std::fill(bRowMean.begin(), bRowMean.end(), 0.f);
    be2_toksp::poolBiasHost(bias.data(), kValidBits.data(), kLiveCnt.data(),
                            layers, heads, T, bMax.data(), bRowMean.data());
    assert(!std::isfinite(bMax[0]));
    assert(!std::isfinite(bRowMean[2 * nk + 0]));
    bias[2 * T + 1] = 10.0f;
  }

  // Odd T sizes (515, 777) in poolBiasHost (trailing partial Q tile and partial K block).
  for (int oddT : {515, 777}) {
    const int onq = be2_toksp::numQTiles(oddT);
    const int onk = be2_toksp::numKTiles(oddT);
    assert(oddT % be2_toksp::BN != 0 && oddT % be2_toksp::BQ != 0);
    std::vector<int> km(oddT, 1);
    km[oddT - 1] = 0;  // keep trailing block partially live
    std::vector<uint32_t> kv(onk, 0u);
    std::vector<uint8_t> kl(onk, 0u);
    const int tot = be2_toksp::buildKeyMaskHost(km.data(), oddT, kv.data(), kl.data());
    assert(tot == oddT - 1);
    std::vector<float> ob((size_t)oddT * oddT, 0.f);
    for (int q = 0; q < oddT; ++q) {
      for (int k = 0; k < oddT; ++k) {
        ob[(size_t)q * oddT + k] = km[k] ? (1.5f + 0.01f * (float)(q % 11) - 0.02f * (float)(k % 13))
                                         : std::numeric_limits<float>::quiet_NaN();
      }
    }
    std::vector<float> obMax((size_t)onq * onk, 0.f);
    std::vector<float> obMean((size_t)oddT * onk, 0.f);
    be2_toksp::poolBiasHost(ob.data(), kv.data(), kl.data(), 1, 1, oddT, obMax.data(), obMean.data());
    for (int qt = 0; qt < onq; ++qt) {
      float mx = -std::numeric_limits<float>::infinity();
      for (int kb = 0; kb < onk; ++kb) {
        const float v = obMax[(size_t)qt * onk + kb];
        assert(std::isfinite(v) && v <= 0.f);
        if (v > mx) mx = v;
      }
      assert(std::fabs(mx) < 1e-5f);
    }
    for (int q = 0; q < oddT; ++q) {
      for (int kb = 0; kb < onk; ++kb) {
        assert(std::isfinite(obMean[(size_t)q * onk + kb]));
      }
    }
  }
}

void testPartitionConservationAndExactCoarse() {
  for (int T : {513, 515, 600, 777, 1025, 1200, 4096}) {
    const int nk = be2_toksp::numKTiles(T);
    const int nq = be2_toksp::numQTiles(T);
    std::vector<int> keyMask(T, 1);
    // Trailing padding + one interior masked block if nk >= 6.
    for (int k = T - 17; k < T; ++k) keyMask[k] = 0;
    if (nk >= 6) {
      for (int k = 96; k < 128; ++k) keyMask[k] = 0;
    }

    std::vector<uint32_t> kValidBits(nk, 0u);
    std::vector<uint8_t> kLiveCnt(nk, 0u);
    const int totalLive = be2_toksp::buildKeyMaskHost(keyMask.data(), T, kValidBits.data(), kLiveCnt.data());

    std::vector<float> scores(nk, 0.f);
    for (int kb = 0; kb < nk; ++kb) scores[kb] = -0.1f * (float)kb;
    scores[nk - 2] = 3.5f;  // strong distant block

    for (int qt = 0; qt < nq; qt += std::max(1, nq / 3)) {
      const auto part = be2_toksp::selectPartitionHost(scores.data(), kLiveCnt.data(), qt, nk, 4, 1, false);
      int sumFine = 0, sumCoarse = 0;
      std::vector<bool> seen(nk, false);
      for (uint8_t kb : part.fineList) {
        assert(kb < nk);
        assert(!seen[kb]);
        seen[kb] = true;
        assert(kLiveCnt[kb] > 0);
        const bool bit = kb < 64 ? ((part.maskLo >> kb) & 1ull) != 0 : ((part.maskHi >> (kb - 64)) & 1ull) != 0;
        assert(bit);
        sumFine += kLiveCnt[kb];
      }
      for (uint8_t kb : part.coarseList) {
        assert(kb < nk);
        assert(!seen[kb]);
        seen[kb] = true;
        assert(kLiveCnt[kb] > 0);
        const bool bit = kb < 64 ? ((part.maskLo >> kb) & 1ull) != 0 : ((part.maskHi >> (kb - 64)) & 1ull) != 0;
        assert(!bit);
        sumCoarse += kLiveCnt[kb];
      }
      // Exact partition weight conservation: zero dropped keys, zero overlap.
      assert(sumFine + sumCoarse == totalLive);
      for (int kb = 0; kb < nk; ++kb) {
        assert(seen[kb] == (kLiveCnt[kb] > 0));
      }
    }

    // Non-finite score (NaN, +Inf, -Inf) must force all live blocks into fineList with empty coarseList.
    for (float badSc : {std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity()}) {
      scores[0] = badSc;
      const auto partBad = be2_toksp::selectPartitionHost(scores.data(), kLiveCnt.data(), 0, nk, 4, 1, false);
      assert(partBad.coarseList.empty());
      int sumAllFine = 0;
      for (uint8_t kb : partBad.fineList) sumAllFine += kLiveCnt[kb];
      assert(sumAllFine == totalLive);
    }
  }

  // Single live block (nLiveBlks == 1): all other blocks masked -> fineList={onlyKb}, coarseList empty.
  {
    const int T = 520;
    const int nk = be2_toksp::numKTiles(T);
    std::vector<int> keyMask(T, 0);
    for (int k = 96; k < 128; ++k) keyMask[k] = 1;  // only kb == 3 is live
    std::vector<uint32_t> kValidBits(nk, 0u);
    std::vector<uint8_t> kLiveCnt(nk, 0u);
    const int totalLive = be2_toksp::buildKeyMaskHost(keyMask.data(), T, kValidBits.data(), kLiveCnt.data());
    assert(totalLive == 32);
    std::vector<float> scores(nk, -1.f);
    scores[3] = 2.5f;
    const auto partOne = be2_toksp::selectPartitionHost(scores.data(), kLiveCnt.data(), 0, nk, 4, 1, false);
    assert(partOne.fineList.size() == 1 && partOne.fineList[0] == 3);
    assert(partOne.coarseList.empty());
    assert(partOne.maskLo == (1ull << 3) && partOne.maskHi == 0ull);
  }

  // All keys masked (totalLive == 0): both lists must be empty.
  {
    const int T = 520;
    const int nk = be2_toksp::numKTiles(T);
    std::vector<int> keyMask(T, 0);
    std::vector<uint32_t> kValidBits(nk, 0u);
    std::vector<uint8_t> kLiveCnt(nk, 0u);
    const int totalLive = be2_toksp::buildKeyMaskHost(keyMask.data(), T, kValidBits.data(), kLiveCnt.data());
    assert(totalLive == 0);
    std::vector<float> scores(nk, 0.f);
    const auto partEmpty = be2_toksp::selectPartitionHost(scores.data(), kLiveCnt.data(), 0, nk, 4, 1, false);
    assert(partEmpty.fineList.empty() && partEmpty.coarseList.empty());
    assert(partEmpty.maskLo == 0ull && partEmpty.maskHi == 0ull);
  }

  // Numerical exactness check: block-constant K, V, bias -> fine+coarse output == dense output.
  {
    const int T = 544, D = 48;
    const int nk = be2_toksp::numKTiles(T);
    std::vector<int> keyMask(T, 1);
    for (int k = 520; k < T; ++k) keyMask[k] = 0;       // partial final block (24 live)
    for (int k = 160; k < 192; ++k) keyMask[k] = 0;     // fully masked block kb=5
    std::vector<uint32_t> kValidBits(nk, 0u);
    std::vector<uint8_t> kLiveCnt(nk, 0u);
    const int totalLive = be2_toksp::buildKeyMaskHost(keyMask.data(), T, kValidBits.data(), kLiveCnt.data());
    assert(totalLive == 488);

    std::vector<float> Q(D), K((size_t)T * D), V((size_t)T * D), b(T);
    for (int d = 0; d < D; ++d) Q[d] = 0.05f * (float)((d % 7) - 3);
    for (int kb = 0; kb < nk; ++kb) {
      for (int r = 0; r < be2_toksp::BN && kb * be2_toksp::BN + r < T; ++r) {
        const int k = kb * be2_toksp::BN + r;
        b[k] = -0.2f * (float)(kb % 5);
        for (int d = 0; d < D; ++d) {
          K[(size_t)k * D + d] = 0.03f * (float)(((kb + d) % 9) - 4);
          V[(size_t)k * D + d] = 0.1f * (float)((kb % 4) + (d % 3));
        }
      }
    }

    // Dense reference
    const float scale = 1.f / std::sqrt((float)D);
    float mDense = -std::numeric_limits<float>::infinity();
    std::vector<float> logits(T, -std::numeric_limits<float>::infinity());
    for (int k = 0; k < T; ++k) {
      if (!keyMask[k]) continue;
      float dot = 0.f;
      for (int d = 0; d < D; ++d) dot += Q[d] * K[(size_t)k * D + d];
      logits[k] = dot * scale + b[k];
      if (logits[k] > mDense) mDense = logits[k];
    }
    double lDense = 0.0;
    std::vector<double> oDense(D, 0.0);
    for (int k = 0; k < T; ++k) {
      if (!keyMask[k]) continue;
      const double w = std::exp((double)(logits[k] - mDense));
      lDense += w;
      for (int d = 0; d < D; ++d) oDense[d] += w * V[(size_t)k * D + d];
    }
    for (int d = 0; d < D; ++d) oDense[d] /= lDense;

    // Fine+coarse exact-partition output
    std::vector<float> scores(nk, 0.f);
    scores[0] = 10.f;
    const auto part = be2_toksp::selectPartitionHost(scores.data(), kLiveCnt.data(), 0, nk, 4, 1, false);
    assert(!part.coarseList.empty());
    float mSp = -std::numeric_limits<float>::infinity();
    std::vector<float> fineLogits, coarseLogits;
    std::vector<int> fineKeys;
    for (uint8_t kb : part.fineList) {
      for (int r = 0; r < be2_toksp::BN && kb * be2_toksp::BN + r < T; ++r) {
        const int k = kb * be2_toksp::BN + r;
        if (!keyMask[k]) continue;
        float dot = 0.f;
        for (int d = 0; d < D; ++d) dot += Q[d] * K[(size_t)k * D + d];
        const float sc = dot * scale + b[k];
        fineKeys.push_back(k);
        fineLogits.push_back(sc);
        if (sc > mSp) mSp = sc;
      }
    }
    for (uint8_t kb : part.coarseList) {
      const int k0 = kb * be2_toksp::BN;
      std::vector<float> km(D, 0.f);
      float bm = 0.f;
      for (int r = 0; r < be2_toksp::BN && k0 + r < T; ++r) {
        if (!keyMask[k0 + r]) continue;
        bm += b[k0 + r];
        for (int d = 0; d < D; ++d) km[d] += K[(size_t)(k0 + r) * D + d];
      }
      bm /= (float)kLiveCnt[kb];
      for (int d = 0; d < D; ++d) km[d] /= (float)kLiveCnt[kb];
      float dot = 0.f;
      for (int d = 0; d < D; ++d) dot += Q[d] * km[d];
      const float sc = dot * scale + bm + std::log((float)kLiveCnt[kb]);
      coarseLogits.push_back(sc);
      if (sc > mSp) mSp = sc;
    }
    double lSp = 0.0;
    std::vector<double> oSp(D, 0.0);
    for (size_t i = 0; i < fineKeys.size(); ++i) {
      const double w = std::exp((double)(fineLogits[i] - mSp));
      lSp += w;
      for (int d = 0; d < D; ++d) oSp[d] += w * V[(size_t)fineKeys[i] * D + d];
    }
    for (size_t i = 0; i < part.coarseList.size(); ++i) {
      const uint8_t kb = part.coarseList[i];
      const int k0 = kb * be2_toksp::BN;
      std::vector<double> vm(D, 0.0);
      for (int r = 0; r < be2_toksp::BN && k0 + r < T; ++r) {
        if (!keyMask[k0 + r]) continue;
        for (int d = 0; d < D; ++d) vm[d] += V[(size_t)(k0 + r) * D + d];
      }
      for (int d = 0; d < D; ++d) vm[d] /= (double)kLiveCnt[kb];
      const double w = std::exp((double)(coarseLogits[i] - mSp));
      lSp += w;
      for (int d = 0; d < D; ++d) oSp[d] += w * vm[d];
    }
    for (int d = 0; d < D; ++d) {
      oSp[d] /= lSp;
      assert(std::fabs(oSp[d] - oDense[d]) < 1e-6);
    }
  }
}

void testGramBypass() {
  const int live = 1024, D = 48;
  const double denom = (double)live * live * D;
  assert(be2_toksp::gramBypassPassHost(1.0 * denom, 10.0 * denom, live, D, 3.5f));
  assert(!be2_toksp::gramBypassPassHost(4.0 * denom, 10.0 * denom, live, D, 3.5f));
  // Cancellation guard: tot=0, totAbs*1e-4 > tauMs -> fail closed (false).
  assert(!be2_toksp::gramBypassPassHost(0.0, 40000.0 * denom, live, D, 3.5f));
  // NaN / Inf / totalLive==0 -> fail closed (false).
  assert(!be2_toksp::gramBypassPassHost(std::numeric_limits<double>::quiet_NaN(), denom, live, D, 3.5f));
  assert(!be2_toksp::gramBypassPassHost(denom, std::numeric_limits<double>::infinity(), live, D, 3.5f));
  assert(!be2_toksp::gramBypassPassHost(0.0, 0.0, 0, D, 3.5f));
}

}  // namespace

int main() {
  testDormantAndPolicy();
  test64BitLayouts();
  testBiasPoolingWithPadMask();
  testPartitionConservationAndExactCoarse();
  testGramBypass();
  std::printf("test_toksp: all checks passed\n");
  return 0;
}
