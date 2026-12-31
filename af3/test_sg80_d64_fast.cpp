// Offline CPU-only regression & reference simulation for lean fixed-K D=64 sparse TriAttn
// (LF_SPARSE_GRID80_D64_FAST in af3/src/sparsegrid80_d64.{cuh,_tu.cu}).
//
// Compile & run:
//   /opt/homebrew/bin/g++-15 -std=c++17 -O2 -Wall -Wextra -Werror af3/test_sg80_d64_fast.cpp -o /tmp/test_sg80_d64_fast && /tmp/test_sg80_d64_fast

#define LF_SG80_D64_HOST_ONLY 1
#define LF_SPARSE_GRID80_D64 1
#define LF_SPARSE_GRID80_D64_FAST 1
#include "src/sparsegrid80_d64.cuh"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using namespace sparsegrid80_d64;

namespace {

// ---------------------------------------------------------------------------
// Exact IEEE-754 binary16 <-> binary32 bit-level conversions (no CUDA needed)
// ---------------------------------------------------------------------------
uint16_t f32ToF16Bits(float f) {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  const uint32_t sign = (u >> 16) & 0x8000u;
  const uint32_t exp = (u >> 23) & 0xFFu;
  const uint32_t mant = u & 0x7FFFFFu;
  if (exp == 0xFFu) {
    if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);  // Inf
    return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));   // qNaN
  }
  const int e = static_cast<int>(exp) - 127 + 15;
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);  // overflow -> Inf
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);
    const uint32_t m = mant | 0x800000u;
    const int shift = 14 - e;
    const uint32_t halfBit = 1u << (shift - 1);
    const uint32_t rounded = (m + halfBit - 1u + ((m >> shift) & 1u)) >> shift;
    return static_cast<uint16_t>(sign | rounded);
  }
  const uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
  if (rounded & 0x00800000u) {
    const int e2 = e + 1;
    if (e2 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e2) << 10));
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | (rounded >> 13));
}

float f16BitsToF32(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t out = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      int e = -14;
      uint32_t m = mant;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

bool f16IsNonFinite(uint16_t h) {
  return (h & 0x7C00u) == 0x7C00u;
}

constexpr uint16_t F16_QNAN = 0x7E00u;
constexpr uint16_t F16_PINF = 0x7C00u;
constexpr uint16_t F16_NINF = 0xFC00u;

// ---------------------------------------------------------------------------
// Exact CPU Reference of D64Fast Pipeline:
//   1) d64_fast_pool_qkv_k  (RB=8 all-row Q mean+RMS, norm-weighted K mean+RMS, V NaN/Inf)
//   2) d64_fast_agg_bias_k  (b_lse, b_mean, b_pmass with bitwise non-finite guard)
//   3) d64_fast_topk_k      (transposed K_blk dot + score + 3-tier ord + uint32 binary search)
// ---------------------------------------------------------------------------
struct RefOutputs {
  std::vector<uint16_t> qBlk;   // [G*H, NQ_BLK, 64]
  std::vector<float> qRad;      // [G*H, NQ_BLK]
  std::vector<uint8_t> qBad;    // [G*H, NQ_BLK]
  std::vector<uint16_t> kBlk;   // [G*H, 8, NK_BLK, 8] (transposed layout!)
  std::vector<float> kRad;      // [G*H, NK_BLK]
  std::vector<uint8_t> kBad;    // [G*H, NK_BLK]
  std::vector<float> bLse;      // [H, NQ_BLK, NK_BLK]
  std::vector<float> bMean;     // [H, NQ_BLK, NK_BLK]
  std::vector<float> bPm;       // [H, NQ_BLK, NK_BLK]
  std::vector<int32_t> blkIdx;  // [G*H, NQ_BLK, kOut]
  int nqBlk = 0;
  int nkBlk = 0;
  int G = 0;
  int kOut = 0;
};

// Exact mirror of GPU warp binary search in d64_fast_topk_k (lowest-index tie breaking, ascending output).
std::vector<int32_t> warpBsearchTopK(const std::vector<uint32_t>& ord, int nkKeep) {
  const int nkBlk = static_cast<int>(ord.size());
  const int kOut = std::min(nkKeep, nkBlk);
  std::vector<int32_t> out;
  out.reserve(static_cast<size_t>(kOut));
  if (kOut >= nkBlk) {
    for (int i = 0; i < nkBlk; ++i) out.push_back(i);
    return out;
  }

  uint32_t hiKey = 0u, loKey = 0xFFFFFFFFu;
  for (uint32_t k : ord) {
    hiKey = std::max(hiKey, k);
    loKey = std::min(loKey, k);
  }

  uint32_t lo = loKey, hi = hiKey, thr = lo;
  int gtCnt = -1;
  for (int it = 0; it < 32; ++it) {
    const uint32_t mid = lo + ((hi - lo) >> 1);
    int cnt = 0;
    for (int idx = 0; idx < nkBlk; ++idx) {
      if (ord[idx] > mid) ++cnt;
    }
    if (cnt == kOut) {
      thr = mid;
      gtCnt = cnt;
      break;
    }
    if (cnt > kOut) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
    if (lo >= hi) {
      thr = lo;
      break;
    }
  }

  if (gtCnt == kOut) {
    for (int idx = 0; idx < nkBlk; ++idx) {
      if (ord[idx] > thr) out.push_back(idx);
    }
  } else {
    int gtTot = 0;
    for (int idx = 0; idx < nkBlk; ++idx) {
      if (ord[idx] > thr) ++gtTot;
    }
    const int eqNeed = kOut - gtTot;
    int eqTaken = 0;
    for (int idx = 0; idx < nkBlk; ++idx) {
      if (ord[idx] > thr) {
        out.push_back(idx);
      } else if (ord[idx] == thr && eqTaken < eqNeed) {
        out.push_back(idx);
        ++eqTaken;
      }
    }
  }
  return out;
}

// Brute-force ground-truth Top-K with identical tie-breaking (highest ord, lowest index, sorted ascending).
std::vector<int32_t> bruteTopK(const std::vector<uint32_t>& ord, int nkKeep) {
  const int nkBlk = static_cast<int>(ord.size());
  const int kOut = std::min(nkKeep, nkBlk);
  std::vector<int32_t> idx(nkBlk);
  std::iota(idx.begin(), idx.end(), 0);
  std::stable_sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) {
    if (ord[a] != ord[b]) return ord[a] > ord[b];
    return a < b;
  });
  idx.resize(static_cast<size_t>(kOut));
  std::sort(idx.begin(), idx.end());
  return idx;
}

RefOutputs runFastSelectorRef(const std::vector<uint16_t>& qkvg,
                              const std::vector<uint16_t>& biasLog2,
                              int stride, int B, int N, int heads, float scale,
                              int nkKeep, bool pinDiag, bool pinTail, bool pinAnchor,
                              int rStride = 1, bool checkV = true) {
  RefOutputs r{};
  r.G = (B + D64_RB - 1) / D64_RB;
  r.nqBlk = (N + D64_QB - 1) / D64_QB;
  r.nkBlk = (N + D64_BK - 1) / D64_BK;
  r.kOut = std::min(nkKeep, r.nkBlk);

  const size_t GH = static_cast<size_t>(r.G) * static_cast<size_t>(heads);
  const size_t Wd = static_cast<size_t>(heads) * D64_D;
  const size_t posStride = 4 * Wd;
  const size_t rowStride = static_cast<size_t>(N) * posStride;

  r.qBlk.assign(GH * r.nqBlk * D64_D, 0u);
  r.qRad.assign(GH * r.nqBlk, 0.0f);
  r.qBad.assign(GH * r.nqBlk, 0u);
  r.kBlk.assign(GH * r.nkBlk * D64_D, 0u);
  r.kRad.assign(GH * r.nkBlk, 0.0f);
  r.kBad.assign(GH * r.nkBlk, 0u);
  r.bLse.assign(static_cast<size_t>(heads) * r.nqBlk * r.nkBlk, 0.0f);
  r.bMean.assign(static_cast<size_t>(heads) * r.nqBlk * r.nkBlk, 0.0f);
  r.bPm.assign(static_cast<size_t>(heads) * r.nqBlk * r.nkBlk, 0.0f);
  r.blkIdx.assign(GH * r.nqBlk * static_cast<size_t>(r.kOut), -1);

  // Stage 1: d64_fast_pool_qkv_k
  for (int g = 0; g < r.G; ++g) {
    const int b0 = g * D64_RB;
    const int b1 = std::min(B, b0 + D64_RB);
    const int nRows = b1 - b0;
    for (int h = 0; h < heads; ++h) {
      const size_t gh = static_cast<size_t>(g) * heads + h;
      for (int qb = 0; qb < r.nqBlk; ++qb) {
        double qSum[D64_D] = {};
        double qSqSum = 0.0;
        int totCnt = 0;
        bool qBadAny = false;

        for (int w = 0; w < 4; ++w) {
          const int kb = qb * 4 + w;
          const int k0 = kb * D64_BK;
          const int k1 = std::min(N, k0 + D64_BK);
          const int nTok = (k0 < N) ? (k1 - k0) : 0;
          if (nTok <= 0) continue;

          double kAcc[D64_D] = {};
          double kWsum = 0.0;
          double kWSqSum = 0.0;
          bool kBadAny = false;
          int nSamples = 0;

          for (int rr = 0; rr < nRows; rr += rStride) {
            const size_t rowBase = static_cast<size_t>(b0 + rr) * rowStride + static_cast<size_t>(h) * D64_D;
            for (int t = 0; t < nTok; ++t) {
              const size_t base = rowBase + static_cast<size_t>(k0 + t) * posStride;
              double n2 = 0.0;
              float kf[D64_D];
              for (int d = 0; d < D64_D; ++d) {
                const uint16_t qu = qkvg[base + d];
                const uint16_t ku = qkvg[base + Wd + d];
                if (f16IsNonFinite(qu)) qBadAny = true;
                if (f16IsNonFinite(ku)) kBadAny = true;
                if (checkV && f16IsNonFinite(qkvg[base + 2 * Wd + d])) kBadAny = true;
                const float qf = f16BitsToF32(qu);
                const float kv = f16BitsToF32(ku);
                qSum[d] += qf;
                qSqSum += static_cast<double>(qf) * qf;
                kf[d] = kv;
                n2 += static_cast<double>(kv) * kv;
              }
              const double wt = std::sqrt(n2 + 1e-8);
              kWsum += wt;
              kWSqSum += wt * n2;
              for (int d = 0; d < D64_D; ++d) kAcc[d] += static_cast<double>(kf[d]) * wt;
              ++nSamples;
            }
          }
          totCnt += nSamples;

          if (kb < r.nkBlk) {
            const float invKw = (nSamples > 0 && !(kWsum <= 1e-8) && std::isfinite(kWsum))
                                    ? static_cast<float>(1.0 / kWsum)
                                    : 0.0f;
            float muKsq = 0.0f;
            for (int d = 0; d < D64_D; ++d) {
              const float km = static_cast<float>(kAcc[d]) * invKw;
              muKsq += km * km;
              const uint16_t packed = f32ToF16Bits(km);
              if (f16IsNonFinite(packed)) kBadAny = true;
              // Exact transposed K_blk layout: [G*H, 8, NK_BLK, 8]
              const int g8 = d >> 3;
              const int loc = d & 7;
              r.kBlk[((gh * 8 + g8) * r.nkBlk + kb) * 8 + loc] = packed;
            }
            const float kVar = std::max(0.0f, static_cast<float>(kWSqSum) * invKw - muKsq);
            const float kRad = (nSamples > 0) ? std::sqrt(kVar) : 0.0f;
            if (nSamples > 0 && !std::isfinite(kRad)) kBadAny = true;
            r.kRad[gh * r.nkBlk + kb] = std::isfinite(kRad) ? kRad : 0.0f;
            r.kBad[gh * r.nkBlk + kb] = kBadAny ? 1u : 0u;
          }
        }

        const float invTot = (totCnt > 0) ? (1.0f / static_cast<float>(totCnt)) : 0.0f;
        float muQsq = 0.0f;
        for (int d = 0; d < D64_D; ++d) {
          const float qm = static_cast<float>(qSum[d]) * invTot;
          muQsq += qm * qm;
          const uint16_t packed = f32ToF16Bits(qm);
          if (totCnt > 0 && f16IsNonFinite(packed)) qBadAny = true;
          r.qBlk[(gh * r.nqBlk + qb) * D64_D + d] = packed;
        }
        const float qRad = (totCnt > 0)
                               ? std::sqrt(std::max(0.0f, static_cast<float>(qSqSum) * invTot - muQsq))
                               : 0.0f;
        if (totCnt > 0 && !std::isfinite(qRad)) qBadAny = true;
        r.qRad[gh * r.nqBlk + qb] = std::isfinite(qRad) ? qRad : 0.0f;
        r.qBad[gh * r.nqBlk + qb] = qBadAny ? 1u : 0u;
      }
    }
  }

  // Stage 2: d64_fast_agg_bias_k
  const float pinf = std::numeric_limits<float>::infinity();
  for (int h = 0; h < heads; ++h) {
    const size_t bHead = static_cast<size_t>(h) * N * stride;
    for (int qb = 0; qb < r.nqBlk; ++qb) {
      const int q0 = qb * D64_QB;
      const int q1 = std::min(N, q0 + D64_QB);
      std::vector<float> lseT(r.nkBlk, 0.0f);
      float gmax = -1e30f;

      for (int kb = 0; kb < r.nkBlk; ++kb) {
        const int k0 = kb * D64_BK;
        const int k1 = std::min(N, k0 + D64_BK);
        float mx = -1e30f;
        float sum = 0.0f;
        int cnt = 0;
        bool bad = false;
        for (int q = q0; q < q1; ++q) {
          for (int k = k0; k < k1; ++k) {
            const uint16_t u = biasLog2[bHead + static_cast<size_t>(q) * stride + k];
            if (f16IsNonFinite(u)) {
              bad = true;
            } else {
              const float v = f16BitsToF32(u) * D64_FAST_INV_LOG2E;
              mx = std::max(mx, v);
              sum += v;
            }
            ++cnt;
          }
        }
        const size_t o = (static_cast<size_t>(h) * r.nqBlk + qb) * r.nkBlk + kb;
        if (bad) {
          r.bLse[o] = pinf;
          r.bMean[o] = 0.0f;
          lseT[kb] = pinf;
          continue;
        }
        float esum = 0.0f;
        for (int q = q0; q < q1; ++q) {
          for (int k = k0; k < k1; ++k) {
            const float v = f16BitsToF32(biasLog2[bHead + static_cast<size_t>(q) * stride + k]) * D64_FAST_INV_LOG2E;
            esum += std::exp(v - mx);
          }
        }
        const float lse = mx + std::log(esum / static_cast<float>(std::max(cnt, 1)) + 1e-12f);
        const float mean = sum / static_cast<float>(std::max(cnt, 1));
        r.bLse[o] = lse;
        r.bMean[o] = mean;
        const float lt = lse * D64_FAST_INV_T_PM;
        lseT[kb] = lt;
        if (std::isfinite(lt)) gmax = std::max(gmax, lt);
      }

      float gsum = 1e-12f;
      std::vector<float> exps(r.nkBlk, 0.0f);
      for (int kb = 0; kb < r.nkBlk; ++kb) {
        if (std::isfinite(lseT[kb])) {
          exps[kb] = std::exp(lseT[kb] - gmax);
          gsum += exps[kb];
        } else {
          exps[kb] = lseT[kb];
        }
      }
      for (int kb = 0; kb < r.nkBlk; ++kb) {
        const size_t o = (static_cast<size_t>(h) * r.nqBlk + qb) * r.nkBlk + kb;
        r.bPm[o] = std::isfinite(exps[kb]) ? (exps[kb] / gsum) : exps[kb];
      }
    }
  }

  // Stage 3: d64_fast_topk_k
  for (int g = 0; g < r.G; ++g) {
    for (int h = 0; h < heads; ++h) {
      const size_t gh = static_cast<size_t>(g) * heads + h;
      for (int qb = 0; qb < r.nqBlk; ++qb) {
        const float qr = r.qRad[gh * r.nqBlk + qb];
        std::vector<uint32_t> ord(r.nkBlk, 0u);
        for (int kb = 0; kb < r.nkBlk; ++kb) {
          float dot = 0.0f;
          for (int d8 = 0; d8 < 8; ++d8) {
            const size_t kBase = ((gh * 8 + d8) * r.nkBlk + kb) * 8;
            const size_t qBase = (gh * r.nqBlk + qb) * D64_D + d8 * 8;
            for (int j = 0; j < 8; ++j) {
              dot += f16BitsToF32(r.qBlk[qBase + j]) * f16BitsToF32(r.kBlk[kBase + j]);
            }
          }
          const float kr = r.kRad[gh * r.nkBlk + kb];
          const bool kbBad = r.kBad[gh * r.nkBlk + kb] != 0u;
          const size_t bOff = (static_cast<size_t>(h) * r.nqBlk + qb) * r.nkBlk + kb;
          const float bl = r.bLse[bOff];
          const float bm = r.bMean[bOff];
          const float bp = r.bPm[bOff];
          const float sc = (dot + D64_FAST_C_ENV * qr * kr) * scale
                         + D64_FAST_W_LSE * bl
                         + D64_FAST_W_PM * bp
                         + D64_FAST_W_BM * (bm > 0.0f ? bm : 0.0f);
          ord[kb] = fastScoreToOrdHost(sc, kbBad, qb, kb, r.nkBlk, pinDiag, pinTail, pinAnchor);
        }

        const auto got = warpBsearchTopK(ord, nkKeep);
        const auto ref = bruteTopK(ord, nkKeep);
        assert(got == ref);
        assert(static_cast<int>(got.size()) == r.kOut);
        for (int j = 0; j < r.kOut; ++j) {
          assert(got[j] >= 0 && got[j] < r.nkBlk);
          if (j > 0) assert(got[j] > got[j - 1]);
          r.blkIdx[(gh * r.nqBlk + qb) * r.kOut + j] = got[j];
        }
      }
    }
  }
  return r;
}

void verifyLayoutRegions(int n, size_t rows, int heads, int nkKeep) {
  const D64FastLayout m = fastLayoutFor(n, rows, heads, nkKeep);
  const size_t G = (rows + D64_RB - 1) / D64_RB;
  const size_t H = static_cast<size_t>(heads);
  const size_t nqBlk = static_cast<size_t>((n + D64_QB - 1) / D64_QB);
  const size_t nkBlk = static_cast<size_t>((n + D64_BK - 1) / D64_BK);

  const size_t offs[] = {
      m.offQblk, m.offQrad, m.offQbad, m.offKblk, m.offKrad,
      m.offKbad, m.offBlse, m.offBmean, m.offBpm, m.offBlkIdx, m.totalBytes};
  const size_t sizes[] = {
      G * H * nqBlk * D64_D * sizeof(uint16_t),
      G * H * nqBlk * sizeof(float),
      G * H * nqBlk * sizeof(uint8_t),
      G * H * nkBlk * D64_D * sizeof(uint16_t),
      G * H * nkBlk * sizeof(float),
      G * H * nkBlk * sizeof(uint8_t),
      H * nqBlk * nkBlk * sizeof(float),
      H * nqBlk * nkBlk * sizeof(float),
      H * nqBlk * nkBlk * sizeof(float),
      G * H * nqBlk * static_cast<size_t>(nkKeep) * sizeof(int32_t)};

  for (size_t i = 0; i < 11; ++i) {
    assert((offs[i] & 15u) == 0u);
  }
  for (size_t i = 0; i < 10; ++i) {
    assert(offs[i] + sizes[i] <= offs[i + 1]);
  }
  assert(fastMetaBytes(n, rows, heads, nkKeep) == m.totalBytes);
  // Row-chunking budget bound: fixed + rows * bytesPerRow >= exact metaBytes(rows)
  if (rows > 0) {
    const size_t budget = fastFixedBytes(n, heads, nkKeep) + rows * fastBytesPerRow(n, heads, nkKeep);
    assert(budget >= m.totalBytes);
  }
}

void testLayoutAndSizing() {
  // 1. Exact ~8.7x reduction vs D64Layout for IntelliFold-2 (H=8) & Chai-1 (H=4).
  const size_t d64_1000_h8  = metaBytes(1000, 1000, 8);
  const size_t fast_1000_h8 = fastMetaBytes(1000, 1000, 8, 16);
  const double ratio_1000   = static_cast<double>(d64_1000_h8) / static_cast<double>(fast_1000_h8);
  assert(ratio_1000 >= 8.5 && ratio_1000 <= 9.0);
  assert(fast_1000_h8 < 25u * 1024u * 1024u);  // ~22.2 MiB

  const size_t d64_1400_h8  = metaBytes(1400, 1400, 8);
  const size_t fast_1400_h8 = fastMetaBytes(1400, 1400, 8, 16);
  const double ratio_1400   = static_cast<double>(d64_1400_h8) / static_cast<double>(fast_1400_h8);
  assert(ratio_1400 >= 8.5 && ratio_1400 <= 9.0);
  assert(fast_1400_h8 < 48u * 1024u * 1024u);  // ~43.4 MiB

  const size_t d64_2048_h8  = metaBytes(2048, 2048, 8);
  const size_t fast_2048_h8 = fastMetaBytes(2048, 2048, 8, 24);
  const double ratio_2048   = static_cast<double>(d64_2048_h8) / static_cast<double>(fast_2048_h8);
  assert(ratio_2048 >= 8.0 && ratio_2048 <= 8.6);
  assert(fast_2048_h8 < 105u * 1024u * 1024u);  // ~101.3 MiB

  const size_t d64_1000_h4  = metaBytes(1000, 1000, 4);
  const size_t fast_1000_h4 = fastMetaBytes(1000, 1000, 4, 16);
  const double ratio_chai   = static_cast<double>(d64_1000_h4) / static_cast<double>(fast_1000_h4);
  assert(ratio_chai >= 8.5 && ratio_chai <= 9.0);

  // 2. Sweep alignment, non-overlap, and chunking fallback budget across edge shapes.
  for (int n : {600, 601, 607, 768, 1000, 1400, 1536, 1537, 2048, 4096}) {
    for (int heads : {4, 8, 12, 16}) {
      for (int nk : {8, 16, 24, 32}) {
        for (size_t rows : {size_t(0), size_t(1), size_t(7), size_t(8), size_t(9),
                            size_t(15), size_t(16), size_t(63), size_t(256), static_cast<size_t>(n)}) {
          verifyLayoutRegions(n, rows, heads, nk);
        }
      }
    }
  }

  // 3. Verify chunking R alignment + consumer gridDim.y slab partitioning math.
  for (int n : {601, 1000, 1400, 2048}) {
    for (size_t rawR : {size_t(25), size_t(133), size_t(511), static_cast<size_t>(n)}) {
      size_t R = rawR;
      if (R < static_cast<size_t>(n) && R > static_cast<size_t>(D64_RB)) {
        R -= R % D64_RB;
      }
      assert(R >= static_cast<size_t>(n) || (R % D64_RB) == 0);
      for (size_t r0 = 0; r0 < static_cast<size_t>(n); r0 += R) {
        const size_t rows = std::min(R, static_cast<size_t>(n) - r0);
        assert((r0 % D64_RB) == 0);
        assert((rows % D64_RB) == 0 || (r0 + rows == static_cast<size_t>(n)));
        // Consumer gridDim.y partitioning (perHead * heads <= 65535)
        for (int heads : {4, 8, 16}) {
          size_t per = static_cast<size_t>(65535 / heads) * 2u;
          per &= ~static_cast<size_t>(D64_RB - 1);
          if (per == 0) per = D64_RB;
          size_t covered = 0;
          for (size_t at = 0; at < rows; at += per) {
            const size_t r = std::min(per, rows - at);
            assert((at % D64_RB) == 0);
            const size_t gridY = static_cast<size_t>(heads) * ((r + 1) / 2);
            assert(gridY <= 65535u);
            covered += r;
          }
          assert(covered == rows);
        }
      }
    }
  }

  std::printf("[PASS] testLayoutAndSizing: IF2 N=1000 %.2f MiB (%.2fx vs D64), "
              "N=1400 %.2f MiB (%.2fx), N=2048 %.2f MiB (%.2fx), Chai1 N=1000 %.2f MiB (%.2fx)\n",
              fast_1000_h8 / (1024.0 * 1024.0), ratio_1000,
              fast_1400_h8 / (1024.0 * 1024.0), ratio_1400,
              fast_2048_h8 / (1024.0 * 1024.0), ratio_2048,
              fast_1000_h4 / (1024.0 * 1024.0), ratio_chai);
}

void testSelectorSimulationAndInvariants() {
  std::mt19937 rng(20261231u);
  std::normal_distribution<float> dist(0.0f, 0.35f);

  // 1. Random shapes (including non-multiple-of-8 N and B, H=4 and H=8, K=64/128/192/256)
  //    with planted high-signal keys + diag/tail/anchor preservation checks.
  struct Case {
    int B, N, H, nkKeep;
    bool pinDiag, pinTail, pinAnchor;
  };
  const Case cases[] = {
      {13, 259, 4, 16, true,  true,  false},  // non-mult-8 B & N, K=128
      {16, 320, 8, 16, true,  true,  false},  // H=8 IntelliFold-2 shape
      {7,  201, 4, 8,  true,  true,  true},   // partial RB group + anchor pinning, K=64
      {8,  300, 8, 24, true,  true,  false},  // K=192
      {9,  353, 4, 32, false, false, false},  // unpinned K=256
      {8,  64,  4, 16, true,  true,  false},  // nkBlk < nkKeep clamping check (min(16, 8) = 8)
  };

  for (const auto& tc : cases) {
    const int stride = ((tc.N + 7) / 8) * 8;
    const size_t Wd = static_cast<size_t>(tc.H) * D64_D;
    const size_t posStride = 4 * Wd;
    const size_t rowStride = static_cast<size_t>(tc.N) * posStride;

    std::vector<uint16_t> qkvg(static_cast<size_t>(tc.B) * rowStride, 0u);
    std::vector<uint16_t> bias(static_cast<size_t>(tc.H) * tc.N * stride, 0u);
    for (auto& x : qkvg) x = f32ToF16Bits(dist(rng));
    for (auto& x : bias) x = f32ToF16Bits(dist(rng) * 1.442695f);

    // Plant a strong distant target block at kbTarget for qb=0, h=0, g=0.
    const int nkBlk = (tc.N + D64_BK - 1) / D64_BK;
    const int kbTarget = std::max(0, nkBlk - 5);
    for (int q = 0; q < std::min(tc.N, D64_QB); ++q) {
      for (int k = kbTarget * D64_BK; k < std::min(tc.N, (kbTarget + 1) * D64_BK); ++k) {
        bias[static_cast<size_t>(q) * stride + k] = f32ToF16Bits(18.0f * 1.442695f);
      }
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(D64_D));
    const RefOutputs out = runFastSelectorRef(
        qkvg, bias, stride, tc.B, tc.N, tc.H, scale, tc.nkKeep,
        tc.pinDiag, tc.pinTail, tc.pinAnchor);

    assert(out.kOut == std::min(tc.nkKeep, nkBlk));
    for (int g = 0; g < out.G; ++g) {
      for (int h = 0; h < tc.H; ++h) {
        const size_t gh = static_cast<size_t>(g) * tc.H + h;
        for (int qb = 0; qb < out.nqBlk; ++qb) {
          assert(out.qBad[gh * out.nqBlk + qb] == 0u);
          const int32_t* idx = &out.blkIdx[(gh * out.nqBlk + qb) * out.kOut];
          auto hasKb = [&](int target) -> bool {
            return std::binary_search(idx, idx + out.kOut, target);
          };
          if (tc.pinDiag && out.kOut >= 6) {
            for (int kb = 4 * qb; kb < std::min(4 * qb + 4, nkBlk); ++kb) {
              assert(hasKb(kb));
            }
          }
          if (tc.pinTail && out.kOut >= 6) {
            assert(hasKb(nkBlk - 1));
          }
          if (tc.pinAnchor && out.kOut >= 6) {
            assert(hasKb(0));
          }
          if (g == 0 && h == 0 && qb == 0) {
            assert(hasKb(kbTarget));
          }
        }
      }
    }
  }

  // 2. PLUMB Rule #1 NaN / +Inf / -Inf fail-safe tests (odd ligand rows, hidden V, hidden bias -Inf, all-NaN).
  {
    const int B = 8, N = 260, H = 4, nkKeep = 16;
    const int stride = ((N + 7) / 8) * 8;
    const int nkBlk = (N + D64_BK - 1) / D64_BK;
    const size_t Wd = static_cast<size_t>(H) * D64_D;
    const size_t posStride = 4 * Wd;
    const size_t rowStride = static_cast<size_t>(N) * posStride;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D64_D));

    auto makeClean = [&]() {
      std::vector<uint16_t> qkvg(static_cast<size_t>(B) * rowStride, f32ToF16Bits(0.1f));
      std::vector<uint16_t> bias(static_cast<size_t>(H) * N * stride, f32ToF16Bits(-4.0f));
      return std::make_pair(qkvg, bias);
    };

    // 2a. Hidden NaN in K at ODD row r=5 (single-atom ligand row) and distant kb=27.
    {
      auto [qkvg, bias] = makeClean();
      const int badKb = 27;
      const int badTok = badKb * D64_BK + 3;
      const int badRow = 5;  // ODD row!
      const int badH = 2;
      qkvg[badRow * rowStride + badTok * posStride + Wd + badH * D64_D + 17] = F16_QNAN;

      const RefOutputs out = runFastSelectorRef(qkvg, bias, stride, B, N, H, scale, nkKeep, true, true, false);
      assert(out.kBad[badH * nkBlk + badKb] == 1u);
      for (int qb = 0; qb < out.nqBlk; ++qb) {
        const int32_t* idx = &out.blkIdx[(badH * out.nqBlk + qb) * out.kOut];
        assert(std::binary_search(idx, idx + out.kOut, badKb));
      }
    }

    // 2b. Hidden -Inf in V ONLY (all Q, K, bias finite!) at ODD row r=7 and distant kb=23.
    {
      auto [qkvg, bias] = makeClean();
      const int badKb = 23;
      const int badTok = badKb * D64_BK + 6;
      const int badRow = 7;  // ODD row!
      const int badH = 3;
      qkvg[badRow * rowStride + badTok * posStride + 2 * Wd + badH * D64_D + 63] = F16_NINF;

      const RefOutputs out = runFastSelectorRef(qkvg, bias, stride, B, N, H, scale, nkKeep, true, true, false);
      assert(out.kBad[badH * nkBlk + badKb] == 1u);
      for (int qb = 0; qb < out.nqBlk; ++qb) {
        const int32_t* idx = &out.blkIdx[(badH * out.nqBlk + qb) * out.kOut];
        assert(std::binary_search(idx, idx + out.kOut, badKb));
      }
    }

    // 2c. Hidden -Inf in a SINGLE element of bias_log2 at (h=1, q=37 [qb=1], k=212 [kb=26]).
    {
      auto [qkvg, bias] = makeClean();
      const int badH = 1, badQ = 37, badQb = badQ / D64_QB, badKb = 26, badK = badKb * D64_BK + 4;
      bias[(static_cast<size_t>(badH) * N + badQ) * stride + badK] = F16_NINF;

      const RefOutputs out = runFastSelectorRef(qkvg, bias, stride, B, N, H, scale, nkKeep, true, true, false);
      const size_t oBad = (static_cast<size_t>(badH) * out.nqBlk + badQb) * nkBlk + badKb;
      const size_t oFin = (static_cast<size_t>(badH) * out.nqBlk + badQb) * nkBlk + 0;
      assert(!std::isfinite(out.bLse[oBad]));
      assert(std::isfinite(out.bLse[oFin]) && std::isfinite(out.bPm[oFin]));
      const int32_t* idx = &out.blkIdx[(badH * out.nqBlk + badQb) * out.kOut];
      assert(std::binary_search(idx, idx + out.kOut, badKb));
    }

    // 2d. All-NaN inputs: must still emit exactly nkKeep unique sorted indices [0..nkKeep-1].
    {
      std::vector<uint16_t> qkvg(static_cast<size_t>(B) * rowStride, F16_QNAN);
      std::vector<uint16_t> bias(static_cast<size_t>(H) * N * stride, F16_PINF);
      const RefOutputs out = runFastSelectorRef(qkvg, bias, stride, B, N, H, scale, nkKeep, true, true, false);
      for (int h = 0; h < H; ++h) {
        for (int qb = 0; qb < out.nqBlk; ++qb) {
          assert(out.qBad[h * out.nqBlk + qb] == 1u);
          const int32_t* idx = &out.blkIdx[(h * out.nqBlk + qb) * out.kOut];
          for (int j = 0; j < nkKeep; ++j) assert(idx[j] == j);
        }
      }
    }

    // 2e. Extreme finite FP16 (+/-65504): zero false non-finite flags and finite float spreads!
    {
      std::vector<uint16_t> qkvg(static_cast<size_t>(B) * rowStride, f32ToF16Bits(65504.0f));
      for (size_t i = 0; i < qkvg.size(); i += 2) qkvg[i] = f32ToF16Bits(-65504.0f);
      std::vector<uint16_t> bias(static_cast<size_t>(H) * N * stride, f32ToF16Bits(1000.0f));
      const RefOutputs out = runFastSelectorRef(qkvg, bias, stride, B, N, H, scale, nkKeep, true, true, false);
      for (uint8_t qb : out.qBad) assert(qb == 0u);
      for (uint8_t kb : out.kBad) assert(kb == 0u);
      for (float qr : out.qRad) assert(std::isfinite(qr) && qr >= 0.0f);
      for (float kr : out.kRad) assert(std::isfinite(kr) && kr >= 0.0f);
    }

    // 2f. Tie-breaking edge cases: -0.0f == +0.0f, all equal scores, exact boundary splits.
    {
      assert(fastF32ToOrdHost(-0.0f) == fastF32ToOrdHost(+0.0f));
      assert(fastF32ToOrdHost(-1.0f) < fastF32ToOrdHost(0.0f));
      assert(fastF32ToOrdHost(0.0f) < fastF32ToOrdHost(1.0f));
      assert(fastF32ToOrdHost(3.4e38f) < 0xFF800000u);
      assert(fastScoreToOrdHost(3.4e38f, false, 0, 0, 64, true, false, false) > fastF32ToOrdHost(3.4e38f));
      assert(fastScoreToOrdHost(3.4e38f, false, 0, 0, 64, true, false, false) < 0xFFFFFFFFu);
      assert(fastScoreToOrdHost(-1e30f, true, 0, 10, 64, true, true, true) == 0xFFFFFFFFu);

      std::vector<uint32_t> allSame(75, fastF32ToOrdHost(1.5f));
      assert(warpBsearchTopK(allSame, 16) == bruteTopK(allSame, 16));
      std::vector<uint32_t> allMax(75, 0xFFFFFFFFu);
      assert(warpBsearchTopK(allMax, 16) == bruteTopK(allMax, 16));
      std::vector<uint32_t> halfMax(75, 0xFF000000u);
      for (int i = 0; i < 20; ++i) halfMax[i * 3] = 0xFFFFFFFFu;
      assert(warpBsearchTopK(halfMax, 16) == bruteTopK(halfMax, 16));
    }
  }

  std::printf("[PASS] testSelectorSimulationAndInvariants: RB=8 pooling, bias agg, 3-tier warp-bsearch Top-K, "
              "diag/tail/anchor pinning, PLUMB NaN/Inf/V/-Inf fail-safe verified\n");
}

void testDispatchGateAndKSchedule() {
  // 1. Model matching: mode 1 = IntelliFold-2 & Chai-1 only; mode 2 = all D=64 models.
  assert(fastModelMatches("intellifold2", 1));
  assert(fastModelMatches("chai1", 1));
  assert(!fastModelMatches("openbind0", 1));
  assert(!fastModelMatches("boltz2", 1));
  assert(!fastModelMatches("rosettafold3", 1));
  assert(!fastModelMatches("protenix2", 1));
  assert(!fastModelMatches("mol1", 1));
  assert(!fastModelMatches("opendde", 1));
  assert(!fastModelMatches(nullptr, 1));
  assert(!fastModelMatches("intellifold2", 0));
  assert(fastModelMatches("custom_d64", 2));

  // 2. K schedule (128 for N <= 1536, 192 for N > 1536) and AF3_SG80_D64_FAST_K override validation.
  assert(fastResolveK(600, 0) == 128);
  assert(fastResolveK(1000, 0) == 128);
  assert(fastResolveK(1536, 0) == 128);
  assert(fastResolveK(1537, 0) == 192);
  assert(fastResolveK(2048, 0) == 192);
  assert(fastResolveK(4096, 0) == 192);
  for (int k : {64, 128, 192, 256}) {
    assert(fastResolveK(1000, k) == k);
    assert(fastResolveK(2048, k) == k);
  }
  for (int badK : {-64, 0, 32, 96, 100, 160, 320, 512}) {
    assert(fastResolveK(1000, badK) == 128);
    assert(fastResolveK(2048, badK) == 192);
  }

  // 3. Device gate: sm_80 (A100/A30) & sm_86 (RTX 30) only.
  assert(fastDeviceOk(80));
  assert(fastDeviceOk(86));
  assert(!fastDeviceOk(75));
  assert(!fastDeviceOk(89));
  assert(!fastDeviceOk(90));
  assert(!fastDeviceOk(100));
  assert(!fastDeviceOk(120));

  // 4. Full dispatch gate checks.
  const char* blk2 = "trunk.pairformerBlocks.2.triangleAttentionStartingNode";
  const char* blk47 = "trunk.pairformerBlocks.47.triangleAttentionEndingNode";
  const char* blk0 = "trunk.pairformerBlocks.0.triangleAttentionStartingNode";
  const char* blk1 = "trunk.pairformerBlocks.1.triangleAttentionEndingNode";
  const char* msa0 = "trunk.msaBlocks.0.triangleAttentionStartingNode";
  const char* conf1 = "confidence.blocks.1.triangleAttentionStartingNode";
  const char* conf2 = "confidence.blocks.2.triangleAttentionStartingNode";

  // IntelliFold-2 (H=8, D=64) & Chai-1 (H=4, D=64) active on sm_80/sm_86 for N=600..4096.
  assert(fastEligibleCore(true, false, 80, 600,  8, 64, 600,  blk2, 128));
  assert(fastEligibleCore(true, false, 80, 1000, 8, 64, 1000, blk47, 128));
  assert(fastEligibleCore(true, false, 80, 2048, 8, 64, 2048, blk2, 192));
  assert(fastEligibleCore(true, false, 80, 4096, 8, 64, 4096, blk2, 192));
  assert(fastEligibleCore(true, false, 80, 1000, 4, 64, 1000, blk2, 128));
  assert(fastEligibleCore(true, false, 86, 1000, 4, 64, 1000, conf2, 128));

  // Early blocks 0..1 skipped across all stacks.
  assert(!fastEligibleCore(true, false, 80, 1000, 8, 64, 1000, blk0, 128));
  assert(!fastEligibleCore(true, false, 80, 1000, 8, 64, 1000, blk1, 128));
  assert(!fastEligibleCore(true, false, 80, 1000, 8, 64, 1000, msa0, 128));
  assert(!fastEligibleCore(true, false, 80, 1000, 4, 64, 1000, conf1, 128));

  // Final recycle pass kept DENSE.
  assert(!fastEligibleCore(true, true, 80, 1000, 8, 64, 1000, blk2, 128));

  // N < 600 and N > 4096 skipped.
  assert(!fastEligibleCore(true, false, 80, 0,    8, 64, 1,    blk2, 128));
  assert(!fastEligibleCore(true, false, 80, 256,  8, 64, 256,  blk2, 128));
  assert(!fastEligibleCore(true, false, 80, 599,  8, 64, 599,  blk2, 128));
  assert(!fastEligibleCore(true, false, 80, 4097, 8, 64, 4097, blk2, 192));

  // Non-D=64 untouched, invalid heads / rows / off flag rejected.
  assert(!fastEligibleCore(true, false, 80, 1000, 4, 32, 1000, blk2, 128));
  assert(!fastEligibleCore(true, false, 80, 1000, 8, 32, 1000, blk2, 128));
  assert(!fastEligibleCore(true, false, 80, 1000, 4, 16, 1000, blk2, 128));
  assert(!fastEligibleCore(true, false, 80, 1000, 8, 128, 1000, blk2, 128));
  assert(!fastEligibleCore(true, false, 80, 1000, 2, 64, 1000, blk2, 128));
  assert(!fastEligibleCore(true, false, 80, 1000, 32, 64, 1000, blk2, 128));
  assert(!fastEligibleCore(true, false, 80, 1000, 8, 64, 0,    blk2, 128));
  assert(!fastEligibleCore(false, false, 80, 1000, 8, 64, 1000, blk2, 128));

  // Non-Ampere architectures untouched.
  assert(!fastEligibleCore(true, false, 75, 1000, 8, 64, 1000, blk2, 128));
  assert(!fastEligibleCore(true, false, 89, 1000, 8, 64, 1000, blk2, 128));
  assert(!fastEligibleCore(true, false, 90, 1000, 8, 64, 1000, blk2, 128));
  assert(!fastEligibleCore(true, false, 120, 1000, 8, 64, 1000, blk2, 128));

  std::printf("[PASS] testDispatchGateAndKSchedule: IF2 (H=8,D=64) & Chai1 (H=4,D=64) gate, "
              "early blocks 0..1, lastPass dense, N=600..4096, K=128/192 & env override verified\n");
}

// Simulated multi-device capture + FORGET_HOOKS + graph-replay call counter lifecycle check.
void testCaptureMultiDeviceAndGraphLifecycle() {
  struct MockDeviceRuntime {
    enum : int { MAX_D = 4 };
    int readyState[MAX_D] = {-1, -1, -1, -1};
    size_t wsBytes[MAX_D] = {0, 0, 0, 0};
    int curDev = 0;
    bool capturing = false;
    int allocCalls = 0;
    int freeCalls = 0;

    bool fastReady() {
      if (readyState[curDev] >= 0) return readyState[curDev] != 0;
      if (capturing) return false;  // MUST refuse cleanly without mutating state
      readyState[curDev] = 1;
      return true;
    }

    bool prepareWs(size_t need) {
      if (wsBytes[curDev] >= need) return true;
      if (capturing) return false;  // MUST refuse cleanly without allocating inside capture
      if (wsBytes[curDev] > 0) ++freeCalls;
      wsBytes[curDev] = need;
      ++allocCalls;
      return true;
    }

    bool launch(size_t need, bool externalMeta) {
      if (readyState[curDev] != 1 && !fastReady()) return false;
      if (!externalMeta && wsBytes[curDev] < need && !prepareWs(need)) return false;
      ++FAST_CALLS;
      return true;
    }

    void releaseAll() {
      const int saved = curDev;
      for (int d = 0; d < MAX_D; ++d) {
        if (wsBytes[d] > 0) {
          curDev = d;
          wsBytes[d] = 0;
          ++freeCalls;
        }
      }
      curDev = saved;
      FAST_PASS_DENSE = false;
      FAST_CALLS = 0;
    }
  };

  MockDeviceRuntime rt;
  const size_t need = fastMetaBytes(1000, 1000, 8, 16);

  // 1. Unprepared inside capture MUST refuse cleanly with zero allocations and leave state uncached.
  rt.curDev = 0;
  rt.capturing = true;
  assert(!rt.fastReady());
  assert(rt.readyState[0] == -1);
  assert(!rt.launch(need, false));
  assert(rt.allocCalls == 0);
  assert(FAST_CALLS == 0);

  // 2. Prepare outside capture on dev 0 & dev 2 (multi-device), then capture succeeds cleanly.
  rt.capturing = false;
  assert(rt.fastReady());
  assert(rt.prepareWs(need));
  rt.curDev = 2;
  assert(rt.fastReady());
  assert(rt.prepareWs(need));
  assert(rt.allocCalls == 2);

  rt.curDev = 0;
  rt.capturing = true;
  assert(rt.launch(need, false));  // pre-allocated workspace -> succeeds in capture
  assert(rt.allocCalls == 2);      // zero allocations during capture!
  rt.capturing = false;

  // 3. FORGET_HOOKS cleanup frees every device's workspace and preserves current device.
  rt.curDev = 1;
  rt.releaseAll();
  assert(rt.curDev == 1);
  assert(rt.freeCalls == 2);
  assert(rt.wsBytes[0] == 0 && rt.wsBytes[2] == 0);
  assert(FAST_CALLS == 0 && !FAST_PASS_DENSE);

  // 4. After FORGET_HOOKS, unprepared workspace inside capture refuses cleanly again.
  rt.curDev = 0;
  rt.capturing = true;
  assert(!rt.launch(need, false));
  assert(rt.launch(need, true));  // external pre-sized scratch ("grid.sp.meta") succeeds
  rt.capturing = false;

  // 5. Graph-replay FAST_CALLS accounting & lastPass dense across 10-pass IntelliFold-2 trunk.
  //    48 blocks, early blocks 0..1 skipped -> 46 sparse blocks x 2 dirs = 92 calls/pass.
  auto simulateTrunk = [&](int lastPass, bool graphOom) -> uint64_t {
    FAST_ON = true;
    FAST_PASS_DENSE = false;
    FAST_CALLS = 0;
    const bool lastDense = (LF_SPARSE_GRID80_D64_FAST_LAST_DENSE != 0) && FAST_ON;
    bool hasGraph = false;
    uint64_t graphCalls = 0;
    const int nBlocks = 48;

    auto runPass = [&]() {
      for (int blk = 0; blk < nBlocks; ++blk) {
        char pre[96];
        std::snprintf(pre, sizeof(pre), "trunk.pairformerBlocks.%d.triangleAttentionStartingNode", blk);
        for (int dir = 0; dir < 2; ++dir) {
          if (fastEligibleCore(FAST_ON, FAST_PASS_DENSE, 80, 1000, 8, 64, 1000, pre, 128)) {
            assert(rt.launch(need, true));
          }
        }
      }
    };

    for (int pass = 0; pass <= lastPass; ++pass) {
      const bool wantDense = lastDense && (pass == lastPass);
      if (wantDense != FAST_PASS_DENSE) {
        if (hasGraph) {
          hasGraph = false;
          graphCalls = 0;
        }
        FAST_PASS_DENSE = wantDense;
      }
      if (pass == 0 || (lastDense && !hasGraph && pass == lastPass)) {
        runPass();
        continue;
      }
      if (!hasGraph) {
        const uint64_t beforeCap = FAST_CALLS;
        rt.capturing = true;
        runPass();
        rt.capturing = false;
        graphCalls = FAST_CALLS - beforeCap;
        FAST_CALLS = beforeCap;
        if (graphOom) {
          graphCalls = 0;
          runPass();
          continue;
        }
        hasGraph = true;
      }
      FAST_CALLS += graphCalls;
    }
    FAST_PASS_DENSE = false;
    return FAST_CALLS;
  };

  assert(simulateTrunk(9, false) == 9ull * 92ull);  // 10 passes: 0..8 sparse (828), pass 9 dense
  assert(simulateTrunk(9, true)  == 9ull * 92ull);  // graph OOM eager fallback -> identical count
  assert(simulateTrunk(2, false) == 2ull * 92ull);  // 3 passes (Chai-1): 0..1 sparse, pass 2 dense
  assert(simulateTrunk(0, false) == 0ull);          // 1 pass (lastPass == 0): dense

  std::printf("[PASS] testCaptureMultiDeviceAndGraphLifecycle: capture refusal, multi-dev release, "
              "graph-replay call counter (828/828), and lastPass dense verified\n");
}

}  // namespace

int main() {
  testLayoutAndSizing();
  testSelectorSimulationAndInvariants();
  testDispatchGateAndKSchedule();
  testCaptureMultiDeviceAndGraphLifecycle();
  std::printf("ALL sg80_d64_fast host unit tests PASSED!\n");
  return 0;
}
