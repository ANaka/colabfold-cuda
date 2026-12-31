// BioEmu-2 dual-stream denoiser exact-partition sparse+coarse token attention (BQ=64, BN=32, D=48, H=16).
// Supports Hopper (sm_90a WGMMA) and Ampere (sm_80 mma.sync.m16n8k16 + cp.async).
// Default-OFF compile-time opt-in: --define=LF_BE2_TOKEN_SP=1.
// Zero std::getenv calls unless LF_BE2_TOKEN_SP_ENV=1.
#pragma once

#ifndef LF_BE2_TOKEN_SP
#define LF_BE2_TOKEN_SP 0
#endif
#if LF_BE2_TOKEN_SP != 0 && LF_BE2_TOKEN_SP != 1
#error "LF_BE2_TOKEN_SP must be 0 or 1"
#endif

#ifndef LF_BE2_TOKEN_SP_ENV
#define LF_BE2_TOKEN_SP_ENV 0
#endif
#if LF_BE2_TOKEN_SP_ENV != 0 && LF_BE2_TOKEN_SP_ENV != 1
#error "LF_BE2_TOKEN_SP_ENV must be 0 or 1"
#endif

#ifndef LF_BE2_TOKEN_SP_MIN_T
#define LF_BE2_TOKEN_SP_MIN_T 513
#endif
#ifndef LF_BE2_TOKEN_SP_MAX_T
#define LF_BE2_TOKEN_SP_MAX_T 4096
#endif
#ifndef LF_BE2_TOKEN_SP_MIN_K
#define LF_BE2_TOKEN_SP_MIN_K 4
#endif
#ifndef LF_BE2_TOKEN_SP_DIAG
#define LF_BE2_TOKEN_SP_DIAG 1
#endif
#ifndef LF_BE2_TOKEN_SP_TAU_MS_X100
#define LF_BE2_TOKEN_SP_TAU_MS_X100 350
#endif

#if LF_BE2_TOKEN_SP || defined(LF_BE2_TOKSP_HOST_TEST)
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#if LF_BE2_TOKEN_SP && LF_BE2_TOKEN_SP_ENV
#include <cstdlib>
#endif
#if !defined(LF_BE2_TOKSP_HOST_TEST)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace be2_toksp {

inline constexpr int HEADS = 16;
inline constexpr int D_HEAD = 48;
inline constexpr int BQ = 64;
inline constexpr int BN = 32;
inline constexpr int MAX_T = 4096;
inline constexpr int MAX_NK = MAX_T / BN;  // 128 blocks -> fits in 2x uint64_t
inline constexpr int GRAM_SPLIT_K = 4;

inline constexpr size_t align256(size_t b) { return (b + 255u) & ~size_t(255u); }
inline constexpr int numQTiles(int T) { return T <= 0 ? 0 : (T + BQ - 1) / BQ; }
inline constexpr int numKTiles(int T) { return T <= 0 ? 0 : (T + BN - 1) / BN; }

struct Policy {
  bool enabled = (LF_BE2_TOKEN_SP != 0);
  int minT = LF_BE2_TOKEN_SP_MIN_T;
  int maxT = LF_BE2_TOKEN_SP_MAX_T;
  int minK = LF_BE2_TOKEN_SP_MIN_K;
  int diag = LF_BE2_TOKEN_SP_DIAG;
  float tauMs = (float)LF_BE2_TOKEN_SP_TAU_MS_X100 * 0.01f;
};

#if LF_BE2_TOKEN_SP && LF_BE2_TOKEN_SP_ENV
inline void envIntOverride(const char* name, int& dst) {
  if (const char* v = std::getenv(name)) {
    if (*v) dst = std::atoi(v);
  }
}
#endif

inline Policy resolvePolicy() {
  Policy p{};
#if LF_BE2_TOKEN_SP && LF_BE2_TOKEN_SP_ENV
  int en = p.enabled ? 1 : 0;
  envIntOverride("BE2_TOKEN_SP", en);
  p.enabled = (en != 0);
  envIntOverride("BE2_TOKEN_SP_MIN_T", p.minT);
  envIntOverride("BE2_TOKEN_SP_MAX_T", p.maxT);
  envIntOverride("BE2_TOKEN_SP_MIN_K", p.minK);
  envIntOverride("BE2_TOKEN_SP_DIAG", p.diag);
  int tauX100 = LF_BE2_TOKEN_SP_TAU_MS_X100;
  envIntOverride("BE2_TOKEN_SP_TAU_MS_X100", tauX100);
  p.tauMs = (float)tauX100 * 0.01f;
#endif
  p.maxT = std::max(1, std::min(MAX_T, p.maxT));
  p.minT = std::max(1, std::min(p.minT, p.maxT));
  p.minK = std::max(1, std::min(MAX_NK, p.minK));
  p.diag = std::max(0, p.diag);
  if (!(p.tauMs >= 0.f)) p.tauMs = 0.f;
  return p;
}

inline const Policy& policy() {
  static const Policy p = resolvePolicy();
  return p;
}

inline bool eligibleShape(int T, int heads, int dHead, const Policy& p = policy()) {
  if (!p.enabled) return false;
  if (heads != HEADS || dHead != D_HEAD) return false;
  if (T < p.minT || T > p.maxT) return false;
  if (numKTiles(T) > MAX_NK) return false;
  return true;
}

struct FoldCacheLayout {
  size_t offKValidBits = 0;
  size_t offKLiveCnt = 0;
  size_t offTotalLive = 0;
  size_t offBMax = 0;
  size_t offBRowMean = 0;
  size_t totalBytes = 0;
};

inline FoldCacheLayout foldCacheLayout(int layers, int heads, int T) {
  FoldCacheLayout l{};
  if (layers <= 0 || heads <= 0 || T <= 0 || T > MAX_T) return l;
  const size_t nq = (size_t)numQTiles(T);
  const size_t nk = (size_t)numKTiles(T);
  size_t cur = 0;
  l.offKValidBits = cur; cur = align256(cur + nk * sizeof(uint32_t));
  l.offKLiveCnt   = cur; cur = align256(cur + nk * sizeof(uint8_t));
  l.offTotalLive  = cur; cur = align256(cur + sizeof(int));
  l.offBMax       = cur; cur = align256(cur + (size_t)layers * (size_t)heads * nq * nk * sizeof(float));
  l.offBRowMean   = cur; cur = align256(cur + (size_t)layers * (size_t)heads * (size_t)T * nk * sizeof(float));
  l.totalBytes    = cur;
  return l;
}

struct StepScratchLayout {
  size_t offQ96 = 0;
  size_t offK96 = 0;
  size_t offKMeanH = 0;
  size_t offVMeanH = 0;
  size_t offPartGH = 0;
  size_t offHeadBypass = 0;
  size_t offFineMask = 0;
  size_t offFineCnt = 0;
  size_t offFineList = 0;
  size_t offCoarseCnt = 0;
  size_t offCoarseList = 0;
  size_t totalBytes = 0;
};

inline StepScratchLayout stepScratchLayout(int S, int T) {
  StepScratchLayout l{};
  if (S <= 0 || T <= 0 || T > MAX_T) return l;
  const size_t sh = (size_t)S * (size_t)HEADS;
  const size_t nq = (size_t)numQTiles(T);
  const size_t nk = (size_t)numKTiles(T);
  size_t cur = 0;
  l.offQ96        = cur; cur = align256(cur + sh * nq * (2 * (size_t)D_HEAD) * sizeof(float));
  l.offK96        = cur; cur = align256(cur + sh * nk * (2 * (size_t)D_HEAD) * sizeof(float));
  l.offKMeanH     = cur; cur = align256(cur + sh * nk * (size_t)D_HEAD * sizeof(uint16_t));
  l.offVMeanH     = cur; cur = align256(cur + sh * nk * (size_t)D_HEAD * sizeof(uint16_t));
  l.offPartGH     = cur; cur = align256(cur + sh * (size_t)GRAM_SPLIT_K * 3072u * sizeof(float));
  l.offHeadBypass = cur; cur = align256(cur + sh * sizeof(uint8_t));
  l.offFineMask   = cur; cur = align256(cur + sh * nq * 2u * sizeof(uint64_t));
  l.offFineCnt    = cur; cur = align256(cur + sh * nq * sizeof(uint16_t));
  l.offFineList   = cur; cur = align256(cur + sh * nq * nk * sizeof(uint8_t));
  l.offCoarseCnt  = cur; cur = align256(cur + sh * nq * sizeof(uint16_t));
  l.offCoarseList = cur; cur = align256(cur + sh * nq * nk * sizeof(uint8_t));
  l.totalBytes    = cur;
  return l;
}

inline size_t stepScratchBytes(int S, int T) {
  return stepScratchLayout(S, T).totalBytes;
}

// Host-side reference helpers (shared with test_toksp.cpp for exact-partition & pooling invariants).
inline float nanMaxHost(float a, float b) {
  return (a != a || b != b) ? (a + b) : (a > b ? a : b);
}

inline int buildKeyMaskHost(const int* keyMask, int T, uint32_t* kValidBits, uint8_t* kLiveCnt) {
  const int nk = numKTiles(T);
  int totalLive = 0;
  for (int kb = 0; kb < nk; ++kb) {
    uint32_t bits = 0u;
    int cnt = 0;
    const int k0 = kb * BN;
    const int lim = std::min(BN, T - k0);
    for (int r = 0; r < lim; ++r) {
      if (keyMask[k0 + r] != 0) {
        bits |= (1u << r);
        ++cnt;
      }
    }
    kValidBits[kb] = bits;
    kLiveCnt[kb] = (uint8_t)cnt;
    totalLive += cnt;
  }
  return totalLive;
}

inline void poolBiasHost(const float* bias, const uint32_t* kValidBits, const uint8_t* kLiveCnt,
                         int layers, int heads, int T, float* bMax, float* bRowMean) {
  const int nq = numQTiles(T);
  const int nk = numKTiles(T);
  const size_t TT = (size_t)T * (size_t)T;
  for (int l = 0; l < layers; ++l) {
    for (int h = 0; h < heads; ++h) {
      const float* bh = bias + ((size_t)l * (size_t)heads + (size_t)h) * TT;
      for (int qt = 0; qt < nq; ++qt) {
        const int q0 = qt * BQ;
        const int qLim = std::min(q0 + BQ, T);
        float rowRef = -std::numeric_limits<float>::infinity();
        bool rowBad = false;
        for (int kb = 0; kb < nk; ++kb) {
          const int cnt = (int)kLiveCnt[kb];
          const size_t maxIdx = (((size_t)l * heads + h) * (size_t)nq + (size_t)qt) * (size_t)nk + (size_t)kb;
          if (cnt == 0) {
            bMax[maxIdx] = -std::numeric_limits<float>::infinity();
            for (int q = q0; q < qLim; ++q) {
              bRowMean[(((size_t)l * heads + h) * (size_t)T + (size_t)q) * (size_t)nk + (size_t)kb] = 0.f;
            }
            continue;
          }
          const uint32_t vmask = kValidBits[kb];
          const int k0 = kb * BN;
          float tmax = -std::numeric_limits<float>::infinity();
          for (int q = q0; q < qLim; ++q) {
            float sum = 0.f;
            float rmax = -std::numeric_limits<float>::infinity();
            bool rbad = false;
            for (int r = 0; r < BN; ++r) {
              if ((vmask >> r) & 1u) {
                const float v = bh[(size_t)q * (size_t)T + (size_t)(k0 + r)];
                if (!std::isfinite(v)) rbad = true;
                sum += v;
                rmax = nanMaxHost(rmax, v);
              }
            }
            const size_t meanIdx = (((size_t)l * heads + h) * (size_t)T + (size_t)q) * (size_t)nk + (size_t)kb;
            bRowMean[meanIdx] = rbad ? std::numeric_limits<float>::quiet_NaN() : (sum / (float)cnt);
            tmax = nanMaxHost(tmax, rbad ? std::numeric_limits<float>::quiet_NaN() : rmax);
          }
          bMax[maxIdx] = tmax;
          if (!std::isfinite(tmax)) rowBad = true;
          else if (tmax > rowRef) rowRef = tmax;
        }
        if (!rowBad && std::isfinite(rowRef)) {
          for (int kb = 0; kb < nk; ++kb) {
            if (kLiveCnt[kb] == 0) continue;
            const size_t maxIdx = (((size_t)l * heads + h) * (size_t)nq + (size_t)qt) * (size_t)nk + (size_t)kb;
            bMax[maxIdx] -= rowRef;
          }
        }
      }
    }
  }
}

struct PartitionHost {
  uint64_t maskLo = 0ull;
  uint64_t maskHi = 0ull;
  std::vector<uint8_t> fineList;
  std::vector<uint8_t> coarseList;
};

inline PartitionHost selectPartitionHost(const float* scores, const uint8_t* kLiveCnt,
                                         int qt, int nk, int minK, int diag, bool forceAll) {
  PartitionHost out;
  int nLiveBlks = 0;
  float sumSel = 0.f;
  float maxSel = -std::numeric_limits<float>::infinity();
  bool anyNonFinite = forceAll;
  for (int kb = 0; kb < nk; ++kb) {
    if (kLiveCnt[kb] == 0) continue;
    ++nLiveBlks;
    const float sc = scores[kb];
    if (!std::isfinite(sc)) {
      anyNonFinite = true;
    } else {
      sumSel += sc;
      if (sc > maxSel) maxSel = sc;
    }
  }
  if (nLiveBlks == 0) return out;
  const float meanSel = sumSel / (float)nLiveBlks;
  const float thr = meanSel + std::log1pf(std::max(maxSel - meanSel, 0.f));
  if (!std::isfinite(thr)) anyNonFinite = true;

  uint64_t mLo = 0ull, mHi = 0ull;
  auto setBit = [&](int kb) {
    if (kb < 64) mLo |= (1ull << kb);
    else mHi |= (1ull << (kb - 64));
  };
  auto hasBit = [&](int kb) -> bool {
    return kb < 64 ? ((mLo >> kb) & 1ull) != 0 : ((mHi >> (kb - 64)) & 1ull) != 0;
  };

  int fineCnt = 0;
  for (int kb = 0; kb < nk; ++kb) {
    if (kLiveCnt[kb] == 0) continue;
    const bool isDiag = (diag > 0) && (kb == 2 * qt || kb == 2 * qt + 1);
    if (anyNonFinite || isDiag || scores[kb] >= thr) {
      setBit(kb);
      ++fineCnt;
    }
  }

  const int targetMin = std::min(minK, nLiveBlks);
  while (fineCnt < targetMin) {
    int bestKb = -1;
    float bestSc = -std::numeric_limits<float>::infinity();
    for (int kb = 0; kb < nk; ++kb) {
      if (kLiveCnt[kb] == 0 || hasBit(kb)) continue;
      if (bestKb < 0 || scores[kb] > bestSc) {
        bestSc = scores[kb];
        bestKb = kb;
      }
    }
    if (bestKb < 0) break;
    setBit(bestKb);
    ++fineCnt;
  }

  if (fineCnt >= nLiveBlks - 2) {
    for (int kb = 0; kb < nk; ++kb) {
      if (kLiveCnt[kb] > 0 && !hasBit(kb)) {
        setBit(kb);
        ++fineCnt;
      }
    }
  }

  out.maskLo = mLo;
  out.maskHi = mHi;
  for (int kb = 0; kb < nk; ++kb) {
    if (kLiveCnt[kb] == 0) continue;
    if (hasBit(kb)) out.fineList.push_back((uint8_t)kb);
    else out.coarseList.push_back((uint8_t)kb);
  }
  return out;
}

inline bool gramBypassPassHost(double tot, double totAbs, int totalLive, int dHead, float tauMs) {
  if (totalLive <= 0 || !(tauMs > 0.f)) return totalLive > 0;
  const double denom = (double)totalLive * (double)totalLive * (double)dHead;
  const double msExact = tot / denom;
  const double msErr = (totAbs / denom) * 1e-4;
  return std::isfinite(msExact) && std::isfinite(msErr) &&
         ((msExact + msErr) <= (double)tauMs) && (msErr <= (double)tauMs);
}

#if LF_BE2_TOKEN_SP && !defined(LF_BE2_TOKSP_HOST_TEST)
struct FoldCache {
  int T = 0, layers = 0, heads = 0, nq = 0, nk = 0;
  bool ready = false;
  void* devBuf = nullptr;
  size_t devBytes = 0;
  const float* biasSrc = nullptr;
  uint32_t* kValidBits = nullptr;
  uint8_t* kLiveCnt = nullptr;
  int* totalLive = nullptr;
  float* bMax = nullptr;
  float* bRowMean = nullptr;
};

struct LayerCtx {
  const FoldCache* cache = nullptr;
  int layer = 0;
  uint8_t* stepScratch = nullptr;
  size_t stepScratchBytes = 0;
};

bool prepareFoldCache(FoldCache& fc, const float* tbias, const int* keyMask,
                      int T, int layers, int heads, int cc, cudaStream_t stream);

void freeFoldCache(FoldCache& fc) noexcept;

bool launchToken48(const FoldCache& fc, int layer, const half* qkvg, const float* qBias,
                   const float* bias, const int* keyMask, half* out,
                   uint8_t* stepScratch, size_t stepScratchBytes,
                   int T, int H, int S, int cc, cudaStream_t stream);
#endif

}  // namespace be2_toksp
#endif
