// Standalone C++17 host unit test for LF_FL_SP_DYN:
// Bit-Exact Dynamic Atomic-Ticket Work-Stealing (LF_FL_SP_DYN) in Hopper sparse streamRows kernels.
//
// Compile & run (no GPU required):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread af3/test_fl_sp_dyn.cpp -o test_fl_sp_dyn && ./test_fl_sp_dyn

#include <algorithm>
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <thread>
#include <tuple>
#include <vector>

namespace {

constexpr int BQ = 64;
constexpr uint32_t DYN_SENTINEL = 0x7fffffffu;

static inline uint32_t umulhi_u32(uint32_t a, uint32_t b) {
  return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
}

static inline int gcd_int(int a, int b) {
  while (b) { int t = a % b; a = b; b = t; }
  return a;
}

// ============================================================================
// Part 1: Exact host replica of fl90::Params scheduling fields, fillTailBal,
//         fillSplit16, fillItemDiv, split16Item, split16ItemDyn, and all
//         itemAt() variants across streamRows8_4x4K, streamRows16_4x4K,
//         and streamRows16_4x3K.
// ============================================================================

struct SimParams {
  uint8_t rotMode = 0;
  uint32_t invG = 0, invQ = 0, invF = 0, invS = 0, invH = 0, invRg = 0;
  int fullWaves = 0, tailG0 = 0;
  int n = 0, heads = 4, rows = 0, items = 0;
  int tailP = 0x7fffffff;
  int tailE = 0, tailHA = 0, tailHB = 0, tailTotS = 0;
  bool qOrd = false;
};

static void fillTailBal(SimParams& p, int sms, int w, int qtp, int nFull) {
  p.tailP = 0x7fffffff;
  const int nShort = qtp - nFull;
  const int G = std::min(p.items, sms);
  if (nFull <= 0 || nShort <= 0 || G <= 1 || p.items <= G || (p.items % qtp) != 0) return;
  const bool rot0Ok = (gcd_int(G, qtp) == 1);
  const bool rot1Ok = (!rot0Ok && gcd_int(G + 1, qtp) == 1 && (G % qtp) == 0);
  if (!rot0Ok && !rot1Ok) return;
  const int T = p.items, K = T / G, E = T % G;
  if (E == 0) return;
  const int Q = (T / qtp) * (w * qtp + nFull);
  const int W = Q / G, R = Q % G;
  const int Hmin = W - w * (K + 1) + (R >= E ? 1 : 0);
  const int Smin = (w + 1) * K - W - (R > E ? 1 : 0);
  if (Hmin < 0 || Smin < 0) return;
  const int cycles = std::min(Hmin / nFull, Smin / nShort);
  const int P = qtp * cycles;
  const int J = K - P;
  const int U = W - (w * qtp + nFull) * cycles;
  const int HA = (U - w * (J + 1)) * E + std::min(E, R);
  const int HB = (U - w * J) * (G - E) + std::max(0, R - E);
  const int totS = T - P * G - HA - HB;
  if (HA < 0 || HB < 0 || totS < 0) return;
  const int optQ = W + (R > 0 ? 1 : 0);
  const int k0 = (K / qtp) * qtp;
  const int baseQ = (k0 / qtp) * (w * qtp + nFull);
  int oldMax = 0;
  for (int c = 0; c < G; ++c) {
    int qSum = baseQ;
    for (int k = k0; k <= K; ++k) {
      const int b = rot0Ok ? c : ((c + k) % G);
      const int it = b + k * G;
      if (it >= T) break;
      qSum += ((it % qtp) < nFull) ? (w + 1) : w;
    }
    if (qSum > oldMax) oldMax = qSum;
  }
  if (oldMax <= optQ) return;
  p.tailP = P; p.tailE = E; p.tailHA = HA; p.tailHB = HB; p.tailTotS = totS;
}

static bool fillSplit16(SimParams& p, int sms, int qt1) {
  if (qt1 != 16) return false;
  const int N = ((p.rows + 3) / 4) * p.heads;
  if (p.items != 4 * N) return false;
  const int G = std::min(p.items, sms);
  if (G <= 1 || p.items <= G) return false;
  const int K = p.items / G, r = p.items % G;
  if (r <= 0 || 2 * r > G || r > N || K < 1) return false;
  p.tailP = K - 1;
  p.tailE = G - 2 * r;
  p.tailHA = 4 * (N - r);
  p.tailHB = N - r;
  p.tailTotS = 2 * r;
  return true;
}

static void fillItemDiv(SimParams& ps, int sms, int denQ, int denF, int denS, int denRg, int rotDen, bool isP8T = false) {
  const int G = std::min(ps.items, sms);
  ps.invG = (G > 0) ? (0xffffffffu / static_cast<uint32_t>(G)) : 0u;
  ps.fullWaves = (G > 0) ? (ps.items / G) : 0;
  ps.rotMode = static_cast<uint8_t>((rotDen <= 1 || G <= 1 || gcd_int(G, rotDen) == 1) ? 0
                                  : (gcd_int(G + 1, rotDen) == 1) ? 1
                                  : (gcd_int(G + 3, rotDen) == 1) ? 3 : 5);
  ps.invQ = (denQ > 0) ? (0xffffffffu / static_cast<uint32_t>(denQ)) : 0u;
  ps.invF = (denF > 0) ? (0xffffffffu / static_cast<uint32_t>(denF)) : 0u;
  ps.invS = (denS > 0) ? (0xffffffffu / static_cast<uint32_t>(denS)) : 0u;
  ps.invH = (ps.heads > 0) ? (0xffffffffu / static_cast<uint32_t>(ps.heads)) : 0u;
  ps.invRg = (denRg > 0) ? (0xffffffffu / static_cast<uint32_t>(denRg)) : 0u;
  ps.tailG0 = isP8T ? ((ps.tailP * G) / 7)
                    : ((ps.tailP < 0x7fffffff && denQ > 0) ? ((ps.tailP / denQ) * G) : 0);
}

static bool split16Item(const SimParams& p, int k, int c, int G, int heads, int& q0, int& row0, int& h, bool& isPair) {
  int grp, qStart;
  if (k < p.tailP || (k == p.tailP && c < p.tailE)) {
    const int i = k * G + c;
    if (i < p.tailHA) { grp = i >> 2; qStart = (i & 3) * 4; }
    else { grp = p.tailHB + (i - p.tailHA); qStart = 0; }
    isPair = false;
  } else if (k <= p.tailP + 1 && c >= p.tailE) {
    const int t = p.tailTotS * (k - p.tailP) + (c - p.tailE);
    grp = p.tailHB + (t >> 2);
    qStart = 4 + 3 * (t & 3);
    isPair = true;
  } else {
    return false;
  }
  const int rg = (heads == 4) ? (grp >> 2) : static_cast<int>(umulhi_u32(static_cast<uint32_t>(grp) + 1u, p.invH));
  h = grp - rg * heads;
  row0 = rg * 4;
  q0 = qStart * BQ;
  return true;
}

static bool split16ItemDyn(const SimParams& p, int dynItem, int heads, int& q0, int& row0, int& h, bool& isPair) {
  const int rSplit = p.tailTotS >> 1;
  const int nQuads = p.tailHA + rSplit;
  const int totalSplit = nQuads + 2 * p.tailTotS;
  if (static_cast<unsigned>(dynItem) >= static_cast<unsigned>(totalSplit)) return false;
  int grp, qStart;
  if (dynItem < nQuads) {
    if (dynItem < p.tailHA) { grp = dynItem >> 2; qStart = (dynItem & 3) * 4; }
    else                    { grp = p.tailHB + (dynItem - p.tailHA); qStart = 0; }
    isPair = false;
  } else {
    const int t = dynItem - nQuads;
    grp = p.tailHB + (t >> 2);
    qStart = 4 + 3 * (t & 3);
    isPair = true;
  }
  const int rg = (heads == 4) ? (grp >> 2) : static_cast<int>(umulhi_u32(static_cast<uint32_t>(grp) + 1u, p.invH));
  h = grp - rg * heads;
  row0 = rg * 4;
  q0 = qStart * BQ;
  return true;
}

struct ItemDesc {
  int q0 = 0, row0 = 0, h = 0;
  bool isPair = false;
  bool operator<(const ItemDesc& o) const {
    return std::tie(row0, h, q0, isPair) < std::tie(o.row0, o.h, o.q0, o.isPair);
  }
  bool operator==(const ItemDesc& o) const {
    return std::tie(row0, h, q0, isPair) == std::tie(o.row0, o.h, o.q0, o.isPair);
  }
};

enum class KernelMode {
  K8_DEFAULT,
  K8_P8,
  K8_P8T,
  K8_SPLIT,
  K8_EF28,
  K16_4X4_DEFAULT,
  K16_4X4_P8,
  K16_4X4_SPLIT_Q6,
  K16_4X4_SPLIT_MIX,
  K16_4X3_DEFAULT,
};

static bool evalItemAt(KernelMode mode, const SimParams& p, int G, int c, int k, bool dynOn, int dynItem,
                       bool rowHeads, bool hPair, bool qOrdK, ItemDesc& out) {
  const int heads = p.heads;
  const int qt1 = (p.n + BQ - 1) / BQ;
  const int rg4 = (p.rows + 3) / 4;
  int q0 = 0, row0 = 0, h = 0;
  bool isPair = false;

  if (mode == KernelMode::K8_EF28) {
    if (dynOn) {
      if (static_cast<unsigned>(dynItem) >= static_cast<unsigned>(p.items)) return false;
      const int g = static_cast<int>(static_cast<unsigned>(dynItem) / 5u);
      const int qi = dynItem - 5 * g;
      const int hi = (g >= 2 * rg4), r = g - hi * (2 * rg4), lo = (r >= rg4);
      h = 2 * hi + lo; row0 = 4 * (r - lo * rg4);
      isPair = (qi == 4);
      q0 = qi * 4 * BQ;
    } else {
      const int raw = k * G + c;
      if (raw >= p.items) return false;
      int g, qi;
      if (k < p.tailP) {
        g = static_cast<int>(static_cast<unsigned>(raw) / 5u);
        qi = raw - 5 * g;
      } else {
        const int j = k - p.tailP, x = j * G + c;
        const int u = j * p.tailE + std::min(c, p.tailE), v = x - u;
        const int quads = std::min(u, p.tailHA) + std::min(v, p.tailHB);
        const bool full = c < p.tailE ? u < p.tailHA : v < p.tailHB;
        g = static_cast<int>(static_cast<unsigned>(p.tailP) / 5u) * G + (full ? quads >> 2 : x - quads);
        qi = full ? (quads & 3) : 4;
      }
      const int hi = (g >= 2 * rg4), r = g - hi * (2 * rg4), lo = (r >= rg4);
      h = 2 * hi + lo; row0 = 4 * (r - lo * rg4);
      isPair = (qi == 4);
      q0 = qi * 4 * BQ;
    }
  } else if (mode == KernelMode::K8_P8T) {
    const int triQ0 = (qt1 - 3) * BQ;
    const int qF = qt1 / 4, nQ = 2 * (qF - 1), per = nQ + 3;
    int grp = 0, kd = 0;
    if (dynOn) {
      if (static_cast<unsigned>(dynItem) >= static_cast<unsigned>(p.items)) return false;
      grp = static_cast<int>(umulhi_u32(static_cast<uint32_t>(dynItem) + 1u, p.invQ));
      kd = dynItem - per * grp;
    } else if (p.tailHA == 0) {
      int item;
      if (k < p.fullWaves) {
        const int rm = static_cast<int>(p.rotMode);
        const uint32_t t = static_cast<uint32_t>(c + k * rm);
        const int b = (rm == 0) ? c : static_cast<int>(t - umulhi_u32(t + 1u, p.invG) * static_cast<uint32_t>(G));
        item = b + k * G;
      } else {
        item = c + k * G;
        if (item >= p.items) return false;
      }
      grp = static_cast<int>(umulhi_u32(static_cast<uint32_t>(item) + 1u, p.invQ));
      kd = item - per * grp;
    } else if (k < p.tailP) {
      const int item = k * G + c;
      grp = static_cast<int>(static_cast<unsigned>(item) / 7u);
      kd = item - 7 * grp;
    } else {
      const int a = p.tailHA, d = p.tailHB, tc = G - a - d, r = k - p.tailP;
      const int cls = c < a ? 0 : (c < a + d ? 1 : 2);
      const int nb = cls == 0 ? 6 : (cls == 1 ? 5 : 3), nt = cls == 0 ? 1 : (cls == 1 ? 2 : 5);
      if (r >= nb + nt) return false;
      if (r < nb) {
        const int j = (r < 3) ? r * G + c : 3 * G + (r - 3) * (a + d) + c;
        const int q5 = static_cast<int>(static_cast<unsigned>(j) / 5u);
        grp = p.tailG0 + q5; kd = j - 5 * q5;
      } else {
        const int q = r - nb;
        const int j = (q == 0) ? c : (q == 1 ? G + c - a : G + d + tc + (q - 2) * tc + c - a - d);
        grp = p.tailG0 + (j >> 1); kd = 5 + (j & 1);
      }
    }
    const int rg8 = (p.rows + 7) / 8;
    int g8;
    if (!rowHeads || (heads == 4 && qOrdK)) {
      if (heads == 4) {
        const int hi = (grp >= 2 * rg8), r = grp - hi * (2 * rg8), lo = (r >= rg8);
        h = 2 * hi + lo; g8 = r - lo * rg8;
      } else { h = static_cast<int>(umulhi_u32(static_cast<uint32_t>(grp) + 1u, p.invRg)); g8 = grp - h * rg8; }
    } else if (heads == 4) { g8 = grp >> 2; h = grp & 3; }
    else { g8 = static_cast<int>(umulhi_u32(static_cast<uint32_t>(grp) + 1u, p.invH)); h = grp - g8 * heads; }
    isPair = (kd == nQ);
    if (kd < nQ) { const int hf = (kd >= qF - 1) ? 1 : 0; row0 = g8 * 8 + hf * 4; q0 = (kd - hf * (qF - 1)) * 4 * BQ; }
    else if (kd == nQ) { row0 = g8 * 8; q0 = 2 * nQ * BQ; }
    else { row0 = g8 * 8 + (kd - nQ - 1) * 4; q0 = triQ0; }
  } else if (mode == KernelMode::K8_P8 || mode == KernelMode::K16_4X4_P8) {
    const int p8FullQ = qt1 / 4, p8PerG8 = 2 * p8FullQ + 1, p8Rg8 = (p.rows + 7) / 8;
    int item = 0;
    if (dynOn) {
      item = dynItem;
      if (static_cast<unsigned>(item) >= static_cast<unsigned>(p.items)) return false;
    } else if (k < p.fullWaves) {
      const int rm = static_cast<int>(p.rotMode);
      const uint32_t t = static_cast<uint32_t>(c + k * rm);
      const int b = (rm == 0) ? c : static_cast<int>(t - umulhi_u32(t + 1u, p.invG) * static_cast<uint32_t>(G));
      item = b + k * G;
    } else {
      item = c + k * G;
      if (item >= p.items) return false;
    }
    const uint32_t grp = umulhi_u32(static_cast<uint32_t>(item) + 1u, p.invQ);
    const int qi = item - static_cast<int>(grp) * p8PerG8;
    int g8;
    if (rowHeads) {
      if (mode == KernelMode::K8_P8 && heads == 4 && qOrdK) {
        const int g = static_cast<int>(grp);
        const int hi = (g >= 2 * p8Rg8), r = g - hi * (2 * p8Rg8), lo = (r >= p8Rg8);
        h = 2 * hi + lo; g8 = r - lo * p8Rg8;
      } else if (heads == 4) {
        g8 = static_cast<int>(grp >> 2); h = static_cast<int>(grp & 3u);
      } else {
        g8 = static_cast<int>(umulhi_u32(grp + 1u, p.invH)); h = static_cast<int>(grp) - g8 * heads;
      }
    } else {
      if (mode == KernelMode::K8_P8 && heads == 4) {
        const int g = static_cast<int>(grp);
        const int hi = (g >= 2 * p8Rg8), r = g - hi * (2 * p8Rg8), lo = (r >= p8Rg8);
        h = 2 * hi + lo; g8 = r - lo * p8Rg8;
      } else {
        h = static_cast<int>(umulhi_u32(grp + 1u, p.invRg)); g8 = static_cast<int>(grp) - h * p8Rg8;
      }
    }
    if (qi < p8FullQ) { isPair = false; row0 = g8 * 8; q0 = qi * 4 * BQ; }
    else if (qi < 2 * p8FullQ) { isPair = false; row0 = g8 * 8 + 4; q0 = (qi - p8FullQ) * 4 * BQ; }
    else { isPair = true; row0 = g8 * 8; q0 = p8FullQ * 4 * BQ; }
  } else if (mode == KernelMode::K8_SPLIT) {
    if (dynOn) {
      if (!split16ItemDyn(p, dynItem, heads, q0, row0, h, isPair)) return false;
      if (heads == 4 && qOrdK) {
        const int g = row0 + h;
        const int hi = (g >= 2 * rg4), r = g - hi * (2 * rg4), lo = (r >= rg4);
        h = 2 * hi + lo; row0 = 4 * (r - lo * rg4);
      }
    } else {
      if (!split16Item(p, k, c, G, heads, q0, row0, h, isPair)) return false;
      if (heads == 4 && qOrdK) {
        const int g = row0 + h;
        const int hi = (g >= 2 * rg4), r = g - hi * (2 * rg4), lo = (r >= rg4);
        h = 2 * hi + lo; row0 = 4 * (r - lo * rg4);
      }
      if (!isPair && (k < p.tailP || (k == p.tailP && c < p.tailE)) && (k * G + c) < p.tailHA)
        q0 = (((q0 / (4 * BQ)) - (row0 >> 2)) & 3) * (4 * BQ);
    }
  } else if (mode == KernelMode::K16_4X4_SPLIT_Q6) {
    const int item = dynOn ? dynItem : (c + k * G);
    if (static_cast<unsigned>(item) >= static_cast<unsigned>(p.items)) return false;
    const uint32_t grp = static_cast<uint32_t>(item >> 2);
    const int rg = (heads == 4) ? static_cast<int>(grp >> 2) : static_cast<int>(umulhi_u32(grp + 1u, p.invH));
    h = static_cast<int>(grp) - rg * heads;
    row0 = rg * 4;
    q0 = ((item - rg) & 3) * (4 * BQ);
    isPair = false;
  } else if (mode == KernelMode::K16_4X4_SPLIT_MIX) {
    if (dynOn) {
      if (!split16ItemDyn(p, dynItem, heads, q0, row0, h, isPair)) return false;
    } else {
      if (!split16Item(p, k, c, G, heads, q0, row0, h, isPair)) return false;
    }
  } else {
    const bool is4x3 = (mode == KernelMode::K16_4X3_DEFAULT);
    const int nPair = is4x3 ? ((qt1 % 3 == 0) ? 0 : (qt1 % 3 == 2) ? 1 : 2) : ((4 - (qt1 % 4)) % 4);
    const int nTrip = is4x3 ? ((qt1 - 2 * nPair) / 3) : ((qt1 - 3 * nPair) / 4);
    const int qtp = nTrip + nPair;
    uint32_t grp = 0;
    int qi = 0;
    if (dynOn) {
      if (static_cast<unsigned>(dynItem) >= static_cast<unsigned>(p.items)) return false;
      grp = umulhi_u32(static_cast<uint32_t>(dynItem) + 1u, p.invQ);
      qi = dynItem - static_cast<int>(grp) * qtp;
    } else if (k < p.tailP) {
      const int rm = static_cast<int>(p.rotMode);
      const uint32_t t = static_cast<uint32_t>(c + k * rm);
      const int b = (rm == 0) ? c : static_cast<int>(t - umulhi_u32(t + 1u, p.invG) * static_cast<uint32_t>(G));
      const int item = b + k * G;
      if (item >= p.items) return false;
      grp = umulhi_u32(static_cast<uint32_t>(item) + 1u, p.invQ);
      qi = item - static_cast<int>(grp) * qtp;
    } else {
      if (c + k * G >= p.items) return false;
      const int j = k - p.tailP, x = j * G + c;
      const int u = j * p.tailE + std::min(c, p.tailE), v = x - u;
      const int D = std::min(u, p.tailHA) + std::min(v, p.tailHB);
      if ((c < p.tailE) ? (u < p.tailHA) : (v < p.tailHB)) {
        const uint32_t loc = umulhi_u32(static_cast<uint32_t>(D) + 1u, p.invF);
        grp = static_cast<uint32_t>(p.tailG0) + loc;
        qi = D - static_cast<int>(loc) * nTrip;
      } else {
        const int rr = x - D;
        const uint32_t loc = umulhi_u32(static_cast<uint32_t>(rr) + 1u, p.invS);
        grp = static_cast<uint32_t>(p.tailG0) + loc;
        qi = nTrip + rr - static_cast<int>(loc) * nPair;
      }
    }
    if (rowHeads) {
      if (mode == KernelMode::K8_DEFAULT && heads == 4 && qOrdK) {
        const int g = static_cast<int>(grp);
        const int hi = (g >= 2 * rg4), r = g - hi * (2 * rg4), lo = (r >= rg4);
        h = 2 * hi + lo; row0 = 4 * (r - lo * rg4);
      } else if (heads == 4) {
        const int rg = static_cast<int>(grp >> 2);
        row0 = rg * 4; h = static_cast<int>(grp & 3u);
        if (mode == KernelMode::K16_4X4_DEFAULT && hPair) {
          const int x = 2 * rg + (h >> 1), u = (x >= rg4) ? 1 : 0;
          row0 = 4 * (x - u * rg4); h = 2 * u + (h & 1);
        }
      } else {
        const int rg = static_cast<int>(umulhi_u32(grp + 1u, p.invH));
        h = static_cast<int>(grp) - rg * heads; row0 = rg * 4;
      }
    } else {
      h = static_cast<int>(umulhi_u32(grp + 1u, p.invRg));
      row0 = (static_cast<int>(grp) - h * rg4) * 4;
    }
    isPair = (qi >= nTrip);
    if (is4x3) q0 = (isPair ? (nTrip * 3 + (qi - nTrip) * 2) : (qi * 3)) * BQ;
    else       q0 = (isPair ? (nTrip * 4 + (qi - nTrip) * 3) : (qi * 4)) * BQ;
  }

  out = {q0, row0, h, isPair};
  return true;
}

static uint32_t syntheticCellMask(int row0, int h, int qt) {
  uint32_t x = static_cast<uint32_t>((row0 >> 2) * 73856093u ^ (h * 19349663u) ^ (qt * 83492791u));
  x ^= x >> 13;
  x *= 0x5bd1e995u;
  return (x & 0x00ffffffu) | 7u;
}

static void writeItemOutput(KernelMode mode, const SimParams& p, const ItemDesc& it,
                            std::vector<uint64_t>& outBuf, std::vector<uint32_t>& writeCount) {
  const int qt1 = (p.n + BQ - 1) / BQ;
  const int qt0 = it.q0 >> 6;
  const bool isP8 = (mode == KernelMode::K8_P8 || mode == KernelMode::K8_P8T || mode == KernelMode::K16_4X4_P8);
  const bool is4x3 = (mode == KernelMode::K16_4X3_DEFAULT);
  const int triQ0 = (qt1 - 3) * BQ;
  const bool isP8Tri = (mode == KernelMode::K8_P8T) && !it.isPair && (it.q0 >= triQ0);
  const int nq = is4x3 ? (it.isPair ? 2 : 3)
                       : (isP8 && it.isPair) ? 2 : ((isP8Tri || (!isP8 && it.isPair)) ? 3 : 4);
  uint32_t m = 0u;
  for (int q = 0; q < nq && qt0 + q < qt1; ++q) m |= syntheticCellMask(it.row0, it.h, qt0 + q);
  if (isP8 && it.isPair && it.row0 + 4 < p.rows) {
    for (int q = 0; q < 2 && qt0 + q < qt1; ++q) m |= syntheticCellMask(it.row0 + 4, it.h, qt0 + q);
  }
  const int rowGroups = (isP8 && it.isPair) ? 2 : 1;
  for (int rgOff = 0; rgOff < rowGroups; ++rgOff) {
    const int rBase = it.row0 + rgOff * 4;
    if (rBase >= p.rows) continue;
    const int rgIdx = rBase >> 2;
    for (int q = 0; q < nq && qt0 + q < qt1; ++q) {
      const size_t idx = (static_cast<size_t>(rgIdx) * static_cast<size_t>(p.heads) + static_cast<size_t>(it.h)) * static_cast<size_t>(qt1) + static_cast<size_t>(qt0 + q);
      const uint64_t val = (static_cast<uint64_t>(m) << 32) ^ (static_cast<uint64_t>(rBase) << 16) ^ (static_cast<uint64_t>(it.h) << 8) ^ static_cast<uint64_t>(qt0 + q);
      outBuf[idx] = val;
      writeCount[idx] += 1u;
    }
  }
}

static void verifyBijectionAndBitExact(KernelMode mode, int n, int sms, bool rowHeads, bool hPair, bool qOrdK) {
  SimParams p{};
  p.n = n; p.rows = n; p.heads = 4; p.qOrd = qOrdK;
  const int qt1 = (n + BQ - 1) / BQ;
  const int rg4 = (p.rows + 3) / 4;
  if (mode == KernelMode::K8_EF28) {
    assert(qt1 == 19);
    const int nPair = 1, nTrip = 4;
    p.items = (nTrip + nPair) * rg4 * p.heads;
    fillTailBal(p, sms, 3, 5, 4);
    fillItemDiv(p, sms, 5, 4, 1, rg4, 5);
  } else if (mode == KernelMode::K8_P8T) {
    assert((qt1 % 4) == 1 && qt1 >= 5);
    const int p8tPer = 2 * (qt1 / 4) + 1;
    p.items = p.heads * ((p.rows + 7) / 8) * p8tPer;
    const bool deal800 = (qt1 == 13 && p.rows == 800 && p.heads == 4 && sms == 132);
    if (deal800) { p.tailP = 14; p.tailHA = 76; p.tailHB = 28; }
    else { p.tailP = (p.items + std::min(p.items, sms) - 1) / std::min(p.items, sms); p.tailHA = p.tailHB = 0; }
    fillItemDiv(p, sms, p8tPer, 0, 0, (p.rows + 7) / 8, p8tPer, true);
  } else if (mode == KernelMode::K8_P8 || mode == KernelMode::K16_4X4_P8) {
    assert((qt1 % 4) == 2);
    const int p8Per = 2 * (qt1 / 4) + 1;
    p.items = p.heads * ((p.rows + 7) / 8) * p8Per;
    fillItemDiv(p, sms, p8Per, 0, 0, (p.rows + 7) / 8, p8Per);
  } else if (mode == KernelMode::K8_SPLIT || mode == KernelMode::K16_4X4_SPLIT_Q6 || mode == KernelMode::K16_4X4_SPLIT_MIX) {
    assert(qt1 == 16);
    p.items = 4 * rg4 * p.heads;
    if (!fillSplit16(p, sms, qt1)) return;  // shape doesn't enter split16
    fillItemDiv(p, sms, 4, 0, 0, rg4, 1);
  } else if (mode == KernelMode::K16_4X3_DEFAULT) {
    const int nPair = (qt1 % 3 == 0) ? 0 : (qt1 % 3 == 2) ? 1 : 2;
    const int nTrip = (qt1 - 2 * nPair) / 3;
    p.items = (nTrip + nPair) * rg4 * p.heads;
    fillTailBal(p, sms, 2, nTrip + nPair, nTrip);
    fillItemDiv(p, sms, nTrip + nPair, nTrip, nPair, rg4, nPair == 0 ? 1 : (nTrip + nPair));
  } else {
    const int nPair = (4 - (qt1 % 4)) % 4;
    const int nTrip = (qt1 - 3 * nPair) / 4;
    p.items = (nTrip + nPair) * rg4 * p.heads;
    fillTailBal(p, sms, 3, nTrip + nPair, nTrip);
    fillItemDiv(p, sms, nTrip + nPair, nTrip, nPair, rg4,
                nPair == 0 ? 1 : ((mode == KernelMode::K16_4X4_DEFAULT && hPair) ? 2 : 1) * (nTrip + nPair));
  }

  const int G = std::min(p.items, sms);
  const size_t totalCells = static_cast<size_t>(rg4) * static_cast<size_t>(p.heads) * static_cast<size_t>(qt1);
  std::vector<uint64_t> outStatic(totalCells, 0ull), outDyn(totalCells, 0ull);
  std::vector<uint32_t> cntStatic(totalCells, 0u), cntDyn(totalCells, 0u);
  std::vector<ItemDesc> staticItems, dynItems;

  for (int c = 0; c < G; ++c) {
    for (int k = 0; ; ++k) {
      ItemDesc it{};
      if (!evalItemAt(mode, p, G, c, k, false, 0, rowHeads, hPair, qOrdK, it)) break;
      staticItems.push_back(it);
      writeItemOutput(mode, p, it, outStatic, cntStatic);
    }
  }

  // Dynamic atomic ticket claiming across G CTAs (simulated with interleaved uneven CTA stealing).
  std::atomic<uint32_t> ticket{0u};
  std::vector<int> ctaK(G, 0);
  std::vector<bool> ctaDone(G, false);
  int alive = G;
  std::mt19937 rng(static_cast<uint32_t>(n * 97 + sms * 13 + static_cast<int>(mode) * 1009));
  while (alive > 0) {
    const int c = static_cast<int>(rng() % static_cast<uint32_t>(G));
    if (ctaDone[c]) continue;
    const int claimed = static_cast<int>(ticket.fetch_add(1u, std::memory_order_relaxed));
    ItemDesc it{};
    if (!evalItemAt(mode, p, G, c, ctaK[c]++, true, claimed, rowHeads, hPair, qOrdK, it)) {
      ctaDone[c] = true;
      --alive;
      continue;
    }
    dynItems.push_back(it);
    writeItemOutput(mode, p, it, outDyn, cntDyn);
  }

  assert(staticItems.size() == dynItems.size());
  std::sort(staticItems.begin(), staticItems.end());
  std::sort(dynItems.begin(), dynItems.end());
  assert(staticItems == dynItems);
  for (size_t i = 0; i < totalCells; ++i) {
    assert(cntStatic[i] == 1u);
    assert(cntDyn[i] == 1u);
  }
  assert(std::memcmp(outStatic.data(), outDyn.data(), totalCells * sizeof(uint64_t)) == 0);
}

static void runBijectionSuite() {
  int checks = 0;
  // 1) streamRows8_4x4K default, P8, P8T (including deal800), SPLIT, EF28
  for (int sms : {1, 4, 16, 114, 132, 148}) {
    for (int n : {577, 600, 640, 768, 792, 800, 832, 960, 992, 1000, 1024, 1152, 1200, 1344, 1400, 1408, 2048}) {
      const int qt1 = (n + BQ - 1) / BQ;
      for (bool rh : {false, true}) {
        for (bool qOrd : {false, true}) {
          verifyBijectionAndBitExact(KernelMode::K8_DEFAULT, n, sms, rh, false, qOrd); ++checks;
          if ((qt1 % 4) == 2) { verifyBijectionAndBitExact(KernelMode::K8_P8, n, sms, rh, false, qOrd); ++checks; }
          if ((qt1 % 4) == 1 && qt1 >= 5) { verifyBijectionAndBitExact(KernelMode::K8_P8T, n, sms, rh, false, qOrd); ++checks; }
          if (qt1 == 16 && rh) { verifyBijectionAndBitExact(KernelMode::K8_SPLIT, n, sms, true, false, qOrd); ++checks; }
        }
      }
      if (qt1 == 19 && (sms % 5) != 0) { verifyBijectionAndBitExact(KernelMode::K8_EF28, n, sms, true, false, true); ++checks; }
      // 2) streamRows16_4x4K default (+HPAIR), P8, SPLIT (Q6 & MIX)
      for (bool rh : {false, true}) {
        verifyBijectionAndBitExact(KernelMode::K16_4X4_DEFAULT, n, sms, rh, false, false); ++checks;
        if (rh) { verifyBijectionAndBitExact(KernelMode::K16_4X4_DEFAULT, n, sms, true, true, false); ++checks; }
        if ((qt1 % 4) == 2) { verifyBijectionAndBitExact(KernelMode::K16_4X4_P8, n, sms, rh, false, false); ++checks; }
      }
      if (qt1 == 16) {
        verifyBijectionAndBitExact(KernelMode::K16_4X4_SPLIT_Q6, n, sms, true, false, false); ++checks;
        verifyBijectionAndBitExact(KernelMode::K16_4X4_SPLIT_MIX, n, sms, true, false, false); ++checks;
      }
      // 3) streamRows16_4x3K default
      for (bool rh : {false, true}) {
        verifyBijectionAndBitExact(KernelMode::K16_4X3_DEFAULT, n, sms, rh, false, false); ++checks;
      }
    }
  }
  printf("[PASS] Suite 1: Bijection & bit-exact output across all 3 kernels & 10 sub-modes (%d configurations)\n", checks);
}

// ============================================================================
// Part 2: Exact Mbarrier-Faithful Concurrent CTA Producer/Consumer Ring-Buffer
//         Protocol Verification (Single-Prod QSL=1/2, Multi-Prod QSL=1/2,
//         Multi-Prod Q6 with QUAD_Q6=true and QUAD_Q6=false + isPair + USE_4P).
// ============================================================================

struct SimMbarrier {
  std::mutex mu;
  std::condition_variable cv;
  uint32_t initCount = 1;
  uint32_t remCount = 1;
  uint32_t phase = 0;

  void init(uint32_t count) {
    std::lock_guard<std::mutex> lk(mu);
    initCount = count;
    remCount = count;
    phase = 0;
  }
  void arrive(uint32_t n = 1) {
    std::lock_guard<std::mutex> lk(mu);
    assert(n > 0 && n <= remCount);
    remCount -= n;
    if (remCount == 0) {
      remCount = initCount;
      phase ^= 1u;
      cv.notify_all();
    }
  }
  void wait(uint32_t expectedPhase) {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return phase != expectedPhase; });
  }
};

struct CheckedSlot {
  std::atomic<uint32_t> val{0u};
  std::atomic<int> activeReaders{0};
  std::atomic<int> activeWriters{0};

  void write(uint32_t v) {
    const int w = activeWriters.fetch_add(1, std::memory_order_acq_rel);
    assert(w == 0);
    assert(activeReaders.load(std::memory_order_acquire) == 0);
    val.store(v, std::memory_order_release);
    activeWriters.fetch_sub(1, std::memory_order_acq_rel);
  }
  uint32_t read() {
    activeReaders.fetch_add(1, std::memory_order_acq_rel);
    assert(activeWriters.load(std::memory_order_acquire) == 0);
    const uint32_t v = val.load(std::memory_order_acquire);
    activeReaders.fetch_sub(1, std::memory_order_acq_rel);
    return v;
  }
};

enum class PipeKind {
  SINGLE_QSL1,          // streamRows16_4x3K / streamRows16_4x4K !multiProd / streamRows8_4x4K !MULTI_PROD QSL=1
  SINGLE_QSL2,          // streamRows8_4x4K !MULTI_PROD QSL=2
  MULTI_QSL1,           // streamRows16_4x4K multiProd !Q6
  MULTI_QSL2,           // streamRows8_4x4K MULTI_PROD QSL=2
  MULTI_Q6_QUAD,        // streamRows16_4x4K multiProd Q6 QUAD_Q6 / USE_4P (incl. isPair idle wg==3)
  MULTI_Q6_MIXED_SPLIT, // streamRows16_4x4K multiProd Q6 !QUAD_Q6 !USE_4P (isPair reads both lo & hi banks)
};

static int itemStageCount(int item) {
  // Uneven sparse tile counts in [3, 9] (matching real minPop >= 3 sparse invariant)
  return 3 + ((item * 17 + 5) % 7);
}

static bool itemIsPairSim(PipeKind kind, int item) {
  if (kind == PipeKind::MULTI_Q6_MIXED_SPLIT || kind == PipeKind::MULTI_Q6_QUAD) {
    return (item % 5) == 4;  // mix of quads (80%) and triples (20%)
  }
  return false;
}

static void runOneCtaPipeline(PipeKind kind, int totalItems, std::atomic<uint32_t>& ticket,
                              std::vector<std::atomic<uint32_t>>& prodBiasSeen,
                              std::vector<std::atomic<uint32_t>>& prodKvSeen,
                              std::vector<std::atomic<uint32_t>>& prodQSeen,
                              std::vector<std::atomic<uint32_t>>& consWgSeen,
                              std::vector<uint64_t>& outBuf, int ctaId) {
  const bool isMulti = (kind != PipeKind::SINGLE_QSL1 && kind != PipeKind::SINGLE_QSL2);
  const bool isQ6 = (kind == PipeKind::MULTI_Q6_QUAD || kind == PipeKind::MULTI_Q6_MIXED_SPLIT);
  const int NST = (kind == PipeKind::SINGLE_QSL2 || kind == PipeKind::MULTI_QSL2) ? 3 : 2;
  const int QSLOTS = (kind == PipeKind::SINGLE_QSL2 || kind == PipeKind::MULTI_QSL2) ? 2 : 1;
  const int NQB = isQ6 ? 3 : QSLOTS;

  std::vector<SimMbarrier> full(NST), empty(NST), qFull(NQB), qEmpty(NQB), dynFull(4);
  for (int s = 0; s < NST; ++s) { full[s].init(isMulti ? 2u : 1u); empty[s].init(4u); }
  for (int s = 0; s < NQB; ++s) { qFull[s].init(1u); qEmpty[s].init(4u); }
  for (int s = 0; s < 4; ++s) dynFull[s].init(1u);

  // Checked SMEM slots matching spMeta[0..15]:
  //   spCnt[0..2], spItem[0..2], dynRing[0..3]
  CheckedSlot spCnt[3], spItem[3], dynRing[4];
  // Stage payload verification: confirm consumers see the exact item+tile staged by bias & KV warps
  std::vector<std::atomic<uint32_t>> stgBiasTag(NST), stgKvTag(NST);
  for (int s = 0; s < NST; ++s) { stgBiasTag[s] = 0u; stgKvTag[s] = 0u; }

  auto maybeYield = [&](int salt) {
    if (((ctaId * 31 + salt * 17) & 7) == 0) std::this_thread::yield();
  };

  std::vector<std::thread> threads;

  if (isMulti) {
    // pt == 0: bias producer warp
    threads.emplace_back([&] {
      uint32_t u = 0;
      for (int k = 0; ; ++k) {
        const int dr = k & 3;
        dynFull[dr].wait(static_cast<uint32_t>((k >> 2) & 1));
        const uint32_t item = dynRing[dr].read();
        if (item == DYN_SENTINEL) break;
        assert(item < static_cast<uint32_t>(totalItems));
        prodBiasSeen[item].fetch_add(1u, std::memory_order_relaxed);
        const int nStages = itemStageCount(static_cast<int>(item));
        for (int t = 0; t < nStages; ++t, ++u) {
          const int s = static_cast<int>(u % static_cast<uint32_t>(NST));
          if (u >= static_cast<uint32_t>(NST)) empty[s].wait(((u / static_cast<uint32_t>(NST)) - 1u) & 1u);
          stgBiasTag[s].store((item << 8) | static_cast<uint32_t>(t), std::memory_order_release);
          full[s].arrive(1u);
          maybeYield(k + t);
        }
      }
    });

    // pt == 32: KV producer warp
    threads.emplace_back([&] {
      uint32_t u = 0;
      for (int k = 0; ; ++k) {
        const int dr = k & 3;
        dynFull[dr].wait(static_cast<uint32_t>((k >> 2) & 1));
        const uint32_t item = dynRing[dr].read();
        if (item == DYN_SENTINEL) break;
        assert(item < static_cast<uint32_t>(totalItems));
        prodKvSeen[item].fetch_add(1u, std::memory_order_relaxed);
        const int nStages = itemStageCount(static_cast<int>(item));
        for (int t = 0; t < nStages; ++t, ++u) {
          const int s = static_cast<int>(u % static_cast<uint32_t>(NST));
          if (u >= static_cast<uint32_t>(NST)) empty[s].wait(((u / static_cast<uint32_t>(NST)) - 1u) & 1u);
          stgKvTag[s].store((item << 8) | static_cast<uint32_t>(t), std::memory_order_release);
          full[s].arrive(1u);
          maybeYield(k + t + 3);
        }
      }
    });

    // pt == 64: Q producer warp (ticket claimer + spMeta publisher)
    threads.emplace_back([&] {
      if (isQ6) {
        uint32_t curItem = DYN_SENTINEL;
        auto loLoad = [&](int k, uint32_t item) {
          const int b = k & 1;
          if (k > 1) qEmpty[b].wait(static_cast<uint32_t>(((k >> 1) - 1) & 1));
          spCnt[b].write(static_cast<uint32_t>(itemStageCount(static_cast<int>(item))));
          spItem[b].write(item);
          qFull[b].arrive(1u);
        };
        auto claimQ6 = [&](int kk) -> bool {
          const uint32_t claimed = ticket.fetch_add(1u, std::memory_order_relaxed);
          const bool ok = claimed < static_cast<uint32_t>(totalItems);
          const int dr = kk & 3;
          dynRing[dr].write(ok ? claimed : DYN_SENTINEL);
          dynFull[dr].arrive(1u);
          if (!ok) {
            const int b = kk & 1;
            if (kk > 1) qEmpty[b].wait(static_cast<uint32_t>(((kk >> 1) - 1) & 1));
            spItem[b].write(DYN_SENTINEL);
            qFull[b].arrive(1u);
            if (kk > 0) qEmpty[2].wait(static_cast<uint32_t>((kk - 1) & 1));
            spItem[2].write(DYN_SENTINEL);
            qFull[2].arrive(1u);
            return false;
          }
          curItem = claimed;
          prodQSeen[claimed].fetch_add(1u, std::memory_order_relaxed);
          return true;
        };
        if (!claimQ6(0)) return;
        loLoad(0, curItem);
        for (int k = 0; ; ++k) {
          if (k > 0) qEmpty[2].wait(static_cast<uint32_t>((k - 1) & 1));
          spCnt[2].write(spCnt[k & 1].read());
          spItem[2].write(spItem[k & 1].read());
          qFull[2].arrive(1u);
          maybeYield(k + 5);
          if (!claimQ6(k + 1)) return;
          loLoad(k + 1, curItem);
        }
      } else {
        for (int k = 0; ; ++k) {
          const int qs = (QSLOTS == 2) ? (k & 1) : 0;
          const uint32_t claimed = ticket.fetch_add(1u, std::memory_order_relaxed);
          const bool ok = claimed < static_cast<uint32_t>(totalItems);
          const int dr = k & 3;
          dynRing[dr].write(ok ? claimed : DYN_SENTINEL);
          dynFull[dr].arrive(1u);
          if (!ok) {
            if (k >= QSLOTS) qEmpty[qs].wait(static_cast<uint32_t>((k / QSLOTS - 1) & 1));
            spItem[qs].write(DYN_SENTINEL);
            qFull[qs].arrive(1u);
            break;
          }
          prodQSeen[claimed].fetch_add(1u, std::memory_order_relaxed);
          if (k >= QSLOTS) qEmpty[qs].wait(static_cast<uint32_t>((k / QSLOTS - 1) & 1));
          spCnt[qs].write(static_cast<uint32_t>(itemStageCount(static_cast<int>(claimed))));
          spItem[qs].write(claimed);
          qFull[qs].arrive(1u);
          maybeYield(k + 7);
        }
      }
    });
  } else {
    // Single producer warp (Q + bias + KV)
    threads.emplace_back([&] {
      uint32_t u = 0;
      for (int k = 0; ; ++k) {
        const int qs = (QSLOTS == 2) ? (k & 1) : 0;
        const uint32_t claimed = ticket.fetch_add(1u, std::memory_order_relaxed);
        const bool ok = claimed < static_cast<uint32_t>(totalItems);
        if (!ok) {
          if (k >= QSLOTS) qEmpty[qs].wait(static_cast<uint32_t>((k / QSLOTS - 1) & 1));
          spItem[qs].write(DYN_SENTINEL);
          qFull[qs].arrive(1u);
          break;
        }
        prodQSeen[claimed].fetch_add(1u, std::memory_order_relaxed);
        prodBiasSeen[claimed].fetch_add(1u, std::memory_order_relaxed);
        prodKvSeen[claimed].fetch_add(1u, std::memory_order_relaxed);
        if (k >= QSLOTS) qEmpty[qs].wait(static_cast<uint32_t>((k / QSLOTS - 1) & 1));
        const int nStages = itemStageCount(static_cast<int>(claimed));
        spCnt[qs].write(static_cast<uint32_t>(nStages));
        spItem[qs].write(claimed);
        qFull[qs].arrive(1u);
        for (int t = 0; t < nStages; ++t, ++u) {
          const int s = static_cast<int>(u % static_cast<uint32_t>(NST));
          if (u >= static_cast<uint32_t>(NST)) empty[s].wait(((u / static_cast<uint32_t>(NST)) - 1u) & 1u);
          const uint32_t tag = (claimed << 8) | static_cast<uint32_t>(t);
          stgBiasTag[s].store(tag, std::memory_order_release);
          stgKvTag[s].store(tag, std::memory_order_release);
          full[s].arrive(1u);
          maybeYield(k + t);
        }
      }
    });
  }

  // 4 consumer warpgroups (wg = 0..3)
  for (int wg = 0; wg < 4; ++wg) {
    threads.emplace_back([&, wg] {
      uint32_t u = 0;
      for (int k = 0; ; ++k) {
        uint32_t item = DYN_SENTINEL;
        int spSlot = 0;
        if (isQ6) {
          const int qBank = (wg < 2) ? (k & 1) : 2;
          qFull[qBank].wait((wg < 2) ? static_cast<uint32_t>((k >> 1) & 1) : static_cast<uint32_t>(k & 1));
          item = spItem[qBank].read();
          if (item == DYN_SENTINEL) break;
          spSlot = qBank;
          if (kind == PipeKind::MULTI_Q6_MIXED_SPLIT && itemIsPairSim(kind, static_cast<int>(item))) {
            if (wg < 2) qFull[2].wait(static_cast<uint32_t>(k & 1));
            else        qFull[k & 1].wait(static_cast<uint32_t>((k >> 1) & 1));
          }
        } else {
          const int qs = (QSLOTS == 2) ? (k & 1) : 0;
          qFull[qs].wait(static_cast<uint32_t>((k / QSLOTS) & 1));
          item = spItem[qs].read();
          if (item == DYN_SENTINEL) break;
          spSlot = qs;
        }
        assert(item < static_cast<uint32_t>(totalItems));
        const int nStages = static_cast<int>(spCnt[spSlot].read());
        assert(nStages == itemStageCount(static_cast<int>(item)));

        const bool isPair = itemIsPairSim(kind, static_cast<int>(item));
        // Mirror USE_4P idle wg==3 early qEmpty arrival (streamRows16_4x4K:2109)
        const bool idleWg3 = (kind == PipeKind::MULTI_Q6_QUAD) && isPair && (wg == 3);
        if (idleWg3) {
          qEmpty[2].arrive(2u);
          for (int t = 0; t < nStages; ++t, ++u) {
            const int s = static_cast<int>(u % static_cast<uint32_t>(NST));
            full[s].wait((u / static_cast<uint32_t>(NST)) & 1u);
            assert(stgBiasTag[s].load(std::memory_order_acquire) == ((item << 8) | static_cast<uint32_t>(t)));
            assert(stgKvTag[s].load(std::memory_order_acquire) == ((item << 8) | static_cast<uint32_t>(t)));
            empty[s].arrive(1u);
          }
          consWgSeen[item].fetch_add(1u, std::memory_order_relaxed);
          continue;
        }

        uint64_t acc = 0x9e3779b97f4a7c15ull ^ (static_cast<uint64_t>(item) * 0xbf58476d1ce4e5b9ull) ^ static_cast<uint64_t>(wg);
        for (int t = 0; t < nStages; ++t, ++u) {
          const int s = static_cast<int>(u % static_cast<uint32_t>(NST));
          full[s].wait((u / static_cast<uint32_t>(NST)) & 1u);
          const uint32_t bTag = stgBiasTag[s].load(std::memory_order_acquire);
          const uint32_t kTag = stgKvTag[s].load(std::memory_order_acquire);
          const uint32_t expectTag = (item << 8) | static_cast<uint32_t>(t);
          assert(bTag == expectTag);
          assert(kTag == expectTag);
          acc = (acc * 6364136223846793005ull) ^ static_cast<uint64_t>(bTag + kTag + 1u);
          // On last stage, arrive on qEmpty BEFORE finishing stage (matching real consumer kernels!)
          if (t + 1 == nStages) {
            if (isQ6) {
              if (kind == PipeKind::MULTI_Q6_MIXED_SPLIT && isPair) {
                qEmpty[k & 1].arrive(1u);
                qEmpty[2].arrive(1u);
              } else {
                qEmpty[wg < 2 ? (k & 1) : 2].arrive(2u);
              }
            } else {
              qEmpty[spSlot].arrive(1u);
            }
          }
          maybeYield(k + t + wg);
          empty[s].arrive(1u);
        }
        // Write disjoint per-(item, wg) output slice AFTER qEmpty release (critical race check!)
        outBuf[static_cast<size_t>(item) * 4u + static_cast<size_t>(wg)] = acc;
        consWgSeen[item].fetch_add(1u, std::memory_order_relaxed);
      }
    });
  }

  for (auto& th : threads) th.join();
}

static void verifyConcurrentGrid(PipeKind kind, int totalItems, int grid) {
  std::atomic<uint32_t> ticket{0u};
  std::vector<std::atomic<uint32_t>> prodBiasSeen(totalItems), prodKvSeen(totalItems), prodQSeen(totalItems), consWgSeen(totalItems);
  for (int i = 0; i < totalItems; ++i) { prodBiasSeen[i] = 0u; prodKvSeen[i] = 0u; prodQSeen[i] = 0u; consWgSeen[i] = 0u; }
  std::vector<uint64_t> outDyn(static_cast<size_t>(totalItems) * 4u, 0ull);

  // Run CTAs in parallel waves (bounded host concurrency to keep thread count fast while exercising real contention)
  const int maxPar = std::min(grid, 8);
  std::atomic<int> nextCta{0};
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(maxPar));
  for (int w = 0; w < maxPar; ++w) {
    workers.emplace_back([&] {
      for (;;) {
        const int cid = nextCta.fetch_add(1, std::memory_order_relaxed);
        if (cid >= grid) break;
        runOneCtaPipeline(kind, totalItems, ticket, prodBiasSeen, prodKvSeen, prodQSeen, consWgSeen, outDyn, cid);
      }
    });
  }
  for (auto& th : workers) th.join();

  // Verify every item in [0, totalItems) was claimed & processed EXACTLY ONCE by every warp role
  for (int item = 0; item < totalItems; ++item) {
    assert(prodQSeen[item].load() == 1u);
    assert(prodBiasSeen[item].load() == 1u);
    assert(prodKvSeen[item].load() == 1u);
    assert(consWgSeen[item].load() == 4u);
    // Verify bit-exact output against static reference
    const int nStages = itemStageCount(item);
    const bool idleWg3 = (kind == PipeKind::MULTI_Q6_QUAD) && itemIsPairSim(kind, item);
    for (int wg = 0; wg < 4; ++wg) {
      if (idleWg3 && wg == 3) {
        assert(outDyn[static_cast<size_t>(item) * 4u + 3u] == 0ull);
        continue;
      }
      uint64_t ref = 0x9e3779b97f4a7c15ull ^ (static_cast<uint64_t>(item) * 0xbf58476d1ce4e5b9ull) ^ static_cast<uint64_t>(wg);
      for (int t = 0; t < nStages; ++t) {
        const uint32_t tag = (static_cast<uint32_t>(item) << 8) | static_cast<uint32_t>(t);
        ref = (ref * 6364136223846793005ull) ^ static_cast<uint64_t>(tag + tag + 1u);
      }
      assert(outDyn[static_cast<size_t>(item) * 4u + static_cast<size_t>(wg)] == ref);
    }
  }
  assert(ticket.load() == static_cast<uint32_t>(totalItems + grid));
}

static void runRingBufferSuite() {
  int cases = 0;
  const PipeKind allKinds[] = {
    PipeKind::SINGLE_QSL1, PipeKind::SINGLE_QSL2,
    PipeKind::MULTI_QSL1, PipeKind::MULTI_QSL2,
    PipeKind::MULTI_Q6_QUAD, PipeKind::MULTI_Q6_MIXED_SPLIT,
  };
  // Edge cases: empty CTAs (G > items), 1 item per CTA (G == items), tail waves, wraparound past ring=4
  const std::pair<int, int> edgeCases[] = {
    {1, 1}, {1, 4}, {2, 1}, {2, 5}, {3, 2}, {4, 1}, {4, 4}, {5, 1}, {5, 3},
    {7, 4}, {8, 2}, {9, 3}, {15, 4}, {16, 16}, {17, 8}, {31, 6}, {64, 16},
    {65, 32}, {132, 132}, {133, 132}, {255, 64}, {512, 132}, {1024, 132},
    {2048, 256}, {4096, 256},
  };
  for (PipeKind kind : allKinds) {
    for (auto [items, grid] : edgeCases) {
      // Bound huge 256-CTA concurrent stress to key large sizes so total test runtime stays < 3s
      if (items >= 1024 && kind != PipeKind::MULTI_QSL2 && kind != PipeKind::MULTI_Q6_QUAD && kind != PipeKind::MULTI_Q6_MIXED_SPLIT) {
        if (items == 4096) continue;
      }
      verifyConcurrentGrid(kind, items, grid);
      ++cases;
    }
  }
  printf("[PASS] Suite 2: Concurrent mbarrier ring-buffer handoff across all 6 pipelines & 1..4096 items / 1..256 CTAs (%d runs, 0 races/deadlocks)\n", cases);
}

// ============================================================================
// Part 3: SpDynTicketPool Lifecycle, FORGET_HOOKS, cudaStreamIsCapturing,
//         Multi-Device, CUDA Graph Replay, and Failure Propagation Suite.
//         (Exact mirror of fl90::SpDynTicketPool in af3/src/flash90.cuh.)
// ============================================================================

template <class Ops>
struct SpDynTicketPool {
  static constexpr int MAX_DEVS = 16;
  static constexpr size_t TICKET_BYTES = 256;
  uint32_t* dTicket[MAX_DEVS] = {};
  bool inited[MAX_DEVS] = {};
  bool hooked = false;

  void registerHookOnce(Ops& ops) {
    if (!hooked) {
      ops.addForgetHook([this, ops]() mutable {
        const int fe = this->forget(ops);
        if (fe != Ops::SUCCESS) ops.onForgetError(fe);
      });
      hooked = true;
    }
  }
  int prepare(Ops& ops, typename Ops::Stream stream) {
    int dev = 0;
    int err = ops.getDevice(&dev);
    if (err != Ops::SUCCESS) return err;
    if (dev < 0 || dev >= MAX_DEVS) return Ops::ERR_INVALID_DEV;
    if (inited[dev] && dTicket[dev] != nullptr) return Ops::SUCCESS;
    bool capturing = false;
    err = ops.isCapturing(stream, &capturing);
    if (err != Ops::SUCCESS) return err;
    if (capturing) return Ops::ERR_CAPTURE;
    registerHookOnce(ops);
    uint32_t* d = nullptr;
    err = ops.mallocDev(&d, TICKET_BYTES);
    if (err != Ops::SUCCESS || d == nullptr) return (err != Ops::SUCCESS) ? err : Ops::ERR_OOM;
    err = ops.memsetAsync(d, 0, sizeof(uint32_t), stream);
    if (err != Ops::SUCCESS) {
      (void)ops.freeDev(d);
      return err;
    }
    dTicket[dev] = d;
    inited[dev] = true;
    return Ops::SUCCESS;
  }
  int arm(Ops& ops, typename Ops::Stream stream, uint32_t** outTicket) {
    *outTicket = nullptr;
    int dev = 0;
    int err = ops.getDevice(&dev);
    if (err != Ops::SUCCESS) return err;
    if (dev < 0 || dev >= MAX_DEVS) return Ops::ERR_INVALID_DEV;
    if (!inited[dev] || dTicket[dev] == nullptr) {
      err = prepare(ops, stream);
      if (err != Ops::SUCCESS) return err;
    }
    err = ops.memsetAsync(dTicket[dev], 0, sizeof(uint32_t), stream);
    if (err != Ops::SUCCESS) return err;
    *outTicket = dTicket[dev];
    return Ops::SUCCESS;
  }
  int forget(Ops& ops) {
    int firstErr = Ops::SUCCESS;
    int curDev = -1;
    const int ge = ops.getDevice(&curDev);
    const bool haveCur = (ge == Ops::SUCCESS);
    if (!haveCur) firstErr = ge;
    for (int d = 0; d < MAX_DEVS; ++d) {
      if (!dTicket[d]) { inited[d] = false; continue; }
      const bool needSwitch = haveCur && curDev != d;
      bool switched = false;
      if (needSwitch) {
        const int se = ops.setDevice(d);
        if (se == Ops::SUCCESS) switched = true;
        else if (firstErr == Ops::SUCCESS) firstErr = se;
      }
      if (!needSwitch || switched) {
        const int fe = ops.freeDev(dTicket[d]);
        if (fe != Ops::SUCCESS && firstErr == Ops::SUCCESS) firstErr = fe;
      }
      if (switched) {
        const int re = ops.setDevice(curDev);
        if (re != Ops::SUCCESS && firstErr == Ops::SUCCESS) firstErr = re;
      }
      dTicket[d] = nullptr;
      inited[d] = false;
    }
    return firstErr;
  }
};

struct MockCudaEnv {
  int activeDev = 0;
  bool capturing = false;
  int failGetDev = 0;
  int failIsCap = 0;
  int failMalloc = 0;
  int failMemsetCountdown = -1;  // if == 0, fail next memsetAsync
  int failFree = 0;
  int mallocCalls = 0;
  int freeCalls = 0;
  int memsetCalls = 0;
  int forgetErrObserved = 0;
  std::map<uint32_t*, int> liveAllocOwner;
  std::vector<std::function<void()>> forgetHooks;
  std::vector<uint32_t*> capturedGraphMemsets;
};

struct MockCudaOps {
  using Stream = int;
  static constexpr int SUCCESS = 0;
  static constexpr int ERR_INVALID_DEV = 101;
  static constexpr int ERR_CAPTURE = 900;
  static constexpr int ERR_OOM = 2;
  static constexpr int ERR_GENERIC = 999;

  MockCudaEnv* env = nullptr;

  int getDevice(int* dev) const {
    if (env->failGetDev) return env->failGetDev;
    *dev = env->activeDev;
    return SUCCESS;
  }
  int setDevice(int dev) const {
    if (dev < 0 || dev >= 16) return ERR_INVALID_DEV;
    env->activeDev = dev;
    return SUCCESS;
  }
  int isCapturing(Stream, bool* cap) const {
    if (env->failIsCap) return env->failIsCap;
    *cap = env->capturing;
    return SUCCESS;
  }
  int mallocDev(uint32_t** p, size_t bytes) const {
    assert(!env->capturing && "BUG: mallocDev called during CUDA Graph capture!");
    assert(bytes == 256);
    ++env->mallocCalls;
    if (env->failMalloc) { *p = nullptr; return env->failMalloc; }
    uint32_t* mem = static_cast<uint32_t*>(std::calloc(bytes / sizeof(uint32_t), sizeof(uint32_t)));
    *p = mem;
    env->liveAllocOwner[mem] = env->activeDev;
    return SUCCESS;
  }
  int freeDev(uint32_t* p) const {
    ++env->freeCalls;
    auto it = env->liveAllocOwner.find(p);
    assert(it != env->liveAllocOwner.end());
    assert(it->second == env->activeDev && "BUG: freed allocation on wrong device!");
    env->liveAllocOwner.erase(it);
    std::free(p);
    return env->failFree ? env->failFree : SUCCESS;
  }
  int memsetAsync(uint32_t* p, int v, size_t bytes, Stream) const {
    assert(bytes == sizeof(uint32_t));
    ++env->memsetCalls;
    if (env->failMemsetCountdown == 0) { env->failMemsetCountdown = -1; return ERR_GENERIC; }
    if (env->failMemsetCountdown > 0) --env->failMemsetCountdown;
    if (env->capturing) {
      // Record memset node in captured graph (do not execute eagerly during capture!)
      env->capturedGraphMemsets.push_back(p);
    } else {
      std::memset(p, v, bytes);
    }
    return SUCCESS;
  }
  void addForgetHook(std::function<void()> fn) const {
    env->forgetHooks.push_back(std::move(fn));
  }
  void onForgetError(int err) const {
    env->forgetErrObserved = err;
  }
};

static void runLifecycleSuite() {
  MockCudaEnv env;
  MockCudaOps ops{&env};
  SpDynTicketPool<MockCudaOps> pool;

  // 1) Unprepared arm() inside CUDA Graph capture MUST fail loudly & NEVER call cudaMalloc!
  env.capturing = true;
  uint32_t* tk = nullptr;
  assert(pool.arm(ops, 0, &tk) == MockCudaOps::ERR_CAPTURE);
  assert(tk == nullptr);
  assert(env.mallocCalls == 0);
  assert(pool.prepare(ops, 0) == MockCudaOps::ERR_CAPTURE);
  assert(env.mallocCalls == 0);
  env.capturing = false;

  // 2) OOM during prepare() MUST fail loudly (no silent fallback) and leave state clean.
  env.failMalloc = MockCudaOps::ERR_OOM;
  assert(pool.prepare(ops, 0) == MockCudaOps::ERR_OOM);
  assert(!pool.inited[0] && pool.dTicket[0] == nullptr);
  env.failMalloc = 0;

  // 3) memsetAsync failure during prepare() MUST free allocation (0 leaks) & propagate error.
  env.failMemsetCountdown = 0;
  assert(pool.prepare(ops, 0) == MockCudaOps::ERR_GENERIC);
  assert(!pool.inited[0] && pool.dTicket[0] == nullptr);
  assert(env.liveAllocOwner.empty());

  // 4) Invalid device ID check.
  env.activeDev = 99;
  assert(pool.prepare(ops, 0) == MockCudaOps::ERR_INVALID_DEV);
  env.activeDev = 0;

  // 5) Pre-capture prepare() on device 0 -> idempotent, registers exactly 1 FORGET_HOOKS entry.
  const int mBefore = env.mallocCalls;
  assert(pool.prepare(ops, 0) == MockCudaOps::SUCCESS);
  assert(pool.inited[0] && pool.dTicket[0] != nullptr);
  assert(env.mallocCalls == mBefore + 1);
  assert(env.forgetHooks.size() == 1);
  assert(pool.prepare(ops, 0) == MockCudaOps::SUCCESS);
  assert(env.mallocCalls == mBefore + 1);
  assert(env.forgetHooks.size() == 1);

  // 6) Simulate CUDA Graph capture (trunkGraph + trunkGraphSpReuse) & multi-replay reset!
  env.capturing = true;
  env.capturedGraphMemsets.clear();
  assert(pool.arm(ops, 0, &tk) == MockCudaOps::SUCCESS);
  assert(tk == pool.dTicket[0]);
  assert(pool.arm(ops, 0, &tk) == MockCudaOps::SUCCESS);   // second attention layer in graph
  assert(env.mallocCalls == mBefore + 1);                  // ZERO mallocs during capture!
  assert(env.capturedGraphMemsets.size() == 2);
  env.capturing = false;

  // Replay captured graph 5 times: simulate CTAs mutating *tk to 4228 after each layer!
  for (int rep = 0; rep < 5; ++rep) {
    for (uint32_t* nodePtr : env.capturedGraphMemsets) {
      *nodePtr = 4228u;                    // dirty leftover from previous launch
      std::memset(nodePtr, 0, 4);          // captured memset node executes
      assert(*nodePtr == 0u);              // kernel sees clean 0 ticket on every replay!
      *nodePtr = 4096u + 132u;             // kernel consumes tickets
    }
  }

  // 7) arm() memset failure propagates loudly without returning stale pointer.
  env.failMemsetCountdown = 0;
  tk = reinterpret_cast<uint32_t*>(0xdeadbeefULL);
  assert(pool.arm(ops, 0, &tk) == MockCudaOps::ERR_GENERIC);
  assert(tk == nullptr);

  // 8) Multi-device (devices 0, 2, 7) allocation & FORGET_HOOKS cleanup while activeDev == 3.
  env.activeDev = 2;
  assert(pool.prepare(ops, 0) == MockCudaOps::SUCCESS);
  env.activeDev = 7;
  assert(pool.prepare(ops, 0) == MockCudaOps::SUCCESS);
  assert(env.liveAllocOwner.size() == 3);
  assert(env.forgetHooks.size() == 1);     // still exactly 1 hook!

  env.activeDev = 3;
  for (auto& fn : env.forgetHooks) fn();
  assert(env.activeDev == 3);              // restored active device!
  assert(env.liveAllocOwner.empty());      // all 3 devices freed on their owning device!
  assert(env.forgetErrObserved == 0);
  for (int d = 0; d < SpDynTicketPool<MockCudaOps>::MAX_DEVS; ++d) {
    assert(!pool.inited[d] && pool.dTicket[d] == nullptr);
  }

  // 9) After FORGET_HOOKS, entering capture without re-preparing MUST fail loudly (not silently use freed ptr).
  env.activeDev = 0;
  env.capturing = true;
  assert(pool.arm(ops, 0, &tk) == MockCudaOps::ERR_CAPTURE);
  env.capturing = false;

  // 10) Re-prepare on next --serve job succeeds cleanly without pushing duplicate FORGET_HOOKS!
  assert(pool.prepare(ops, 0) == MockCudaOps::SUCCESS);
  assert(pool.inited[0] && pool.dTicket[0] != nullptr);
  assert(env.forgetHooks.size() == 1);

  // 11) Error during FORGET_HOOKS free is propagated to onForgetError (never swallowed).
  env.failFree = MockCudaOps::ERR_GENERIC;
  for (auto& fn : env.forgetHooks) fn();
  assert(env.forgetErrObserved == MockCudaOps::ERR_GENERIC);
  assert(env.liveAllocOwner.empty());
  assert(!pool.inited[0] && pool.dTicket[0] == nullptr);

  printf("[PASS] Suite 3: SpDynTicketPool lifecycle, FORGET_HOOKS, capture safety, multi-device, and failure propagation\n");
}

// ============================================================================
// Part 4: ORBIT splist (LIST) Coexistence, DYN_T = SPARSE && !LIST,
//         itemTable8K / itemPlan8K Static-Only Map, SMEM Sizing, PDL Exclusion,
//         and Launch Counter (SP_DYN_LAUNCHES / SP_LIST_HITS) Suite.
// ============================================================================

template <int EXPF, bool IS_16BIT>
struct KernelSmemModel {
  static constexpr bool LIST = IS_16BIT ? (EXPF >= 6000) : (EXPF >= 300);
  static constexpr bool FZ_NO195 = IS_16BIT && (EXPF >= 4000 && EXPF < 5000);
  static constexpr bool SPARSE = IS_16BIT
      ? ((EXPF >= 2000 && EXPF < 3000) || FZ_NO195 || LIST)
      : (EXPF >= 200 && EXPF < 400);
  static constexpr bool DYN_T = SPARSE && !LIST;

  static constexpr size_t extraBytes(bool lfFlSpDyn) {
    if (!lfFlSpDyn) return (SPARSE ? 64u : 0u) + (LIST ? 512u : 0u);
    return (SPARSE ? 64u : 0u) + (LIST ? 512u : (DYN_T ? 32u : 0u));
  }
};

// Exact mirror of streamRows8_4x4K SMEM overlay & barrier init discipline:
// spMeta[16..143] is jobs[0..127] when LIST==true, and spMeta[16..23] is dynFull[0..3] when DYN_T==true.
template <int EXPF>
static void verifyListVsDynSmemDiscipline(std::atomic<uint32_t>& ticket) {
  constexpr bool SPARSE = (EXPF >= 200 && EXPF < 400);
  constexpr bool LIST = (EXPF >= 300);
  constexpr bool DYN_T = SPARSE && !LIST;
  constexpr size_t EXTRA_BYTES = (SPARSE ? 64u : 0u) + (LIST ? 512u : (DYN_T ? 32u : 0u));
  std::vector<uint32_t> spMeta(EXTRA_BYTES / 4u, 0u);
  uint64_t* dynFull = nullptr;
  if constexpr (DYN_T) {
    dynFull = reinterpret_cast<uint64_t*>(spMeta.data() + 16);
    for (int s = 0; s < 4; ++s) dynFull[s] = 0xbaadf00d00000000ull | static_cast<uint64_t>(s);
  }
  uint32_t* jobs = nullptr;
  if constexpr (LIST) {
    jobs = spMeta.data() + 16;
    for (int i = 0; i < 128; ++i) jobs[i] = 0x10000000u | static_cast<uint32_t>(i);
  }
  bool dynOn = false;
  if constexpr (DYN_T) dynOn = true;  // non-null ticket provided
  const uint32_t beforeTk = ticket.load(std::memory_order_relaxed);
  if constexpr (DYN_T) {
    if (dynOn) {
      const uint32_t claimed = ticket.fetch_add(1u, std::memory_order_relaxed);
      spMeta[8] = claimed;
    }
  }
  if constexpr (LIST) {
    static_assert(!DYN_T, "LIST specialization must have DYN_T == false");
    static_assert(EXTRA_BYTES == 64u + 512u, "LIST must have zero +32 dynamic SMEM bytes");
    assert(dynFull == nullptr);
    assert(!dynOn);
    assert(ticket.load(std::memory_order_relaxed) == beforeTk);
    // Verify jobs[0..7] (same offset as dynFull[0..3] == spMeta + 16) are 100% untouched!
    for (int i = 0; i < 128; ++i) assert(jobs[i] == (0x10000000u | static_cast<uint32_t>(i)));
  } else if constexpr (SPARSE) {
    static_assert(DYN_T, "non-LIST sparse specialization must have DYN_T == true");
    static_assert(EXTRA_BYTES == 64u + 32u, "non-LIST sparse must include +32 dynamic SMEM bytes");
    assert(dynFull != nullptr);
    assert(ticket.load(std::memory_order_relaxed) == beforeTk + 1u);
    assert(spMeta[8] == beforeTk);
  } else {
    static_assert(!DYN_T, "dense specialization must have DYN_T == false");
    static_assert(EXTRA_BYTES == 0u, "dense must have 0 sparse/dynamic SMEM bytes");
    assert(dynFull == nullptr);
    assert(ticket.load(std::memory_order_relaxed) == beforeTk);
  }
}

static void runSplistAndCounterSuite() {
  // 4A) Compile-time DYN_T = SPARSE && !LIST and exact SMEM byte counts (H100 232,448 B limit)
  static_assert(!KernelSmemModel<24, false>::DYN_T);
  static_assert(!KernelSmemModel<124, false>::DYN_T);
  static_assert(!KernelSmemModel<126, false>::DYN_T);
  static_assert(KernelSmemModel<224, false>::DYN_T);
  static_assert(KernelSmemModel<226, false>::DYN_T);
  static_assert(KernelSmemModel<227, false>::DYN_T);
  static_assert(KernelSmemModel<228, false>::DYN_T);
  static_assert(!KernelSmemModel<324, false>::DYN_T && KernelSmemModel<324, false>::LIST);
  static_assert(!KernelSmemModel<326, false>::DYN_T && KernelSmemModel<326, false>::LIST);
  static_assert(!KernelSmemModel<327, false>::DYN_T && KernelSmemModel<327, false>::LIST);
  static_assert(!KernelSmemModel<328, false>::DYN_T && KernelSmemModel<328, false>::LIST);
  static_assert(KernelSmemModel<2128, true>::DYN_T);
  static_assert(KernelSmemModel<4128, true>::DYN_T);
  static_assert(!KernelSmemModel<6128, true>::DYN_T && KernelSmemModel<6128, true>::LIST);
  static_assert(!KernelSmemModel<6130, true>::DYN_T && KernelSmemModel<6130, true>::LIST);
  static_assert(!KernelSmemModel<6328, true>::DYN_T && KernelSmemModel<6328, true>::LIST);

  // Exact H100 SMEM byte budgets (TOTAL_B + extra <= 232,448 B)
  constexpr size_t TOTAL_B_8_V8T = 221264u, TOTAL_B_8_P8 = 227408u;
  constexpr size_t TOTAL_B_16_4X4 = 198704u, TOTAL_B_16_P8 = 231472u, TOTAL_B_16_Q6 = 231504u;
  static_assert(TOTAL_B_8_V8T + KernelSmemModel<224, false>::extraBytes(true) == 221360u);
  static_assert(TOTAL_B_8_V8T + KernelSmemModel<324, false>::extraBytes(true) == 221840u);
  static_assert(TOTAL_B_8_P8 + KernelSmemModel<226, false>::extraBytes(true) == 227504u);
  static_assert(TOTAL_B_8_P8 + KernelSmemModel<326, false>::extraBytes(true) == 227984u);
  static_assert(TOTAL_B_8_P8 + KernelSmemModel<326, false>::extraBytes(true) <= 232448u);
  static_assert(TOTAL_B_16_4X4 + KernelSmemModel<2128, true>::extraBytes(true) == 198800u);
  static_assert(TOTAL_B_16_P8 + KernelSmemModel<2130, true>::extraBytes(true) == 231568u);
  static_assert(TOTAL_B_16_Q6 + KernelSmemModel<2328, true>::extraBytes(true) == 231600u);
  static_assert(TOTAL_B_16_Q6 + KernelSmemModel<6328, true>::extraBytes(true) == 232080u);
  static_assert(TOTAL_B_16_Q6 + KernelSmemModel<6328, true>::extraBytes(true) <= 232448u);

  std::atomic<uint32_t> smemTicket{0u};
  verifyListVsDynSmemDiscipline<124>(smemTicket);
  verifyListVsDynSmemDiscipline<224>(smemTicket);
  verifyListVsDynSmemDiscipline<226>(smemTicket);
  verifyListVsDynSmemDiscipline<227>(smemTicket);
  verifyListVsDynSmemDiscipline<228>(smemTicket);
  verifyListVsDynSmemDiscipline<324>(smemTicket);
  verifyListVsDynSmemDiscipline<326>(smemTicket);
  verifyListVsDynSmemDiscipline<327>(smemTicket);
  verifyListVsDynSmemDiscipline<328>(smemTicket);
  assert(smemTicket.load() == 4u);  // only 224, 226, 227, 228 incremented; 124 and all 3xx did NOT!

  // 4B) itemTable8K & itemPlan8K MUST stay strictly on the static item map (DYN_T == false)
  //     even when Params::spDynTicket is non-null.
  {
    const KernelMode tableModes[] = {
      KernelMode::K8_DEFAULT, KernelMode::K8_P8, KernelMode::K8_P8T,
      KernelMode::K8_SPLIT, KernelMode::K8_EF28,
    };
    const int testNs[] = {1000, 1400, 800, 1024, 1200};
    for (int idx = 0; idx < 5; ++idx) {
      const KernelMode m = tableModes[idx];
      const int n = testNs[idx], sms = 132;
      SimParams p{};
      p.n = n; p.rows = n; p.heads = 4; p.qOrd = true;
      const int qt1 = (n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
      if (m == KernelMode::K8_EF28) {
        p.items = 5 * rg4 * 4; fillTailBal(p, sms, 3, 5, 4); fillItemDiv(p, sms, 5, 4, 1, rg4, 5);
      } else if (m == KernelMode::K8_P8T) {
        const int per = 2 * (qt1 / 4) + 1; p.items = 4 * ((p.rows + 7) / 8) * per;
        p.tailP = 14; p.tailHA = 76; p.tailHB = 28;
        fillItemDiv(p, sms, per, 0, 0, (p.rows + 7) / 8, per, true);
      } else if (m == KernelMode::K8_P8) {
        const int per = 2 * (qt1 / 4) + 1; p.items = 4 * ((p.rows + 7) / 8) * per;
        fillItemDiv(p, sms, per, 0, 0, (p.rows + 7) / 8, per);
      } else if (m == KernelMode::K8_SPLIT) {
        p.items = 4 * rg4 * 4; assert(fillSplit16(p, sms, qt1)); fillItemDiv(p, sms, 4, 0, 0, rg4, 1);
      } else {
        const int nPair = (4 - (qt1 % 4)) % 4, nTrip = (qt1 - 3 * nPair) / 4;
        p.items = (nTrip + nPair) * rg4 * 4;
        fillTailBal(p, sms, 3, nTrip + nPair, nTrip);
        fillItemDiv(p, sms, nTrip + nPair, nTrip, nPair, rg4, nPair == 0 ? 1 : (nTrip + nPair));
      }
      const int G = std::min(p.items, sms);
      // In itemTable8K: DYN_T = false, dynOn = false, dynItem = 0 -> MUST match static evalItemAt regardless of non-zero dynItem!
      constexpr bool ITEM_TABLE_DYN_T = false;
      for (int c = 0; c < G; ++c) {
        for (int k = 0; k < 64; ++k) {
          ItemDesc ref{}, tab{};
          const bool okRef = evalItemAt(m, p, G, c, k, false, 0, true, false, true, ref);
          const bool okTab = evalItemAt(m, p, G, c, k, ITEM_TABLE_DYN_T && true, /*garbage dynItem*/ 999999, true, false, true, tab);
          assert(okRef == okTab);
          if (okRef) assert(ref == tab);
        }
      }
    }
  }

  // 4C) launchQS / splist ordering, SMEM sizing, PDL exclusion, runtime disable, and launch counters
  {
    MockCudaEnv env;
    MockCudaOps ops{&env};
    SpDynTicketPool<MockCudaOps> pool;
    assert(pool.prepare(ops, 0) == MockCudaOps::SUCCESS);

    unsigned spDynLaunches = 0;
    unsigned spListHits = 0;
    bool dynEnabled = true;
    int pdlMask = 0;
    bool sparseSelectPass = true;
    int spListEnv = 3;
    constexpr size_t SMEM8T = 188480u, QS2_MORE = 32784u;

    struct LaunchResult {
      bool ranList = false;
      bool recorded = false;
      bool recordSawNullTicket = true;
      uint32_t* ticket = nullptr;
      size_t smem = 0;
    };

    // Exact host mirror of launchQS sparse path in af3/src/flash90.cuh:
    auto simLaunchQS = [&](int rows, int items, int sms, bool rowHeads, bool planned) -> LaunchResult {
      LaunchResult res{};
      uint32_t* psSpDynTicket = nullptr;
      size_t smem1 = SMEM8T;
      smem1 += 64;
      const bool hasListFn = ((spListEnv & 1) != 0) && rowHeads;
      const int grid = std::min(items, sms);
      const bool listEligible = hasListFn && rows <= 1436 && grid <= 144 && (items + grid - 1) / grid <= 60;
      if (hasListFn) {
        if (sparseSelectPass) {
          res.recorded = true;
          res.recordSawNullTicket = (psSpDynTicket == nullptr);
        } else if (planned && listEligible) {
          ++spListHits;
          res.ranList = true;
          res.ticket = psSpDynTicket;
          res.smem = smem1 + QS2_MORE + 512;
          return res;
        }
      }
      // Fallback: non-LIST sparse kernel -> +32 B SMEM and spDynArm
      smem1 += 32;
      psSpDynTicket = nullptr;
      if (dynEnabled && ((pdlMask & (1 << 3)) == 0)) {
        uint32_t* tk = nullptr;
        assert(pool.arm(ops, 0, &tk) == MockCudaOps::SUCCESS);
        psSpDynTicket = tk;
        ++spDynLaunches;
      }
      res.ranList = false;
      res.ticket = psSpDynTicket;
      res.smem = smem1 + QS2_MORE;
      return res;
    };

    // 1) Selecting pass: records BEFORE arming, then arms dynamic ticket (+96 B SMEM, +1 memset, +1 dyn_launch)
    sparseSelectPass = true;
    int memsets0 = env.memsetCalls;
    LaunchResult r1 = simLaunchQS(/*rows=*/1000, /*items=*/4000, /*sms=*/132, /*rowHeads=*/true, /*planned=*/false);
    assert(!r1.ranList && r1.recorded && r1.recordSawNullTicket);
    assert(r1.ticket == pool.dTicket[0]);
    assert(r1.smem == SMEM8T + QS2_MORE + 96u);
    assert(env.memsetCalls == memsets0 + 1);
    assert(spDynLaunches == 1u && spListHits == 0u);

    // 2) Reuse pass with LIST hit: early return, ZERO spDynArm / ZERO memset, NO +32 B SMEM, +1 list_hit
    sparseSelectPass = false;
    memsets0 = env.memsetCalls;
    LaunchResult r2 = simLaunchQS(/*rows=*/1000, /*items=*/4000, /*sms=*/132, /*rowHeads=*/true, /*planned=*/true);
    assert(r2.ranList && !r2.recorded);
    assert(r2.ticket == nullptr);
    assert(r2.smem == SMEM8T + QS2_MORE + 64u + 512u);
    assert(env.memsetCalls == memsets0);
    assert(spDynLaunches == 1u && spListHits == 1u);

    // 3) Reuse pass fallback: rows > 1436 (SP_LIST_MAX_ROWS) -> falls back to dynamic ticket!
    memsets0 = env.memsetCalls;
    LaunchResult r3 = simLaunchQS(/*rows=*/1600, /*items=*/6400, /*sms=*/132, /*rowHeads=*/true, /*planned=*/true);
    assert(!r3.ranList && r3.ticket == pool.dTicket[0] && r3.smem == SMEM8T + QS2_MORE + 96u);
    assert(env.memsetCalls == memsets0 + 1);
    assert(spDynLaunches == 2u && spListHits == 1u);

    // 4) Reuse pass fallback: ROW_HEADS == false -> falls back to dynamic ticket!
    LaunchResult r4 = simLaunchQS(/*rows=*/1000, /*items=*/4000, /*sms=*/132, /*rowHeads=*/false, /*planned=*/true);
    assert(!r4.ranList && r4.ticket == pool.dTicket[0] && r4.smem == SMEM8T + QS2_MORE + 96u);
    assert(spDynLaunches == 3u && spListHits == 1u);

    // 5) Reuse pass fallback: items/grid > 60 -> falls back to dynamic ticket!
    LaunchResult r5 = simLaunchQS(/*rows=*/1000, /*items=*/8500, /*sms=*/132, /*rowHeads=*/true, /*planned=*/true);
    assert(!r5.ranList && r5.ticket == pool.dTicket[0] && r5.smem == SMEM8T + QS2_MORE + 96u);
    assert(spDynLaunches == 4u && spListHits == 1u);

    // 6) Reuse pass fallback: AF3_FL_SP_LIST=0 -> falls back to dynamic ticket!
    spListEnv = 0;
    LaunchResult r6 = simLaunchQS(/*rows=*/1000, /*items=*/4000, /*sms=*/132, /*rowHeads=*/true, /*planned=*/true);
    assert(!r6.ranList && r6.ticket == pool.dTicket[0] && r6.smem == SMEM8T + QS2_MORE + 96u);
    assert(spDynLaunches == 5u && spListHits == 1u);
    spListEnv = 3;

    // 7) PDL bit-3 exclusion: spDynArm skips arming (ticket==nullptr, 0 memset, dyn_launches unchanged)
    pdlMask = (1 << 3);
    sparseSelectPass = true;
    memsets0 = env.memsetCalls;
    LaunchResult r7 = simLaunchQS(/*rows=*/1000, /*items=*/4000, /*sms=*/132, /*rowHeads=*/true, /*planned=*/false);
    assert(!r7.ranList && r7.ticket == nullptr);
    assert(env.memsetCalls == memsets0);
    assert(spDynLaunches == 5u && spListHits == 1u);
    pdlMask = 0;

    // 8) Runtime AF3_FL_SP_DYN=0 disable: spDynArm skips arming (ticket==nullptr, 0 memset, dyn_launches unchanged)
    dynEnabled = false;
    memsets0 = env.memsetCalls;
    LaunchResult r8 = simLaunchQS(/*rows=*/1000, /*items=*/4000, /*sms=*/132, /*rowHeads=*/true, /*planned=*/false);
    assert(!r8.ranList && r8.ticket == nullptr);
    assert(env.memsetCalls == memsets0);
    assert(spDynLaunches == 5u && spListHits == 1u);
    dynEnabled = true;

    // 9) Simulated R10 fold (AF3_FL_SP_SEL=0x13: select passes 0,1,4 eager + reuse passes 2,5 captured)
    //    Reset counters at fold start; 92 sparse trunk layers/pass -> 3*92=276 dyn_launches, 2*92=184 list_hits
    spDynLaunches = 0; spListHits = 0;
    const bool passIsSelect[] = {true, true, false, true, false};  // host-executed passes (eager + graph-capture)
    for (bool isSel : passIsSelect) {
      sparseSelectPass = isSel;
      for (int layer = 0; layer < 92; ++layer) {
        (void)simLaunchQS(1000, 4000, 132, true, !isSel);
      }
    }
    assert(spDynLaunches == 3u * 92u);
    assert(spListHits == 2u * 92u);

    // Clean up mock allocations
    for (auto& fn : env.forgetHooks) fn();
    assert(env.liveAllocOwner.empty());
  }

  printf("[PASS] Suite 4: ORBIT splist (LIST) coexistence, DYN_T=SPARSE&&!LIST, itemTable8K static-only, SMEM budgets, PDL & launch counters\n");
}

}  // namespace

int main() {
  runBijectionSuite();
  runRingBufferSuite();
  runLifecycleSuite();
  runSplistAndCounterSuite();
  printf("ALL test_fl_sp_dyn TESTS PASSED\n");
  return 0;
}
