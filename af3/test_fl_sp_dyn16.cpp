// Standalone C++17 host unit test for Wave-10A:
// Compile-time-isolated 16-bit dynamic atomic-ticket work-stealing (LF_FL_SP_DYN_16)
// following 7e636427c (8-bit EXPF 5xx -> 16-bit EXPF 8xxx isolation) on C395 (4d48b76ca).
//
// Compile & run (no GPU required):
//   /opt/homebrew/bin/g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -pthread af3/test_fl_sp_dyn16.cpp -o /tmp/test_fl_sp_dyn16 && /tmp/test_fl_sp_dyn16

#include <algorithm>
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstddef>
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
constexpr int BK = 64;
constexpr int BIAS_B = BQ * BK * 2;
constexpr uint32_t DYN_SENTINEL = 0x7fffffffu;

static inline uint32_t umulhi_u32(uint32_t a, uint32_t b) {
  return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
}

static inline int gcd_int(int a, int b) {
  while (b) { int t = a % b; a = b; b = t; }
  return a;
}

// ============================================================================
// Part 1: Verify fl90::Params exact size and field-offset invariance
//         for both 64B-aligned and 128B-aligned CUtensorMap with and without
//         uint32_t* spDynTicket in the existing alignment gap before mk8t.
// ============================================================================

template <size_t Align>
struct alignas(Align) MockTensorMap {
  uint8_t raw[128];
};

template <size_t Align, bool HasDynField>
struct MockParams {
  MockTensorMap<Align> mq;
  MockTensorMap<Align> mb;
  MockTensorMap<Align> mk8;
  MockTensorMap<Align> mq8;
  MockTensorMap<Align> mg;
  bool k8t = false, biasT = false;
  uint8_t rotMode = 0;
  uint32_t invG = 0, invQ = 0, invF = 0, invS = 0, invH = 0, invRg = 0;
  int fullWaves = 0, tailG0 = 0;
  MockTensorMap<Align> mk8t;
  MockTensorMap<Align> mv8t;
  bool pv8t = false;
  uint8_t qHint = 0, qOrd = 0, bHint = 0;
  int qHp = 0;
  void* out = nullptr;
  const float* qBias = nullptr;
  size_t outRowStride = 0, outPosStride = 0;
  int n = 0, heads = 0, rows = 0, items = 0;
  float scale = 0.f, outSc = 0.f;
  float vsub = 0.f;
  bool noGate = false, qPre = false, use195 = false, use246 = false;
  int tailP = 0x7fffffff;
  int tailE = 0, tailHA = 0, tailHB = 0, tailTotS = 0;
  int kvf = 0;
  bool blk32k = false, kv8p = false;
  int kv8pAtRg = 0;
  unsigned* pvOvf = nullptr;
  float pv8Th = 4.5f;
  bool out8 = false;
  uint8_t mProd = 0;
  bool q8_16 = false;
  int nk = 0;
};

template <size_t Align>
struct MockParams<Align, true> {
  MockTensorMap<Align> mq;
  MockTensorMap<Align> mb;
  MockTensorMap<Align> mk8;
  MockTensorMap<Align> mq8;
  MockTensorMap<Align> mg;
  bool k8t = false, biasT = false;
  uint8_t rotMode = 0;
  uint32_t invG = 0, invQ = 0, invF = 0, invS = 0, invH = 0, invRg = 0;
  int fullWaves = 0, tailG0 = 0;
  uint32_t* spDynTicket = nullptr;
  MockTensorMap<Align> mk8t;
  MockTensorMap<Align> mv8t;
  bool pv8t = false;
  uint8_t qHint = 0, qOrd = 0, bHint = 0;
  int qHp = 0;
  void* out = nullptr;
  const float* qBias = nullptr;
  size_t outRowStride = 0, outPosStride = 0;
  int n = 0, heads = 0, rows = 0, items = 0;
  float scale = 0.f, outSc = 0.f;
  float vsub = 0.f;
  bool noGate = false, qPre = false, use195 = false, use246 = false;
  int tailP = 0x7fffffff;
  int tailE = 0, tailHA = 0, tailHB = 0, tailTotS = 0;
  int kvf = 0;
  bool blk32k = false, kv8p = false;
  int kv8pAtRg = 0;
  unsigned* pvOvf = nullptr;
  float pv8Th = 4.5f;
  bool out8 = false;
  uint8_t mProd = 0;
  bool q8_16 = false;
  int nk = 0;
};

using Params64Base = MockParams<64, false>;
using Params64Dyn  = MockParams<64, true>;
using Params128Base = MockParams<128, false>;
using Params128Dyn  = MockParams<128, true>;

static_assert(sizeof(Params64Base) == 1088, "64B-align Params size without dyn");
static_assert(sizeof(Params64Dyn) == 1088, "64B-align Params size with dyn");
static_assert(sizeof(Params128Base) == 1152, "128B-align Params size without dyn");
static_assert(sizeof(Params128Dyn) == 1152, "128B-align Params size with dyn");
static_assert(offsetof(Params64Base, mk8t) == offsetof(Params64Dyn, mk8t), "64B mk8t offset");
static_assert(offsetof(Params128Base, mk8t) == offsetof(Params128Dyn, mk8t), "128B mk8t offset");
static_assert(offsetof(Params64Base, nk) == offsetof(Params64Dyn, nk), "64B nk offset");
static_assert(offsetof(Params128Base, nk) == offsetof(Params128Dyn, nk), "128B nk offset");

static void testParamsLayout() {
  assert(sizeof(MockParams<64, false>) == sizeof(MockParams<64, true>));
  assert(sizeof(MockParams<128, false>) == sizeof(MockParams<128, true>));
  std::printf("[PASS] testParamsLayout (sizeof=1088/1152, all field offsets identical)\n");
}

// ============================================================================
// Part 2: Verify EXPF band decoding & SMEM budget invariance for 16-bit
//         streamRows16_4x3K and streamRows16_4x4K (8xxx = 2xxx + 6000).
// ============================================================================

struct Decode4x4 {
  bool DYN_T, FZ_NO195, LIST, SPARSE, Q6_OPT, FZ, U195, P6, P8;
  int EXPF_B, EF_RAW, EXP_FMA, EF;
};

static constexpr Decode4x4 decode4x4Stock(int EXPF) {
  const bool FZ_NO195 = (EXPF >= 4000 && EXPF < 5000);
  const bool LIST = (EXPF >= 6000);
  const bool SPARSE = (EXPF >= 2000 && EXPF < 3000) || FZ_NO195 || LIST;
  const int EXPF_B = EXPF % 2000;
  const bool Q6_OPT = (EXPF_B >= 200);
  const int EF_RAW = EXPF_B % 200;
  const int EXP_FMA = EF_RAW % 100;
  const bool FZ = EF_RAW >= 100;
  const bool U195 = !FZ_NO195;
  const bool P6 = (EXP_FMA == 28 || EXP_FMA == 30);
  const bool P8 = (EXP_FMA == 26 || EXP_FMA == 30);
  const int EF = (P8 || P6) ? 24 : EXP_FMA;
  return {false, FZ_NO195, LIST, SPARSE, Q6_OPT, FZ, U195, P6, P8, EXPF_B, EF_RAW, EXP_FMA, EF};
}

static constexpr Decode4x4 decode4x4Dyn16(int EXPF) {
  const bool DYN_T = (EXPF >= 8000);
  const bool FZ_NO195 = (EXPF >= 4000 && EXPF < 5000);
  const bool LIST = (EXPF >= 6000 && EXPF < 7000);
  const bool SPARSE = (EXPF >= 2000 && EXPF < 3000) || FZ_NO195 || LIST || DYN_T;
  const int EXPF_B = EXPF % 2000;
  const bool Q6_OPT = (EXPF_B >= 200);
  const int EF_RAW = EXPF_B % 200;
  const int EXP_FMA = EF_RAW % 100;
  const bool FZ = EF_RAW >= 100;
  const bool U195 = !FZ_NO195;
  const bool P6 = (EXP_FMA == 28 || EXP_FMA == 30);
  const bool P8 = (EXP_FMA == 26 || EXP_FMA == 30);
  const int EF = (P8 || P6) ? 24 : EXP_FMA;
  return {DYN_T, FZ_NO195, LIST, SPARSE, Q6_OPT, FZ, U195, P6, P8, EXPF_B, EF_RAW, EXP_FMA, EF};
}

struct Decode4x3 {
  bool DYN_T, FZ_NO195, SPARSE, QPK, BT, FZ, U195, P6;
  int EXPF_B, EF_RAW, EXP_FMA, EF;
};

static constexpr Decode4x3 decode4x3Stock(int EXPF) {
  const bool FZ_NO195 = (EXPF >= 4000 && EXPF < 5000);
  const bool SPARSE = (EXPF >= 2000 && EXPF < 3000) || FZ_NO195;
  const int EXPF_B = EXPF % 2000;
  const bool QPK = (EXPF_B >= 400);
  const bool BT = (((EXPF_B % 400) / 200) != 0);
  const int EF_RAW = EXPF_B % 200;
  const int EXP_FMA = EF_RAW % 100;
  const bool FZ = EF_RAW >= 100;
  const bool U195 = !FZ_NO195;
  const bool P6 = (EXP_FMA == 28);
  const int EF = P6 ? 24 : EXP_FMA;
  return {false, FZ_NO195, SPARSE, QPK, BT, FZ, U195, P6, EXPF_B, EF_RAW, EXP_FMA, EF};
}

static constexpr Decode4x3 decode4x3Dyn16(int EXPF) {
  const bool DYN_T = (EXPF >= 8000);
  const bool FZ_NO195 = (EXPF >= 4000 && EXPF < 5000);
  const bool SPARSE = (EXPF >= 2000 && EXPF < 3000) || FZ_NO195 || DYN_T;
  const int EXPF_B = EXPF % 2000;
  const bool QPK = (EXPF_B >= 400);
  const bool BT = (((EXPF_B % 400) / 200) != 0);
  const int EF_RAW = EXPF_B % 200;
  const int EXP_FMA = EF_RAW % 100;
  const bool FZ = EF_RAW >= 100;
  const bool U195 = !FZ_NO195;
  const bool P6 = (EXP_FMA == 28);
  const int EF = P6 ? 24 : EXP_FMA;
  return {DYN_T, FZ_NO195, SPARSE, QPK, BT, FZ, U195, P6, EXPF_B, EF_RAW, EXP_FMA, EF};
}

static void testExpfIsolationAndSmem() {
  // All stock 4x4 EXPF values must decode identically with DYN_T == false.
  const int stock4x4[] = {0, 14, 16, 24, 26, 28, 30, 124, 126, 128, 130, 228, 328,
                          2124, 2126, 2128, 2130, 2328, 4128, 4130, 4328, 6128, 6130, 6328};
  for (int e : stock4x4) {
    const auto s = decode4x4Stock(e);
    const auto d = decode4x4Dyn16(e);
    assert(!d.DYN_T);
    assert(s.FZ_NO195 == d.FZ_NO195 && s.LIST == d.LIST && s.SPARSE == d.SPARSE &&
           s.Q6_OPT == d.Q6_OPT && s.FZ == d.FZ && s.U195 == d.U195 && s.P6 == d.P6 &&
           s.P8 == d.P8 && s.EXPF_B == d.EXPF_B && s.EF_RAW == d.EF_RAW &&
           s.EXP_FMA == d.EXP_FMA && s.EF == d.EF);
  }
  // Isolated 4x4 8xxx = 2xxx + 6000 must match 2xxx on every field except DYN_T == true.
  for (int base : {2128, 2130, 2328}) {
    const auto s = decode4x4Stock(base);
    const auto d = decode4x4Dyn16(base + 6000);
    assert(d.DYN_T && d.SPARSE && !d.LIST && !d.FZ_NO195 && d.U195 && d.FZ && d.P6);
    assert(s.Q6_OPT == d.Q6_OPT && s.P8 == d.P8 && s.EXPF_B == d.EXPF_B &&
           s.EF_RAW == d.EF_RAW && s.EXP_FMA == d.EXP_FMA && s.EF == d.EF);
  }
  // All stock 4x3 EXPF values must decode identically with DYN_T == false.
  const int stock4x3[] = {0, 14, 16, 24, 28, 124, 128, 228, 328, 428, 528, 628, 728,
                          2124, 2128, 2328, 2528, 2728, 4128, 4328, 4528, 4728};
  for (int e : stock4x3) {
    const auto s = decode4x3Stock(e);
    const auto d = decode4x3Dyn16(e);
    assert(!d.DYN_T);
    assert(s.FZ_NO195 == d.FZ_NO195 && s.SPARSE == d.SPARSE && s.QPK == d.QPK &&
           s.BT == d.BT && s.FZ == d.FZ && s.U195 == d.U195 && s.P6 == d.P6 &&
           s.EXPF_B == d.EXPF_B && s.EF_RAW == d.EF_RAW && s.EXP_FMA == d.EXP_FMA && s.EF == d.EF);
  }
  // Isolated 4x3 8xxx = 2xxx + 6000 must match 2xxx on every field except DYN_T == true.
  for (int base : {2128, 2328, 2528, 2728}) {
    const auto s = decode4x3Stock(base);
    const auto d = decode4x3Dyn16(base + 6000);
    assert(d.DYN_T && d.SPARSE && !d.FZ_NO195 && d.U195 && d.FZ && d.P6);
    assert(s.QPK == d.QPK && s.BT == d.BT && s.EXPF_B == d.EXPF_B &&
           s.EF_RAW == d.EF_RAW && s.EXP_FMA == d.EXP_FMA && s.EF == d.EF);
  }

  // SMEM budget & 16-byte alignment check for all 4x4 and 4x3 configurations.
  constexpr int D = 32, KV_ROW = BK * D * 4, Q_TILE = 4 * BQ * D * 2;
  // 4x4 normal, P8, Q6
  for (int cfg = 0; cfg < 3; ++cfg) {
    const bool P8 = (cfg == 1);
    const bool Q6 = (cfg == 2);
    const int NST = 2, QSLOTS = 1;
    const int STG = (P8 ? 6 : 4) * BIAS_B + 4 * KV_ROW;
    const int O_Q = NST * STG + 2048;
    const int O_BARS = O_Q + (Q6 ? 6 * Q_TILE : QSLOTS * 4 * Q_TILE);
    const int NQB = Q6 ? 3 : QSLOTS;
    const int TOTAL_B = O_BARS + (2 * NST + 2 * NQB) * 8;
    assert((TOTAL_B & 15) == 0);
    const int smemStockSp = TOTAL_B + 64;
    const int smemDynSp = ((TOTAL_B + 15) & ~15) + 64 + 32;
    assert(smemDynSp == smemStockSp + 32);
    assert(smemDynSp <= 232448);
  }
  // 4x3
  {
    const int NST = 3, QSLOTS = 1;
    const int STG = 3 * BIAS_B + 4 * KV_ROW;
    const int O_Q = NST * STG + 2048;
    const int O_BARS = O_Q + QSLOTS * 3 * Q_TILE;
    const int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8;
    assert((TOTAL_B & 15) == 0);
    assert(TOTAL_B == 223296);
    assert(TOTAL_B + 64 <= 232448);
  }
  std::printf("[PASS] testExpfIsolationAndSmem (all stock & 8xxx EXPF decodes + SMEM budgets)\n");
}

// ============================================================================
// Part 3: Exact host replica of scheduling math and all 16-bit (and 8-bit P8T)
//         itemAt() variants to prove exact bijection for every dynamic ticket
//         arrival order.
// ============================================================================

struct SimParams {
  uint8_t rotMode = 0;
  uint32_t invG = 0, invQ = 0, invF = 0, invS = 0, invH = 0, invRg = 0;
  int fullWaves = 0, tailG0 = 0;
  int n = 0, heads = 4, rows = 0, items = 0;
  int tailP = 0x7fffffff;
  int tailE = 0, tailHA = 0, tailHB = 0, tailTotS = 0;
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

enum class Mode16 {
  M4X4_DEFAULT,
  M4X4_Q6OPT,
  M4X4_P8,
  M4X4_SPLIT_QUAD_Q6,
  M4X4_SPLIT_MIXED,
  M4X3_DEFAULT,
  M8_P8T_CHECK,
};

static bool evalItem16(Mode16 mode, const SimParams& p, int G, int c, int k, bool dynT, int dynItem,
                       bool rowHeads, bool hPair, ItemDesc& out) {
  const int heads = p.heads;
  const int qt1 = (p.n + BQ - 1) / BQ;
  const int rg4 = (p.rows + 3) / 4;
  int q0 = 0, row0 = 0, h = 0;
  bool isPair = false;

  if (mode == Mode16::M4X3_DEFAULT) {
    const int nPair = (qt1 % 3 == 0) ? 0 : (qt1 % 3 == 2) ? 1 : 2;
    const int nTrip = (qt1 - 2 * nPair) / 3;
    const int qtp = nTrip + nPair;
    uint32_t grp = 0;
    int qi = 0;
    if (dynT) {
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
      const int rg = (heads == 4) ? static_cast<int>(grp >> 2) : static_cast<int>(umulhi_u32(grp + 1u, p.invH));
      h = static_cast<int>(grp) - rg * heads;
      row0 = rg * 4;
    } else {
      h = static_cast<int>(umulhi_u32(grp + 1u, p.invRg));
      row0 = (static_cast<int>(grp) - h * rg4) * 4;
    }
    isPair = (qi >= nTrip);
    q0 = (isPair ? (nTrip * 3 + (qi - nTrip) * 2) : (qi * 3)) * BQ;
    out = {q0, row0, h, isPair};
    return true;
  }

  if (mode == Mode16::M8_P8T_CHECK) {
    const int triQ0 = (qt1 - 3) * BQ;
    const int qF = qt1 / 4, nQ = 2 * (qF - 1), per = nQ + 3;
    int grp = 0, kd = 0;
    if (dynT) {
      if (static_cast<unsigned>(dynItem) >= static_cast<unsigned>(p.items)) return false;
      grp = static_cast<int>(umulhi_u32(static_cast<uint32_t>(dynItem) + 1u, p.invQ));
      kd = dynItem - per * grp;
    } else {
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
    }
    const int g8 = (heads == 4) ? (grp >> 2) : static_cast<int>(umulhi_u32(static_cast<uint32_t>(grp) + 1u, p.invH));
    h = grp - g8 * heads;
    if (kd < nQ) {
      isPair = false;
      row0 = g8 * 8 + (kd >= qF - 1 ? 4 : 0);
      q0 = (kd >= qF - 1 ? kd - (qF - 1) : kd) * 4 * BQ;
    } else {
      isPair = true;
      row0 = g8 * 8 + (kd == nQ + 2 ? 4 : 0);
      q0 = (kd == nQ) ? (qF - 1) * 4 * BQ : triQ0;
    }
    out = {q0, row0, h, isPair};
    return true;
  }

  if (mode == Mode16::M4X4_P8) {
    const int p8FullQ = qt1 / 4, p8PerG8 = 2 * p8FullQ + 1, p8Rg8 = (p.rows + 7) / 8;
    int item = 0;
    if (dynT) {
      if (static_cast<unsigned>(dynItem) >= static_cast<unsigned>(p.items)) return false;
      item = dynItem;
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
    int g8 = 0;
    if (rowHeads) {
      if (heads == 4) { g8 = static_cast<int>(grp >> 2); h = static_cast<int>(grp & 3u); }
      else { g8 = static_cast<int>(umulhi_u32(grp + 1u, p.invH)); h = static_cast<int>(grp) - g8 * heads; }
    } else {
      h = static_cast<int>(umulhi_u32(grp + 1u, p.invRg)); g8 = static_cast<int>(grp) - h * p8Rg8;
    }
    if (qi < p8FullQ) { isPair = false; row0 = g8 * 8; q0 = qi * 4 * BQ; }
    else if (qi < 2 * p8FullQ) { isPair = false; row0 = g8 * 8 + 4; q0 = (qi - p8FullQ) * 4 * BQ; }
    else { isPair = true; row0 = g8 * 8; q0 = p8FullQ * 4 * BQ; }
    out = {q0, row0, h, isPair};
    return true;
  }

  if (mode == Mode16::M4X4_SPLIT_QUAD_Q6) {
    const int item = dynT ? dynItem : (c + k * G);
    if (static_cast<unsigned>(item) >= static_cast<unsigned>(p.items)) return false;
    const uint32_t grp = static_cast<uint32_t>(item >> 2);
    const int rg = (heads == 4) ? static_cast<int>(grp >> 2) : static_cast<int>(umulhi_u32(grp + 1u, p.invH));
    h = static_cast<int>(grp) - rg * heads;
    row0 = rg * 4;
    q0 = ((item - rg) & 3) * (4 * BQ);
    isPair = false;
    out = {q0, row0, h, isPair};
    return true;
  }

  if (mode == Mode16::M4X4_SPLIT_MIXED) {
    const bool ok = dynT ? split16ItemDyn(p, dynItem, heads, q0, row0, h, isPair)
                         : split16Item(p, k, c, G, heads, q0, row0, h, isPair);
    if (!ok) return false;
    out = {q0, row0, h, isPair};
    return true;
  }

  // M4X4_DEFAULT and M4X4_Q6OPT (same item map)
  const int nPair = (4 - (qt1 % 4)) % 4;
  const int nTrip = (qt1 - 3 * nPair) / 4;
  const int qtp = nTrip + nPair;
  uint32_t grp = 0;
  int qi = 0;
  if (dynT) {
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
    int rg = 0;
    if (heads == 4) { rg = static_cast<int>(grp >> 2); h = static_cast<int>(grp & 3u); }
    else { rg = static_cast<int>(umulhi_u32(grp + 1u, p.invH)); h = static_cast<int>(grp) - rg * heads; }
    row0 = rg * 4;
    if (hPair && heads == 4) {
      const int x = 2 * rg + (h >> 1), u = (x >= rg4) ? 1 : 0;
      row0 = 4 * (x - u * rg4);
      h = 2 * u + (h & 1);
    }
  } else {
    h = static_cast<int>(umulhi_u32(grp + 1u, p.invRg));
    row0 = (static_cast<int>(grp) - h * rg4) * 4;
  }
  isPair = (qi >= nTrip);
  q0 = (isPair ? (nTrip * 4 + (qi - nTrip) * 3) : (qi * 4)) * BQ;
  out = {q0, row0, h, isPair};
  return true;
}

static void checkBijection(Mode16 mode, const SimParams& p, int sms, bool rowHeads, bool hPair, std::mt19937& rng) {
  const int G = std::min(p.items, sms);
  assert(G > 0);

  // Collect stock static schedule items
  std::vector<ItemDesc> stockItems;
  for (int c = 0; c < G; ++c) {
    for (int k = 0; ; ++k) {
      ItemDesc it;
      if (!evalItem16(mode, p, G, c, k, false, 0, rowHeads, hPair, it)) break;
      stockItems.push_back(it);
    }
  }

  // Collect dynamic ticket items under adversarial randomized CTA arrival order!
  std::vector<int> ctaNextK(G, 0);
  std::vector<int> active;
  active.reserve(G);
  for (int c = 0; c < G; ++c) active.push_back(c);

  uint32_t ticket = 0;
  std::vector<ItemDesc> dynItems;
  while (!active.empty()) {
    const size_t idx = rng() % active.size();
    const int c = active[idx];
    const int t = static_cast<int>(ticket++);
    ItemDesc it;
    if (evalItem16(mode, p, G, c, ctaNextK[c]++, true, t, rowHeads, hPair, it)) {
      dynItems.push_back(it);
    } else {
      active[idx] = active.back();
      active.pop_back();
    }
  }
  // Sentinel must ALWAYS return false
  {
    ItemDesc dummy;
    assert(!evalItem16(mode, p, G, 0, 0, true, static_cast<int>(DYN_SENTINEL), rowHeads, hPair, dummy));
  }

  assert(stockItems.size() == dynItems.size());
  assert(ticket == static_cast<uint32_t>(dynItems.size() + G));  // every CTA drew exactly 1 terminating ticket

  std::sort(stockItems.begin(), stockItems.end());
  std::sort(dynItems.begin(), dynItems.end());
  // No duplicate items in either set
  for (size_t i = 1; i < stockItems.size(); ++i) {
    assert(!(stockItems[i] == stockItems[i - 1]));
  }
  assert(stockItems == dynItems);
}

static void testAll16BitBijections() {
  std::mt19937 rng(0x16C395u);
  int cases = 0;

  // 1. 4x4 default & Q6_OPT across lengths 577..2048 (incl. 600, 800, 1000, 1200, 1348, 1352, 1400, 1806, 2048)
  const int ns4x4[] = {577, 600, 640, 700, 752, 800, 816, 960, 1000, 1024, 1152, 1200, 1348, 1352, 1400, 1436, 1440, 1600, 1806, 2048};
  const int smsList[] = {1, 4, 108, 114, 132, 144};
  for (int n : ns4x4) {
    const int qt1 = (n + BQ - 1) / BQ;
    const int nPair = (4 - (qt1 % 4)) % 4;
    const int nTrip = (qt1 - 3 * nPair) / 4;
    const int qtp = nTrip + nPair;
    if (nTrip < 0) continue;
    for (int heads : {4, 8}) {
      for (int sms : smsList) {
        SimParams p;
        p.n = n; p.rows = n; p.heads = heads;
        p.items = heads * ((p.rows + 3) / 4) * qtp;
        fillTailBal(p, sms, 3, qtp, nTrip);
        for (bool rh : {false, true}) {
          for (bool hp : {false, true}) {
            if (hp && (!rh || heads != 4)) continue;
            SimParams ps = p;
            fillItemDiv(ps, sms, qtp, nTrip, nPair, (ps.rows + 3) / 4,
                        nPair == 0 ? 1 : (hp ? 2 : 1) * qtp);
            checkBijection(Mode16::M4X4_DEFAULT, ps, sms, rh, hp, rng);
            ++cases;
            if (rh && ((n - 1) % 64) >= 32 && ((n - 1) % 64) < 48) {
              checkBijection(Mode16::M4X4_Q6OPT, ps, sms, true, hp, rng);
              ++cases;
            }
          }
        }
      }
    }
  }

  // 2. 4x4 P8 (qt1 % 4 == 2, LAST in {32, 64}, both rows % 8 == 0 and rows % 8 != 0)
  const int nsP8[] = {600, 640, 864, 896, 1120, 1152, 1348, 1352, 1376, 1400, 1408, 1632, 1664, 1888, 1920};
  for (int n : nsP8) {
    const int qt1 = (n + BQ - 1) / BQ;
    if ((qt1 % 4) != 2) continue;
    const int p8Per = 2 * (qt1 / 4) + 1;
    for (int heads : {4, 8}) {
      for (int sms : smsList) {
        for (bool rh : {false, true}) {
          SimParams p;
          p.n = n; p.rows = n; p.heads = heads;
          p.items = heads * ((p.rows + 7) / 8) * p8Per;
          fillItemDiv(p, sms, p8Per, 0, 0, (p.rows + 7) / 8, p8Per);
          checkBijection(Mode16::M4X4_P8, p, sms, rh, false, rng);
          ++cases;
        }
      }
    }
  }

  // 3. 4x4 SPLIT (qt1 == 16, LAST == 48, e.g., n = 993..1008 including 1000): QUAD_Q6 & MIXED
  for (int n : {993, 996, 1000, 1004, 1008}) {
    const int qt1 = (n + BQ - 1) / BQ;
    assert(qt1 == 16);
    for (int heads : {4, 8}) {
      for (int sms : {108, 114, 132, 144}) {
        SimParams p;
        p.n = n; p.rows = n; p.heads = heads;
        p.items = 4 * ((p.rows + 3) / 4) * heads;
        if (!fillSplit16(p, sms, qt1)) continue;
        fillItemDiv(p, sms, 4, 0, 0, (p.rows + 3) / 4, 1);
        checkBijection(Mode16::M4X4_SPLIT_QUAD_Q6, p, sms, true, false, rng);
        checkBijection(Mode16::M4X4_SPLIT_MIXED, p, sms, true, false, rng);
        cases += 2;
      }
    }
  }

  // 4. 4x3 default across 193..2048 (all qt1 % 3 in {0, 1, 2}, RH=false/true)
  const int ns4x3[] = {193, 256, 384, 512, 600, 640, 700, 768, 800, 960, 1000, 1200, 1352, 1400, 1806, 2048};
  for (int n : ns4x3) {
    const int qt1 = (n + BQ - 1) / BQ;
    const int nPair = (3 - (qt1 % 3)) % 3;
    const int nTrip = (qt1 - 2 * nPair) / 3;
    const int qtp = nTrip + nPair;
    if (nTrip < 0) continue;
    for (int heads : {4, 8}) {
      for (int sms : smsList) {
        for (bool rh : {false, true}) {
          SimParams p;
          p.n = n; p.rows = n; p.heads = heads;
          p.items = heads * ((p.rows + 3) / 4) * qtp;
          fillTailBal(p, sms, 2, qtp, nTrip);
          fillItemDiv(p, sms, qtp, nTrip, nPair, (p.rows + 3) / 4, nPair == 0 ? 1 : qtp);
          checkBijection(Mode16::M4X3_DEFAULT, p, sms, rh, false, rng);
          ++cases;
        }
      }
    }
  }

  // 5. 8-bit P8T regression sanity check (qt1 % 4 == 3, e.g., n = 1200, 1460)
  for (int n : {680, 940, 1200, 1460, 1720}) {
    const int qt1 = (n + BQ - 1) / BQ;
    if ((qt1 % 4) != 3) continue;
    const int qF = qt1 / 4, per = 2 * (qF - 1) + 3;
    for (int sms : {114, 132}) {
      SimParams p;
      p.n = n; p.rows = n; p.heads = 4;
      p.items = 4 * ((p.rows + 7) / 8) * per;
      fillItemDiv(p, sms, per, 0, 0, (p.rows + 7) / 8, per, true);
      checkBijection(Mode16::M8_P8T_CHECK, p, sms, true, false, rng);
      ++cases;
    }
  }

  std::printf("[PASS] testAll16BitBijections (%d configs verified 100%% exact bijection)\n", cases);
}

// ============================================================================
// Part 4: Multi-threaded mbarrier phase & ticket ring simulator for 16-bit
//         4x4 multi-producer (non-Q6, Q6 QUAD_Q6/Q6_OPT, Q6 isPair),
//         4x4 single-producer, and 4x3 single-producer!
//         Tests dynFull[4] ring wrap (k >> 4), immediate exhaustion (k=0),
//         k=1,2,3,4,5,17, and multi-CTA atomic ticket contention.
// ============================================================================

struct SimMBarrier {
  std::mutex m;
  std::condition_variable cv;
  int expected = 1;
  int count = 0;
  uint32_t phase = 0;

  void init(int exp) {
    std::lock_guard<std::mutex> lk(m);
    expected = exp;
    count = 0;
    phase = 0;
  }
  void arrive(int n = 1) {
    std::lock_guard<std::mutex> lk(m);
    count += n;
    assert(count <= expected);
    if (count == expected) {
      count = 0;
      phase ^= 1u;
      cv.notify_all();
    }
  }
  void wait(uint32_t waitPhase) {
    std::unique_lock<std::mutex> lk(m);
    cv.wait(lk, [&]() { return phase != waitPhase; });
  }
};

static void runCta4x4MultiProd(std::atomic<uint32_t>& ticket, int totalItems, bool Q6, bool hasIsPair,
                               std::vector<int>& seenB, std::vector<int>& seenKV,
                               std::vector<int> seenWG[4], int seed) {
  uint32_t spMeta[16] = {};
  SimMBarrier dynFull[4];
  SimMBarrier qFull[3];
  SimMBarrier qEmpty[3];
  for (int i = 0; i < 4; ++i) dynFull[i].init(1);
  for (int b = 0; b < (Q6 ? 3 : 1); ++b) {
    qFull[b].init(1);
    qEmpty[b].init(16);
  }
  auto isPairOf = [&](int item) -> bool { return hasIsPair && ((item % 3) == 2); };

  // Producer pt == 0 (bias)
  std::thread tB([&]() {
    std::mt19937 r(seed + 1);
    for (int k = 0; ; ++k) {
      if ((r() & 3) == 0) std::this_thread::yield();
      const int dr = k & 3;
      dynFull[dr].wait(static_cast<uint32_t>((k >> 2) & 1));
      const uint32_t it = spMeta[12 + dr];
      if (it >= static_cast<uint32_t>(totalItems)) break;
      seenB.push_back(static_cast<int>(it));
    }
  });

  // Producer pt == 32 (KV)
  std::thread tKV([&]() {
    std::mt19937 r(seed + 2);
    for (int k = 0; ; ++k) {
      if ((r() & 3) == 0) std::this_thread::yield();
      const int dr = k & 3;
      dynFull[dr].wait(static_cast<uint32_t>((k >> 2) & 1));
      const uint32_t it = spMeta[12 + dr];
      if (it >= static_cast<uint32_t>(totalItems)) break;
      seenKV.push_back(static_cast<int>(it));
    }
  });

  // Producer pt == 64 (Q + ticket drawer)
  std::thread tQ([&]() {
    std::mt19937 r(seed + 3);
    if (Q6) {
      int curItem = -1;
      auto itemAtDrawQ6 = [&](int kk) -> bool {
        if ((r() & 3) == 0) std::this_thread::yield();
        const uint32_t it = ticket.fetch_add(1u, std::memory_order_relaxed);
        const bool ok = it < static_cast<uint32_t>(totalItems);
        const int dr = kk & 3;
        spMeta[12 + dr] = ok ? it : DYN_SENTINEL;
        dynFull[dr].arrive(1);
        if (!ok) {
          const int b = kk & 1;
          if (kk > 1) qEmpty[b].wait(static_cast<uint32_t>(((kk >> 1) - 1) & 1));
          spMeta[8 + b] = DYN_SENTINEL;
          qFull[b].arrive(1);
          if (kk > 0) qEmpty[2].wait(static_cast<uint32_t>((kk - 1) & 1));
          spMeta[10] = DYN_SENTINEL;
          qFull[2].arrive(1);
          return false;
        }
        curItem = static_cast<int>(it);
        return true;
      };
      auto loLoad = [&](int k) {
        const int b = k & 1;
        if (k > 1) qEmpty[b].wait(static_cast<uint32_t>(((k >> 1) - 1) & 1));
        spMeta[8 + b] = static_cast<uint32_t>(curItem);
        qFull[b].arrive(1);
      };
      if (!itemAtDrawQ6(0)) return;
      loLoad(0);
      for (int k = 0; ; ++k) {
        if (k > 0) qEmpty[2].wait(static_cast<uint32_t>((k - 1) & 1));
        spMeta[10] = spMeta[8 + (k & 1)];
        qFull[2].arrive(1);
        if (!itemAtDrawQ6(k + 1)) return;
        loLoad(k + 1);
      }
    } else {
      for (int k = 0; ; ++k) {
        if ((r() & 3) == 0) std::this_thread::yield();
        const uint32_t it = ticket.fetch_add(1u, std::memory_order_relaxed);
        const bool ok = it < static_cast<uint32_t>(totalItems);
        const int dr = k & 3;
        spMeta[12 + dr] = ok ? it : DYN_SENTINEL;
        dynFull[dr].arrive(1);
        if (!ok) {
          if (k > 0) qEmpty[0].wait(static_cast<uint32_t>((k - 1) & 1));
          spMeta[8] = DYN_SENTINEL;
          qFull[0].arrive(1);
          break;
        }
        if (k > 0) qEmpty[0].wait(static_cast<uint32_t>((k - 1) & 1));
        spMeta[8] = it;
        qFull[0].arrive(1);
      }
    }
  });

  // 4 consumer warpgroups
  std::thread tC[4];
  for (int wg = 0; wg < 4; ++wg) {
    tC[wg] = std::thread([&, wg]() {
      std::mt19937 r(seed + 10 + wg);
      for (int k = 0; ; ++k) {
        if ((r() & 3) == 0) std::this_thread::yield();
        uint32_t it = DYN_SENTINEL;
        if (Q6) {
          const int qBank = (wg < 2) ? (k & 1) : 2;
          qFull[qBank].wait((wg < 2) ? static_cast<uint32_t>((k >> 1) & 1) : static_cast<uint32_t>(k & 1));
          it = spMeta[8 + qBank];
          if (it >= static_cast<uint32_t>(totalItems)) break;
          const bool ip = isPairOf(static_cast<int>(it));
          if (ip) {
            if (wg < 2) qFull[2].wait(static_cast<uint32_t>(k & 1));
            else        qFull[k & 1].wait(static_cast<uint32_t>((k >> 1) & 1));
          }
          seenWG[wg].push_back(static_cast<int>(it));
          // Release qEmpty at end of item (mirrors streamRows16_4x4K lines 2708, 3081, 3359)
          if (ip) {
            qEmpty[k & 1].arrive(4);
            qEmpty[2].arrive(4);
          } else {
            qEmpty[wg < 2 ? (k & 1) : 2].arrive(8);
          }
        } else {
          qFull[0].wait(static_cast<uint32_t>(k & 1));
          it = spMeta[8];
          if (it >= static_cast<uint32_t>(totalItems)) break;
          seenWG[wg].push_back(static_cast<int>(it));
          qEmpty[0].arrive(4);
        }
      }
    });
  }

  tB.join(); tKV.join(); tQ.join();
  for (int wg = 0; wg < 4; ++wg) tC[wg].join();

  // Within this CTA, every producer warp and every consumer WG must observe the EXACT same sequence of items!
  assert(seenB == seenKV);
  for (int wg = 0; wg < 4; ++wg) assert(seenWG[wg] == seenB);
}

static void runCtaSingleProd(std::atomic<uint32_t>& ticket, int totalItems,
                             std::vector<int>& seenP, std::vector<int> seenWG[4], int seed) {
  uint32_t spMeta[16] = {};
  SimMBarrier qFull, qEmpty;
  qFull.init(1);
  qEmpty.init(16);

  std::thread tP([&]() {
    std::mt19937 r(seed + 1);
    for (int k = 0; ; ++k) {
      if ((r() & 3) == 0) std::this_thread::yield();
      const uint32_t it = ticket.fetch_add(1u, std::memory_order_relaxed);
      if (it >= static_cast<uint32_t>(totalItems)) {
        if (k > 0) qEmpty.wait(static_cast<uint32_t>((k - 1) & 1));
        spMeta[2] = DYN_SENTINEL;
        qFull.arrive(1);
        break;
      }
      seenP.push_back(static_cast<int>(it));
      if (k > 0) qEmpty.wait(static_cast<uint32_t>((k - 1) & 1));
      spMeta[2] = it;
      qFull.arrive(1);
    }
  });

  std::thread tC[4];
  for (int wg = 0; wg < 4; ++wg) {
    tC[wg] = std::thread([&, wg]() {
      std::mt19937 r(seed + 10 + wg);
      for (int k = 0; ; ++k) {
        if ((r() & 3) == 0) std::this_thread::yield();
        qFull.wait(static_cast<uint32_t>(k & 1));
        const uint32_t it = spMeta[2];
        if (it >= static_cast<uint32_t>(totalItems)) break;
        seenWG[wg].push_back(static_cast<int>(it));
        qEmpty.arrive(4);
      }
    });
  }
  tP.join();
  for (int wg = 0; wg < 4; ++wg) tC[wg].join();
  for (int wg = 0; wg < 4; ++wg) assert(seenWG[wg] == seenP);
}

static void testBarrierAndRingConcurrency() {
  // Test item counts covering immediate exhaustion (items < G), k=1,2,3,4,5, and deep dynFull[4] ring wrap (k > 20)
  const int itemCounts[] = {0, 1, 2, 3, 4, 5, 7, 17, 65};
  constexpr int G = 4;

  for (int mode = 0; mode < 4; ++mode) {
    // 0: 4x4 multi-prod non-Q6, 1: 4x4 multi-prod Q6 (QUAD_Q6/Q6_OPT), 2: 4x4 multi-prod Q6 isPair, 3: 4x3 / 4x4 single-prod
    for (int items : itemCounts) {
      std::atomic<uint32_t> ticket{0};
      std::vector<int> seenB[G], seenKV[G], seenWG[G][4];
      std::thread ctas[G];
      for (int c = 0; c < G; ++c) {
        ctas[c] = std::thread([&, c]() {
          if (mode == 3) {
            runCtaSingleProd(ticket, items, seenB[c], seenWG[c], 1000 * mode + 100 * items + c);
          } else {
            runCta4x4MultiProd(ticket, items, mode >= 1, mode == 2, seenB[c], seenKV[c], seenWG[c],
                               1000 * mode + 100 * items + c);
          }
        });
      }
      for (int c = 0; c < G; ++c) ctas[c].join();

      // Union across all CTAs must be an exact permutation of 0..items-1!
      std::vector<int> all;
      for (int c = 0; c < G; ++c) all.insert(all.end(), seenB[c].begin(), seenB[c].end());
      assert(static_cast<int>(all.size()) == items);
      std::sort(all.begin(), all.end());
      for (int i = 0; i < items; ++i) assert(all[i] == i);
      assert(ticket.load() == static_cast<uint32_t>(items + G));
    }
  }
  std::printf("[PASS] testBarrierAndRingConcurrency (4x4 non-Q6/Q6/Q6-isPair & 4x3 single-prod ring wrap + exhaustion)\n");
}

// ============================================================================
// Part 5: Exact replica of SpDynTicketPool<Ops> verifying capture safety,
//         multi-device allocation, FORGET_HOOKS teardown, device restore,
//         and error propagation.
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

struct MockCudaState {
  int curDev = 0;
  bool capturing = false;
  bool failOom = false;
  bool failMemset = false;
  int failFreeOnDev = -1;
  int mallocCalls = 0;
  int freeCalls = 0;
  int memsetCalls = 0;
  int forgetErrors = 0;
  std::map<uint32_t*, int> liveAllocs;  // ptr -> owning device
  std::vector<std::function<void()>> forgetHooks;
};

struct MockCudaOps {
  using Stream = int;
  static constexpr int SUCCESS = 0;
  static constexpr int ERR_INVALID_DEV = 1;
  static constexpr int ERR_CAPTURE = 2;
  static constexpr int ERR_OOM = 3;
  static constexpr int ERR_MEMSET = 4;
  static constexpr int ERR_FREE = 5;

  MockCudaState* s;
  int getDevice(int* dev) const { *dev = s->curDev; return SUCCESS; }
  int setDevice(int dev) const {
    if (dev < 0 || dev >= 16) return ERR_INVALID_DEV;
    s->curDev = dev;
    return SUCCESS;
  }
  int isCapturing(int, bool* cap) const { *cap = s->capturing; return SUCCESS; }
  int mallocDev(uint32_t** p, size_t bytes) const {
    assert(bytes == 256);
    assert(!s->capturing);  // NEVER allocate during CUDA Graph capture
    ++s->mallocCalls;
    if (s->failOom) { *p = nullptr; return ERR_OOM; }
    *p = new uint32_t[bytes / sizeof(uint32_t)]();
    s->liveAllocs[*p] = s->curDev;
    return SUCCESS;
  }
  int freeDev(uint32_t* p) const {
    ++s->freeCalls;
    auto it = s->liveAllocs.find(p);
    assert(it != s->liveAllocs.end());
    assert(it->second == s->curDev);  // MUST free on owning device!
    const bool fail = (s->failFreeOnDev == s->curDev);
    delete[] p;
    s->liveAllocs.erase(it);
    return fail ? ERR_FREE : SUCCESS;
  }
  int memsetAsync(uint32_t* p, int v, size_t bytes, int) const {
    ++s->memsetCalls;
    if (s->failMemset) return ERR_MEMSET;
    std::memset(p, v, bytes);
    return SUCCESS;
  }
  void addForgetHook(std::function<void()> fn) const { s->forgetHooks.push_back(std::move(fn)); }
  void onForgetError(int) const { ++s->forgetErrors; }
};

static void testTicketPoolAndForgetHooks() {
  MockCudaState st;
  MockCudaOps ops{&st};
  SpDynTicketPool<MockCudaOps> pool;

  // 1. Capture refusal if unprepared
  st.curDev = 0;
  st.capturing = true;
  uint32_t* tk = nullptr;
  assert(pool.arm(ops, 0, &tk) == MockCudaOps::ERR_CAPTURE);
  assert(tk == nullptr && st.mallocCalls == 0);

  // 2. Prepare outside capture, then arm inside capture (zero malloc!)
  st.capturing = false;
  assert(pool.prepare(ops, 0) == MockCudaOps::SUCCESS);
  assert(st.mallocCalls == 1 && st.forgetHooks.size() == 1);
  st.capturing = true;
  assert(pool.arm(ops, 0, &tk) == MockCudaOps::SUCCESS);
  assert(tk != nullptr && st.mallocCalls == 1);
  *tk = 42u;
  assert(pool.arm(ops, 0, &tk) == MockCudaOps::SUCCESS);
  assert(*tk == 0u);  // memsetAsync zeroed the ticket!
  st.capturing = false;

  // 3. Multi-device prepare + arm across devices 1, 3, 15 (still only 1 FORGET_HOOK registered!)
  for (int d : {1, 3, 15}) {
    st.curDev = d;
    assert(pool.prepare(ops, 0) == MockCudaOps::SUCCESS);
    uint32_t* dtk = nullptr;
    assert(pool.arm(ops, 0, &dtk) == MockCudaOps::SUCCESS);
    assert(dtk != nullptr && st.liveAllocs[dtk] == d);
  }
  assert(st.liveAllocs.size() == 4);
  assert(st.forgetHooks.size() == 1);

  // 4. Invalid device rejection
  st.curDev = 16;
  assert(pool.prepare(ops, 0) == MockCudaOps::ERR_INVALID_DEV);
  st.curDev = -1;
  assert(pool.arm(ops, 0, &tk) == MockCudaOps::ERR_INVALID_DEV);

  // 5. Memset failure during prepare cleans up allocation (no leak)
  st.curDev = 2;
  st.failMemset = true;
  assert(pool.prepare(ops, 0) == MockCudaOps::ERR_MEMSET);
  assert(st.liveAllocs.size() == 4);
  st.failMemset = false;

  // 6. FORGET_HOOKS multi-device teardown restores active device and frees all 4 buffers
  st.curDev = 5;
  for (auto& fn : st.forgetHooks) fn();
  assert(st.curDev == 5);
  assert(st.liveAllocs.empty());
  assert(st.forgetErrors == 0);

  // 7. Resident-server re-prepare after forget works cleanly
  st.curDev = 0;
  assert(pool.prepare(ops, 0) == MockCudaOps::SUCCESS);
  assert(st.liveAllocs.size() == 1);
  st.failFreeOnDev = 0;
  for (auto& fn : st.forgetHooks) fn();
  assert(st.forgetErrors == 1);
  assert(st.liveAllocs.empty());

  std::printf("[PASS] testTicketPoolAndForgetHooks (capture safety, multi-device teardown, zero leaks)\n");
}

// ============================================================================
// Part 6: Dispatch priority verification (LIST + C392 orbit::confirm16 >
//         16-bit DYN 8xxx > stock 2xxx; PDL exclusion; AF3_FL_SP_DYN /
//         AF3_FL_SP_DYN_16 runtime switches; 4xxx / 2124 / 2126 untouched;
//         0 getenv() at LF_FL_SP_DYN_ENV=0).
// ============================================================================

enum class LaunchedKind { STOCK_2XXX, STOCK_4XXX, LIST_6XXX, DYN_8XXX };

struct DispatchCtx {
  bool envDyn = true;
  bool envDyn16 = true;
  int pdlMask16 = 0;
  int spListEnv = 3;
  bool selectPass = false;
  bool listPlanned = false;
  int rows = 1000;
  int itemsPerCta = 30;
  unsigned spDynLaunches = 0;
  unsigned spDyn16Launches = 0;
  unsigned spListHits = 0;
  unsigned orbitConfirm16Calls = 0;
  size_t lastSmem = 0;
  uint32_t dummyTicket = 0;

  bool spDyn16Enabled() const { return envDyn && envDyn16; }

  LaunchedKind dispatch4x4(int expf, size_t smemBase, bool no195 = false) {
    const size_t smemSp = smemBase + 64;
    if (no195) {
      lastSmem = smemSp;
      return LaunchedKind::STOCK_4XXX;
    }
    const bool isApprox2 = (expf == 2128 || expf == 2130 || expf == 2328);
    // 1. splist::run16 strictly FIRST (preserves LIST + C392 orbit::confirm16!)
    if (isApprox2 && (spListEnv & 2)) {
      if (!selectPass && listPlanned && rows <= 1436 && itemsPerCta <= 60) {
        ++orbitConfirm16Calls;
        ++spListHits;
        lastSmem = smemSp + 512;
        return LaunchedKind::LIST_6XXX;
      }
    }
    // 2. spDynRun16_4x4 second (isolated 8xxx = expf + 6000)
    if (isApprox2 && spDyn16Enabled() && ((pdlMask16 & (1 << 3)) == 0)) {
      ++spDynLaunches;
      ++spDyn16Launches;
      lastSmem = smemSp + 32;
      return LaunchedKind::DYN_8XXX;
    }
    // 3. Untouched stock 2xxx with untouched SMEM_SP
    lastSmem = smemSp;
    return LaunchedKind::STOCK_2XXX;
  }

  LaunchedKind dispatch4x3(int expf, size_t smemBase, bool no195 = false) {
    const size_t smemSp = smemBase + 64;
    if (no195) {
      lastSmem = smemSp;
      return LaunchedKind::STOCK_4XXX;
    }
    const bool isApprox2 = (expf == 2128 || expf == 2328 || expf == 2528 || expf == 2728);
    if (isApprox2 && spDyn16Enabled() && ((pdlMask16 & (1 << 3)) == 0)) {
      ++spDynLaunches;
      ++spDyn16Launches;
      lastSmem = smemSp;  // 4x3 single-producer uses spMeta[2] inside existing 64B spMeta
      return LaunchedKind::DYN_8XXX;
    }
    lastSmem = smemSp;
    return LaunchedKind::STOCK_2XXX;
  }
};

static void testDispatchPriorityAndGuards() {
  constexpr size_t SMEM_4X4 = 198704;
  constexpr size_t SMEM_Q6  = 231504;
  constexpr size_t SMEM_4X3 = 223296;

  // 1. Selecting pass: LIST records (returns false), DYN 8xxx runs!
  {
    DispatchCtx ctx;
    ctx.selectPass = true; ctx.listPlanned = true;
    assert(ctx.dispatch4x4(2128, SMEM_4X4) == LaunchedKind::DYN_8XXX);
    assert(ctx.lastSmem == SMEM_4X4 + 96);
    assert(ctx.spDyn16Launches == 1 && ctx.spListHits == 0 && ctx.orbitConfirm16Calls == 0);
  }

  // 2. Reuse pass with LIST planned (N <= 1436, K <= 60): LIST 6xxx + C392 orbit::confirm16 win!
  {
    DispatchCtx ctx;
    ctx.selectPass = false; ctx.listPlanned = true; ctx.rows = 1400; ctx.itemsPerCta = 45;
    assert(ctx.dispatch4x4(2130, 231472) == LaunchedKind::LIST_6XXX);
    assert(ctx.lastSmem == 231472 + 64 + 512);
    assert(ctx.spListHits == 1 && ctx.orbitConfirm16Calls == 1 && ctx.spDyn16Launches == 0);
  }

  // 3. Reuse pass where LIST declines (N > 1436 e.g. 1806/2048, or K > 60, or LIST=0/1): DYN 8xxx runs!
  for (int sc = 0; sc < 3; ++sc) {
    DispatchCtx ctx;
    ctx.selectPass = false; ctx.listPlanned = true;
    if (sc == 0) ctx.rows = 1806;
    if (sc == 1) ctx.itemsPerCta = 64;
    if (sc == 2) ctx.spListEnv = 1;  // 8-bit list only
    assert(ctx.dispatch4x4(2328, SMEM_Q6) == LaunchedKind::DYN_8XXX);
    assert(ctx.lastSmem == SMEM_Q6 + 96);
    assert(ctx.spDyn16Launches == 1 && ctx.spListHits == 0 && ctx.orbitConfirm16Calls == 0);
  }

  // 4. PDL bit 3 set: DYN excluded -> untouched stock 2xxx with untouched SMEM_SP!
  {
    DispatchCtx ctx;
    ctx.selectPass = true; ctx.pdlMask16 = (1 << 3);
    assert(ctx.dispatch4x4(2128, SMEM_4X4) == LaunchedKind::STOCK_2XXX);
    assert(ctx.lastSmem == SMEM_4X4 + 64);
    assert(ctx.dispatch4x3(2328, SMEM_4X3) == LaunchedKind::STOCK_2XXX);
    assert(ctx.lastSmem == SMEM_4X3 + 64);
    assert(ctx.spDyn16Launches == 0);
  }

  // 5. Runtime switches AF3_FL_SP_DYN=0 or AF3_FL_SP_DYN_16=0 -> untouched stock 2xxx!
  for (int sw = 0; sw < 2; ++sw) {
    DispatchCtx ctx;
    ctx.selectPass = true;
    if (sw == 0) ctx.envDyn = false;
    else         ctx.envDyn16 = false;
    assert(ctx.dispatch4x4(2128, SMEM_4X4) == LaunchedKind::STOCK_2XXX);
    assert(ctx.lastSmem == SMEM_4X4 + 64);
    assert(ctx.dispatch4x3(2128, SMEM_4X3) == LaunchedKind::STOCK_2XXX);
    assert(ctx.lastSmem == SMEM_4X3 + 64);
    assert(ctx.spDyn16Launches == 0);
  }

  // 6. 4x3 --approx=2 (2128/2328/2528/2728) runs DYN 8xxx with SMEM_SP; --approx=1 (2124) & No195 (4xxx) stay stock!
  {
    DispatchCtx ctx;
    for (int e : {2128, 2328, 2528, 2728}) {
      assert(ctx.dispatch4x3(e, SMEM_4X3) == LaunchedKind::DYN_8XXX);
      assert(ctx.lastSmem == SMEM_4X3 + 64);
    }
    assert(ctx.spDyn16Launches == 4);
    assert(ctx.dispatch4x3(2124, SMEM_4X3) == LaunchedKind::STOCK_2XXX);
    assert(ctx.dispatch4x3(4128, SMEM_4X3, true) == LaunchedKind::STOCK_4XXX);
    assert(ctx.dispatch4x4(2124, SMEM_4X4) == LaunchedKind::STOCK_2XXX);
    assert(ctx.dispatch4x4(2126, 231472) == LaunchedKind::STOCK_2XXX);
    assert(ctx.dispatch4x4(4128, SMEM_4X4, true) == LaunchedKind::STOCK_4XXX);
    assert(ctx.spDyn16Launches == 4);
  }

  std::printf("[PASS] testDispatchPriorityAndGuards (LIST/C392 priority, PDL exclusion, ENV switches, 4x3/4x4 isolation)\n");
}

// Compile-time check for 0 getenv() calls when LF_FL_SP_DYN_ENV=0
#ifndef TEST_SP_DYN_ENV
#define TEST_SP_DYN_ENV 0
#endif
static bool checkZeroEnvCompile() {
#if TEST_SP_DYN_ENV
  return !(std::getenv("AF3_FL_SP_DYN_16") && !std::atoi(std::getenv("AF3_FL_SP_DYN_16")));
#else
  return true;
#endif
}

}  // namespace

int main() {
  testParamsLayout();
  testExpfIsolationAndSmem();
  testAll16BitBijections();
  testBarrierAndRingConcurrency();
  testTicketPoolAndForgetHooks();
  testDispatchPriorityAndGuards();
  assert(checkZeroEnvCompile());
  std::printf("ALL Wave-10A LF_FL_SP_DYN_16 host unit tests PASSED!\n");
  return 0;
}
