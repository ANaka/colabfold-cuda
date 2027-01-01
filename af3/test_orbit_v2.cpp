// Standalone C++17 host unit test for ORBIT arbitrary-length coverage (LF_ORBIT_V2):
//   - unionK host mirror across n in {600, 800, 801, 1000, 1001, 1200, 1348, 1349, 1357, 1365, 1400, 1405, 1408}
//   - 8-bit & 16-bit (standard Mix, Split, P8, P8T; odd/even rg4; rem4 in {0,1,2,3})
//   - Pre-compaction 60-wave splist::record() dispatch assertion matching flash90.cuh P8/P8T/Mix arithmetic
//   - End-to-end poisoned-buffer bit-exact producer->consumer verification for:
//       * ginColOnly90K8 (8-bit Col, C397 dead-head SMEM-pack skip + selective TMA stores)
//       * toutGin90K (8-bit Row, C397 dead-head SMEM-pack skip + selective TMA stores)
//       * toutGinBoth90K_16_3WG (16-bit Row TMA + Col u < L4 ballot selective stores)
//   - orbit::begin() / orbit::ready() eligibility matrix + AF3_ORBIT_ANY_LEN / AF3_ORBIT_FORCE_FULL toggles
//   - orbit::audit() evenZero / allZero / fallback checks
//   - C405 covered-slot flags: valid 226 (2|96|128) two-full-key / no-tail exact union in 8-bit,
//     full-write fallback in 16-bit, and invalid 130 (2|128) fallback in both widths
//   - 64-bit size, pitch, alignment, and fault-injection checks
//
// Build & run:
//   /opt/homebrew/bin/g++-15 -std=c++17 -O2 -Wall -Wextra -Werror af3/test_orbit_v2.cpp -o /tmp/test_orbit_v2 && /tmp/test_orbit_v2

#if defined(LF_ORBIT_V2) && (LF_ORBIT_V2 != 0) && (LF_ORBIT_V2 != 1)
#error "LF_ORBIT_V2 must be 0 or 1"
#endif

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace orbit_v2_test {

constexpr int SP_SLOTS = 128;
constexpr size_t SP_SLOT_WORDS = 70656;
constexpr int SP_LIST_AT = 46080;
constexpr int SP_LIST_MAX_G = 144;
constexpr int SP_LIST_MAX_ROWS = 1436;
constexpr int BQ = 64;

constexpr int maxRows = 1408;
constexpr int pitch = 1408;
constexpr int workers = 132;

static_assert(maxRows <= pitch && pitch <= SP_LIST_MAX_ROWS && (pitch & 3) == 0 && workers <= SP_LIST_MAX_G, "pitch/workers invariants");
static_assert(16 + ((maxRows + 3) / 4) * 4 * 32 <= SP_LIST_AT, "rg4 mask table fits before SP_LIST_AT");
static_assert(SP_LIST_AT + workers * 128 <= (int)SP_SLOT_WORDS, "balanced list fits inside SP_SLOT_WORDS");

struct Selection {
  unsigned char use[SP_SLOTS] = {};
};

struct Key {
  int n = 0, rows = 0, heads = 4, grid = workers, nk = 0;
};

struct EnvCfg {
  bool anyLen = true;
  bool forceFull = false;
  bool spReuse = true;
  int spListEnv = 3;
};

static bool eligibleLen(int n, const EnvCfg& env) {
  return env.anyLen ? (n >= 600 && n <= maxRows) : (n >= 600 && n <= 1408 && (n & 7) == 0);
}

static bool beginCheck(int n, bool is16, const EnvCfg& env) {
  return eligibleLen(n, env) && env.spReuse && ((env.spListEnv & (is16 ? 2 : 1)) != 0);
}

static bool readyCheck(const Key& k, int n, bool is16, const EnvCfg& env, int slot, bool planned) {
  if (!planned || !env.spReuse || !(env.spListEnv & (is16 ? 2 : 1))) return false;
  if (slot < 0 || slot >= SP_SLOTS || (slot >= 96 && slot < 112)) return false;
  return k.n == n && k.rows == n && k.heads == 4 && k.grid == workers && k.nk == 0;
}

// Exact host mirror of fl90::splist::orbit::unionK (LF_ORBIT_V2=1).
static void unionKHost(const uint32_t* slots, uint32_t* live, const Selection& use, int n, bool is16) {
  const int L4 = (n + 3) & ~3;
  const int L8 = (n + 7) & ~7;
  if (n <= 0 || L4 > pitch) return;
  const int tiles = (n + 63) / 64;
  for (int id = 0; id < SP_SLOTS; ++id) {
    const uint32_t* slot = slots + (size_t)id * SP_SLOT_WORDS;
    uint32_t* out = live + (size_t)id * (size_t)pitch;
    const bool flagOk = (slot[1] & ~96u) == 2u || (!is16 && slot[1] == (2u | 96u | 128u));
    if (!use.use[id] || slot[0] != 2u || !flagOk || slot[2] != (unsigned)tiles ||
        slot[3] != 4u || slot[6] != 0u) {
      for (int i = 0; i < L4; ++i) out[i] = ~0u;
      continue;
    }
    uint32_t bits[pitch];
    uint32_t bad = 0u;
    for (int i = 0; i < L4; ++i) bits[i] = 0u;
    for (int j = 0; j < workers * 64; ++j) {
      const uint32_t* job = slot + SP_LIST_AT + (size_t)(j >> 6) * 128u + (size_t)(j & 63);
      const uint32_t d = job[0];
      if (!d) continue;
      const int w = (int)(d >> 16);
      const int off = (int)(d & 65535u) - 16;
      const int task = off >> 5;
      const int qt0 = off & 31;
      const uint32_t b = job[64];
      const bool qtBad = is16 ? (qt0 >= tiles || qt0 + w > tiles + (w == 2 ? 1 : 0)) : (qt0 + w > tiles);
      if (off < 0 || task >= L8 || w < 2 || w > 4 || qtBad ||
          (w == 2 && ((task & 4) || task >= L4)) || !b || (tiles < 32 && (b >> tiles))) {
        bad = 1u;
        continue;
      }
      if (task < L4) {
        bits[task] |= b;
        if (w == 2 && task + 4 < L4) bits[task + 4] |= b;
      }
    }
    for (int i = 0; i < L4; ++i) if (!bits[i]) bad = 1u;
    for (int i = 0; i < L4; ++i) out[i] = bad ? ~0u : bits[i];
  }
}

struct AuditStats {
  uint32_t kept = 0, total = 0, full4 = 0, pair2 = 0;
  uint32_t evenZero = 0, evenGrp = 0, allZero = 0, allGrp = 0;
  uint32_t oddKept = 0, oddTot = 0;
  bool fallbackOk = true;
};

static AuditStats auditHost(const uint32_t* live, const Selection& use, int n) {
  AuditStats st{};
  const int L4 = (n + 3) & ~3;
  const uint32_t nTiles = (uint32_t)((n + 63) / 64);
  const uint32_t all = (nTiles >= 32u) ? ~0u : ((1u << nTiles) - 1u);
  for (int s = 0; s < SP_SLOTS; ++s) {
    const size_t base = (size_t)s * (size_t)pitch;
    for (int i = 0; i < L4; ++i) {
      if (!use.use[s] && live[base + (size_t)i] != ~0u) st.fallbackOk = false;
      if (use.use[s]) {
        st.kept += (uint32_t)__builtin_popcount(live[base + (size_t)i] & all);
        st.total += nTiles;
      }
    }
    if (use.use[s]) {
      for (int i = 0; i < L4; i += 4) {
        const uint32_t a = live[base + (size_t)i];
        const uint32_t b = live[base + (size_t)i + 1];
        const uint32_t c = live[base + (size_t)i + 2];
        const uint32_t d = live[base + (size_t)i + 3];
        const uint32_t f4 = a & b & c & d & all;
        st.full4 += (uint32_t)__builtin_popcount(f4);
        st.pair2 += (uint32_t)__builtin_popcount((((a & b) | (b & c) | (c & d)) & ~f4) & all);
        const uint32_t z4 = (~(a | b | c | d)) & all;
        const uint32_t zCnt = (uint32_t)__builtin_popcount(z4);
        st.allZero += zCnt;
        st.allGrp += nTiles;
        if (!(s & 1)) {
          st.evenZero += zCnt;
          st.evenGrp += nTiles;
        } else {
          st.oddKept += (uint32_t)(__builtin_popcount(a & all) + __builtin_popcount(b & all) +
                                   __builtin_popcount(c & all) + __builtin_popcount(d & all));
          st.oddTot += 4u * nTiles;
        }
      }
    }
  }
  return st;
}

struct Item {
  int row0;
  int h;
  int q0;
  int w; // 2, 3, or 4
  uint32_t mask;
};

static uint32_t xorshift32(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

enum class DealKind { Mix, Split, P8, P8T };

static std::vector<Item> buildSlot(uint32_t* slot, int n, bool is16, DealKind deal, uint32_t seed) {
  std::memset(slot, 0, SP_SLOT_WORDS * sizeof(uint32_t));
  const int tiles = (n + 63) / 64;
  const int rg4 = (n + 3) / 4;
  const int rg8 = (n + 7) / 8;
  const uint32_t fullM = (tiles >= 32) ? ~0u : ((1u << tiles) - 1u);
  const int last = (n - 1) % 64 + 1;

  slot[0] = 2u;
  slot[1] = is16 ? (2u | 96u) : 2u;
  slot[2] = (uint32_t)tiles;
  slot[3] = 4u;
  slot[6] = 0u;

  uint32_t rng = seed ^ (uint32_t)(n * 2654435761u) ^ (is16 ? 0x9e3779b9u : 0u);
  for (int rg = 0; rg < rg4; ++rg) {
    const uint32_t sharedDead = xorshift32(rng) & fullM;
    const uint32_t loOnly = xorshift32(rng) & fullM;
    const uint32_t hiOnly = xorshift32(rng) & fullM;
    for (int h = 0; h < 4; ++h) {
      for (int qt = 0; qt < tiles; ++qt) {
        uint32_t m = 0u;
        const uint32_t r = xorshift32(rng);
        const int rt = (rg * 4) >> 6;
        m |= (1u << rt);
        m |= (1u << (r % (uint32_t)tiles));
        m |= (1u << ((r >> 8) % (uint32_t)tiles));
        m &= ~sharedDead;
        if (h >= 2) m &= ~loOnly;
        if (h < 2)  m &= ~hiOnly;
        m |= (1u << rt);
        slot[16 + (rg * 4 + h) * 32 + qt] = m & fullM;
      }
    }
  }

  auto getItemMask = [&](int q0, int row0, int h, int w) -> uint32_t {
    const bool isPair = (deal == DealKind::P8 || deal == DealKind::P8T) ? (w == 2) : (w == 3);
    const bool P8 = (deal == DealKind::P8 || deal == DealKind::P8T);
    if (row0 >= n) {
      uint32_t mPad = 7u;
      if (last < 64) mPad |= (1u << (tiles - 1));
      return mPad & fullM;
    }
    const int qt0 = q0 >> 6;
    const uint32_t* base = slot + 16 + ((row0 >> 2) * 4 + h) * 32 + qt0;
    uint32_t m = base[0];
    if (qt0 + 1 < tiles) m |= base[1];
    if (w > 2 && qt0 + 2 < tiles) m |= base[2];
    if (w > 3 && qt0 + 3 < tiles) m |= base[3];
    if (P8 && isPair && row0 + 4 < n) {
      const uint32_t* base2 = base + 4 * 32;
      m |= base2[0];
      if (qt0 + 1 < tiles) m |= base2[1];
    }
    const int rt = row0 >> 6;
    if (rt < tiles) m |= (1u << rt);
    if (P8 && isPair && row0 + 4 < n) {
      const int rt2 = (row0 + 4) >> 6;
      if (rt2 < tiles) m |= (1u << rt2);
    }
    if (!is16 && last < 64) m |= (1u << (tiles - 1));
    m &= fullM;
    if (__builtin_popcount(m) < 3) m = (m | 7u) & fullM;
    return m;
  };

  std::vector<Item> items;
  if (deal == DealKind::P8) {
    assert((tiles % 4) == 2);
    const int p8FullQ = tiles / 4;
    for (int g8 = 0; g8 < rg8; ++g8) {
      for (int h = 0; h < 4; ++h) {
        for (int qi = 0; qi < p8FullQ; ++qi) {
          const int q0 = qi * 4 * BQ;
          items.push_back({g8 * 8, h, q0, 4, getItemMask(q0, g8 * 8, h, 4)});
          items.push_back({g8 * 8 + 4, h, q0, 4, getItemMask(q0, g8 * 8 + 4, h, 4)});
        }
        const int q0 = p8FullQ * 4 * BQ;
        items.push_back({g8 * 8, h, q0, 2, getItemMask(q0, g8 * 8, h, 2)});
      }
    }
  } else if (deal == DealKind::P8T) {
    assert((tiles % 4) == 1 && tiles >= 5);
    const int qF = tiles / 4;
    const int nQ = 2 * (qF - 1);
    const int triQ0 = (tiles - 3) * BQ;
    for (int g8 = 0; g8 < rg8; ++g8) {
      for (int h = 0; h < 4; ++h) {
        for (int kd = 0; kd < nQ; ++kd) {
          const int hf = (kd >= qF - 1) ? 1 : 0;
          const int row0 = g8 * 8 + hf * 4;
          const int q0 = (kd - hf * (qF - 1)) * 4 * BQ;
          items.push_back({row0, h, q0, 4, getItemMask(q0, row0, h, 4)});
        }
        items.push_back({g8 * 8, h, 2 * nQ * BQ, 2, getItemMask(2 * nQ * BQ, g8 * 8, h, 2)});
        items.push_back({g8 * 8, h, triQ0, 3, getItemMask(triQ0, g8 * 8, h, 3)});
        items.push_back({g8 * 8 + 4, h, triQ0, 3, getItemMask(triQ0, g8 * 8 + 4, h, 3)});
      }
    }
  } else if (deal == DealKind::Split) {
    assert(tiles == 16);
    for (int rg = 0; rg < rg4; ++rg) {
      for (int h = 0; h < 4; ++h) {
        for (int q = 0; q < 4; ++q) {
          const int q0 = q * 4 * BQ;
          items.push_back({rg * 4, h, q0, 4, getItemMask(q0, rg * 4, h, 4)});
        }
      }
    }
  } else {
    const int nPair = (4 - (tiles % 4)) % 4;
    const int nTrip = (tiles - 3 * nPair) / 4;
    for (int rg = 0; rg < rg4; ++rg) {
      for (int h = 0; h < 4; ++h) {
        for (int qi = 0; qi < nTrip; ++qi) {
          const int q0 = qi * 4 * BQ;
          items.push_back({rg * 4, h, q0, 4, getItemMask(q0, rg * 4, h, 4)});
        }
        for (int qi = 0; qi < nPair; ++qi) {
          const int q0 = (nTrip * 4 + qi * 3) * BQ;
          items.push_back({rg * 4, h, q0, 3, getItemMask(q0, rg * 4, h, 3)});
        }
      }
    }
  }

  // Distribute items across 132 workers x up to 64 slots (compacted fallback if an artificial
  // deal exceeds 132*64; production's pre-compaction 60-wave splist::record() cap is verified
  // separately by testPreCompaction60WaveDispatch()).
  if (items.size() > (size_t)workers * 64u) {
    std::vector<Item> compact;
    compact.reserve((size_t)rg4 * 4u);
    std::vector<uint32_t> merged((size_t)rg4 * 4u, 0u);
    for (const auto& it : items) {
      if (it.row0 < rg4 * 4) merged[(size_t)(it.row0 >> 2) * 4u + (size_t)it.h] |= it.mask;
    }
    for (int rg = 0; rg < rg4; ++rg) {
      for (int h = 0; h < 4; ++h) {
        compact.push_back({rg * 4, h, 0, 4, merged[(size_t)rg * 4u + (size_t)h]});
      }
    }
    items = std::move(compact);
  }
  assert(items.size() <= (size_t)workers * 64u);

  for (size_t idx = 0; idx < items.size(); ++idx) {
    const int c = (int)(idx % (size_t)workers);
    const int k = (int)(idx / (size_t)workers);
    assert(k < 64);
    const Item& it = items[idx];
    const uint32_t d = (uint32_t)(16 + ((it.row0 >> 2) * 4 + it.h) * 32 + (it.q0 >> 6)) | ((uint32_t)it.w << 16);
    slot[SP_LIST_AT + (size_t)c * 128u + (size_t)k] = d;
    slot[SP_LIST_AT + (size_t)c * 128u + 64u + (size_t)k] = it.mask;
  }
  return items;
}

static uint32_t expectedVal(int row, int h, int kt, int kv) {
  return 0x10000000u ^ ((uint32_t)row * 0x9e3779b1u) ^ ((uint32_t)h << 20) ^ ((uint32_t)kt << 8) ^ (uint32_t)kv;
}

// Verify producer selective stores (with C397 dead-head SMEM-pack skip & 16-bit u < L4 ballot)
// against every consumer read on poisoned buffers!
static void verifyProducerConsumer(int n, bool is16, const std::vector<Item>& rowItems,
                                   const std::vector<Item>& colItems,
                                   const uint32_t* rowLive, const uint32_t* colLive,
                                   bool expectZeroSkips) {
  const int tiles = (n + 63) / 64;
  const int L4 = (n + 3) & ~3;
  const uint32_t POISON = 0xDEADBEEFu;

  if (!is16) {
    // 1) 8-bit Row: toutGin90K (C397 dead-head SMEM-pack skip + selective TMA stores)
    std::vector<uint32_t> rowBuf((size_t)L4 * (size_t)tiles * 2u, POISON);
    uint64_t rowHeadSkips = 0;
    for (int i = 0; i < n; ++i) {
      for (int kt = 0; kt < tiles; ++kt) {
        const uint32_t* live4 = rowLive + (size_t)(i >> 2) * 4u;
        const uint32_t tileBit = 1u << kt;
        const uint32_t orbitHeads =
            (uint32_t)(!!(live4[0] & tileBit)) | ((uint32_t)(!!(live4[1] & tileBit)) << 1) |
            ((uint32_t)(!!(live4[2] & tileBit)) << 2) | ((uint32_t)(!!(live4[3] & tileBit)) << 3);
        for (int h = 0; h < 4; ++h) {
          if (!(orbitHeads & (1u << h))) { ++rowHeadSkips; continue; }
          rowBuf[((size_t)((i >> 2) * 4 + h) * (size_t)tiles + (size_t)kt) * 2u + 0u] = expectedVal(i >> 2, h, kt, 0);
          rowBuf[((size_t)((i >> 2) * 4 + h) * (size_t)tiles + (size_t)kt) * 2u + 1u] = expectedVal(i >> 2, h, kt, 1);
        }
      }
    }
    if (expectZeroSkips) assert(rowHeadSkips == 0);
    for (const auto& it : rowItems) {
      for (int kt = 0; kt < tiles; ++kt) {
        if (!((it.mask >> kt) & 1u)) continue;
        if (it.row0 < n) {
          const int rg = it.row0 >> 2;
          assert(rowBuf[((size_t)(rg * 4 + it.h) * (size_t)tiles + (size_t)kt) * 2u + 0u] == expectedVal(rg, it.h, kt, 0));
          assert(rowBuf[((size_t)(rg * 4 + it.h) * (size_t)tiles + (size_t)kt) * 2u + 1u] == expectedVal(rg, it.h, kt, 1));
        }
        if (it.w == 2 && it.row0 + 4 < n) {
          const int rg2 = (it.row0 + 4) >> 2;
          assert(rowBuf[((size_t)(rg2 * 4 + it.h) * (size_t)tiles + (size_t)kt) * 2u + 0u] == expectedVal(rg2, it.h, kt, 0));
          assert(rowBuf[((size_t)(rg2 * 4 + it.h) * (size_t)tiles + (size_t)kt) * 2u + 1u] == expectedVal(rg2, it.h, kt, 1));
        }
      }
    }

    // 2) 8-bit Col: ginColOnly90K8 (C397 dead-head SMEM-pack skip + selective TMA stores)
    std::vector<uint32_t> colBuf((size_t)L4 * (size_t)tiles * 2u, POISON);
    uint64_t colHeadSkips = 0;
    for (int ar = 0; ar < n; ++ar) {
      for (int bT = 0; bT < tiles; ++bT) {
        const uint32_t* live4 = colLive + (size_t)(ar >> 2) * 4u;
        const uint32_t tileBit = 1u << bT;
        const uint32_t orbitHeads =
            (uint32_t)(!!(live4[0] & tileBit)) | ((uint32_t)(!!(live4[1] & tileBit)) << 1) |
            ((uint32_t)(!!(live4[2] & tileBit)) << 2) | ((uint32_t)(!!(live4[3] & tileBit)) << 3);
        for (int grp = 0; grp < 4; ++grp) {
          if (!(orbitHeads & (1u << grp))) { ++colHeadSkips; continue; }
          colBuf[((size_t)((ar >> 2) * 4 + grp) * (size_t)tiles + (size_t)bT) * 2u + 0u] = expectedVal(ar >> 2, grp, bT, 0);
          colBuf[((size_t)((ar >> 2) * 4 + grp) * (size_t)tiles + (size_t)bT) * 2u + 1u] = expectedVal(ar >> 2, grp, bT, 1);
        }
      }
    }
    if (expectZeroSkips) assert(colHeadSkips == 0);
    for (const auto& it : colItems) {
      for (int kt = 0; kt < tiles; ++kt) {
        if (!((it.mask >> kt) & 1u)) continue;
        if (it.row0 < n) {
          const int rg = it.row0 >> 2;
          assert(colBuf[((size_t)(rg * 4 + it.h) * (size_t)tiles + (size_t)kt) * 2u + 0u] == expectedVal(rg, it.h, kt, 0));
          assert(colBuf[((size_t)(rg * 4 + it.h) * (size_t)tiles + (size_t)kt) * 2u + 1u] == expectedVal(rg, it.h, kt, 1));
        }
        if (it.w == 2 && it.row0 + 4 < n) {
          const int rg2 = (it.row0 + 4) >> 2;
          assert(colBuf[((size_t)(rg2 * 4 + it.h) * (size_t)tiles + (size_t)kt) * 2u + 0u] == expectedVal(rg2, it.h, kt, 0));
          assert(colBuf[((size_t)(rg2 * 4 + it.h) * (size_t)tiles + (size_t)kt) * 2u + 1u] == expectedVal(rg2, it.h, kt, 1));
        }
      }
    }
  } else {
    // 3) 16-bit Row + Col: toutGinBoth90K_16_3WG (Row selective TMA + Col u < L4 warp ballot!)
    std::vector<uint32_t> rowBuf((size_t)n * 4u * (size_t)tiles * 2u, POISON);
    std::vector<uint32_t> colBuf((size_t)n * 4u * (size_t)tiles * 2u, POISON);
    uint64_t rowHeadSkips = 0, colStoreSkips = 0;

    for (int i = 0; i < n; ++i) {
      for (int jT = 0; jT < tiles; ++jT) {
        const int j0 = jT * 64;

        // Row K/V (Steps 1 & 2)
        const uint32_t* rLive = rowLive + (size_t)(i >> 2) * 4u;
        const uint32_t rTile = 1u << (j0 >> 6);
        const uint32_t rh =
            (uint32_t)(!!(rLive[0] & rTile)) | ((uint32_t)(!!(rLive[1] & rTile)) << 1) |
            ((uint32_t)(!!(rLive[2] & rTile)) << 2) | ((uint32_t)(!!(rLive[3] & rTile)) << 3);
        for (int h = 0; h < 4; ++h) {
          if (!(rh & (1u << h))) { ++rowHeadSkips; continue; }
          rowBuf[(((size_t)i * 4u + (size_t)h) * (size_t)tiles + (size_t)jT) * 2u + 0u] = expectedVal(i, h, jT, 0);
          rowBuf[(((size_t)i * 4u + (size_t)h) * (size_t)tiles + (size_t)jT) * 2u + 1u] = expectedVal(i, h, jT, 1);
        }

        // Col K/V (Steps 4 & 5) — exact mirror of warp ballot u < ((p.L + 3) & ~3)!
        const int ktB = i >> 6;
        for (int wiw = 0; wiw < 4; ++wiw) {
          uint32_t colBallot = 0u;
          for (int lane = 0; lane < 32; ++lane) {
            const int u = j0 + 4 * (wiw >> 1) + 8 * (lane >> 2) + (lane & 3);
            if (u < L4 && ((colLive[u] >> ktB) & 1u)) colBallot |= (1u << lane);
          }
          for (int lane = 0; lane < 32; ++lane) {
            const int tw = wiw * 32 + lane;
            const int h = (tw >> 2) & 3;
            const int rBase = (tw >> 4) & 7;
            for (int s = 0; s < 8; ++s) {
              const int rIdx = rBase + 8 * s;
              const int j = j0 + rIdx;
              if (j < n) {
                if ((colBallot >> (4 * s + h)) & 1u) {
                  colBuf[(((size_t)j * 4u + (size_t)h) * (size_t)tiles + (size_t)ktB) * 2u + 0u] = expectedVal(j, h, ktB, 0);
                  colBuf[(((size_t)j * 4u + (size_t)h) * (size_t)tiles + (size_t)ktB) * 2u + 1u] = expectedVal(j, h, ktB, 1);
                } else {
                  ++colStoreSkips;
                }
              }
            }
          }
        }
      }
    }
    if (expectZeroSkips) {
      assert(rowHeadSkips == 0 && colStoreSkips == 0);
    }
    auto check16 = [&](const std::vector<Item>& items, const std::vector<uint32_t>& buf) {
      for (const auto& it : items) {
        for (int kt = 0; kt < tiles; ++kt) {
          if (!((it.mask >> kt) & 1u)) continue;
          for (int dr = 0; dr < 4; ++dr) {
            const int r = it.row0 + dr;
            if (r < n) {
              assert(buf[(((size_t)r * 4u + (size_t)it.h) * (size_t)tiles + (size_t)kt) * 2u + 0u] == expectedVal(r, it.h, kt, 0));
              assert(buf[(((size_t)r * 4u + (size_t)it.h) * (size_t)tiles + (size_t)kt) * 2u + 1u] == expectedVal(r, it.h, kt, 1));
            }
          }
          if (it.w == 2) {
            for (int dr = 0; dr < 4; ++dr) {
              const int r = it.row0 + 4 + dr;
              if (r < n) {
                assert(buf[(((size_t)r * 4u + (size_t)it.h) * (size_t)tiles + (size_t)kt) * 2u + 0u] == expectedVal(r, it.h, kt, 0));
                assert(buf[(((size_t)r * 4u + (size_t)it.h) * (size_t)tiles + (size_t)kt) * 2u + 1u] == expectedVal(r, it.h, kt, 1));
              }
            }
          }
        }
      }
    };
    check16(rowItems, rowBuf);
    check16(colItems, colBuf);
  }
}

static void testUnionKAndProducerConsumer() {
  const int lengths[] = { 600, 800, 801, 1000, 1001, 1200, 1348, 1349, 1357, 1365, 1400, 1405, 1408 };
  const uint32_t CANARY = 0xCAFEBABEu;
  std::vector<uint32_t> slots((size_t)SP_SLOTS * SP_SLOT_WORDS, 0u);
  const size_t PAD = 16;
  std::vector<uint32_t> liveBuf(PAD + (size_t)SP_SLOTS * (size_t)pitch + PAD, CANARY);
  uint32_t* live = liveBuf.data() + PAD;

  for (int n : lengths) {
    const int tiles = (n + 63) / 64;
    const int L4 = (n + 3) & ~3;
    for (int prec = 0; prec < 2; ++prec) {
      const bool is16 = (prec == 1);
      DealKind deal = DealKind::Mix;
      if ((tiles % 4) == 2) deal = DealKind::P8;
      else if (tiles == 16) deal = DealKind::Split;
      else if (!is16 && (tiles % 4) == 1) deal = DealKind::P8T;

      std::fill(liveBuf.begin(), liveBuf.end(), CANARY);
      Selection use{};
      use.use[0] = use.use[1] = 1;
      use.use[10] = use.use[11] = 1;
      auto row0 = buildSlot(slots.data() + 0 * SP_SLOT_WORDS, n, is16, deal, 101u);
      auto col0 = buildSlot(slots.data() + 1 * SP_SLOT_WORDS, n, is16, deal, 202u);
      auto row10 = buildSlot(slots.data() + 10 * SP_SLOT_WORDS, n, is16, deal, 303u);
      auto col10 = buildSlot(slots.data() + 11 * SP_SLOT_WORDS, n, is16, deal, 404u);
      (void)row10; (void)col10;

      unionKHost(slots.data(), live, use, n, is16);

      // Verify ZERO OOB writes: sentinels before/after live AND unused [L4..pitch) tail words untouched!
      for (size_t i = 0; i < PAD; ++i) {
        assert(liveBuf[i] == CANARY);
        assert(liveBuf[PAD + (size_t)SP_SLOTS * (size_t)pitch + i] == CANARY);
      }
      for (int s = 0; s < SP_SLOTS; ++s) {
        for (int i = L4; i < pitch; ++i) {
          assert(live[(size_t)s * (size_t)pitch + (size_t)i] == CANARY);
        }
      }

      const AuditStats as = auditHost(live, use, n);
      assert(as.fallbackOk);
      assert(as.total == (uint32_t)(4 * L4 * tiles));
      assert(as.kept < as.total);
      assert(as.evenGrp == (uint32_t)(2 * (L4 / 4) * tiles));
      assert(as.allGrp == (uint32_t)(4 * (L4 / 4) * tiles));
      assert(as.allZero >= as.evenZero);

      verifyProducerConsumer(n, is16, row0, col0, live + 0 * (size_t)pitch, live + 1 * (size_t)pitch, false);

      // Force-full verification (AF3_ORBIT_FORCE_FULL=1 => all masks ~0u => 0 skips)
      Selection emptyUse{};
      unionKHost(slots.data(), live, emptyUse, n, is16);
      const AuditStats fullAs = auditHost(live, emptyUse, n);
      assert(fullAs.fallbackOk);
      verifyProducerConsumer(n, is16, row0, col0, live + 0 * (size_t)pitch, live + 1 * (size_t)pitch, true);
    }
  }
  std::printf("[PASS] testUnionKAndProducerConsumer (13 lengths x 8-bit/16-bit x sparse/forcefull)\n");
}

// Pre-compaction 60-wave splist::record() dispatch assertion matching flash90.cuh's
// streamRows8_4x4 / streamRows16_4x4 P8 / P8T / Mix job arithmetic at grid=132 (heads=4).
static void testPreCompaction60WaveDispatch() {
  auto wavesFor = [](int n, bool is16) -> int {
    const int qt1 = (n + 63) / 64;
    const int last = ((n - 1) % 64) + 1;
    const int LAST = (last <= 16) ? 16 : (last <= 32) ? 32 : (last <= 48) ? 48 : 64;
    const int rg4 = (n + 3) / 4;
    const int rg8 = (n + 7) / 8;
    constexpr int heads = 4;
    int items = 0;
    if (!is16) {
      if ((qt1 % 4) == 2) {
        items = heads * rg8 * (2 * (qt1 / 4) + 1); // P8
      } else if (LAST <= 32 && (qt1 % 4) == 1 && qt1 >= 5) {
        items = heads * rg8 * (2 * (qt1 / 4) + 1); // P8T
      } else {
        const int nPair = (4 - (qt1 % 4)) % 4;
        const int nTrip = (qt1 - 3 * nPair) / 4;
        items = heads * rg4 * (nTrip + nPair);     // Mix / Split
      }
    } else {
      if ((LAST == 64 || LAST == 32) && (qt1 % 4) == 2) {
        items = heads * rg8 * (2 * (qt1 / 4) + 1); // 16-bit P8 (LAST 32/64 only)
      } else {
        const int nPair = (4 - (qt1 % 4)) % 4;
        const int nTrip = (qt1 - 3 * nPair) / 4;
        items = heads * rg4 * (nTrip + nPair);     // Mix / Split
      }
    }
    return (items + workers - 1) / workers;
  };

  for (int n = 600; n <= SP_LIST_MAX_ROWS; ++n) {
    const int w8 = wavesFor(n, false);
    const int w16 = wavesFor(n, true);
    const bool excl8 = (n >= 1321 && n <= 1344) || (n >= 1409 && n <= 1436);
    const bool excl16 = (n >= 1321 && n <= 1360) || (n >= 1377 && n <= 1392) || (n >= 1409 && n <= 1436);
    assert((w8 > 60) == excl8);
    assert((w16 > 60) == excl16);
  }

  assert(wavesFor(1001, false) == 31 && wavesFor(1001, true) == 31);
  assert(wavesFor(1349, false) == 57 && wavesFor(1349, true) == 62);
  assert(wavesFor(1365, false) == 57 && wavesFor(1365, true) == 57);
  assert(wavesFor(1400, false) == 59 && wavesFor(1400, true) == 59);
  for (int n = 1401; n <= 1408; ++n) {
    assert(wavesFor(n, false) == 59 && wavesFor(n, true) == 59);
  }
  for (int n = 1409; n <= 1436; ++n) {
    assert(wavesFor(n, false) >= 65 && wavesFor(n, true) >= 65);
  }
  std::printf("[PASS] testPreCompaction60WaveDispatch (exact >60w ranges verified across 600..1436)\n");
}

static void testFaultInjection() {
  std::vector<uint32_t> slots((size_t)SP_SLOTS * SP_SLOT_WORDS, 0u);
  std::vector<uint32_t> live((size_t)SP_SLOTS * (size_t)pitch, 0x12345678u);
  Selection use{};
  use.use[0] = 1;

  auto expectAllOnes = [&](int n) {
    const int L4 = (n + 3) & ~3;
    for (int i = 0; i < L4; ++i) assert(live[(size_t)i] == ~0u);
  };

  for (int n : { 1001, 1348, 1405 }) {
    const int tiles = (n + 63) / 64;
    const int L4 = (n + 3) & ~3;
    const int L8 = (n + 7) & ~7;
    const DealKind deal = ((tiles % 4) == 2) ? DealKind::P8 : (tiles == 16 ? DealKind::Split : DealKind::Mix);

    buildSlot(slots.data(), n, false, deal, 7u);
    slots[0] = 1u;
    unionKHost(slots.data(), live.data(), use, n, false);
    expectAllOnes(n);

    buildSlot(slots.data(), n, false, deal, 7u);
    slots[1] = 2u | 128u; // 130: invalid for both 8-bit and 16-bit
    unionKHost(slots.data(), live.data(), use, n, false);
    expectAllOnes(n);

    buildSlot(slots.data(), n, true, deal, 7u);
    slots[1] = 2u | 128u; // 130: invalid for both 8-bit and 16-bit
    unionKHost(slots.data(), live.data(), use, n, true);
    expectAllOnes(n);

    buildSlot(slots.data(), n, false, deal, 7u);
    slots[1] = 2u | 32u | 128u; // 162: missing bit 64, invalid for both widths
    unionKHost(slots.data(), live.data(), use, n, false);
    expectAllOnes(n);

    buildSlot(slots.data(), n, true, deal, 7u);
    slots[1] = 2u | 96u | 128u; // 226: valid in 8-bit only, must fall back in 16-bit
    unionKHost(slots.data(), live.data(), use, n, true);
    expectAllOnes(n);

    buildSlot(slots.data(), n, true, deal, 7u);
    slots[1] = 3u;
    unionKHost(slots.data(), live.data(), use, n, true);
    expectAllOnes(n);

    buildSlot(slots.data(), n, false, deal, 7u);
    slots[6] = 1u;
    unionKHost(slots.data(), live.data(), use, n, false);
    expectAllOnes(n);

    buildSlot(slots.data(), n, false, deal, 7u);
    slots[SP_LIST_AT] = (uint32_t)(16 + L8 * 32) | (4u << 16);
    unionKHost(slots.data(), live.data(), use, n, false);
    expectAllOnes(n);

    buildSlot(slots.data(), n, false, deal, 7u);
    slots[SP_LIST_AT] = (uint32_t)(16 + 4 * 32) | (2u << 16);
    unionKHost(slots.data(), live.data(), use, n, false);
    expectAllOnes(n);

    if (L8 > L4) {
      buildSlot(slots.data(), n, false, deal, 7u);
      slots[SP_LIST_AT] = (uint32_t)(16 + L4 * 32) | (2u << 16);
      unionKHost(slots.data(), live.data(), use, n, false);
      expectAllOnes(n);
    }

    buildSlot(slots.data(), n, false, deal, 7u);
    slots[SP_LIST_AT + 64] |= (1u << tiles);
    unionKHost(slots.data(), live.data(), use, n, false);
    expectAllOnes(n);

    buildSlot(slots.data(), n, false, deal, 7u);
    for (int j = 0; j < workers * 64; ++j) {
      uint32_t& d = slots[SP_LIST_AT + (size_t)(j >> 6) * 128u + (size_t)(j & 63)];
      if (!d) continue;
      const int task = ((int)(d & 65535u) - 16) >> 5;
      if (task == L4 - 1 || ((d >> 16) == 2u && task + 4 == L4 - 1)) d = 0u;
    }
    unionKHost(slots.data(), live.data(), use, n, false);
    expectAllOnes(n);
  }
  std::printf("[PASS] testFaultInjection (all fault modes including 130/226(16b) fall back cleanly to ~0u)\n");
}

// Verify C405 covered-slot flags without forcing the partial tail or padding to >= 3 keys:
//   - Valid slot[1] = 226 (2 | 96 | 128) in 8-bit with two-full-key jobs and no partial tail
//     produces the exact union of consumed masks for every task (and passes producer->consumer).
//   - The exact same 226 slot falls back to full writes (~0u) in 16-bit.
//   - slot[1] in {2|32, 2|64, 2|96} produces the exact union on both widths, proving the 16-bit
//     226 fallback comes strictly from flagOk.
//   - slot[1] = 130 (2 | 128) falls back to full writes (~0u) on both widths.
static void testCoveredSlot226() {
  const int lengths[] = { 800, 1001, 1200, 1348, 1400, 1405 };
  const uint32_t CANARY = 0xCAFEBABEu;
  std::vector<uint32_t> slots((size_t)SP_SLOTS * SP_SLOT_WORDS, 0u);
  const size_t PAD = 16;
  std::vector<uint32_t> liveBuf(PAD + (size_t)SP_SLOTS * (size_t)pitch + PAD, CANARY);
  uint32_t* live = liveBuf.data() + PAD;

  Selection use{};
  use.use[0] = 1;

  for (int n : lengths) {
    const int tiles = (n + 63) / 64;
    const int last = ((n - 1) % 64) + 1;
    assert(last < 64 && tiles >= 10);
    const int L4 = (n + 3) & ~3;
    const int rg4 = (n + 3) / 4;
    const int rg8 = (n + 7) / 8;
    const uint32_t fullM = (tiles >= 32) ? ~0u : ((1u << tiles) - 1u);
    const uint32_t tailBit = 1u << (tiles - 1);

    DealKind deal = DealKind::Mix;
    if ((tiles % 4) == 2) deal = DealKind::P8;
    else if (tiles == 16) deal = DealKind::Split;
    else if ((tiles % 4) == 1) deal = DealKind::P8T;
    const bool hasPair = (deal == DealKind::P8 || deal == DealKind::P8T);

    // Build a clean C405 covered slot (slot[1] = 226) directly without forcing tailBit
    // and without padding to >= 3 keys.
    uint32_t* slot = slots.data();
    std::memset(slot, 0, SP_SLOT_WORDS * sizeof(uint32_t));
    slot[0] = 2u;
    slot[1] = 2u | 96u | 128u; // 226
    slot[2] = (uint32_t)tiles;
    slot[3] = 4u;
    slot[6] = 0u;

    const uint32_t mTwoA = (1u << 0) | (1u << 2); // 2 full keys, no partial tail
    const uint32_t mTwo1 = (1u << 0) | (1u << 3); // 2 full keys, no partial tail
    const uint32_t mTwo2 = (1u << 0) | (1u << 5); // 2 full keys, no partial tail
    const uint32_t mTwoB = (1u << 0) | (1u << 4); // 2 full keys, no partial tail
    assert(((mTwoA | mTwo1 | mTwo2 | mTwoB) & tailBit) == 0u);

    std::vector<int> taskJobCount((size_t)L4 + 8u, 0);
    auto makeCoveredMask = [&](int row0, int h, int w) -> uint32_t {
      const int task = (row0 >> 2) * 4 + h;
      if (row0 >= n) return mTwoA; // odd-rg4 padding item in [L4, L8)
      const int idx = taskJobCount[(size_t)task]++;
      if (task == 0) return mTwoA; // every job for task 0 is a two-full-key job, no tail
      if (task == 1) return (idx == 0) ? mTwo1 : mTwo2; // union of two-full-key jobs, no tail
      if (task == 4) return mTwoB; // merges with task 0's w==2 pair job when P8/P8T
      const int rt = row0 >> 6;
      const int alt = (rt + 1 + ((task + idx + w) % (tiles - 2))) % (tiles - 1);
      uint32_t m = (1u << rt) | (1u << alt);
      if (rt == alt) m |= (1u << ((rt + 1) % (tiles - 1)));
      if ((task & 3) == 3) {
        const int alt2 = (alt + 2) % (tiles - 1);
        m |= (1u << alt2);
      }
      return m & fullM;
    };

    std::vector<Item> items;
    if (deal == DealKind::P8) {
      const int p8FullQ = tiles / 4;
      for (int g8 = 0; g8 < rg8; ++g8) {
        for (int h = 0; h < 4; ++h) {
          for (int qi = 0; qi < p8FullQ; ++qi) {
            const int q0 = qi * 4 * BQ;
            items.push_back({g8 * 8, h, q0, 4, makeCoveredMask(g8 * 8, h, 4)});
            items.push_back({g8 * 8 + 4, h, q0, 4, makeCoveredMask(g8 * 8 + 4, h, 4)});
          }
          const int q0 = p8FullQ * 4 * BQ;
          items.push_back({g8 * 8, h, q0, 2, makeCoveredMask(g8 * 8, h, 2)});
        }
      }
    } else if (deal == DealKind::P8T) {
      const int qF = tiles / 4;
      const int nQ = 2 * (qF - 1);
      const int triQ0 = (tiles - 3) * BQ;
      for (int g8 = 0; g8 < rg8; ++g8) {
        for (int h = 0; h < 4; ++h) {
          for (int kd = 0; kd < nQ; ++kd) {
            const int hf = (kd >= qF - 1) ? 1 : 0;
            const int row0 = g8 * 8 + hf * 4;
            const int q0 = (kd - hf * (qF - 1)) * 4 * BQ;
            items.push_back({row0, h, q0, 4, makeCoveredMask(row0, h, 4)});
          }
          items.push_back({g8 * 8, h, 2 * nQ * BQ, 2, makeCoveredMask(g8 * 8, h, 2)});
          items.push_back({g8 * 8, h, triQ0, 3, makeCoveredMask(g8 * 8, h, 3)});
          items.push_back({g8 * 8 + 4, h, triQ0, 3, makeCoveredMask(g8 * 8 + 4, h, 3)});
        }
      }
    } else if (deal == DealKind::Split) {
      for (int rg = 0; rg < rg4; ++rg) {
        for (int h = 0; h < 4; ++h) {
          for (int q = 0; q < 4; ++q) {
            const int q0 = q * 4 * BQ;
            items.push_back({rg * 4, h, q0, 4, makeCoveredMask(rg * 4, h, 4)});
          }
        }
      }
    } else {
      const int nPair = (4 - (tiles % 4)) % 4;
      const int nTrip = (tiles - 3 * nPair) / 4;
      for (int rg = 0; rg < rg4; ++rg) {
        for (int h = 0; h < 4; ++h) {
          for (int qi = 0; qi < nTrip; ++qi) {
            const int q0 = qi * 4 * BQ;
            items.push_back({rg * 4, h, q0, 4, makeCoveredMask(rg * 4, h, 4)});
          }
          for (int qi = 0; qi < nPair; ++qi) {
            const int q0 = (nTrip * 4 + qi * 3) * BQ;
            items.push_back({rg * 4, h, q0, 3, makeCoveredMask(rg * 4, h, 3)});
          }
        }
      }
    }
    assert(items.size() <= (size_t)workers * 60u);

    std::vector<uint32_t> expected((size_t)L4, 0u);
    for (size_t idx = 0; idx < items.size(); ++idx) {
      const int c = (int)(idx % (size_t)workers);
      const int k = (int)(idx / (size_t)workers);
      const Item& it = items[idx];
      const int task = (it.row0 >> 2) * 4 + it.h;
      const uint32_t d = (uint32_t)(16 + task * 32 + (it.q0 >> 6)) | ((uint32_t)it.w << 16);
      slot[SP_LIST_AT + (size_t)c * 128u + (size_t)k] = d;
      slot[SP_LIST_AT + (size_t)c * 128u + 64u + (size_t)k] = it.mask;
      if (task < L4) {
        expected[(size_t)task] |= it.mask;
        if (it.w == 2 && task + 4 < L4) expected[(size_t)(task + 4)] |= it.mask;
      }
    }

    assert(expected[0] == mTwoA && __builtin_popcount(expected[0]) == 2 && (expected[0] & tailBit) == 0u);
    assert(expected[1] == (mTwo1 | mTwo2) && (expected[1] & tailBit) == 0u);
    assert(expected[4] == (hasPair ? (mTwoA | mTwoB) : mTwoB) && (expected[4] & tailBit) == 0u);
    for (int t = 0; t < L4; ++t) {
      assert(expected[(size_t)t] != 0u && expected[(size_t)t] != ~0u && expected[(size_t)t] != fullM);
    }

    auto checkCanaries = [&]() {
      for (size_t i = 0; i < PAD; ++i) {
        assert(liveBuf[i] == CANARY);
        assert(liveBuf[PAD + (size_t)SP_SLOTS * (size_t)pitch + i] == CANARY);
      }
      for (int s = 0; s < SP_SLOTS; ++s) {
        for (int i = L4; i < pitch; ++i) {
          assert(live[(size_t)s * (size_t)pitch + (size_t)i] == CANARY);
        }
      }
    };

    // 1) 8-bit with slot[1] = 226: exact union of consumed masks for every task!
    std::fill(liveBuf.begin(), liveBuf.end(), CANARY);
    unionKHost(slots.data(), live, use, n, false);
    checkCanaries();
    for (int t = 0; t < L4; ++t) {
      assert(live[(size_t)t] == expected[(size_t)t]);
    }
    assert(live[0] == mTwoA && __builtin_popcount(live[0]) == 2 && (live[0] & tailBit) == 0u);
    assert(live[1] == (mTwo1 | mTwo2) && (live[1] & tailBit) == 0u);
    assert(live[4] == (hasPair ? (mTwoA | mTwoB) : mTwoB) && (live[4] & tailBit) == 0u);
    verifyProducerConsumer(n, false, items, items, live, live, false);

    // 2) Exact same 226 slot in 16-bit: must fall back to full writes (~0u)!
    std::fill(liveBuf.begin(), liveBuf.end(), CANARY);
    unionKHost(slots.data(), live, use, n, true);
    checkCanaries();
    for (int t = 0; t < L4; ++t) {
      assert(live[(size_t)t] == ~0u);
    }

    // 3) Same slot with optional-tail flags {2|32, 2|64, 2|96}: exact union on BOTH widths!
    for (uint32_t okFlag : { 2u | 32u, 2u | 64u, 2u | 96u }) {
      slot[1] = okFlag;
      for (int prec = 0; prec < 2; ++prec) {
        std::fill(liveBuf.begin(), liveBuf.end(), CANARY);
        unionKHost(slots.data(), live, use, n, prec == 1);
        checkCanaries();
        for (int t = 0; t < L4; ++t) {
          assert(live[(size_t)t] == expected[(size_t)t]);
        }
      }
    }

    // 4) Same slot with invalid 130 (2 | 128): full-write fallback on BOTH widths!
    slot[1] = 2u | 128u;
    for (int prec = 0; prec < 2; ++prec) {
      std::fill(liveBuf.begin(), liveBuf.end(), CANARY);
      unionKHost(slots.data(), live, use, n, prec == 1);
      checkCanaries();
      for (int t = 0; t < L4; ++t) {
        assert(live[(size_t)t] == ~0u);
      }
    }
  }
  std::printf("[PASS] testCoveredSlot226 (6 partial-tail lengths: 226 exact union in 8b & ~0u in 16b; 34/66/98 exact union both; 130 ~0u both)\n");
}

static void testEligibilityMatrix() {
  EnvCfg v2Default{};
  EnvCfg v2NoAnyLen{}; v2NoAnyLen.anyLen = false;
  EnvCfg v2ForceFull{}; v2ForceFull.forceFull = true;

  assert(!beginCheck(599, false, v2Default));
  assert(!beginCheck(599, true,  v2Default));
  assert( beginCheck(600, false, v2Default));
  assert( beginCheck(600, true,  v2Default));
  assert( beginCheck(1001, false, v2Default));
  assert( beginCheck(1348, false, v2Default));
  assert( beginCheck(1348, true,  v2Default));
  assert( beginCheck(1401, false, v2Default));
  assert( beginCheck(1405, false, v2Default));
  assert( beginCheck(1405, true,  v2Default));
  assert( beginCheck(1408, false, v2Default));
  assert( beginCheck(1408, true,  v2Default));
  assert(!beginCheck(1409, false, v2Default));
  assert(!beginCheck(1409, true,  v2Default));
  assert(!beginCheck(1436, false, v2Default));
  assert(!beginCheck(1436, true,  v2Default));
  assert(!beginCheck(1437, false, v2Default));
  assert(!beginCheck(1437, true,  v2Default));

  assert(!beginCheck(599,  false, v2NoAnyLen));
  assert( beginCheck(600,  false, v2NoAnyLen));
  assert(!beginCheck(1001, false, v2NoAnyLen));
  assert(!beginCheck(1348, false, v2NoAnyLen));
  assert( beginCheck(1408, false, v2NoAnyLen));
  assert(!beginCheck(1409, false, v2NoAnyLen));
  assert(!beginCheck(1416, false, v2NoAnyLen));
  assert(!beginCheck(1436, false, v2NoAnyLen));

  assert(beginCheck(1348, false, v2ForceFull));

  EnvCfg only8{}; only8.spListEnv = 1;
  EnvCfg only16{}; only16.spListEnv = 2;
  assert( beginCheck(1348, false, only8));
  assert(!beginCheck(1348, true,  only8));
  assert(!beginCheck(1348, false, only16));
  assert( beginCheck(1348, true,  only16));

  Key kGood{1348, 1348, 4, 132, 0};
  Key kBadHeads{1348, 1348, 8, 132, 0};
  Key kBadSms{1348, 1348, 4, 114, 0};
  Key kBadNk{1348, 1348, 4, 132, 12};
  assert( readyCheck(kGood,     1348, false, v2Default, 0, true));
  assert(!readyCheck(kBadHeads, 1348, false, v2Default, 0, true));
  assert(!readyCheck(kBadSms,   1348, false, v2Default, 0, true));
  assert(!readyCheck(kBadNk,    1348, false, v2Default, 0, true));
  assert(!readyCheck(kGood,     1348, false, v2Default, 96, true));
  assert(!readyCheck(kGood,     1348, false, v2Default, 0, false));

  std::printf("[PASS] testEligibilityMatrix\n");
}

static void test64BitSizeAndAlignment() {
  const size_t totalWords = (size_t)SP_SLOTS * (size_t)pitch;
  const size_t totalBytes = totalWords * sizeof(uint32_t);
  assert(totalWords == 128u * 1408u);
  assert(totalBytes == 720896u);
  assert(totalBytes < (size_t)std::numeric_limits<uint32_t>::max());
  for (int s = 0; s < SP_SLOTS; ++s) {
    const size_t byteOff = (size_t)s * (size_t)pitch * sizeof(uint32_t);
    assert((byteOff & 15u) == 0u);
  }
  for (int n = 600; n <= maxRows; ++n) {
    const int L4 = (n + 3) & ~3;
    const int L8 = (n + 7) & ~7;
    assert(L4 <= pitch);
    assert(L8 <= pitch);
    const int tiles = (n + 63) / 64;
    const int maxOff = (L8 - 1) * 32 + (tiles - 1);
    assert(16 + maxOff <= 65535);
  }
  std::printf("[PASS] test64BitSizeAndAlignment\n");
}

} // namespace orbit_v2_test

int main() {
  orbit_v2_test::test64BitSizeAndAlignment();
  orbit_v2_test::testEligibilityMatrix();
  orbit_v2_test::testPreCompaction60WaveDispatch();
  orbit_v2_test::testUnionKAndProducerConsumer();
  orbit_v2_test::testCoveredSlot226();
  orbit_v2_test::testFaultInjection();
  std::printf("ALL ORBIT V2 HOST TESTS PASSED!\n");
  return 0;
}
