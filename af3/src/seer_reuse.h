// Multi-pass SeerAttention sparse mask reuse (LF_FL_SEER_REUSE).
// Default-OFF (LF_FL_SEER_REUSE=0, LF_FL_SEER_REUSE_ENV=0).
//
// Pre-allocates one mask buffer per eligible sparse TriAttn slot before pass 0
// (outside CUDA graph capture). On select passes (default bitmask 0x23 -> passes
// {0, 1, 5}), selectors write fresh per-slot masks into slotBuf[slot]; on reuse
// passes ({2, 3, 4, 6, 7, 8}), producers skip qMean/kMean HBM writes and
// consumers read slotBuf[slot] directly with zero selector kernel launches.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#ifndef LF_TLS
#define LF_TLS
#endif

#ifndef LF_FL_SEER_REUSE
#define LF_FL_SEER_REUSE 0
#endif

#ifndef LF_FL_SEER_REUSE_ENV
#define LF_FL_SEER_REUSE_ENV 0
#endif

// Bitmask over sparse pass indices 0..31: bit p == 1 selects fresh masks on pass p,
// bit p == 0 reuses cached per-slot masks. Default 0x23 matches warp-hopper's
// FoldBench-proven AF3_FL_SP_SEL (select on {0, 1, 5}; reuse on {2, 3, 4, 6, 7, 8}).
#ifndef LF_FL_SEER_REUSE_MASK
#define LF_FL_SEER_REUSE_MASK 0x23u
#endif

namespace seer_reuse {

enum class PassRole : uint8_t {
  Dense = 0,
  Select = 1,
  Reuse = 2,
};

enum class SlotKind : uint8_t {
  None = 0,
  C128_16 = 1,
  C128_8_Mean = 2,
  Wide_8 = 3,
  Wide_16 = 4,
  D64_8 = 5,
  D64_2x2 = 6,
};

static constexpr int HEADER_U32 = 16;
static constexpr int MAX_TILES64 = 64;
static constexpr int MAX_N64 = 4096;
static constexpr int MAX_HEADS = 16;

inline uint32_t parsePassMaskStr(const char* s, uint32_t fallback) noexcept {
  if (!s || !*s) return fallback;
  while (*s == ' ' || *s == '\t') ++s;
  if (!*s || *s == '-') return fallback;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(s, &end, 0);
  if (end == s) return fallback;
  while (*end == ' ' || *end == '\t') ++end;
  if (*end != '\0') return fallback;
  return static_cast<uint32_t>(v & 0xffffffffull);
}

inline uint32_t passMask() noexcept {
  constexpr uint32_t defMask = static_cast<uint32_t>(LF_FL_SEER_REUSE_MASK);
#if LF_FL_SEER_REUSE_ENV != 0
  return parsePassMaskStr(std::getenv("LF_FL_SEER_REUSE_MASK"), defMask);
#else
  return defMask;
#endif
}

// Compute the pass role for pass `pass` given `flSpLimit` (sparse passes are
// [0, flSpLimit)), bitmask `mask` (0 disables reuse -> all sparse passes select),
// and whether a valid prior selection exists (`hasValidSelection`). Pass 0 or
// any pass after invalidation (e.g., pvRedo) is always forced to Select.
inline PassRole passRoleFor(int pass, int flSpLimit, uint32_t mask, bool hasValidSelection) noexcept {
  if (pass < 0 || pass >= flSpLimit) return PassRole::Dense;
  if (mask == 0u || !hasValidSelection || pass == 0) return PassRole::Select;
  const int bit = pass < 31 ? pass : 31;
  return ((mask >> bit) & 1u) ? PassRole::Select : PassRole::Reuse;
}

// True iff at least one sparse pass in [0, flSpLimit) runs in Reuse role.
inline bool hasAnyReusePass(int flSpLimit, uint32_t mask) noexcept {
  if (flSpLimit <= 1 || mask == 0u) return false;
  for (int p = 1; p < flSpLimit; ++p) {
    if (passRoleFor(p, flSpLimit, mask, true) == PassRole::Reuse) return true;
  }
  return false;
}

// Count how many passes in [fromPass, flSpLimit) will execute with `role`.
inline int remainingRolePasses(int fromPass, int flSpLimit, uint32_t mask, PassRole role,
                               bool hasValidSelectionAtFrom) noexcept {
  if (fromPass < 0) fromPass = 0;
  int cnt = 0;
  bool valid = hasValidSelectionAtFrom;
  for (int p = fromPass; p < flSpLimit; ++p) {
    const PassRole r = passRoleFor(p, flSpLimit, mask, valid);
    if (r == PassRole::Select) valid = true;
    if (r == role) ++cnt;
  }
  return cnt;
}

// Exact byte size of one 64-bit Seer mask slot: 16 u32 header (64 B) +
// [ceil(n/4)][heads][64] u64 masks. Always a multiple of 64 bytes.
inline size_t slotBytesFor(int n, int heads) noexcept {
  if (n < 1 || n > MAX_N64 || heads < 1 || heads > MAX_HEADS) return 0;
  const size_t rg4 = static_cast<size_t>((n + 3) / 4);
  return static_cast<size_t>(HEADER_U32) * sizeof(uint32_t) +
         rg4 * static_cast<size_t>(heads) * static_cast<size_t>(MAX_TILES64) * sizeof(uint64_t);
}

// Overflow-safe total byte size for `maxSlots` mask buffers.
inline size_t totalBytesFor(int maxSlots, int n, int heads) noexcept {
  if (maxSlots < 1) return 0;
  const size_t sb = slotBytesFor(n, heads);
  if (sb == 0) return 0;
  const size_t slots = static_cast<size_t>(maxSlots);
  if (slots > (~static_cast<size_t>(0)) / sb) return 0;
  return slots * sb;
}

struct SlotCountSpec {
  int nPairformerBlocks = 0;
  int nMsaBlocks = 0;
  int nTemplateBlocks = 0;
  int numTemplates = 0;
  int skipB = 2;
  int msaSkipB = 0;
  int whereMask = 1;
  bool isC128 = false;
  bool widePair = false;
  bool wideMsa = false;
};

// Deterministic upper bound on sparse TriAttn slots in a single trunk pass.
inline int computeMaxSlots(const SlotCountSpec& sp) noexcept {
  const int nPb = sp.nPairformerBlocks > 0 ? sp.nPairformerBlocks : 0;
  const int skipB = sp.skipB > 0 ? sp.skipB : 0;
  const int latePb = nPb > skipB ? (nPb - skipB) : 0;
  const int earlyPb = nPb < skipB ? nPb : skipB;
  int slots = 0;
  if (sp.isC128) {
    if (sp.whereMask & 1) slots += 2 * latePb;
    if (sp.whereMask & 8) slots += 2 * earlyPb;
    if (sp.whereMask & 2) {
      const int nMsa = sp.nMsaBlocks > 0 ? sp.nMsaBlocks : 0;
      const int mSkip = sp.msaSkipB > 0 ? sp.msaSkipB : 0;
      if (nMsa > mSkip) slots += 2 * (nMsa - mSkip);
    }
    if (sp.whereMask & 4) {
      const int nTmpl = sp.nTemplateBlocks > 0 ? sp.nTemplateBlocks : 0;
      const int tCnt = sp.numTemplates > 0 ? sp.numTemplates : 0;
      slots += 2 * nTmpl * tCnt;
    }
  } else {
    if (sp.widePair) slots += 2 * latePb;
    if (sp.wideMsa && sp.nMsaBlocks > 0) slots += 2 * sp.nMsaBlocks;
  }
  return slots;
}

struct SlotMeta {
  SlotKind kind = SlotKind::None;
  uint8_t heads = 0;
  uint8_t spJoint = 0;
  uint8_t populated = 0;
  int rows = 0;
};

struct State {
  uint32_t* slotBase = nullptr;
  size_t slotWords = 0;
  size_t allocBytes = 0;
  int maxSlots = 0;
  int n = 0;
  int maxHeads = 0;

  bool enabled = false;
  bool inSparsePass = false;
  bool selectPass = true;
  bool hasValidSelection = false;
  int slotCursor = 0;
  int expectedSlots = -1;

  std::vector<SlotMeta> slots;
  std::string pendingError;

  void bindBuffer(uint32_t* base, int numSlots, int tokens, int heads, size_t bytes) {
    slotBase = base;
    maxSlots = numSlots;
    n = tokens;
    maxHeads = heads;
    allocBytes = bytes;
    const size_t sb = slotBytesFor(tokens, heads);
    slotWords = sb / sizeof(uint32_t);
    enabled = (base != nullptr && numSlots > 0 && sb > 0 &&
               bytes >= static_cast<size_t>(numSlots) * sb);
    inSparsePass = false;
    selectPass = true;
    hasValidSelection = false;
    slotCursor = 0;
    expectedSlots = -1;
    slots.assign(enabled ? static_cast<size_t>(numSlots) : 0u, SlotMeta{});
    pendingError.clear();
  }

  void clearState() noexcept {
    slotBase = nullptr;
    slotWords = 0;
    allocBytes = 0;
    maxSlots = 0;
    n = 0;
    maxHeads = 0;
    enabled = false;
    inSparsePass = false;
    selectPass = true;
    hasValidSelection = false;
    slotCursor = 0;
    expectedSlots = -1;
    slots.clear();
    pendingError.clear();
  }

  // Invalidate cached selections (e.g., on pvRedo or adaptive threshold change):
  // forces the next sparse pass to run Select and repopulate every slot.
  void invalidate() noexcept {
    hasValidSelection = false;
    selectPass = true;
    slotCursor = 0;
    expectedSlots = -1;
    for (auto& m : slots) m = SlotMeta{};
    pendingError.clear();
  }

  void beginPass(PassRole role) noexcept {
    slotCursor = 0;
    pendingError.clear();
    if (!enabled || role == PassRole::Dense) {
      inSparsePass = false;
      selectPass = true;
      return;
    }
    inSparsePass = true;
    selectPass = (role == PassRole::Select) || !hasValidSelection;
  }

  bool endPass() {
    if (!enabled || !inSparsePass) return true;
    if (!pendingError.empty()) return false;
    if (selectPass) {
      if (expectedSlots < 0) {
        expectedSlots = slotCursor;
      } else if (slotCursor != expectedSlots) {
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "seer reuse: select pass slot count mismatch (got %d, expected %d)",
                      slotCursor, expectedSlots);
        pendingError = buf;
        return false;
      }
      hasValidSelection = true;
    } else {
      if (expectedSlots < 0 || slotCursor != expectedSlots) {
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "seer reuse: reuse pass slot count mismatch (got %d, expected %d)",
                      slotCursor, expectedSlots);
        pendingError = buf;
        return false;
      }
    }
    return true;
  }

  bool active() const noexcept { return enabled && inSparsePass; }
  bool isSelectPass() const noexcept { return !active() || selectPass; }
  bool isReusePass() const noexcept { return active() && !selectPass; }
  bool wantProducerMeans() const noexcept { return !isReusePass(); }

  uint32_t* slotPtr(int slot) const noexcept {
    if (!slotBase || slot < 0 || slot >= maxSlots || slotWords == 0) return nullptr;
    return slotBase + static_cast<size_t>(slot) * slotWords;
  }

  int acquireSlot() {
    if (!active()) return -1;
    const int s = slotCursor++;
    if (s < 0 || s >= maxSlots) {
      char buf[160];
      std::snprintf(buf, sizeof(buf),
                    "seer reuse: slot index %d out of bounds (maxSlots=%d)",
                    s, maxSlots);
      if (pendingError.empty()) pendingError = buf;
      return -1;
    }
    if (!selectPass && expectedSlots >= 0 && s >= expectedSlots) {
      char buf[160];
      std::snprintf(buf, sizeof(buf),
                    "seer reuse: reuse slot index %d exceeds locked select count %d",
                    s, expectedSlots);
      if (pendingError.empty()) pendingError = buf;
      return -1;
    }
    return s;
  }

  void recordSelect(int slot, SlotKind kind, int heads, int rows, bool spJoint, bool populated) noexcept {
    if (slot < 0 || slot >= maxSlots) return;
    if (!populated) {
      slots[static_cast<size_t>(slot)] = SlotMeta{};
      return;
    }
    SlotMeta m{};
    m.kind = kind;
    m.heads = static_cast<uint8_t>(heads);
    m.spJoint = spJoint ? 1u : 0u;
    m.populated = 1u;
    m.rows = rows;
    slots[static_cast<size_t>(slot)] = m;
  }

  // Returns:
  //   1  => cached slot valid (outBuf & outSpJoint populated; skip selector)
  //   0  => slot ran dense on selectPass (stay dense / fall through)
  //  -1  => invariant violation (pendingError set; fail job via lfFailJob)
  int lookupReuse(int slot, SlotKind expectedKind, int heads, int rows,
                  uint32_t*& outBuf, bool& outSpJoint) {
    outBuf = nullptr;
    outSpJoint = false;
    if (slot < 0 || slot >= maxSlots) {
      if (pendingError.empty()) pendingError = "seer reuse: lookupReuse slot out of range";
      return -1;
    }
    const SlotMeta& m = slots[static_cast<size_t>(slot)];
    if (!m.populated) return 0;
    if (m.kind != expectedKind || static_cast<int>(m.heads) != heads || m.rows != rows) {
      char buf[192];
      std::snprintf(buf, sizeof(buf),
                    "seer reuse: slot %d metadata mismatch (cached kind=%d h=%d rows=%d vs got kind=%d h=%d rows=%d)",
                    slot, static_cast<int>(m.kind), static_cast<int>(m.heads), m.rows,
                    static_cast<int>(expectedKind), heads, rows);
      if (pendingError.empty()) pendingError = buf;
      return -1;
    }
    outBuf = slotPtr(slot);
    if (!outBuf) {
      if (pendingError.empty()) pendingError = "seer reuse: null slot buffer on reuse";
      return -1;
    }
    outSpJoint = (m.spJoint != 0u);
    return 1;
  }
};

inline State& state() {
  static LF_TLS State s{};
  return s;
}

inline bool active() noexcept { return state().active(); }
inline bool wantProducerMeans() noexcept { return state().wantProducerMeans(); }

// Reusable noexcept RAII guard (shared by host tests and production teardown).
template <class Fn>
struct ScopeExit {
  Fn fn;
  bool armed = true;
  explicit ScopeExit(Fn&& f) noexcept : fn(std::move(f)), armed(true) {}
  ScopeExit(const ScopeExit&) = delete;
  ScopeExit& operator=(const ScopeExit&) = delete;
  void dismiss() noexcept { armed = false; }
  ~ScopeExit() noexcept {
    if (!armed) return;
    try { fn(); } catch (...) {}
  }
};

template <class Fn>
inline ScopeExit<Fn> makeScopeExit(Fn&& fn) noexcept {
  return ScopeExit<Fn>(std::forward<Fn>(fn));
}

}  // namespace seer_reuse
