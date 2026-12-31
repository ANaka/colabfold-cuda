// Standalone C++17 host unit test for Multi-Pass sparsegrid80 WIDE Mask Reuse (af3/src/sparsegrid80.h).
// Build & run:
//   g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -Iaf3/src -DLF_SPARSE_GRID80=0 -DLF_SPARSE_GRID80_REUSE=1 -DLF_SPARSE_GRID80_REUSE_ENV=0 af3/test_sg80_reuse.cpp -o /tmp/test_sg80_reuse_noenv && /tmp/test_sg80_reuse_noenv
//   g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -Iaf3/src -DLF_SPARSE_GRID80=0 -DLF_SPARSE_GRID80_REUSE=1 -DLF_SPARSE_GRID80_REUSE_ENV=1 af3/test_sg80_reuse.cpp -o /tmp/test_sg80_reuse_env && /tmp/test_sg80_reuse_env
//   g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -Iaf3/src -DLF_SPARSE_GRID80=0 -DLF_SPARSE_GRID80_REUSE=1 -DLF_SPARSE_GRID80_REUSE_LAST_DENSE=1 af3/test_sg80_reuse.cpp -o /tmp/test_sg80_reuse_dense && /tmp/test_sg80_reuse_dense

#include "sparsegrid80.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace sparsegrid80;
using namespace sparsegrid80::reuse;

// Compile-time noexcept verification of core schedule, lookup, and teardown APIs.
static_assert(noexcept(normalizePassMask(0x0Bu)), "normalizePassMask must be noexcept");
static_assert(noexcept(parsePassMaskStr(nullptr, 0x0Bu)), "parsePassMaskStr must be noexcept");
static_assert(noexcept(passMask()), "passMask must be noexcept");
static_assert(noexcept(parseBudgetMbStr(nullptr, 384u)), "parseBudgetMbStr must be noexcept");
static_assert(noexcept(maxBudgetMb()), "maxBudgetMb must be noexcept");
static_assert(noexcept(traceEnabled()), "traceEnabled must be noexcept");
static_assert(noexcept(passRoleFor(0, 10, 0x0Bu, false)), "passRoleFor must be noexcept");
static_assert(noexcept(hasAnyReusePass(10, 0x0Bu)), "hasAnyReusePass must be noexcept");
static_assert(noexcept(remainingRolePasses(1, 10, 0x0Bu, PassRole::Select, true)), "remainingRolePasses must be noexcept");
static_assert(noexcept(parsePairformerSlot("trunk.pairformerBlocks.2.pairAttention1")), "parsePairformerSlot must be noexcept");
static_assert(noexcept(requestedSlotsForBlocks(48)), "requestedSlotsForBlocks must be noexcept");
static_assert(noexcept(computeSlotGeometry(SlotShape{})), "computeSlotGeometry must be noexcept");
static_assert(noexcept(computeAffordableSlots(92, 1024, 384u << 20, 40ull << 30, 80ull << 30)), "computeAffordableSlots must be noexcept");
static_assert(noexcept(computeModelKey("openbind0", 48, 4, 80, false)), "computeModelKey must be noexcept");
static_assert(noexcept(std::declval<State&>().foldReset()), "State::foldReset must be noexcept");
static_assert(noexcept(std::declval<State&>().invalidateAll()), "State::invalidateAll must be noexcept");
static_assert(noexcept(std::declval<State&>().beginPass(PassRole::Select)), "State::beginPass must be noexcept");
static_assert(noexcept(std::declval<State&>().endPassEager()), "State::endPassEager must be noexcept");
static_assert(noexcept(std::declval<State&>().endPassCaptured()), "State::endPassCaptured must be noexcept");
static_assert(noexcept(std::declval<State&>().recordGraphLaunch(PassStats{}, PassRole::Reuse)), "State::recordGraphLaunch must be noexcept");
static_assert(noexcept(std::declval<State&>().release(DeviceOps{})), "State::release must be noexcept");
static_assert(noexcept(sg80ReuseFoldReset()), "sg80ReuseFoldReset must be noexcept");

struct MockCudaEnv {
  int curDevice = 0;
  bool capturing = false;
  bool failAlloc = false;
  bool failMemInfo = false;
  size_t freeBytesPerDev[4] = {
      size_t(40ull) << 30,
      size_t(40ull) << 30,
      size_t(40ull) << 30,
      size_t(40ull) << 30,
  };
  size_t totalBytesPerDev[4] = {
      size_t(80ull) << 30,
      size_t(80ull) << 30,
      size_t(80ull) << 30,
      size_t(80ull) << 30,
  };

  struct AllocRec {
    size_t bytes = 0;
    int device = -1;
    std::vector<uint8_t> storage;
  };
  std::map<void*, AllocRec> liveAllocs;
  int allocCount = 0;
  int freeCount = 0;
  int lastFreeDevice = -1;
  int deviceSwitchCount = 0;
  int wrongDeviceFreeCount = 0;

  DeviceOps ops() noexcept {
    DeviceOps o{};
    o.userCtx = this;
    o.isCapturing = [](void* ctx, void*) noexcept -> bool {
      return static_cast<MockCudaEnv*>(ctx)->capturing;
    };
    o.getDevice = [](void* ctx) noexcept -> int {
      return static_cast<MockCudaEnv*>(ctx)->curDevice;
    };
    o.setDevice = [](void* ctx, int dev) noexcept -> bool {
      auto* self = static_cast<MockCudaEnv*>(ctx);
      if (dev < 0 || dev >= 4) return false;
      if (self->curDevice != dev) ++self->deviceSwitchCount;
      self->curDevice = dev;
      return true;
    };
    o.memGetInfo = [](void* ctx, size_t* f, size_t* t) noexcept -> bool {
      auto* self = static_cast<MockCudaEnv*>(ctx);
      if (self->failMemInfo || self->curDevice < 0 || self->curDevice >= 4) return false;
      *f = self->freeBytesPerDev[self->curDevice];
      *t = self->totalBytesPerDev[self->curDevice];
      return true;
    };
    o.allocBytes = [](void* ctx, size_t bytes) noexcept -> void* {
      auto* self = static_cast<MockCudaEnv*>(ctx);
      if (self->capturing) std::abort();  // must NEVER allocate inside capture
      if (self->failAlloc || bytes == 0 || self->curDevice < 0 || self->curDevice >= 4) return nullptr;
      if (self->freeBytesPerDev[self->curDevice] < bytes) return nullptr;
      try {
        // Ensure 256-byte aligned pointer like cudaMalloc.
        std::vector<uint8_t> raw(bytes + SLOT_ALIGN, 0u);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(raw.data());
        const uintptr_t aligned = (addr + SLOT_ALIGN - 1u) & ~(SLOT_ALIGN - 1u);
        void* p = reinterpret_cast<void*>(aligned);
        self->freeBytesPerDev[self->curDevice] -= bytes;
        AllocRec rec{};
        rec.bytes = bytes;
        rec.device = self->curDevice;
        rec.storage = std::move(raw);
        self->liveAllocs.emplace(p, std::move(rec));
        ++self->allocCount;
        return p;
      } catch (...) {
        return nullptr;
      }
    };
    o.freeBytes = [](void* ctx, void* ptr) noexcept {
      auto* self = static_cast<MockCudaEnv*>(ctx);
      if (!ptr) return;
      auto it = self->liveAllocs.find(ptr);
      assert(it != self->liveAllocs.end());
      if (self->curDevice != it->second.device) {
        ++self->wrongDeviceFreeCount;
      }
      self->lastFreeDevice = self->curDevice;
      self->freeBytesPerDev[it->second.device] += it->second.bytes;
      self->liveAllocs.erase(it);
      ++self->freeCount;
    };
    return o;
  }
};

void testSlotKeyParsing() {
  // Valid pairformer slots (default skipBlocks = 2, maxSlots = 128).
  assert(parsePairformerSlot("trunk.pairformerBlocks.2.pairAttention1") == 0);
  assert(parsePairformerSlot("trunk.pairformerBlocks.2.pairAttention2") == 1);
  assert(parsePairformerSlot("trunk.pairformerBlocks.3.pairAttention1") == 2);
  assert(parsePairformerSlot("trunk.pairformerBlocks.3.pairAttention2") == 3);
  assert(parsePairformerSlot("trunk.pairformerBlocks.47.pairAttention1") == 90);
  assert(parsePairformerSlot("trunk.pairformerBlocks.47.pairAttention2") == 91);
  assert(parsePairformerSlot("trunk.pairformerBlocks.63.pairAttention1") == 122);
  assert(parsePairformerSlot("trunk.pairformerBlocks.63.pairAttention2") == 123);
  assert(parsePairformerSlot("trunk.pairformerBlocks.65.pairAttention1") == 126);
  assert(parsePairformerSlot("trunk.pairformerBlocks.65.pairAttention2") == 127);

  // Early blocks (k < skipBlocks) MUST return -1.
  assert(parsePairformerSlot("trunk.pairformerBlocks.0.pairAttention1") == -1);
  assert(parsePairformerSlot("trunk.pairformerBlocks.0.pairAttention2") == -1);
  assert(parsePairformerSlot("trunk.pairformerBlocks.1.pairAttention1") == -1);
  assert(parsePairformerSlot("trunk.pairformerBlocks.1.pairAttention2") == -1);

  // Out-of-bounds blocks MUST return -1.
  assert(parsePairformerSlot("trunk.pairformerBlocks.66.pairAttention1") == -1);
  assert(parsePairformerSlot("trunk.pairformerBlocks.66.pairAttention2") == -1);
  assert(parsePairformerSlot("trunk.pairformerBlocks.999999999.pairAttention1") == -1);

  // Confidence, MSA, template, and malformed keys MUST return -1.
  assert(parsePairformerSlot("confidence.blocks.2.pairAttention1") == -1);
  assert(parsePairformerSlot("confidence.blocks.2.pairAttention2") == -1);
  assert(parsePairformerSlot("ddeConfidence.blocks.2.pairAttention1") == -1);
  assert(parsePairformerSlot("trunk.msaBlocks.2.pairAttention1") == -1);
  assert(parsePairformerSlot("trunk.msaBlocks.3.pairAttention2") == -1);
  assert(parsePairformerSlot("trunk.template.blocks.2.pairAttention1") == -1);
  assert(parsePairformerSlot("trunk.pairformerBlocks.2.singleAttention") == -1);
  assert(parsePairformerSlot("trunk.pairformerBlocks.2.pairAttention3") == -1);
  assert(parsePairformerSlot("trunk.pairformerBlocks.2.pairAttention1.extra") == -1);
  assert(parsePairformerSlot("trunk.pairformerBlocks.02.pairAttention1") == -1);
  assert(parsePairformerSlot("trunk.pairformerBlocks.-1.pairAttention1") == -1);
  assert(parsePairformerSlot("trunk.pairformerBlocks..pairAttention1") == -1);
  assert(parsePairformerSlot("") == -1);
  assert(parsePairformerSlot(nullptr) == -1);

  // Custom skipBlocks = 0 covers 64 blocks (0..63 -> slots 0..127).
  assert(parsePairformerSlot("trunk.pairformerBlocks.0.pairAttention1", 0, 128) == 0);
  assert(parsePairformerSlot("trunk.pairformerBlocks.63.pairAttention2", 0, 128) == 127);
  assert(parsePairformerSlot("trunk.pairformerBlocks.64.pairAttention1", 0, 128) == -1);

  // Requested slot counts.
  assert(requestedSlotsForBlocks(0, 2) == 0);
  assert(requestedSlotsForBlocks(2, 2) == 0);
  assert(requestedSlotsForBlocks(48, 2) == 92);
  assert(requestedSlotsForBlocks(64, 2) == 124);
  assert(requestedSlotsForBlocks(66, 2) == 128);
  assert(requestedSlotsForBlocks(80, 2) == 128);  // clamped to MAX_SLOTS
}

void testPassBitmaskAndSchedules() {
  // Default mask 0x0B = binary 1011 -> passes {0, 1, 3}.
  assert(normalizePassMask(0x0Bu) == 0x0Bu);
  // Bit 0 is ALWAYS forced on for any non-zero mask.
  assert(normalizePassMask(0x0Au) == 0x0Bu);
  assert(normalizePassMask(0x08u) == 0x09u);
  assert(normalizePassMask(0x02u) == 0x03u);
  // Mask == 0 cleanly disables reuse.
  assert(normalizePassMask(0x00u) == 0x00u);

  // String parser edge cases.
  assert(parsePassMaskStr("0x0B", 0x0Bu) == 0x0Bu);
  assert(parsePassMaskStr(" 0x0a ", 0x0Bu) == 0x0Bu);  // bit 0 forced on
  assert(parsePassMaskStr("11", 0x23u) == 0x0Bu);
  assert(parsePassMaskStr("0", 0x0Bu) == 0u);          // explicit disable
  assert(parsePassMaskStr("0x0", 0x0Bu) == 0u);
  assert(parsePassMaskStr("-1", 0x0Bu) == 0x0Bu);      // fallback
  assert(parsePassMaskStr("garbage", 0x0Bu) == 0x0Bu); // fallback
  assert(parsePassMaskStr("0x0Bxyz", 0x0Bu) == 0x0Bu); // trailing garbage -> fallback
  assert(parsePassMaskStr("", 0x0Bu) == 0x0Bu);
  assert(parsePassMaskStr(nullptr, 0x0Bu) == 0x0Bu);

  assert(parseBudgetMbStr("256", 384u) == 256u);
  assert(parseBudgetMbStr("0", 384u) == 0u);
  assert(parseBudgetMbStr("-10", 384u) == 384u);
  assert(parseBudgetMbStr("bad", 384u) == 384u);

  // --recycles=0 (lastPass=0, spLimit=1) & --recycles=1 (lastPass=1, spLimit=2) with 0x0B: no reuse passes!
  assert(!hasAnyReusePass(1, 0x0Bu));
  assert(!hasAnyReusePass(2, 0x0Bu));
  // With 0x01, even --recycles=1 (spLimit=2) has pass 1 as reuse.
  assert(hasAnyReusePass(2, 0x01u));
  // Mask 0 never has reuse passes.
  assert(!hasAnyReusePass(10, 0x00u));

  // --recycles=2 (passes 0, 1, 2; spLimit=3) with 0x0B: {Select, Select, Reuse}.
  assert(hasAnyReusePass(3, 0x0Bu));
  assert(passRoleFor(0, 3, 0x0Bu, false) == PassRole::Select);
  assert(passRoleFor(1, 3, 0x0Bu, true) == PassRole::Select);
  assert(passRoleFor(2, 3, 0x0Bu, true) == PassRole::Reuse);
  assert(passRoleFor(3, 3, 0x0Bu, true) == PassRole::Dense);
  assert(remainingRolePasses(1, 3, 0x0Bu, PassRole::Select, true) == 1);
  assert(remainingRolePasses(2, 3, 0x0Bu, PassRole::Reuse, true) == 1);

  // --recycles=3 (passes 0, 1, 2, 3; spLimit=4) with 0x0B: {Select, Select, Reuse, Select}.
  assert(hasAnyReusePass(4, 0x0Bu));
  assert(passRoleFor(0, 4, 0x0Bu, false) == PassRole::Select);
  assert(passRoleFor(1, 4, 0x0Bu, true) == PassRole::Select);
  assert(passRoleFor(2, 4, 0x0Bu, true) == PassRole::Reuse);
  assert(passRoleFor(3, 4, 0x0Bu, true) == PassRole::Select);
  // Select graph is worthwhile at pass 1 (2 remaining selects: 1, 3); reuse at pass 2 is single-use (1 remaining).
  assert(remainingRolePasses(1, 4, 0x0Bu, PassRole::Select, true) == 2);
  assert(remainingRolePasses(2, 4, 0x0Bu, PassRole::Reuse, true) == 1);

  // --recycles=9 (passes 0..9; spLimit=10) with 0x0B:
  // Select on {0, 1, 3} (3 passes), Reuse on {2, 4, 5, 6, 7, 8, 9} (7 passes).
  assert(hasAnyReusePass(10, 0x0Bu));
  int nSel = 0, nReuse = 0;
  for (int p = 0; p < 10; ++p) {
    const PassRole r = passRoleFor(p, 10, 0x0Bu, p > 0);
    if (p == 0 || p == 1 || p == 3) {
      assert(r == PassRole::Select);
      ++nSel;
    } else {
      assert(r == PassRole::Reuse);
      ++nReuse;
    }
  }
  assert(nSel == 3 && nReuse == 7);
  assert(remainingRolePasses(1, 10, 0x0Bu, PassRole::Select, true) == 2);
  assert(remainingRolePasses(2, 10, 0x0Bu, PassRole::Reuse, true) == 7);

  // Without valid prior selection, even a reuse-scheduled pass MUST fall back to Select.
  assert(passRoleFor(2, 10, 0x0Bu, false) == PassRole::Select);

  // Final pass dense (spLimit=9 for lastPass=9): pass 9 is Dense!
  assert(passRoleFor(9, 9, 0x0Bu, true) == PassRole::Dense);
  assert(remainingRolePasses(2, 9, 0x0Bu, PassRole::Reuse, true) == 6);

  // Env toggle verification: ENV=0 ignores getenv; ENV=1 reads AF3_SG80_*.
  setenv("AF3_SG80_REUSE_SEL", "0x23", 1);
  setenv("AF3_SG80_REUSE_MAX_MB", "192", 1);
  setenv("AF3_SG80_TRACE", "1", 1);
  setenv("AF3_FL_SP_TRACE", "0", 1);
#if LF_SPARSE_GRID80_REUSE_ENV
  assert(passMask() == 0x23u);
  assert(maxBudgetMb() == 192u);
  assert(traceEnabled());
  setenv("AF3_SG80_TRACE", "0", 1);
  setenv("AF3_FL_SP_TRACE", "1", 1);
  assert(traceEnabled());
  setenv("AF3_FL_SP_TRACE", "0", 1);
#if !LF_SPARSE_GRID80_REUSE_TRACE
  assert(!traceEnabled());
#endif
  // Nonzero mask without bit 0 still forces bit 0 on via env.
  setenv("AF3_SG80_REUSE_SEL", "0x0A", 1);
  assert(passMask() == 0x0Bu);
  // Zero disables reuse via env.
  setenv("AF3_SG80_REUSE_SEL", "0", 1);
  assert(passMask() == 0u);
#else
  assert(passMask() == normalizePassMask(static_cast<uint32_t>(LF_SPARSE_GRID80_REUSE_SEL)));
  assert(maxBudgetMb() == static_cast<uint32_t>(LF_SPARSE_GRID80_REUSE_MAX_MB));
#if !LF_SPARSE_GRID80_REUSE_TRACE
  assert(!traceEnabled());
#endif
#endif
  unsetenv("AF3_SG80_REUSE_SEL");
  unsetenv("AF3_SG80_REUSE_MAX_MB");
  unsetenv("AF3_SG80_TRACE");
  unsetenv("AF3_FL_SP_TRACE");
}

void testVramGeometryAndBudgetCap() {
  // Exact per-slot byte checks (fixed-K K=128 -> nkKeep=16, int32_t = 4B, 256B aligned).
  // N=1000: G=125, nqBlk=32 -> H=4: 125*4*32*16*4 = 1,024,000 B (exact multiple of 256B).
  const SlotShape s1000_h4 = makeShape(1000, 4, 128, 1000, false);
  const SlotGeometry g1000_h4 = computeSlotGeometry(s1000_h4);
  assert(g1000_h4.blkIdxBytes == 1024000u);
  assert(g1000_h4.blkCntBytes == 0u);
  assert(g1000_h4.slotBytes == 1024000u);
  assert((g1000_h4.slotBytes % SLOT_ALIGN) == 0u);
  assert(92u * g1000_h4.slotBytes == 94208000u);  // ~89.84 MiB

  // N=1000, H=8: 2,048,000 B/slot -> 92 slots = 188,416,000 B (~179.69 MiB).
  const SlotShape s1000_h8 = makeShape(1000, 8, 128, 1000, false);
  const SlotGeometry g1000_h8 = computeSlotGeometry(s1000_h8);
  assert(g1000_h8.slotBytes == 2048000u);
  assert(92u * g1000_h8.slotBytes == 188416000u);

  // N=1400: G=175, nqBlk=44 -> H=4: 175*4*44*16*4 = 1,971,200 B (exact multiple of 256B).
  const SlotShape s1400_h4 = makeShape(1400, 4, 128, 1400, false);
  const SlotGeometry g1400_h4 = computeSlotGeometry(s1400_h4);
  assert(g1400_h4.blkIdxBytes == 1971200u);
  assert(g1400_h4.slotBytes == 1971200u);
  assert(92u * g1400_h4.slotBytes == 181350400u);  // ~172.95 MiB

  // N=1400, H=8 (Protenix-2): 3,942,400 B/slot -> 92 slots = 362,700,800 B (~345.90 MiB < 384 MiB!).
  const SlotShape s1400_h8 = makeShape(1400, 8, 128, 1400, false);
  const SlotGeometry g1400_h8 = computeSlotGeometry(s1400_h8);
  assert(g1400_h8.slotBytes == 3942400u);
  assert(92u * g1400_h8.slotBytes == 362700800u);
  assert(92u * g1400_h8.slotBytes < (size_t(384u) << 20));

  // Adaptive-K geometry includes both BlkIdx (32 int32s/tile) and BlkCnt (1 uint8/tile), both 256B aligned.
  const SlotShape s1000_adapt = makeShape(1000, 8, 256, 1000, true);
  const SlotGeometry g1000_adapt = computeSlotGeometry(s1000_adapt);
  assert(g1000_adapt.blkIdxBytes == 125u * 8u * 32u * 32u * 4u);
  assert(g1000_adapt.blkCntBytes == 125u * 8u * 32u);
  assert((g1000_adapt.blkCntOffset % SLOT_ALIGN) == 0u);
  assert(g1000_adapt.blkCntOffset >= g1000_adapt.blkIdxBytes);
  assert((g1000_adapt.slotBytes % SLOT_ALIGN) == 0u);
  assert(g1000_adapt.slotBytes >= g1000_adapt.blkCntOffset + g1000_adapt.blkCntBytes);

  // Budget cap fallback: N=2048, H=4, K=192 -> 6 MiB/slot -> 92 slots = 552 MiB > 384 MiB cap!
  // Under 384 MiB cap with 40 GiB free, exactly 64 slots fit (64 * 6 MiB == 384 MiB).
  const SlotShape s2048_h4 = makeShape(2048, 4, 192, 2048, false);
  const SlotGeometry g2048_h4 = computeSlotGeometry(s2048_h4);
  assert(g2048_h4.slotBytes == (size_t(6u) << 20));
  const int fit2048 = computeAffordableSlots(92, g2048_h4.slotBytes, size_t(384u) << 20,
                                             size_t(40ull) << 30, size_t(80ull) << 30);
  assert(fit2048 == 64);

  // Free memory margin protection: 80 GiB card with only 7 GiB free (< 10% = 8 GiB margin) -> 0 slots!
  assert(computeAffordableSlots(92, g1000_h4.slotBytes, size_t(384u) << 20,
                                size_t(7ull) << 30, size_t(80ull) << 30) == 0);
  // 4 GiB card with only 400 MiB free (< 512 MiB floor margin) -> 0 slots!
  assert(computeAffordableSlots(92, g1000_h4.slotBytes, size_t(384u) << 20,
                                size_t(400u) << 20, size_t(4ull) << 30) == 0);

  // Verify State::prepare honors budget cap & clean OOM decline.
  MockCudaEnv env;
  State st{};
  const uint64_t mKey = computeModelKey("openbind0", 48, 4, 80, false);

  // Cap = 384 MiB at N=2048 H=4 -> allocates 64/92 slots; slots 64..91 fall back cleanly!
  assert(st.prepare(s2048_h4, 92, mKey, size_t(384u) << 20, nullptr, env.ops()));
  assert(st.enabled && st.numSlots == 64 && st.requestedSlots == 92);
  assert(st.allocBytes == 64u * g2048_h4.slotBytes);
  st.beginPass(PassRole::Select);
  int32_t* pIdx = nullptr;
  uint8_t* pCnt = nullptr;
  assert(st.acquireSelect(63, s2048_h4, 0, pIdx, pCnt) && pIdx != nullptr);
  st.commitSelect(63, s2048_h4);
  assert(!st.acquireSelect(64, s2048_h4, 0, pIdx, pCnt) && pIdx == nullptr);
  assert(st.shouldCountFallback(64));
  st.recordFallback();
  st.endPassEager();
  assert(SG80_REUSE_SELECT_CALLS == 1 && SG80_REUSE_FALLBACK_CALLS == 1);

  // Tiny cap smaller than 1 slot -> disables reuse cleanly & frees old buffer!
  assert(!st.prepare(s2048_h4, 92, mKey, size_t(1u) << 20, nullptr, env.ops()));
  assert(!st.enabled && st.buf == nullptr && env.liveAllocs.empty());

  // Simulated cudaMalloc OOM -> declines cleanly with zero leak!
  env.failAlloc = true;
  assert(!st.prepare(s1000_h4, 92, mKey, size_t(384u) << 20, nullptr, env.ops()));
  assert(!st.enabled && st.buf == nullptr && env.liveAllocs.empty());
  env.failAlloc = false;

  st.release(env.ops());
  assert(env.liveAllocs.empty());
}

void testRowChunkingSafety() {
  MockCudaEnv env;
  State st{};
  const SlotShape full = makeShape(1000, 4, 128, 1000, false);
  const uint64_t mKey = computeModelKey("boltz2", 48, 4, 80, false);
  assert(st.prepare(full, 92, mKey, size_t(384u) << 20, nullptr, env.ops()));

  // Pass 0: Select.
  st.beginPass(PassRole::Select);
  int32_t* pIdx = nullptr;
  uint8_t* pCnt = nullptr;

  // Chunked select calls (rowOffset != 0 OR rows != n) MUST NEVER write into the slot buffer!
  const SlotShape chunk0 = makeShape(1000, 4, 128, 512, false);
  const SlotShape chunk1 = makeShape(1000, 4, 128, 488, false);
  assert(!st.acquireSelect(0, chunk0, 0, pIdx, pCnt));
  assert(!st.acquireSelect(0, chunk1, 512, pIdx, pCnt));
  assert(!st.acquireSelect(0, full, 8, pIdx, pCnt));  // nonzero rowOffset even with rows==n

  // Unchunked select call populates slot 0 cleanly.
  assert(st.acquireSelect(0, full, 0, pIdx, pCnt) && pIdx != nullptr);
  pIdx[0] = 42;
  st.commitSelect(0, full);
  st.endPassEager();

  // Pass 1: Reuse.
  st.beginPass(PassRole::Reuse);
  // Unchunked lookup hits and returns exact pointer & data.
  int32_t* rIdx = nullptr;
  assert(st.lookupReuse(0, full, 0, rIdx, pCnt));
  assert(rIdx == pIdx && rIdx[0] == 42);
  st.recordHit();

  // Chunked lookups MUST miss (clean fallback, zero aliasing!).
  assert(!st.lookupReuse(0, chunk0, 0, rIdx, pCnt) && rIdx == nullptr);
  assert(st.shouldCountFallback(0));
  st.recordFallback();

  assert(!st.lookupReuse(0, chunk1, 512, rIdx, pCnt) && rIdx == nullptr);
  assert(st.shouldCountFallback(0));
  st.recordFallback();

  assert(!st.lookupReuse(0, full, 512, rIdx, pCnt) && rIdx == nullptr);
  assert(st.shouldCountFallback(0));
  st.recordFallback();
  st.endPassEager();

  assert(SG80_REUSE_SELECT_CALLS == 1);
  assert(SG80_REUSE_HIT_CALLS == 1);
  assert(SG80_REUSE_FALLBACK_CALLS == 3);

  st.release(env.ops());
  assert(env.liveAllocs.empty());
}

void testCaptureTimeAllocationRefusal() {
  MockCudaEnv env;
  State st{};
  const SlotShape s = makeShape(1000, 4, 128, 1000, false);
  const uint64_t mKey = computeModelKey("openbind0", 48, 4, 80, false);

  // Case 1: Unprepared state during active CUDA graph capture -> MUST refuse cleanly without calling malloc.
  env.capturing = true;
  assert(!st.prepare(s, 92, mKey, size_t(384u) << 20, nullptr, env.ops()));
  assert(!st.enabled && st.buf == nullptr);
  assert(env.allocCount == 0 && env.freeCount == 0);

  // Calls inside capture while unprepared cleanly fall back (return false, zero allocs).
  int32_t* pIdx = nullptr;
  uint8_t* pCnt = nullptr;
  assert(!st.lookupReuse(0, s, 0, pIdx, pCnt));
  assert(!st.acquireSelect(0, s, 0, pIdx, pCnt));
  assert(env.allocCount == 0);

  // Case 2: Prepare outside capture, then attempt re-prepare inside capture -> refuses without freeing live buf!
  env.capturing = false;
  assert(st.prepare(s, 92, mKey, size_t(384u) << 20, nullptr, env.ops()));
  uint8_t* liveBuf = st.buf;
  assert(liveBuf != nullptr && env.allocCount == 1 && env.freeCount == 0);

  env.capturing = true;
  const SlotShape sLarger = makeShape(1400, 8, 128, 1400, false);
  assert(!st.prepare(sLarger, 92, mKey, size_t(384u) << 20, nullptr, env.ops()));
  assert(st.buf == liveBuf && st.enabled);
  assert(env.allocCount == 1 && env.freeCount == 0);

  env.capturing = false;
  st.release(env.ops());
  assert(env.liveAllocs.empty());
}

void testFoldResetAndShapeModelInvalidation() {
  MockCudaEnv env;
  State st{};
  const SlotShape base = makeShape(1000, 4, 128, 1000, false);
  const uint64_t k1 = computeModelKey("openbind0", 48, 4, 80, false);
  const uint64_t k2 = computeModelKey("boltz2", 48, 4, 80, false);
  assert(k1 != k2);

  assert(st.prepare(base, 92, k1, size_t(384u) << 20, nullptr, env.ops()));
  const uint64_t gen1 = st.generation;

  st.beginPass(PassRole::Select);
  int32_t* p0 = nullptr;
  int32_t* p1 = nullptr;
  uint8_t* c0 = nullptr;
  assert(st.acquireSelect(0, base, 0, p0, c0));
  st.commitSelect(0, base);
  assert(st.acquireSelect(1, base, 0, p1, c0));
  st.commitSelect(1, base);
  assert(p0 != p1);
  st.endPassEager();
  assert(st.populatedCount() == 2);

  // Every single field of SlotShape is validated on reuse lookup.
  st.beginPass(PassRole::Reuse);
  int32_t* r = nullptr;
  assert(st.lookupReuse(0, base, 0, r, c0) && r == p0);
  { SlotShape bad = base; bad.n = 1008;         assert(!st.lookupReuse(0, bad, 0, r, c0)); }
  { SlotShape bad = base; bad.heads = 8;        assert(!st.lookupReuse(0, bad, 0, r, c0)); }
  { SlotShape bad = base; bad.kKeep = 192;      assert(!st.lookupReuse(0, bad, 0, r, c0)); }
  { SlotShape bad = base; bad.nkBlk += 1;       assert(!st.lookupReuse(0, bad, 0, r, c0)); }
  { SlotShape bad = base; bad.nqBlk += 1;       assert(!st.lookupReuse(0, bad, 0, r, c0)); }
  { SlotShape bad = base; bad.G += 1;           assert(!st.lookupReuse(0, bad, 0, r, c0)); }
  { SlotShape bad = base; bad.chunkRows = 992;  assert(!st.lookupReuse(0, bad, 0, r, c0)); }
  { SlotShape bad = base; bad.adaptive = true;  assert(!st.lookupReuse(0, bad, 0, r, c0)); }

  // Slot-level invalidation (e.g. failed launchTopK) invalidates only that slot.
  st.invalidateSlot(0);
  assert(!st.lookupReuse(0, base, 0, r, c0));
  assert(st.lookupReuse(1, base, 0, r, c0) && r == p1);
  st.endPassEager();

  // Fold reset bumps generation, clears hasValidSelectPass & trace counters, invalidates all slots.
  st.foldReset();
  assert(st.generation > gen1);
  assert(!st.hasValidSelectPass);
  assert(st.populatedCount() == 0);
  assert(SG80_REUSE_SELECT_CALLS == 0 && SG80_REUSE_HIT_CALLS == 0 && SG80_REUSE_FALLBACK_CALLS == 0);

  // Attempting reuse immediately after foldReset forces Select (inPass with isSelectPass == true).
  st.beginPass(PassRole::Reuse);
  assert(st.isSelectPass);
  assert(!st.lookupReuse(1, base, 0, r, c0));
  st.endPassEager();

  // Re-preparing with a different modelKey reuses device buffer (same size) and bumps generation.
  const int prevAllocs = env.allocCount;
  assert(st.prepare(base, 92, k2, size_t(384u) << 20, nullptr, env.ops()));
  assert(st.modelKey == k2);
  assert(env.allocCount == prevAllocs);  // buffer reused without churn
  assert(st.populatedCount() == 0);

  // Test global sg80ReuseFoldReset() on singleton state().
  auto& g = state();
  const uint64_t gBefore = g.generation;
  sg80ReuseFoldReset();
  assert(g.generation > gBefore);
  assert(!g.hasValidSelectPass);

  st.release(env.ops());
  assert(env.liveAllocs.empty());
}

void testFullFoldGraphReplayAndAdaptiveSlots() {
  MockCudaEnv env;
  auto& st = state();
  const int nBlocks = 48;
  const int reqSlots = requestedSlotsForBlocks(nBlocks);  // 92
  assert(reqSlots == 92);

  const SlotShape shape = makeShape(1000, 4, 128, 1000, false);
  const uint64_t mKey = computeModelKey("openbind0", nBlocks, 4, 80, false);
  assert(st.prepare(shape, reqSlots, mKey, size_t(384u) << 20, nullptr, env.ops()));

  const uint32_t mask = 0x0Bu;  // passes {0, 1, 3} select; {2, 4, 5, 6, 7, 8, 9} reuse
  const int lastPass = 9;
  const int spLimit = LF_SPARSE_GRID80_REUSE_LAST_DENSE ? lastPass : (lastPass + 1);

  bool hasSelGraph = false;
  bool hasReuseGraph = false;
  PassStats selGraphStats{};
  PassStats reuseGraphStats{};
  int selectorKernelLaunches = 0;
  int flashKernelLaunches = 0;
  int selGraphLaunches = 0;
  int reuseGraphLaunches = 0;

  auto runOnePassBody = [&](int passNum, bool isCapture) {
    // Include early blocks (0..1), eligible pairformer blocks (2..47), and MSA blocks (2..3).
    for (int k = 0; k < nBlocks; ++k) {
      for (int dir = 0; dir < 2; ++dir) {
        const std::string pre = "trunk.pairformerBlocks." + std::to_string(k) +
                                (dir == 0 ? ".pairAttention1" : ".pairAttention2");
        const int slot = parsePairformerSlot(pre.c_str());
        if (k < LF_SPARSE_GRID80_SKIP_BLOCKS) {
          assert(slot == -1);
          continue;  // dense early blocks never enter sparsegrid80
        }
        assert(slot == (k - LF_SPARSE_GRID80_SKIP_BLOCKS) * 2 + dir);
        int32_t* pIdx = nullptr;
        uint8_t* pCnt = nullptr;
        if (st.lookupReuse(slot, shape, 0, pIdx, pCnt)) {
          // Verify cached data matches last select pass (written before this reuse).
          assert(pIdx != nullptr && pCnt == nullptr);
          assert(pIdx[0] == slot * 1000 + (passNum >= 3 ? 3 : 1) || pIdx[0] == slot * 1000 + 0);
          st.recordHit();
          if (!isCapture) ++flashKernelLaunches;
        } else if (st.acquireSelect(slot, shape, 0, pIdx, pCnt)) {
          assert(pIdx != nullptr && pCnt == nullptr);
          pIdx[0] = slot * 1000 + passNum;
          st.commitSelect(slot, shape);
          if (!isCapture) {
            selectorKernelLaunches += 3;
            ++flashKernelLaunches;
          }
        } else {
          // Dense final pass or fallback: must never corrupt persistent slots.
          if (st.shouldCountFallback(slot)) st.recordFallback();
          if (!isCapture) {
            selectorKernelLaunches += 3;
            ++flashKernelLaunches;
          }
        }
      }
    }
    // MSA blocks run fresh and must never touch pairformer slots or counters.
    for (int mk = 2; mk < 4; ++mk) {
      const std::string mpre = "trunk.msaBlocks." + std::to_string(mk) + ".pairAttention1";
      const int mslot = parsePairformerSlot(mpre.c_str());
      assert(mslot == -1);
      int32_t* pIdx = nullptr;
      uint8_t* pCnt = nullptr;
      assert(!st.lookupReuse(mslot, shape, 0, pIdx, pCnt));
      assert(!st.acquireSelect(mslot, shape, 0, pIdx, pCnt));
      assert(!st.shouldCountFallback(mslot));
    }
  };

  for (int pass = 0; pass <= lastPass; ++pass) {
    const PassRole role = passRoleFor(pass, spLimit, mask, st.hasValidSelectPass);
    if (pass == 0) {
      assert(role == PassRole::Select);
      st.beginPass(role);
      runOnePassBody(pass, false);
      st.endPassEager();
      assert(st.hasValidSelectPass);
      continue;
    }
    if (role == PassRole::Dense) {
      st.beginPass(PassRole::Dense);
      assert(st.forceDensePass && !st.inPass);
      // Verify dense pass leaves every cached slot untouched.
      assert(st.populatedCount() == 92);
      st.endPassEager();
      continue;
    }
    const bool useReuse = (role == PassRole::Reuse);
    bool& activeGraph = useReuse ? hasReuseGraph : hasSelGraph;
    PassStats& activeStats = useReuse ? reuseGraphStats : selGraphStats;
    const int rem = remainingRolePasses(pass, spLimit, mask, role, st.hasValidSelectPass);
    if (!activeGraph && rem <= 1) {
      st.beginPass(role);
      runOnePassBody(pass, false);
      st.endPassEager();
      continue;
    }
    if (!activeGraph) {
      st.beginPass(role);
      runOnePassBody(pass, true);
      activeStats = st.endPassCaptured();
      activeGraph = true;
    }
    // Simulated cudaGraphLaunch replay.
    st.recordGraphLaunch(activeStats, role);
    if (useReuse) {
      ++reuseGraphLaunches;
      flashKernelLaunches += 92;
    } else {
      ++selGraphLaunches;
      selectorKernelLaunches += 3 * 92;
      flashKernelLaunches += 92;
    }
  }

  // Post-trunk confidence head MUST never touch or corrupt slots (even before release).
  {
    const int cSlot = parsePairformerSlot("confidence.blocks.2.pairAttention1");
    assert(cSlot == -1);
    int32_t* pIdx = nullptr;
    uint8_t* pCnt = nullptr;
    assert(!st.lookupReuse(cSlot, shape, 0, pIdx, pCnt));
    assert(!st.acquireSelect(cSlot, shape, 0, pIdx, pCnt));
  }

  assert(hasSelGraph && hasReuseGraph);
  assert(selGraphLaunches == 2);    // passes 1, 3
#if LF_SPARSE_GRID80_REUSE_LAST_DENSE
  assert(reuseGraphLaunches == 6);  // passes 2, 4, 5, 6, 7, 8 (pass 9 dense)
  assert(SG80_REUSE_SELECT_CALLS == 3u * 92u);
  assert(SG80_REUSE_HIT_CALLS == 6u * 92u);
  assert(SG80_REUSE_FALLBACK_CALLS == 0u);
  assert(selectorKernelLaunches == 3 * 3 * 92);
  assert(flashKernelLaunches == 9 * 92);
#else
  assert(reuseGraphLaunches == 7);  // passes 2, 4, 5, 6, 7, 8, 9
  assert(SG80_REUSE_SELECT_CALLS == 3u * 92u);
  assert(SG80_REUSE_HIT_CALLS == 7u * 92u);
  assert(SG80_REUSE_FALLBACK_CALLS == 0u);
  assert(selectorKernelLaunches == 3 * 3 * 92);
  assert(flashKernelLaunches == 10 * 92);
#endif

  st.release(env.ops());
  assert(env.liveAllocs.empty());

  // Also verify Adaptive-K caches BOTH BlkIdx and BlkCnt in disjoint 256B-aligned regions.
  const SlotShape adaptShape = makeShape(1000, 4, 256, 1000, true);
  assert(st.prepare(adaptShape, 8, computeModelKey("protenix2", 6, 4, 80, true),
                    size_t(384u) << 20, nullptr, env.ops()));
  st.beginPass(PassRole::Select);
  int32_t* aIdx0 = nullptr;
  uint8_t* aCnt0 = nullptr;
  int32_t* aIdx1 = nullptr;
  uint8_t* aCnt1 = nullptr;
  assert(st.acquireSelect(0, adaptShape, 0, aIdx0, aCnt0) && aIdx0 && aCnt0);
  assert((reinterpret_cast<uintptr_t>(aIdx0) % SLOT_ALIGN) == 0u);
  assert((reinterpret_cast<uintptr_t>(aCnt0) % SLOT_ALIGN) == 0u);
  assert(reinterpret_cast<uint8_t*>(aCnt0) >= reinterpret_cast<uint8_t*>(aIdx0) + st.geom.blkIdxBytes);
  aIdx0[0] = 77;
  aCnt0[0] = 24;
  st.commitSelect(0, adaptShape);

  assert(st.acquireSelect(1, adaptShape, 0, aIdx1, aCnt1) && aIdx1 && aCnt1);
  assert(reinterpret_cast<uint8_t*>(aIdx1) >= aCnt0 + st.geom.blkCntBytes);
  aIdx1[0] = 88;
  aCnt1[0] = 16;
  st.commitSelect(1, adaptShape);
  st.endPassEager();

  st.beginPass(PassRole::Reuse);
  int32_t* rIdx = nullptr;
  uint8_t* rCnt = nullptr;
  assert(st.lookupReuse(0, adaptShape, 0, rIdx, rCnt) && rIdx[0] == 77 && rCnt[0] == 24);
  assert(st.lookupReuse(1, adaptShape, 0, rIdx, rCnt) && rIdx[0] == 88 && rCnt[0] == 16);
  st.endPassEager();

  st.release(env.ops());
  assert(env.liveAllocs.empty());
}

void testForgetHooksAndMultiDeviceTeardown() {
  MockCudaEnv env;
  State st{};
  std::vector<std::function<void()>> forgetHooks;

  const SlotShape shape = makeShape(1000, 4, 128, 1000, false);
  const uint64_t mKey = computeModelKey("rf3", 48, 4, 80, false);

  // 1. Allocate on device 0, switch to device 1, run FORGET_HOOKS -> frees on device 0 and restores device 1!
  env.curDevice = 0;
  assert(st.prepare(shape, 92, mKey, size_t(384u) << 20, nullptr, env.ops()));
  assert(st.allocDevice == 0 && env.liveAllocs.size() == 1);

  forgetHooks.push_back([&]() { st.release(env.ops()); });

  env.curDevice = 1;
  for (auto& hook : forgetHooks) hook();

  assert(!st.enabled && st.buf == nullptr && st.allocDevice == -1);
  assert(env.liveAllocs.empty());
  assert(env.wrongDeviceFreeCount == 0);
  assert(env.lastFreeDevice == 0);
  assert(env.curDevice == 1);  // caller's device restored!

  // 2. Allocate on device 1, then switch to device 2 and re-prepare -> frees device 1 buf on device 1, allocates on device 2!
  assert(st.prepare(shape, 92, mKey, size_t(384u) << 20, nullptr, env.ops()));
  assert(st.allocDevice == 1 && env.liveAllocs.size() == 1);

  env.curDevice = 2;
  assert(st.prepare(shape, 92, mKey, size_t(384u) << 20, nullptr, env.ops()));
  assert(st.allocDevice == 2 && env.liveAllocs.size() == 1);
  assert(env.wrongDeviceFreeCount == 0);
  assert(env.lastFreeDevice == 1);
  assert(env.curDevice == 2);

  // 3. Simulated --serve exception unwinding cleans up via noexcept RAII guard.
  bool guardRan = false;
  try {
    struct MockGuard {
      State& s;
      MockCudaEnv& e;
      bool& ran;
      ~MockGuard() noexcept {
        ran = true;
        s.release(e.ops());
      }
    } guard{st, env, guardRan};
    st.beginPass(PassRole::Select);
    throw std::runtime_error("simulated serve job error");
  } catch (const std::runtime_error&) {
    // Expected.
  }
  assert(guardRan);
  assert(!st.enabled && !st.inPass && st.buf == nullptr);
  assert(env.liveAllocs.empty());
  assert(env.wrongDeviceFreeCount == 0);
}

}  // namespace

int main() {
  testSlotKeyParsing();
  testPassBitmaskAndSchedules();
  testVramGeometryAndBudgetCap();
  testRowChunkingSafety();
  testCaptureTimeAllocationRefusal();
  testFoldResetAndShapeModelInvalidation();
  testFullFoldGraphReplayAndAdaptiveSlots();
  testForgetHooksAndMultiDeviceTeardown();
  std::printf("test_sg80_reuse: ALL PASSED (ENV=%d, LAST_DENSE=%d)\n",
              LF_SPARSE_GRID80_REUSE_ENV, LF_SPARSE_GRID80_REUSE_LAST_DENSE);
  return 0;
}
