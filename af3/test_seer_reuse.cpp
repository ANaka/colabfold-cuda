// Standalone host unit test for Multi-Pass Seer Sparse Mask Reuse (af3/src/seer_reuse.h).
// Build & run:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iaf3/src -DLF_FL_SEER_REUSE=1 -DLF_FL_SEER_REUSE_ENV=0 af3/test_seer_reuse.cpp -o /tmp/test_seer_reuse_noenv && /tmp/test_seer_reuse_noenv
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iaf3/src -DLF_FL_SEER_REUSE=1 -DLF_FL_SEER_REUSE_ENV=1 af3/test_seer_reuse.cpp -o /tmp/test_seer_reuse_env && /tmp/test_seer_reuse_env
#include "seer_reuse.h"

#include <cassert>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace seer_reuse;

struct SimJobFailure : std::runtime_error {
  int code;
  explicit SimJobFailure(const std::string& msg, int c = 1) : std::runtime_error(msg), code(c) {}
};

// Compile-time noexcept verification of core schedule/teardown APIs.
static_assert(noexcept(parsePassMaskStr(nullptr, 0x23u)), "parsePassMaskStr must be noexcept");
static_assert(noexcept(passMask()), "passMask must be noexcept");
static_assert(noexcept(passRoleFor(0, 9, 0x23u, false)), "passRoleFor must be noexcept");
static_assert(noexcept(hasAnyReusePass(9, 0x23u)), "hasAnyReusePass must be noexcept");
static_assert(noexcept(remainingRolePasses(1, 9, 0x23u, PassRole::Select, true)), "remainingRolePasses must be noexcept");
static_assert(noexcept(slotBytesFor(1024, 4)), "slotBytesFor must be noexcept");
static_assert(noexcept(totalBytesFor(92, 1024, 4)), "totalBytesFor must be noexcept");
static_assert(noexcept(computeMaxSlots(SlotCountSpec{})), "computeMaxSlots must be noexcept");
static_assert(noexcept(std::declval<State&>().clearState()), "State::clearState must be noexcept");
static_assert(noexcept(std::declval<State&>().invalidate()), "State::invalidate must be noexcept");
static_assert(noexcept(std::declval<State&>().beginPass(PassRole::Select)), "State::beginPass must be noexcept");
static_assert(noexcept(std::declval<const State&>().wantProducerMeans()), "wantProducerMeans must be noexcept");

void testPassScheduleAndEnv() {
  // Default mask must be 0x23 (select on passes {0, 1, 5}; reuse on {2, 3, 4, 6, 7, 8}).
  assert(LF_FL_SEER_REUSE_MASK == 0x23u);

  // parsePassMaskStr coverage: hex, decimal, whitespace, malformed, negative, empty.
  assert(parsePassMaskStr(nullptr, 0x23u) == 0x23u);
  assert(parsePassMaskStr("", 0x23u) == 0x23u);
  assert(parsePassMaskStr("   ", 0x23u) == 0x23u);
  assert(parsePassMaskStr("0x23", 0x1u) == 0x23u);
  assert(parsePassMaskStr("  0X11  ", 0x23u) == 0x11u);
  assert(parsePassMaskStr("35", 0x1u) == 0x23u);
  assert(parsePassMaskStr("0", 0x23u) == 0u);
  assert(parsePassMaskStr("-1", 0x23u) == 0x23u);
  assert(parsePassMaskStr("0x23junk", 0x15u) == 0x15u);

  // Env toggle behavior: ENV=0 ignores getenv; ENV=1 reads LF_FL_SEER_REUSE_MASK.
  assert(::setenv("LF_FL_SEER_REUSE_MASK", "0x11", 1) == 0);
#if LF_FL_SEER_REUSE_ENV != 0
  assert(passMask() == 0x11u);
  assert(::setenv("LF_FL_SEER_REUSE_MASK", "0x23", 1) == 0);
  assert(passMask() == 0x23u);
#else
  assert(passMask() == 0x23u);
#endif
  ::unsetenv("LF_FL_SEER_REUSE_MASK");
  assert(passMask() == 0x23u);

  // --recycles=9 (10 passes: 0..8 sparse, 9 dense) with mask 0x23.
  constexpr uint32_t M = 0x23u;
  assert(hasAnyReusePass(9, M));
  const PassRole expected10[10] = {
      PassRole::Select,  // 0
      PassRole::Select,  // 1
      PassRole::Reuse,   // 2
      PassRole::Reuse,   // 3
      PassRole::Reuse,   // 4
      PassRole::Select,  // 5
      PassRole::Reuse,   // 6
      PassRole::Reuse,   // 7
      PassRole::Reuse,   // 8
      PassRole::Dense,   // 9 (lastPass)
  };
  bool valid = false;
  for (int p = 0; p <= 9; ++p) {
    const PassRole r = passRoleFor(p, 9, M, valid);
    assert(r == expected10[p]);
    if (r == PassRole::Select) valid = true;
  }
  assert(remainingRolePasses(1, 9, M, PassRole::Select, true) == 2);  // passes 1, 5
  assert(remainingRolePasses(2, 9, M, PassRole::Reuse, true) == 6);   // passes 2, 3, 4, 6, 7, 8
  assert(remainingRolePasses(5, 9, M, PassRole::Select, true) == 1);  // pass 5 only
  assert(remainingRolePasses(6, 9, M, PassRole::Reuse, true) == 3);   // passes 6, 7, 8

  // --recycles=3 (4 passes: 0..2 sparse, 3 dense) with mask 0x23.
  assert(hasAnyReusePass(3, M));
  assert(passRoleFor(0, 3, M, false) == PassRole::Select);
  assert(passRoleFor(1, 3, M, true) == PassRole::Select);
  assert(passRoleFor(2, 3, M, true) == PassRole::Reuse);
  assert(passRoleFor(3, 3, M, true) == PassRole::Dense);
  assert(remainingRolePasses(1, 3, M, PassRole::Select, true) == 1);  // skip capture
  assert(remainingRolePasses(2, 3, M, PassRole::Reuse, true) == 1);   // skip capture

  // --recycles=0, 1, 2 with mask 0x23: zero reuse passes -> zero allocation needed.
  assert(!hasAnyReusePass(0, M));
  assert(!hasAnyReusePass(1, M));
  assert(!hasAnyReusePass(2, M));

  // Mask 0x00 disables reuse; all sparse passes select.
  assert(!hasAnyReusePass(9, 0u));
  for (int p = 0; p < 9; ++p) assert(passRoleFor(p, 9, 0u, true) == PassRole::Select);

  // Mask 0x22 (bit 0 unset): pass 0 STILL forced to Select.
  assert(passRoleFor(0, 9, 0x22u, false) == PassRole::Select);
  assert(passRoleFor(0, 9, 0x22u, true) == PassRole::Select);
  assert(passRoleFor(1, 9, 0x22u, true) == PassRole::Select);
  assert(passRoleFor(2, 9, 0x22u, true) == PassRole::Reuse);

  // Mask 0x01: pass 0 selects, passes 1..8 reuse.
  assert(hasAnyReusePass(9, 0x01u));
  assert(remainingRolePasses(1, 9, 0x01u, PassRole::Reuse, true) == 8);

  // Forced re-select after pvRedo / mid-trunk invalidation on pass 3 (where bit 3 of 0x23 is 0!).
  assert(passRoleFor(3, 9, M, /*hasValidSelection=*/false) == PassRole::Select);
  assert(remainingRolePasses(3, 9, M, PassRole::Select, false) == 2);  // passes 3, 5
  assert(remainingRolePasses(3, 9, M, PassRole::Reuse, false) == 4);   // passes 4, 6, 7, 8
}

void testSlotGeometryAndCounts() {
  // C=128 models (OpenBind-0, Boltz-2, RoseTTAFold-3): 48 blocks, skipB=2, whereMask=1 -> 92 slots.
  {
    SlotCountSpec s{};
    s.nPairformerBlocks = 48;
    s.nMsaBlocks = 4;
    s.nTemplateBlocks = 2;
    s.numTemplates = 4;
    s.skipB = 2;
    s.whereMask = 1;
    s.isC128 = true;
    assert(computeMaxSlots(s) == 92);

    // Extended LF_FL_SP_WHERE=15 (late PB + early PB + MSA + templates): 2*46 + 2*2 + 2*4 + 2*2*4 = 120.
    s.whereMask = 15;
    assert(computeMaxSlots(s) == 120);
  }
  // Wide Protenix-2: 48 blocks, skipB=2, H=8 -> 92 slots.
  {
    SlotCountSpec s{};
    s.nPairformerBlocks = 48;
    s.skipB = 2;
    s.widePair = true;
    assert(computeMaxSlots(s) == 92);
  }
  // Wide Mol-1: 40 pairformer blocks + 4 MSA blocks -> 76 + 8 = 84 slots.
  {
    SlotCountSpec s{};
    s.nPairformerBlocks = 40;
    s.nMsaBlocks = 4;
    s.skipB = 2;
    s.widePair = true;
    s.wideMsa = true;
    assert(computeMaxSlots(s) == 84);
  }
  // D=64 Chai-1: 48 blocks, skipB=2, H=4 -> 92 slots.
  {
    SlotCountSpec s{};
    s.nPairformerBlocks = 48;
    s.skipB = 2;
    s.widePair = true;
    assert(computeMaxSlots(s) == 92);
  }

  // Exact byte sizing & 64-byte alignment across shapes.
  for (int n : {900, 961, 1024, 1400, 2048, 4096}) {
    for (int h : {4, 8, 10, 12, 14, 16}) {
      const size_t rg4 = static_cast<size_t>((n + 3) / 4);
      const size_t sb = slotBytesFor(n, h);
      assert(sb == 64u + rg4 * static_cast<size_t>(h) * 64u * 8u);
      assert((sb % 64u) == 0u);
      assert(totalBytesFor(92, n, h) == 92u * sb);
    }
  }
  // Invalid / overflow inputs return 0 cleanly.
  assert(slotBytesFor(0, 4) == 0u);
  assert(slotBytesFor(4097, 4) == 0u);
  assert(slotBytesFor(1024, 0) == 0u);
  assert(slotBytesFor(1024, 17) == 0u);
  assert(totalBytesFor(0, 1024, 4) == 0u);
  assert(totalBytesFor(-5, 1024, 4) == 0u);
}

void testSlotIndexingAndBounds() {
  constexpr int MAX_SLOTS = 8;
  constexpr int N = 1024;
  constexpr int H = 4;
  const size_t bytes = totalBytesFor(MAX_SLOTS, N, H);
  std::vector<uint32_t> backing(bytes / sizeof(uint32_t), 0u);

  State st{};
  st.bindBuffer(backing.data(), MAX_SLOTS, N, H, bytes);
  assert(st.enabled);
  assert(st.slotPtr(-1) == nullptr);
  assert(st.slotPtr(MAX_SLOTS) == nullptr);
  for (int s = 0; s < MAX_SLOTS; ++s) {
    uint32_t* p = st.slotPtr(s);
    assert(p != nullptr);
    assert(p == backing.data() + static_cast<size_t>(s) * st.slotWords);
    if (s > 0) {
      assert(p == st.slotPtr(s - 1) + st.slotWords);
    }
  }

  // Overflow beyond maxSlots fails cleanly with pendingError.
  st.beginPass(PassRole::Select);
  for (int s = 0; s < MAX_SLOTS; ++s) {
    assert(st.acquireSlot() == s);
    st.recordSelect(s, SlotKind::C128_8_Mean, H, N, false, true);
  }
  assert(st.acquireSlot() == -1);
  assert(!st.pendingError.empty());
  assert(!st.endPass());

  // Clean select pass locking expectedSlots = 6 (< maxSlots = 8).
  st.beginPass(PassRole::Select);
  for (int s = 0; s < 6; ++s) {
    assert(st.acquireSlot() == s);
    st.recordSelect(s, SlotKind::C128_8_Mean, H, N, false, true);
  }
  assert(st.endPass());
  assert(st.expectedSlots == 6);
  assert(st.hasValidSelection);

  // Reuse pass attempting a 7th slot (exceeding expectedSlots) fails cleanly!
  st.beginPass(PassRole::Reuse);
  for (int s = 0; s < 6; ++s) {
    assert(st.acquireSlot() == s);
    uint32_t* out = nullptr;
    bool spJ = false;
    assert(st.lookupReuse(s, SlotKind::C128_8_Mean, H, N, out, spJ) == 1);
    assert(out == st.slotPtr(s));
  }
  assert(st.acquireSlot() == -1);
  assert(!st.pendingError.empty());
  assert(!st.endPass());

  // Reuse pass with fewer slots than expectedSlots fails at endPass()!
  st.beginPass(PassRole::Reuse);
  for (int s = 0; s < 5; ++s) {
    assert(st.acquireSlot() == s);
  }
  assert(!st.endPass());
  assert(!st.pendingError.empty());

  // Metadata mismatch (wrong kind, heads, or rows) fails cleanly at lookupReuse()!
  st.beginPass(PassRole::Reuse);
  assert(st.acquireSlot() == 0);
  uint32_t* out = nullptr;
  bool spJ = false;
  assert(st.lookupReuse(0, SlotKind::C128_16, H, N, out, spJ) == -1);
  assert(!st.pendingError.empty());

  st.beginPass(PassRole::Reuse);
  assert(st.acquireSlot() == 0);
  assert(st.lookupReuse(0, SlotKind::C128_8_Mean, 8, N, out, spJ) == -1);
  assert(!st.pendingError.empty());

  st.beginPass(PassRole::Reuse);
  assert(st.acquireSlot() == 0);
  assert(st.lookupReuse(0, SlotKind::C128_8_Mean, H, N + 4, out, spJ) == -1);
  assert(!st.pendingError.empty());
}

// Simulate a full 10-pass (--recycles=9) two-graph execution verifying exact slot bijection,
// zero selector launches on reuse passes, skipped qMean/kMean HBM writes on reuse passes,
// pass-5 in-place mask refresh read by passes 6..8, mixed dense + fail-closed slots, and
// post-invalidation forced re-select.
void testTwoGraph10PassAnd4PassSimulation() {
  constexpr int N = 1024;
  constexpr int H = 4;
  constexpr int SLOTS = 92;
  constexpr uint32_t MASK = 0x23u;
  const size_t bytes = totalBytesFor(SLOTS, N, H);
  std::vector<uint32_t> deviceMem(bytes / sizeof(uint32_t), 0u);

  // Represent a captured CUDA graph as a list of GPU ops baked at capture time.
  struct BakedOp {
    bool isProducerMeans;
    bool isSelector;
    int slot;
    uint32_t* maskPtr;  // null => dense
    bool spJoint;
  };

  auto runSchedule = [&](int lastPass, bool allowGraphs, bool triggerInvalidateAtPass3) {
    State st{};
    st.bindBuffer(deviceMem.data(), SLOTS, N, H, bytes);
    const int flSpLimit = lastPass;

    std::vector<BakedOp> selGraph;
    std::vector<BakedOp> reuseGraph;
    bool hasSelGraph = false;
    bool hasReuseGraph = false;

    int totalSelectorLaunches = 0;
    int totalMeanWrites = 0;
    int totalConsumerSparse = 0;
    int totalConsumerDense = 0;
    int selGraphCaptures = 0;
    int reuseGraphCaptures = 0;
    uint32_t currentEpoch = 100u;

    // Track last mask epoch written to each slot so consumers can assert exact mask identity.
    std::vector<uint32_t> expectedSlotEpoch(SLOTS, 0u);
    int lastSelectPass = -1;

    auto executeBaked = [&](const std::vector<BakedOp>& ops, int passId) {
      for (const auto& op : ops) {
        if (op.isProducerMeans) {
          ++totalMeanWrites;
        } else if (op.isSelector) {
          ++totalSelectorLaunches;
          // Slot 7 simulates a fail-closed all-ones mask (e.g., NaN/Inf on select pass).
          const uint32_t payload = (op.slot == 7) ? 0xffffffffu : (currentEpoch * 1000u + static_cast<uint32_t>(op.slot));
          op.maskPtr[0] = 3u;
          op.maskPtr[16] = payload;
          expectedSlotEpoch[static_cast<size_t>(op.slot)] = payload;
        } else {
          if (op.maskPtr) {
            ++totalConsumerSparse;
            // Verify consumer sees the EXACT mask written by the most recent select pass!
            assert(op.maskPtr == st.slotPtr(op.slot));
            assert(op.maskPtr[0] == 3u);
            assert(op.maskPtr[16] == expectedSlotEpoch[static_cast<size_t>(op.slot)]);
            assert(op.spJoint == ((op.slot % 3) == 0));
            if (op.slot == 7) assert(op.maskPtr[16] == 0xffffffffu);
            (void)passId;
          } else {
            ++totalConsumerDense;
          }
        }
      }
    };

    auto recordPass = [&](int passId, std::vector<BakedOp>& ops) {
      ops.clear();
      for (int s = 0; s < SLOTS; ++s) {
        // Producer phase (tout90 / goutggin90): skips qMean/kMean writes on reuse pass!
        // Simulate slot 13 having seerReady=false even on select pass (e.g., unfused gin90).
        const bool slotHasProducer = (s != 13);
        const bool wroteMeans = slotHasProducer && st.wantProducerMeans();
        if (wroteMeans) ops.push_back({true, false, s, nullptr, false});

        // Consumer/selector phase (flash90.cuh):
        if (st.active()) {
          const int slot = st.acquireSlot();
          assert(slot == s);
          const bool spJ = (s % 3) == 0;
          if (st.isSelectPass()) {
            uint32_t* sBuf = st.slotPtr(slot);
            assert(sBuf != nullptr);
            const bool ran = wroteMeans;  // seerReady
            st.recordSelect(slot, SlotKind::C128_16, H, N, spJ, ran);
            if (ran) {
              ops.push_back({false, true, slot, sBuf, spJ});
              ops.push_back({false, false, slot, sBuf, spJ});
            } else {
              ops.push_back({false, false, slot, nullptr, false});
            }
          } else {
            uint32_t* sBuf = nullptr;
            bool outSpJ = false;
            const int rc = st.lookupReuse(slot, SlotKind::C128_16, H, N, sBuf, outSpJ);
            assert(rc >= 0);
            if (rc > 0) {
              assert(outSpJ == spJ);
              ops.push_back({false, false, slot, sBuf, outSpJ});
            } else {
              assert(s == 13);  // dense slot on select pass stays dense on reuse pass!
              ops.push_back({false, false, slot, nullptr, false});
            }
          }
        } else {
          // Dense pass (lastPass): no selector, dense consumer.
          ops.push_back({false, false, s, nullptr, false});
        }
      }
      assert(st.endPass());
      (void)passId;
    };

    for (int pass = 0; pass <= lastPass; ++pass) {
      if (triggerInvalidateAtPass3 && pass == 3) {
        hasSelGraph = false;
        hasReuseGraph = false;
        selGraph.clear();
        reuseGraph.clear();
        st.invalidate();
      }
      const bool wantSp = pass < flSpLimit;
      if (!wantSp) {
        hasSelGraph = false;
        hasReuseGraph = false;
      }
      const PassRole role = wantSp
          ? passRoleFor(pass, flSpLimit, MASK, st.hasValidSelection)
          : PassRole::Dense;
      const int rem = wantSp ? remainingRolePasses(pass, flSpLimit, MASK, role, st.hasValidSelection) : 0;

      if (role == PassRole::Select) {
        ++currentEpoch;
        lastSelectPass = pass;
      }

      if (pass == 0 || !allowGraphs || !wantSp ||
          (!(role == PassRole::Reuse ? hasReuseGraph : hasSelGraph) && rem <= 1)) {
        st.beginPass(role);
        std::vector<BakedOp> eagerOps;
        recordPass(pass, eagerOps);
        executeBaked(eagerOps, pass);
      } else if (role == PassRole::Select) {
        if (!hasSelGraph) {
          st.beginPass(role);
          recordPass(pass, selGraph);
          hasSelGraph = true;
          ++selGraphCaptures;
        }
        executeBaked(selGraph, pass);
      } else {
        if (!hasReuseGraph) {
          st.beginPass(role);
          recordPass(pass, reuseGraph);
          hasReuseGraph = true;
          ++reuseGraphCaptures;
        }
        executeBaked(reuseGraph, pass);
      }
    }

    assert(lastSelectPass >= 0);
    return std::tuple<int, int, int, int, int, int>{
        totalSelectorLaunches, totalMeanWrites, totalConsumerSparse,
        totalConsumerDense, selGraphCaptures, reuseGraphCaptures};
  };

  // Case A: --recycles=9 (10-pass), graph capture ON.
  // 91 populated slots + 1 dense slot (slot 13) per sparse pass; 92 dense on pass 9.
  // Select passes: {0, 1, 5} => 3 * 91 = 273 selector launches & mean writes!
  // Reuse passes: {2, 3, 4, 6, 7, 8} => 0 selector launches, 0 mean writes!
  // Graphs captured: 1 select graph (pass 1, replayed pass 5), 1 reuse graph (pass 2, replayed 3,4,6,7,8)!
  {
    auto [sel, means, spCons, dCons, capSel, capReuse] = runSchedule(9, true, false);
    assert(sel == 3 * 91);
    assert(means == 3 * 91 + 91);  // 3 select passes + pass 9 dense (wantProducerMeans()==true on dense!)
    assert(spCons == 9 * 91);
    assert(dCons == 9 * 1 + 92);   // slot 13 dense on 9 sparse passes + all 92 on pass 9
    assert(capSel == 1);
    assert(capReuse == 1);
  }

  // Case B: --recycles=9 (10-pass), eager only (t.native Protenix-2 / graphRefused).
  {
    auto [sel, means, spCons, dCons, capSel, capReuse] = runSchedule(9, false, false);
    assert(sel == 3 * 91);
    assert(spCons == 9 * 91);
    assert(dCons == 9 * 1 + 92);
    assert(capSel == 0);
    assert(capReuse == 0);
    (void)means;
  }

  // Case C: --recycles=3 (4-pass), graph capture ON.
  // Passes 0, 1 select; pass 2 reuses; pass 3 dense.
  // Neither pass 1 nor pass 2 should waste time capturing a 1-use graph!
  {
    auto [sel, means, spCons, dCons, capSel, capReuse] = runSchedule(3, true, false);
    assert(sel == 2 * 91);
    assert(spCons == 3 * 91);
    assert(dCons == 3 * 1 + 92);
    assert(capSel == 0);
    assert(capReuse == 0);
    (void)means;
  }

  // Case D: --recycles=9 with mid-trunk invalidation before pass 3 (simulating pvRedo / adapt flip).
  // Passes {0, 1, 3 (forced!), 5} select (4 select passes); {2, 4, 6, 7, 8} reuse!
  {
    auto [sel, means, spCons, dCons, capSel, capReuse] = runSchedule(9, true, true);
    assert(sel == 4 * 91);
    assert(spCons == 9 * 91);
    assert(capSel == 2);    // pass 1 (invalidated at 3), then re-captured at pass 3 (replayed pass 5)
    assert(capReuse == 2);  // pass 2 (invalidated at 3), then re-captured at pass 4 (replayed 6, 7, 8)
    (void)means;
    (void)dCons;
  }
}

// Verify multi-head stacks (Mol-1 MSA H=14 + Pairformer H=10) share one slot pool safely
// and chunked jobs (0 unchunked slots on pass 0) remain safe across passes.
void testMultiStackAndChunkedFallback() {
  constexpr int N = 1200;
  constexpr int MAX_H = 14;
  constexpr int SLOTS = 84;  // 8 MSA + 76 Pairformer
  const size_t bytes = totalBytesFor(SLOTS, N, MAX_H);
  std::vector<uint32_t> mem(bytes / sizeof(uint32_t), 0u);

  State st{};
  st.bindBuffer(mem.data(), SLOTS, N, MAX_H, bytes);

  // Pass 0 Select: 8 MSA slots (H=14) followed by 76 Pairformer slots (H=10).
  st.beginPass(PassRole::Select);
  for (int i = 0; i < 8; ++i) {
    const int s = st.acquireSlot();
    assert(s == i);
    st.recordSelect(s, SlotKind::Wide_8, 14, N, false, true);
  }
  for (int i = 0; i < 76; ++i) {
    const int s = st.acquireSlot();
    assert(s == 8 + i);
    st.recordSelect(s, SlotKind::Wide_8, 10, N, false, true);
  }
  assert(st.endPass());
  assert(st.expectedSlots == 84);

  // Pass 2 Reuse: exact bijection with per-slot head validation.
  st.beginPass(PassRole::Reuse);
  for (int i = 0; i < 84; ++i) {
    const int s = st.acquireSlot();
    const int h = (i < 8) ? 14 : 10;
    uint32_t* ptr = nullptr;
    bool spJ = false;
    assert(st.lookupReuse(s, SlotKind::Wide_8, h, N, ptr, spJ) == 1);
    assert(ptr == st.slotPtr(i));
  }
  assert(st.endPass());

  // Chunked job: pass 0 takes 0 unchunked slots -> expectedSlots == 0 -> no corruption on pass 1+.
  st.invalidate();
  st.beginPass(PassRole::Select);
  assert(st.endPass());
  assert(st.expectedSlots == 0);
  st.beginPass(PassRole::Dense);
  assert(!st.active());
  assert(st.wantProducerMeans());
}

// Verify FORGET_HOOKS, noexcept RAII unwinding, and --serve OOM -> lfFailJob propagation.
void testForgetHooksRaiiAndServeOom() {
  std::vector<std::function<void()>> forgetHooks;
  int allocCount = 0;
  int freeCount = 0;
  int graphDestroyCount = 0;
  bool failNextAlloc = false;

  struct FakeGraph { int id = 0; };

  auto simAlloc = [&](size_t bytes) -> uint32_t* {
    if (failNextAlloc) {
      throw SimJobFailure("seer reuse: simulated OOM allocating " + std::to_string(bytes) + " B");
    }
    ++allocCount;
    return new uint32_t[bytes / sizeof(uint32_t)]();
  };
  auto simFree = [&](uint32_t* p) noexcept {
    if (p) {
      ++freeCount;
      delete[] p;
    }
  };
  auto release = [&]() noexcept {
    auto& st = state();
    if (st.slotBase) {
      simFree(st.slotBase);
    }
    st.clearState();
  };
  forgetHooks.push_back([&] { release(); });

  // Job 1 (under --serve): OOM during pre-allocation propagates SimJobFailure cleanly,
  // RAII guard unwinds noexcept, server stays alive for Job 2!
  failNextAlloc = true;
  bool caughtOom = false;
  try {
    FakeGraph* gSel = new FakeGraph{1};
    FakeGraph* gReuse = new FakeGraph{2};
    auto guard = makeScopeExit([&]() {
      if (gSel) { ++graphDestroyCount; delete gSel; gSel = nullptr; }
      if (gReuse) { ++graphDestroyCount; delete gReuse; gReuse = nullptr; }
      release();
    });
    const size_t bytes = totalBytesFor(92, 1024, 4);
    uint32_t* buf = simAlloc(bytes);
    state().bindBuffer(buf, 92, 1024, 4, bytes);
  } catch (const SimJobFailure& e) {
    caughtOom = std::string(e.what()).find("simulated OOM") != std::string::npos;
  }
  assert(caughtOom);
  assert(allocCount == 0);
  assert(freeCount == 0);
  assert(graphDestroyCount == 2);
  assert(!state().enabled && state().slotBase == nullptr);

  // Job 2 (under --serve): succeeds allocation, throws mid-pass on slot mismatch;
  // noexcept guard MUST clean up graphs + buffer even if a nested cleanup throws!
  failNextAlloc = false;
  bool caughtMismatch = false;
  try {
    FakeGraph* gSel = new FakeGraph{3};
    FakeGraph* gReuse = new FakeGraph{4};
    auto guard = makeScopeExit([&]() {
      if (gSel) { ++graphDestroyCount; delete gSel; gSel = nullptr; }
      if (gReuse) { ++graphDestroyCount; delete gReuse; gReuse = nullptr; }
      release();
      throw std::runtime_error("must be swallowed by noexcept ScopeExit");
    });
    const size_t bytes = totalBytesFor(4, 960, 4);
    uint32_t* buf = simAlloc(bytes);
    state().bindBuffer(buf, 4, 960, 4, bytes);
    state().beginPass(PassRole::Select);
    for (int s = 0; s < 5; ++s) {
      if (state().acquireSlot() < 0) {
        throw SimJobFailure(state().pendingError);
      }
    }
  } catch (const SimJobFailure& e) {
    caughtMismatch = std::string(e.what()).find("out of bounds") != std::string::npos;
  }
  assert(caughtMismatch);
  assert(allocCount == 1);
  assert(freeCount == 1);
  assert(graphDestroyCount == 4);
  assert(!state().enabled && state().slotBase == nullptr);

  // Job 3: FORGET_HOOKS cleans up any resident buffer cleanly.
  {
    const size_t bytes = totalBytesFor(4, 960, 4);
    uint32_t* buf = simAlloc(bytes);
    state().bindBuffer(buf, 4, 960, 4, bytes);
    assert(state().enabled);
    for (auto& hook : forgetHooks) hook();
    assert(!state().enabled && state().slotBase == nullptr);
    assert(allocCount == 2 && freeCount == 2);
  }
}

}  // namespace

int main() {
  testPassScheduleAndEnv();
  testSlotGeometryAndCounts();
  testSlotIndexingAndBounds();
  testTwoGraph10PassAnd4PassSimulation();
  testMultiStackAndChunkedFallback();
  testForgetHooksRaiiAndServeOom();
  std::printf("test_seer_reuse (ENV=%d): ALL PASSED\n", LF_FL_SEER_REUSE_ENV);
  return 0;
}
