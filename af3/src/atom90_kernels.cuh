// atom90_kernels.cuh - the Hopper atom-block kernels (atomffn90ln.cuh + atomffn90t.cuh) and the selectors that hand their
// instances to the driver (atom90_api.h). PRIVATE to the unit that compiles the kernels: af3/src/atom90_tu.cu for cf-af3,
// whose af3.cu says LF_ATOM90_TU_SPLIT and never sees this file; a port that builds as one unit (bioemu2, rfd4p, the grad tests)
// gets it through atom90_host.cuh, as it got atomffn90ln.cuh before.
#pragma once
#include "atom90_api.h"
#include "atomffn90ln.cuh"

namespace affn90 {
namespace {
// (the Ffn kernels' shared memory by <UP, HAS_TR2>, as the driver had it)
constexpr int SM0_0 = SX_B + 4 * STG_B + 256, SM0_1 = SM0_0 + SX_B;
constexpr int SM1_0 = SX_B + 3 * (STG_B + 16384) + 256, SM1_1 = SM1_0 + SX_B;
// An instance, with its attributes set the first time it is asked for (a process-wide flag, as the driver's were). A
// failure goes back to the driver in Kern::err (its CK reports it and leaves by lfExit); the flag stays clear then.
template <class P> Kern<P> ready(void (*fn)(P), bool& done, int threads, int smem, bool carve) {
  Kern<P> k; k.fn = fn; k.threads = threads; k.smem = smem;
  if (!done) {
    k.err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (k.err == cudaSuccess && carve) k.err = cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    done = k.err == cudaSuccess;
  }
  return k;
}
constexpr unsigned bits() { return 0u; }
template <class... R> constexpr unsigned bits(bool b, R... r) { return (b ? 1u : 0u) | (bits(r...) << 1); }
}  // namespace
// One line an instance the driver can ask for: block size, shared memory, the carve-out preference (the two-blocks-an-SM
// kernels), the selector's arguments as a key, the instance. An instance that is not listed is not compiled.
#define A90_CASE(THREADS, SMEM, CARVE, KEY, ...) \
  case KEY: { static bool done = false; return ready<P>(__VA_ARGS__, done, THREADS, SMEM, CARVE); }

Kern<QkvLnParams> atomQkv90LnSel(bool preNormed, bool fast64, bool s5, bool g306b, bool cond16, bool act16In) {
  using P = QkvLnParams;
  switch (bits(preNormed, fast64, s5, g306b, cond16, act16In)) {
    A90_CASE(512, Q4LN_SMEM, false, bits(false, false, false, false, false, false), atomQkv90LnK<false, false, false, false, false, false>)
    A90_CASE(512, Q4LN_SMEM, false, bits(false, true, false, false, false, false), atomQkv90LnK<false, true, false, false, false, false>)
    A90_CASE(512, Q4LN_SMEM, false, bits(false, true, true, false, false, false), atomQkv90LnK<false, true, true, false, false, false>)
    A90_CASE(512, Q4LN_SMEM, false, bits(false, true, true, true, false, false), atomQkv90LnK<false, true, true, true, false, false>)
    A90_CASE(512, Q4LN_SMEM, false, bits(false, true, true, true, false, true), atomQkv90LnK<false, true, true, true, false, true>)
    A90_CASE(512, Q4LN_SMEM, false, bits(false, true, true, true, true, false), atomQkv90LnK<false, true, true, true, true, false>)
    A90_CASE(512, Q4LN_SMEM, false, bits(false, true, true, true, true, true), atomQkv90LnK<false, true, true, true, true, true>)
    A90_CASE(512, Q4LN_SMEM, false, bits(true, false, false, false, false, false), atomQkv90LnK<true, false, false, false, false, false>)
    A90_CASE(512, Q4LN_SMEM, false, bits(true, true, false, false, false, false), atomQkv90LnK<true, true, false, false, false, false>)
    default: return {};
  }
}
Kern<QkvLnParams> atomQkv90LnTSel(bool preNormed, int na, bool qkvPre, bool full, bool s5) {
  using P = QkvLnParams;
  if (na != 80) return {};
  switch (bits(preNormed, qkvPre, full, s5)) {
    A90_CASE(512, Q4LNT_SMEM, false, bits(false, false, false, false), atomQkv90LnTK<false, 80, false, false, false>)
    A90_CASE(512, Q4LNT_SMEM, false, bits(false, true, false, false), atomQkv90LnTK<false, 80, true, false, false>)
    A90_CASE(512, Q4LNT_SMEM, false, bits(false, true, true, false), atomQkv90LnTK<false, 80, true, true, false>)
    A90_CASE(512, Q4LNT_SMEM, false, bits(false, true, true, true), atomQkv90LnTK<false, 80, true, true, true>)
    A90_CASE(512, Q4LNT_SMEM, false, bits(true, false, false, false), atomQkv90LnTK<true, 80, false, false, false>)
    A90_CASE(512, Q4LNT_SMEM, false, bits(true, true, false, false), atomQkv90LnTK<true, 80, true, false, false>)
    A90_CASE(512, Q4LNT_SMEM, false, bits(true, true, true, false), atomQkv90LnTK<true, 80, true, true, false>)
    default: return {};
  }
}
Kern<QkvLnParams> atomQkv90Ln2Sel(bool preNormed, bool cond16, bool act16In, bool e8, bool out8) {
  using P = QkvLnParams;
  switch (bits(preNormed, cond16, act16In, e8, out8)) {
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(false, false, false, false, false), atomQkv90Ln2K<false, false, false, false, false>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(false, false, false, false, true), atomQkv90Ln2K<false, false, false, false, true>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(false, false, false, true, false), atomQkv90Ln2K<false, false, false, true, false>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(false, false, false, true, true), atomQkv90Ln2K<false, false, false, true, true>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(false, false, true, false, false), atomQkv90Ln2K<false, false, true, false, false>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(false, false, true, false, true), atomQkv90Ln2K<false, false, true, false, true>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(false, false, true, true, false), atomQkv90Ln2K<false, false, true, true, false>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(false, false, true, true, true), atomQkv90Ln2K<false, false, true, true, true>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(false, true, false, false, false), atomQkv90Ln2K<false, true, false, false, false>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(false, true, false, false, true), atomQkv90Ln2K<false, true, false, false, true>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(false, true, false, true, false), atomQkv90Ln2K<false, true, false, true, false>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(false, true, false, true, true), atomQkv90Ln2K<false, true, false, true, true>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(false, true, true, false, false), atomQkv90Ln2K<false, true, true, false, false>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(false, true, true, false, true), atomQkv90Ln2K<false, true, true, false, true>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(false, true, true, true, false), atomQkv90Ln2K<false, true, true, true, false>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(false, true, true, true, true), atomQkv90Ln2K<false, true, true, true, true>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(true, false, false, false, false), atomQkv90Ln2K<true, false, false, false, false>)
    default: return {};
  }
}
Kern<QkvStParams> atomQkvSt90LnSel(int src, bool cond16, bool act16Out, bool skip16, bool e8) {
  using P = QkvStParams;
  if (src != 0 && src != 1) return {};
  switch (bits(src == 1, cond16, act16Out, skip16, e8)) {
    A90_CASE(512, Q4LN_SMEM, false, bits(false, false, false, false, false), atomQkvSt90LnK<0, false, false, false, false>)
    A90_CASE(512, Q4LN_SMEM, false, bits(false, true, true, false, false), atomQkvSt90LnK<0, true, true, false, false>)
    A90_CASE(512, Q4LN_SMEM, false, bits(false, true, true, false, true), atomQkvSt90LnK<0, true, true, false, true>)
    A90_CASE(512, Q4LN_SMEM, false, bits(true, false, false, false, false), atomQkvSt90LnK<1, false, false, false, false>)
    A90_CASE(512, Q4LN_SMEM, false, bits(true, false, false, true, false), atomQkvSt90LnK<1, false, false, true, false>)
    A90_CASE(512, Q4LN_SMEM, false, bits(true, true, true, false, false), atomQkvSt90LnK<1, true, true, false, false>)
    A90_CASE(512, Q4LN_SMEM, false, bits(true, true, true, false, true), atomQkvSt90LnK<1, true, true, false, true>)
    A90_CASE(512, Q4LN_SMEM, false, bits(true, true, true, true, false), atomQkvSt90LnK<1, true, true, true, false>)
    A90_CASE(512, Q4LN_SMEM, false, bits(true, true, true, true, true), atomQkvSt90LnK<1, true, true, true, true>)
    default: return {};
  }
}
Kern<QkvStParams> atomQkvSt90Ln2Sel(int src, bool cond16, bool act16Out, bool skip16, bool e8, bool out8) {
  using P = QkvStParams;
  if (src != 0 && src != 1) return {};
  switch (bits(src == 1, cond16, act16Out, skip16, e8, out8)) {
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(false, false, false, false, false, false), atomQkvSt90Ln2K<0, false, false, false, false, false>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(false, true, true, false, false, false), atomQkvSt90Ln2K<0, true, true, false, false, false>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(false, true, true, false, false, true), atomQkvSt90Ln2K<0, true, true, false, false, true>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(false, true, true, false, true, false), atomQkvSt90Ln2K<0, true, true, false, true, false>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(false, true, true, false, true, true), atomQkvSt90Ln2K<0, true, true, false, true, true>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(true, false, false, false, false, false), atomQkvSt90Ln2K<1, false, false, false, false, false>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(true, false, false, true, false, false), atomQkvSt90Ln2K<1, false, false, true, false, false>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(true, true, true, false, false, false), atomQkvSt90Ln2K<1, true, true, false, false, false>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(true, true, true, false, false, true), atomQkvSt90Ln2K<1, true, true, false, false, true>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(true, true, true, false, true, false), atomQkvSt90Ln2K<1, true, true, false, true, false>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(true, true, true, false, true, true), atomQkvSt90Ln2K<1, true, true, false, true, true>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(true, true, true, true, false, false), atomQkvSt90Ln2K<1, true, true, true, false, false>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(true, true, true, true, false, true), atomQkvSt90Ln2K<1, true, true, true, false, true>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(true, true, true, true, true, false), atomQkvSt90Ln2K<1, true, true, true, true, false>)
    A90_CASE(Q2Lay::THREADS, Q2Lay::SMEM, true, bits(true, true, true, true, true, true), atomQkvSt90Ln2K<1, true, true, true, true, true>)
    default: return {};
  }
}
Kern<LnParams> orbitDecoderSel(int stride, bool two, bool e8) {
  using P = LnParams;
  if (stride != 4) return {};
  switch ((two ? 2 : 0) + (e8 ? 1 : 0)) {
    A90_CASE(384, SM0_1, false, 0, atomFfn90LnK<false,true,true,true,true,true,true,false,4>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, 2, atomFfn90Ln2K<true,true,true,false,false,4>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, 3, atomFfn90Ln2K<true,true,true,false,true,4>)
    default: return {};
  }
}
Kern<LnParams> atomFfn90LnSel(bool up, bool hasTr2, bool fast64, bool s5, bool g306b, bool cond16, bool act16In, bool act16Out) {
  using P = LnParams;
  switch (bits(up, hasTr2, fast64, s5, g306b, cond16, act16In, act16Out)) {
    A90_CASE(384, SM0_0, false, bits(false, false, false, false, false, false, false, false), atomFfn90LnK<false, false, false, false, false, false, false, false>)
    A90_CASE(384, SM0_0, false, bits(false, false, true, false, false, false, false, false), atomFfn90LnK<false, false, true, false, false, false, false, false>)
    A90_CASE(384, SM0_0, false, bits(false, false, true, true, false, false, false, false), atomFfn90LnK<false, false, true, true, false, false, false, false>)
    A90_CASE(384, SM0_1, false, bits(false, true, false, false, false, false, false, false), atomFfn90LnK<false, true, false, false, false, false, false, false>)
    A90_CASE(384, SM0_1, false, bits(false, true, true, false, false, false, false, false), atomFfn90LnK<false, true, true, false, false, false, false, false>)
    A90_CASE(384, SM0_1, false, bits(false, true, true, true, false, false, false, false), atomFfn90LnK<false, true, true, true, false, false, false, false>)
    A90_CASE(384, SM0_1, false, bits(false, true, true, true, true, false, false, false), atomFfn90LnK<false, true, true, true, true, false, false, false>)
    A90_CASE(384, SM0_1, false, bits(false, true, true, true, true, false, false, true), atomFfn90LnK<false, true, true, true, true, false, false, true>)
    A90_CASE(384, SM0_1, false, bits(false, true, true, true, true, false, true, false), atomFfn90LnK<false, true, true, true, true, false, true, false>)
    A90_CASE(384, SM0_1, false, bits(false, true, true, true, true, false, true, true), atomFfn90LnK<false, true, true, true, true, false, true, true>)
    A90_CASE(384, SM0_1, false, bits(false, true, true, true, true, true, false, false), atomFfn90LnK<false, true, true, true, true, true, false, false>)
    A90_CASE(384, SM0_1, false, bits(false, true, true, true, true, true, false, true), atomFfn90LnK<false, true, true, true, true, true, false, true>)
    A90_CASE(384, SM0_1, false, bits(false, true, true, true, true, true, true, false), atomFfn90LnK<false, true, true, true, true, true, true, false>)
    A90_CASE(384, SM0_1, false, bits(false, true, true, true, true, true, true, true), atomFfn90LnK<false, true, true, true, true, true, true, true>)
    A90_CASE(384, SM1_0, false, bits(true, false, false, false, false, false, false, false), atomFfn90LnK<true, false, false, false, false, false, false, false>)
    A90_CASE(384, SM1_1, false, bits(true, true, false, false, false, false, false, false), atomFfn90LnK<true, true, false, false, false, false, false, false>)
    default: return {};
  }
}
Kern<LnParams> atomFfn90LnTSel(bool hasTr2, int na, bool sact, bool full, bool regAct, bool s5) {
  using P = LnParams;
  if (na != 80) return {};
  switch (bits(hasTr2, sact, full, regAct, s5)) {
    A90_CASE(384, (TLay<80, false, false, false>::SMEM), false, bits(false, false, false, false, false), atomFfn90LnTK<false, 80, false, false, false, false>)
    A90_CASE(384, (TLay<80, false, true, false>::SMEM), false, bits(false, true, false, false, false), atomFfn90LnTK<false, 80, true, false, false, false>)
    A90_CASE(384, (TLay<80, false, true, false>::SMEM), false, bits(false, true, true, false, false), atomFfn90LnTK<false, 80, true, true, false, false>)
    A90_CASE(384, (TLay<80, false, true, true>::SMEM), false, bits(false, true, true, true, false), atomFfn90LnTK<false, 80, true, true, true, false>)
    A90_CASE(384, (TLay<80, false, true, true>::SMEM), false, bits(false, true, true, true, true), atomFfn90LnTK<false, 80, true, true, true, true>)
    A90_CASE(384, (TLay<80, true, false, false>::SMEM), false, bits(true, false, false, false, false), atomFfn90LnTK<true, 80, false, false, false, false>)
    A90_CASE(384, (TLay<80, true, true, false>::SMEM), false, bits(true, true, false, false, false), atomFfn90LnTK<true, 80, true, false, false, false>)
    A90_CASE(384, (TLay<80, true, true, false>::SMEM), false, bits(true, true, true, false, false), atomFfn90LnTK<true, 80, true, true, false, false>)
    A90_CASE(384, (TLay<80, true, true, true>::SMEM), false, bits(true, true, true, true, false), atomFfn90LnTK<true, 80, true, true, true, false>)
    A90_CASE(384, (TLay<80, true, true, true>::SMEM), false, bits(true, true, true, true, true), atomFfn90LnTK<true, 80, true, true, true, true>)
    default: return {};
  }
}
Kern<LnParams> atomFfn90Ln2Sel(bool g306b, bool cond16, bool act16In, bool act16Out, bool e8) {
  using P = LnParams;
  switch (bits(g306b, cond16, act16In, act16Out, e8)) {
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(true, false, false, false, false), atomFfn90Ln2K<true, false, false, false, false>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(true, false, false, true, false), atomFfn90Ln2K<true, false, false, true, false>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(true, false, true, false, false), atomFfn90Ln2K<true, false, true, false, false>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(true, false, true, true, false), atomFfn90Ln2K<true, false, true, true, false>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(true, true, false, false, false), atomFfn90Ln2K<true, true, false, false, false>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(true, true, false, false, true), atomFfn90Ln2K<true, true, false, false, true>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(true, true, false, true, false), atomFfn90Ln2K<true, true, false, true, false>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(true, true, false, true, true), atomFfn90Ln2K<true, true, false, true, true>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(true, true, true, false, false), atomFfn90Ln2K<true, true, true, false, false>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(true, true, true, false, true), atomFfn90Ln2K<true, true, true, false, true>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(true, true, true, true, false), atomFfn90Ln2K<true, true, true, true, false>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(true, true, true, true, true), atomFfn90Ln2K<true, true, true, true, true>)
    default: return {};
  }
}
Kern<LnParams> atomFfn90Ln2XSel(bool g306b) {
  using P = LnParams;
  switch (bits(g306b)) {
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(true), atomFfn90Ln2XK<true>)
    default: return {};
  }
}
Kern<LnQParams> atomFfnQkv90LnSel(bool act16In) {
  using P = LnQParams;
  switch (bits(act16In)) {
    A90_CASE(384, SM0_1, false, bits(false), atomFfnQkv90LnK<false>)
    A90_CASE(384, SM0_1, false, bits(true), atomFfnQkv90LnK<true>)
    default: return {};
  }
}
Kern<LnQParams> atomFfnQkv90Ln2Sel(bool act16In, bool e8, bool out8, bool qkvE8) {
  using P = LnQParams;
  switch (bits(act16In, e8, out8, qkvE8)) {
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(false, false, false, false), atomFfnQkv90Ln2K<false, false, false, false>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(false, false, false, true), atomFfnQkv90Ln2K<false, false, false, true>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(false, false, true, false), atomFfnQkv90Ln2K<false, false, true, false>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(false, false, true, true), atomFfnQkv90Ln2K<false, false, true, true>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(false, true, false, true), atomFfnQkv90Ln2K<false, true, false, true>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(false, true, true, true), atomFfnQkv90Ln2K<false, true, true, true>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(true, false, false, false), atomFfnQkv90Ln2K<true, false, false, false>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(true, false, false, true), atomFfnQkv90Ln2K<true, false, false, true>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(true, false, true, false), atomFfnQkv90Ln2K<true, false, true, false>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(true, false, true, true), atomFfnQkv90Ln2K<true, false, true, true>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(true, true, false, true), atomFfnQkv90Ln2K<true, true, false, true>)
    A90_CASE(Ln2Lay::THREADS, Ln2Lay::SMEM, true, bits(true, true, true, true), atomFfnQkv90Ln2K<true, true, true, true>)
    default: return {};
  }
}

#undef A90_CASE
}  // namespace affn90
