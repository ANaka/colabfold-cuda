// atom90_host.cuh - the host side of the Hopper atom-block kernels (atomffn90ln.cuh + atomffn90t.cuh, compiled in their own
// unit, atom90_tu.cu): the dispatch rules, the weight packing maps, the deferred Qkv / start records and the two drivers,
// runQkvLn and runLn. This file is in af3.cu's unit (atom.cuh includes it); the text is the driver half of atomffn90ln.cuh as
// it was at b733062c, with two mechanical changes: a kernel instance is named through its selector
// (atomQkv90Ln2K<false, true, true> -> atomQkv90Ln2K_(false, true, true): atom90_api.h) and the instance brings its block size
// and shared memory (k.threads, k.smem; the attributes are set by the selector, in the kernels' unit). Every launch is made
// here, on the caller's STREAM and by the caller's PDL rule (pdlLaunch / pdlNow / packMark: common.cuh); the overflow word
// travels in the Params as before (pvOvf8 = fl90::pvOvfPtr(), set by atom.cuh). No host state lives in the kernels' unit.
// (The cut follows PLUMB's atom90_tu.cu on the `faster` branch, 2f8f6f89 / 44dd663d: there the launchers are in the unit and
//  read the stream and the PDL state from thread-local copies; here both stay with the caller.)
#pragma once
#include <functional>
#include <map>
#include "atom90_api.h"
#ifndef LF_ATOM90_TU_SPLIT
#include "atom90_kernels.cuh"   // (a port built as one unit: the kernels and their selectors here, as before. af3.cu: atom90_tu.cu)
#endif

namespace affn90 {

// (An instance by its template's arguments. Two ways to fail, both ending in lfExit like every other error of the driver:
//  the unit does not hold the instance, or setting its attributes failed - CK, the text the attribute blocks printed.)
[[noreturn]] inline void noKernel(const char* name) {
  fprintf(stderr, "atom90: %s has no such instance in atom90_tu.cu\n", name); lfExit(1); abort();
}
template <class... T> inline Kern<LnParams> atomFfn90Ln2K_(T... a) { const Kern<LnParams> k = atomFfn90Ln2Sel(a...); if (!k.fn) noKernel("atomFfn90Ln2K"); CK(k.err); return k; }
template <class... T> inline Kern<LnParams> atomFfn90Ln2XK_(T... a) { const Kern<LnParams> k = atomFfn90Ln2XSel(a...); if (!k.fn) noKernel("atomFfn90Ln2XK"); CK(k.err); return k; }
template <class... T> inline Kern<LnParams> atomFfn90LnK_(T... a) { const Kern<LnParams> k = atomFfn90LnSel(a...); if (!k.fn) noKernel("atomFfn90LnK"); CK(k.err); return k; }
template <class... T> inline Kern<LnParams> atomFfn90LnTK_(T... a) { const Kern<LnParams> k = atomFfn90LnTSel(a...); if (!k.fn) noKernel("atomFfn90LnTK"); CK(k.err); return k; }
template <class... T> inline Kern<LnQParams> atomFfnQkv90Ln2K_(T... a) { const Kern<LnQParams> k = atomFfnQkv90Ln2Sel(a...); if (!k.fn) noKernel("atomFfnQkv90Ln2K"); CK(k.err); return k; }
template <class... T> inline Kern<LnQParams> atomFfnQkv90LnK_(T... a) { const Kern<LnQParams> k = atomFfnQkv90LnSel(a...); if (!k.fn) noKernel("atomFfnQkv90LnK"); CK(k.err); return k; }
template <class... T> inline Kern<QkvLnParams> atomQkv90Ln2K_(T... a) { const Kern<QkvLnParams> k = atomQkv90Ln2Sel(a...); if (!k.fn) noKernel("atomQkv90Ln2K"); CK(k.err); return k; }
template <class... T> inline Kern<QkvLnParams> atomQkv90LnK_(T... a) { const Kern<QkvLnParams> k = atomQkv90LnSel(a...); if (!k.fn) noKernel("atomQkv90LnK"); CK(k.err); return k; }
template <class... T> inline Kern<QkvLnParams> atomQkv90LnTK_(T... a) { const Kern<QkvLnParams> k = atomQkv90LnTSel(a...); if (!k.fn) noKernel("atomQkv90LnTK"); CK(k.err); return k; }
template <class... T> inline Kern<QkvStParams> atomQkvSt90Ln2K_(T... a) { const Kern<QkvStParams> k = atomQkvSt90Ln2Sel(a...); if (!k.fn) noKernel("atomQkvSt90Ln2K"); CK(k.err); return k; }
template <class... T> inline Kern<QkvStParams> atomQkvSt90LnK_(T... a) { const Kern<QkvStParams> k = atomQkvSt90LnSel(a...); if (!k.fn) noKernel("atomQkvSt90LnK"); CK(k.err); return k; }

inline bool atomLnInterleaved() {
  static const bool on = !(getenv("AF3_ATOM_LNI") && !atoi(getenv("AF3_ATOM_LNI")));
  return on;
}
inline bool atomPf1On() {
  static const bool on = !(getenv("AF3_ATOM_PF") && !atoi(getenv("AF3_ATOM_PF")));
  return on;
}


// the 80-atom kernels when they shorten the critical path: rows a busiest SM runs, (waves x tile rows), fewer than at 64
// (10,560 atoms on 132 SMs: 1 x 80 against 2 x 64; on 114 SMs both are two waves, 160 against 128, so the 64-row kernel)
inline bool atomsAsN(size_t A) {
  static const int sms = [] { int d, n; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d)); return n; }();
  const size_t w64 = ((A + 63) / 64 + sms - 1) / sms, w80 = ((A + 79) / 80 + sms - 1) / sms;
  return w80 * 80 < w64 * 64;
}

inline bool atomCond16On() {
  static const bool on = !(getenv("AF3_ATOM_COND_F16") && !atoi(getenv("AF3_ATOM_COND_F16")));
  return on;
}
inline bool atomAct16On() {
  static const bool on = !(getenv("AF3_ATOM_ACT_BF16") && !atoi(getenv("AF3_ATOM_ACT_BF16")));
  return on;
}
inline bool atomG306bOn() {
  static const bool on = !(getenv("AF3_ATOM_G306B") && !atoi(getenv("AF3_ATOM_G306B")));
  return on;
}
// (fable #903, 12-24: atomsAsN dates from 12-19 and prices the 64-row kernels of that day, each on its own, one block an SM.
//  Since then the 64-row kernels of a five-sample atom stack run as ONE chain under --approx (canAtom64S5Chain: bf16 state,
//  fused Ffn + Qkv, single track, two blocks an SM), and a single kernel on 80-atom tiles is enough to break it. No benchmark
//  length fires atomsAsN on 132 SMs (their rows sit just outside all of its intervals), so it was never priced again.
//  Measured on 132 SMs, the chain against the 80-atom kernels, diffusion time, no-MSA inputs inside the intervals, by the
//  number of waves of 80-atom tiles:
//    f16 chain (16-bit level 2 / --approx, 8-bit --approx): one wave +0.8..+1.2 pct (the 80-atom kernels win), two waves a
//      tie (-0.4..+0.4 by mode), three -0.7..-2.0, five -1.4..-1.7, six -1.6;
//    8-bit level 2, chain with the e4m3 Qkv and the f16 Ffn (see atomFfnKeepsF16): one wave +0.7, two -1.4, three -2.8;
//    no chain (plain modes): +2.2..+2.7 at one and two waves, level at three: atomsAsN is right there.
//  So: where the chain can run, the 80-atom kernels stay up to TWO waves if the chain would run f16 forms (a tie keeps the
//  route and the bytes it has) and up to ONE wave at 8-bit level 2. Everywhere else atomsAsN as before: plain modes, shapes
//  that are not five full samples, q1 not a multiple of 8, the chain's switches off. atomChainShape repeats the conditions
//  of the chain that can be asked here (its callers in atom.cuh / diffusion.cuh add ATOM_HALF, the model's block layout and
//  "not a part": a stack that fails only those gets 64-row kernels without the chain inside the intervals).
//  One function for the five places that have to agree: three in the Qkv dispatch, the Ffn dispatch, canAtom64S5Chain.
//  AF3_ATOM_TRULE=0: atomsAsN everywhere, the rule before #903; =1: this rule on any card. Default: on with 132 SMs only -
//  all of the above was measured there; on other SM counts the intervals move (on 114 / 120 SMs onto benchmark lengths) and
//  nobody has timed either rule, so atomsAsN stays until someone does.)
inline bool atomChainShape(size_t A, size_t q1) {
  static const bool on = !(getenv("AF3_ATOM64_OPT") && !atoi(getenv("AF3_ATOM64_OPT"))) && !(getenv("AF3_ATOM_S5") && !atoi(getenv("AF3_ATOM_S5")))
                      && !(getenv("AF3_ATOM_FOLD") && !atoi(getenv("AF3_ATOM_FOLD")));
  return on && atomAct16On() && lfmath::allowApprox() && !fl90::PV_HACC_OFF && q1 != 0 && (q1 % 8) == 0 && A == 5 * q1;
}
inline int atomRuleSms() {
  static const int sms = [] { int d, n; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d)); return n; }();
  return sms;
}
inline bool atomRuleOn() {
  static const bool on = getenv("AF3_ATOM_TRULE") ? atoi(getenv("AF3_ATOM_TRULE")) != 0 : atomRuleSms() == 132;
  return on;
}
inline bool atomsAsNRule(size_t A, size_t q1) {
  if (!atomsAsN(A)) return false;
  if (!atomRuleOn() || !atomChainShape(A, q1)) return true;
  static const bool fp8 = fp8TriHopper();
  const bool e8Forms = fp8 && lfmath::allowApprox2();        // (the level is a job's, not the process's: asked at every call)
  return (A + 79) / 80 <= (e8Forms ? 1u : 2u) * (size_t)atomRuleSms();
}
// (#903: rows inside atomsAsN's intervals have never run the e4m3 atom Ffn - the 80-atom kernel has no such form. Where the
//  rule above now sends them to the 64-row chain they keep the f16 Ffn: Claude's paired screen (17 ligand jobs, 12-24) found
//  the e4m3 Ffn there widens the backbone bond scatter from .006 to .017 A, as #869 describes for every other length, and
//  whether that form stays the default is the owner's open question. Costs about 1 pct of diffusion of the 3.9 the chain
//  gains at three waves. AF3_ATOM_FFN_E8=2: the e4m3 Ffn there too.)
inline bool atomFfnKeepsF16(size_t A) {
  static const bool force8 = getenv("AF3_ATOM_FFN_E8") && atoi(getenv("AF3_ATOM_FFN_E8")) == 2;
  return !force8 && atomRuleOn() && atomsAsN(A);
}

inline bool useQkvLn(int C, int Wd, size_t A) {
  static const bool on = hopperKernels() && !(getenv("AF3_AQKV90") && !atoi(getenv("AF3_AQKV90")));
  return on && C == 128 && Wd == 128 && A >= 64;
}

// (fable #538) Ffn(b) + Qkv(b + 1) in one kernel. The block loop arms the next block's Qkv before it runs block b; runLn fuses
// it when it launches the fold-path form and the Qkv's own dispatch would take the matching kernel (one wave of tiles:
// atomFfnQkv90LnK; two blocks an SM: atomFfnQkv90Ln2K, f16 or e4m3); the next block's runQkvLn then finds it done and
// launches nothing. Byte-identical to the two kernels in every mode. Only a weight the unfused Qkv has packed before is
// fused (a fold's first pass through each block runs unfused).
// AF3_ATOM_FQ=0: never.
struct FuseQRec {
  const half* wq = nullptr; const uint4 *qScSh16 = nullptr, *kScSh16 = nullptr;
  half *qg = nullptr, *kv = nullptr; const __nv_bfloat16* act16 = nullptr;
  int A = 0, q1 = 0, route = 0; float eps = 0.f;
  bool out8 = false;
};
struct FuseQ {
  bool armed = false, done = false; int age = 0;
  FuseQRec a, f;                    // a: the Qkv armed for the block now running; f: the one a launched Ffn has fused
  bool reqOut8 = false, nextOut8 = false, lastOut8 = false;
  const float *reqQBias = nullptr, *nextQBias = nullptr;
  unsigned *reqOvf = nullptr, *nextOvf = nullptr;
  float reqQScale = 0.f, nextQScale = 0.f;
};
inline LF_TLS FuseQ FUSEQ;
inline LF_TLS std::map<const half*, half*>* QKV_PACKED = nullptr;
inline LF_TLS std::map<const half*, uint8_t*>* QKV_PACKED8 = nullptr;
inline void fuseArm(const half* wq, const uint4* qScSh16, const uint4* kScSh16, half* qg, half* kv, const __nv_bfloat16* act16) {
  static const bool on = !(getenv("AF3_ATOM_FQ") && !atoi(getenv("AF3_ATOM_FQ")));
  FUSEQ.armed = on && wq && qScSh16 && kScSh16 && qg && kv && act16;
  FUSEQ.a.wq = wq; FUSEQ.a.qScSh16 = qScSh16; FUSEQ.a.kScSh16 = kScSh16; FUSEQ.a.qg = qg; FUSEQ.a.kv = kv; FUSEQ.a.act16 = act16;
}
// The kernel the next Qkv's own dispatch takes for a call with both conditioning tables and the bf16 state (runQkvLn's rules,
// in its order; runQkvLn checks this function against its own choice at every launch of such a call):
// 0: none of the three below, 1: atomQkv90LnK one wave, 2: atomQkv90Ln2K f16, 3: atomQkv90Ln2K e4m3.
inline int fuseQkvRoute(int A, int q1, const half* qg, const half* kv) {
  static const int tOn = getenv("AF3_AQKVT") ? atoi(getenv("AF3_AQKVT")) : 1;
  static const int twoQ = getenv("AF3_ATOM_2XQ") ? atoi(getenv("AF3_ATOM_2XQ")) : 1;
  static const bool atom64Opt = !(getenv("AF3_ATOM64_OPT") && !atoi(getenv("AF3_ATOM64_OPT")));
  static const bool s5Env64 = !(getenv("AF3_ATOM_S5") && !atoi(getenv("AF3_ATOM_S5")));
  static const int sms = [] { int dv, n; CK(cudaGetDevice(&dv)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dv)); return n; }();
  static const bool e8QEnv = fp8TriHopper() && !(getenv("AF3_ATOM_QKV_E8") && !atoi(getenv("AF3_ATOM_QKV_E8")));
  if (tOn && (tOn == 2 || atomsAsNRule((size_t)A, (size_t)(q1 > 0 ? q1 : 0)))) return 0;
  if (!atom64Opt || !s5Env64 || q1 <= 0 || (q1 % 8) != 0 || A != 5 * q1 || ((uintptr_t)qg & 15) || ((uintptr_t)kv & 15)) return 0;
  if (twoQ && (twoQ == 2 || (unsigned)((A + 63) / 64) > (unsigned)sms)) return (e8QEnv && lfmath::allowApprox2()) ? 3 : 2;
  return 1;
}
[[noreturn]] inline void fuseMismatch() {
  fprintf(stderr, "atom Ffn + Qkv fusion: the next Qkv is not the one that was fused\n"); lfExit(1); abort();
}
inline void fuseAfterBlock() {
  FUSEQ.armed = false;
  FUSEQ.nextOut8 = false;
  if (FUSEQ.done && ++FUSEQ.age > 1) { fprintf(stderr, "atom Ffn + Qkv fusion: the fused Qkv was never claimed\n"); lfExit(1); }
}

// #545b / #545c (fable 12-21): the start kernel deferred into block 0's Qkv. The encoder / decoder hand their start launch
// to startArm instead of making it; block 0's runQkvLn runs atomQkvSt90LnK when its own dispatch would take the one-wave
// pre-normed atomQkv90LnK on exactly these rows, and on every other route launches the deferred start kernel first
// (startFlush), so nothing changes there. startAfterBlock stops the run if a deferred start was never made.
// AF3_ATOM_ST=0: never deferred.
struct StartRec {
  bool pending = false; int src = 0;
  const float *stQ = nullptr, *stX = nullptr, *gmask = nullptr, *qMask = nullptr, *Wp = nullptr; const int* idx = nullptr;
  const half* stSkip16 = nullptr;
  size_t n = 0; int dense = 0;
  float* act = nullptr; const float *s1 = nullptr, *h1 = nullptr, *s2 = nullptr, *h2 = nullptr;
  const half *xq = nullptr, *xk = nullptr; int A = 0, q1 = 0;
  std::function<void()> plain;
};
inline LF_TLS StartRec STARTQ;
// (runQkvLn's rules for a pre-normed call, in its order: 1 = the one-wave atomQkv90LnK, 2 = atomQkv90Ln2K, 0 = anything else)
inline int startRoute(int A, int q1, const half* qg, const half* kv) {
  static const int tOn = getenv("AF3_AQKVT") ? atoi(getenv("AF3_AQKVT")) : 1;
  static const int twoQ = getenv("AF3_ATOM_2XQ") ? atoi(getenv("AF3_ATOM_2XQ")) : 1;
  static const bool atom64Opt = !(getenv("AF3_ATOM64_OPT") && !atoi(getenv("AF3_ATOM64_OPT")));
  static const bool pdl64 = !(getenv("AF3_ATOM_PDL") && !atoi(getenv("AF3_ATOM_PDL")));
  static const int sms = [] { int dv, n; CK(cudaGetDevice(&dv)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dv)); return n; }();
  if (tOn && (tOn == 2 || atomsAsNRule((size_t)A, (size_t)(q1 > 0 ? q1 : 0)))) return 0;
  if (!atom64Opt || !pdl64 || q1 <= 0 || (q1 % 8) != 0 || A != 5 * q1 || ((uintptr_t)qg & 15) || ((uintptr_t)kv & 15)) return 0;
  if (twoQ && (twoQ == 2 || (unsigned)((A + 63) / 64) > (unsigned)sms)) return 2;
  return 1;
}
inline bool startOn() {
  static const bool on = hopperKernels() && !(getenv("AF3_ATOM_ST") && !atoi(getenv("AF3_ATOM_ST")));
  return on;
}
inline bool atomSt16On() {
  static const bool on = !(getenv("AF3_ATOM_ST16") && !atoi(getenv("AF3_ATOM_ST16")));
  return on && lfmath::allowApprox2();
}
inline bool startArm(int src, const float* stQ, const float* stX, const int* idx, const float* gmask, const float* Wp, const float* qMask,
                     size_t n, int dense, float* act, const float* s1, const float* h1, const float* s2, const float* h2,
                     const half* xq, const half* xk, int A, int q1, const half* qg, const half* kv, std::function<void()> plain,
                     const half* stSkip16 = nullptr) {
  if (STARTQ.pending) { fprintf(stderr, "atom start fusion: a deferred start kernel was never launched\n"); lfExit(1); }
  if (!startOn() || (!stQ && !(src == 1 && stSkip16)) || !stX || !idx || !gmask || !qMask || !act || !s1 || !h1 || !s2 || !h2 || !xq || !xk ||
      (src == 0 && !Wp) || (src == 1 && dense <= 0) || startRoute(A, q1, qg, kv) == 0) return false;
  StartRec& r = STARTQ;
  r.pending = true; r.src = src; r.stQ = stQ; r.stSkip16 = stSkip16; r.stX = stX; r.idx = idx; r.gmask = gmask; r.Wp = Wp; r.qMask = qMask; r.n = n; r.dense = dense;
  r.act = act; r.s1 = s1; r.h1 = h1; r.s2 = s2; r.h2 = h2; r.xq = xq; r.xk = xk; r.A = A; r.q1 = q1; r.plain = std::move(plain);
  return true;
}
inline void startFlush() {
  if (!STARTQ.pending) return;
  STARTQ.pending = false;
  STARTQ.plain();
}
inline void startAfterBlock() {
  if (STARTQ.pending) { fprintf(stderr, "atom start fusion: block 0 ran without its start kernel\n"); lfExit(1); }
}

inline void runQkvLn(float* act, const half* prevY, const float* prevGate, const float* prevMask,
                     const float* qScale, const float* qShift, const float* kScale, const float* kShift,
                     const half* xqIn, const half* xkIn, half* qg, half* kv,
                     const half* wq, const half* wg, const half* wk, const half* wv,
                     int A, int q1, float eps, bool preNormed,
                     const uint4* qScSh16 = nullptr, const uint4* kScSh16 = nullptr,
                     const __nv_bfloat16* act16 = nullptr,
                     __nv_bfloat16* stActOut16 = nullptr, bool* didStAct16 = nullptr) {
  if (didStAct16) *didStAct16 = false;
  static std::map<const half*, half*> packed;
  static const bool hook = (FORGET_HOOKS.push_back([] { packed.clear(); }), true);
  (void)hook;
  QKV_PACKED = &packed;
  static std::map<const half*, uint8_t*> packed8;
  static const bool hook8 = (FORGET_HOOKS.push_back([] { packed8.clear(); }), true);
  (void)hook8;
  QKV_PACKED8 = &packed8;
  // (fable #538: the Ffn in front has run this Qkv on its own tiles: nothing is launched here. The record and the route are
  //  checked again - a call the fused kernel does not stand for stops the run)
  if (FUSEQ.done) {
    FUSEQ.done = false;
    const FuseQRec& f = FUSEQ.f;
    if (f.wq == wq && f.qg == qg && f.kv == kv && f.qScSh16 == qScSh16 && f.kScSh16 == kScSh16 && f.act16 == act16 &&
        f.A == A && f.q1 == q1 && f.eps == eps && !prevY && !preNormed && f.route == fuseQkvRoute(A, q1, qg, kv)) {
      FUSEQ.lastOut8 = f.out8;
      FUSEQ.reqOut8 = false;
      return;
    }
    fuseMismatch();
  }
  FUSEQ.lastOut8 = false;
  half*& pw = packed[wq];
  const bool fresh = !pw;   // (packed just now: launched the ordinary way, the weight TMA must not run ahead of the pack)
  if (!pw) {
    pw = wpool<half>((size_t)4 * 128 * 128);
    packAtomQkv4WK<<<(unsigned)(((size_t)4 * 128 * 128 + 255) / 256), 256, 0, STREAM>>>(wq, wg, wk, wv, pw);
  }
  // (fable #545: block 0's start kernel rides this launch when it is the one-wave pre-normed kernel on the start's own rows)
  const bool stGo = STARTQ.pending && preNormed && !prevY && act == STARTQ.act && xqIn == STARTQ.xq && xkIn == STARTQ.xk &&
                    qScale == STARTQ.s1 && qShift == STARTQ.h1 && kScale == STARTQ.s2 && kShift == STARTQ.h2 &&
                    A == STARTQ.A && q1 == STARTQ.q1 && startRoute(A, q1, qg, kv) != 0;
  if (!stGo) startFlush();
  QkvLnParams p{};
  p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pw, {128, 128, 4}, {256, 32768}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.act = act; p.prevY = prevY; p.prevGate = prevGate; p.prevMask = prevMask;
  p.qScale = qScale; p.qShift = qShift; p.kScale = kScale; p.kShift = kShift;
  p.qScSh16 = qScSh16; p.kScSh16 = kScSh16; p.act16 = act16;
  p.xqIn = xqIn; p.xkIn = xkIn; p.qg = qg; p.kv = kv; p.A = A; p.q1 = q1; p.invQ = q1 > 0 ? (0xffffffffu / (unsigned)q1) : 0u; p.eps = eps;
  p.lnI = atomLnInterleaved() ? 1 : 0;
  // the atoms-as-N kernel by the same rule (AF3_AQKVT=0: never, =2: always)
  static const int tOn = getenv("AF3_AQKVT") ? atoi(getenv("AF3_AQKVT")) : 1;
  static const bool qkvPre = !(getenv("AF3_ATOM_QKVPRE") && !atoi(getenv("AF3_ATOM_QKVPRE")));
  static const bool fullEnv = !(getenv("AF3_ATOM_FULL") && !atoi(getenv("AF3_ATOM_FULL")));
  if (tOn && (tOn == 2 || atomsAsNRule((size_t)A, (size_t)(q1 > 0 ? q1 : 0)))) {
    const unsigned gridT = (unsigned)((A + 79) / 80);
    static const bool pdl = !(getenv("AF3_ATOM_PDL") && !atoi(getenv("AF3_ATOM_PDL")));
    const bool useFull = fullEnv && qkvPre && ((A % 80) == 0) && (q1 >= 5) && (((uintptr_t)qg & 15) == 0) && (((uintptr_t)kv & 15) == 0);
    // (S5: five samples of 16 x grid atoms - a block takes 16 positions in all five; atomffn90t.cuh. AF3_ATOM_S5=0: off)
    static const bool s5Env = !(getenv("AF3_ATOM_S5") && !atoi(getenv("AF3_ATOM_S5")));
    const bool useS5 = s5Env && useFull && !preNormed && q1 > 0 && A == 5 * q1 && (q1 % 16) == 0;
    auto k = useS5   ? atomQkv90LnTK_(false, 80, true, true, true)
           : useFull ? (preNormed ? atomQkv90LnTK_(true, 80, true, true)  : atomQkv90LnTK_(false, 80, true, true))
           : qkvPre  ? (preNormed ? atomQkv90LnTK_(true, 80, true, false) : atomQkv90LnTK_(false, 80, true, false))
                     : (preNormed ? atomQkv90LnTK_(true, 80, false, false) : atomQkv90LnTK_(false, 80, false, false));
    if (pdl && !fresh) pdlLaunch(k.fn, dim3(gridT), dim3(k.threads), (size_t)k.smem, p);
    else k.fn<<<gridT, k.threads, k.smem, STREAM>>>(p);
    return;
  }
  static const bool atom64Opt = !(getenv("AF3_ATOM64_OPT") && !atoi(getenv("AF3_ATOM64_OPT")));
  static const bool pdl64 = !(getenv("AF3_ATOM_PDL") && !atoi(getenv("AF3_ATOM_PDL")));
  static const bool s5Env64 = !(getenv("AF3_ATOM_S5") && !atoi(getenv("AF3_ATOM_S5")));
  const unsigned grid64 = (unsigned)((A + 63) / 64);
  if (atom64Opt && (((uintptr_t)qg & 15) == 0) && (((uintptr_t)kv & 15) == 0)) {
    const bool useS5 = s5Env64 && !preNormed && q1 > 0 && A == 5 * q1 && (q1 % 8) == 0;
    const bool useCond16 = useS5 && !prevY && qScSh16 != nullptr && kScSh16 != nullptr;
    const bool useAct16  = useS5 && !prevY && act16 != nullptr;
    const bool useG306b  = useS5 && (atomG306bOn() || useCond16 || useAct16);
    auto k = preNormed ? atomQkv90LnK_(true, true, false)
           : !useS5    ? atomQkv90LnK_(false, true, false)
           : !useG306b ? atomQkv90LnK_(false, true, true)
           : (useCond16 ? (useAct16 ? atomQkv90LnK_(false, true, true, true, true, true)
                                    : atomQkv90LnK_(false, true, true, true, true, false))
                        : (useAct16 ? atomQkv90LnK_(false, true, true, true, false, true)
                                    : atomQkv90LnK_(false, true, true, true, false, false)));
    // (fable 12-19: atomQkv90Ln2K, two blocks an SM, when the tiles are more than one wave. AF3_ATOM_2XQ=0: never, 2: always)
    static const int twoQ = getenv("AF3_ATOM_2XQ") ? atoi(getenv("AF3_ATOM_2XQ")) : 1;
    static const int smsQ = [] { int d, n; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d)); return n; }();
    if (twoQ && (twoQ == 2 || grid64 > (unsigned)smsQ) && (preNormed || (useS5 && useG306b))) {
      // (fable 12-19, level 2 only, never under --no-fp8: the four products e4m3, AF3_ATOM_QKV_E8=0 keeps them f16. Worth 1-6 ms
      //  of diffusion at 400-1400 on GH200 (the kernel is bound by its 1 KiB a row of stores more than by its products).
      //  Claude's paired gate on a ligand job, 96 seeds, on minus off: ligand pLDDT -0.07 +- 0.13, CA +0.01 +- 0.05, every
      //  shift under 0.03 of the seed-to-seed spread, no redo)
      static const bool e8QEnv = fp8TriHopper() && !(getenv("AF3_ATOM_QKV_E8") && !atoi(getenv("AF3_ATOM_QKV_E8")));
      const bool e8Q = e8QEnv && lfmath::allowApprox2();    // (the level is a job's, not the process's: asked at every dispatch)
      if (e8Q && !preNormed) {
        uint8_t*& w8 = packed8[wq];
        const bool fresh8 = fresh || !w8;                // (the packer runs before this launch: no early start beside it)
        if (!w8) {
          w8 = wpool<uint8_t>((size_t)4 * 128 * 128);
          tri90::transW1e4K<<<(unsigned)(4 * 16384 / 256), 256, 0, STREAM>>>(pw, w8, 1.f, (size_t)4 * 16384);
        }
        p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, {128, 128, 4}, {128, 16384}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
        bool didOut8 = false;
        if (FUSEQ.reqOut8 && FUSEQ.reqQBias) {
          p.qBias8 = FUSEQ.reqQBias; p.pvOvf8 = FUSEQ.reqOvf; p.qPreScale8 = FUSEQ.reqQScale;
          FUSEQ.lastOut8 = true; didOut8 = true;
        }
        FUSEQ.reqOut8 = false;
        if (useCond16 && useAct16 && fuseQkvRoute(A, q1, qg, kv) != 3) fuseMismatch();
        auto k8 = didOut8
                ? (useCond16 ? (useAct16 ? atomQkv90Ln2K_(false, true,  true,  true, true)  : atomQkv90Ln2K_(false, true,  false, true, true))
                             : (useAct16 ? atomQkv90Ln2K_(false, false, true,  true, true)  : atomQkv90Ln2K_(false, false, false, true, true)))
                : (useCond16 ? (useAct16 ? atomQkv90Ln2K_(false, true,  true,  true, false) : atomQkv90Ln2K_(false, true,  false, true, false))
                             : (useAct16 ? atomQkv90Ln2K_(false, false, true,  true, false) : atomQkv90Ln2K_(false, false, false, true, false)));
        if (pdl64 && !fresh8) pdlLaunch(k8.fn, dim3(grid64), dim3(k8.threads), (size_t)k8.smem, p);
        else k8.fn<<<grid64, k8.threads, k8.smem, STREAM>>>(p);
        return;
      }
      if (stGo) {
        if (!(pdl64 && preNormed) || startRoute(A, q1, qg, kv) != 2) { fprintf(stderr, "atom start fusion: route\n"); lfExit(1); }
        const StartRec r = STARTQ;
        STARTQ.pending = false;
        const bool useSt16 = atomSt16On() && qScSh16 != nullptr && kScSh16 != nullptr && stActOut16 != nullptr;
        const bool useStSkip16 = (r.src == 1) && (r.stSkip16 != nullptr);
        const bool useStE8 = e8Q && useSt16;
        QkvStParams ps{};
        static_cast<QkvLnParams&>(ps) = p;
        bool fresh8 = fresh, didStOut8 = false;
        if (useStE8) {
          uint8_t*& w8 = packed8[wq];
          fresh8 = fresh || !w8;
          if (!w8) {
            w8 = wpool<uint8_t>((size_t)4 * 128 * 128);
            tri90::transW1e4K<<<(unsigned)(4 * 16384 / 256), 256, 0, STREAM>>>(pw, w8, 1.f, (size_t)4 * 16384);
          }
          ps.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, {128, 128, 4}, {128, 16384}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
          if (FUSEQ.reqOut8 && FUSEQ.reqQBias) {
            ps.qBias8 = FUSEQ.reqQBias; ps.pvOvf8 = FUSEQ.reqOvf; ps.qPreScale8 = FUSEQ.reqQScale;
            FUSEQ.lastOut8 = true; didStOut8 = true;
          }
        } else if (!fp8TriHopper() && useSt16 && FUSEQ.reqOut8 && FUSEQ.reqQBias) {
          ps.qBias8 = FUSEQ.reqQBias; ps.pvOvf8 = FUSEQ.reqOvf; ps.qPreScale8 = FUSEQ.reqQScale;
          FUSEQ.lastOut8 = true; didStOut8 = true;
        }
        FUSEQ.reqOut8 = false;
        ps.stQ = r.stQ; ps.stSkip16 = r.stSkip16; ps.stActOut16 = useSt16 ? stActOut16 : nullptr;
        ps.stX = r.stX; ps.stIdx = r.idx; ps.stGmask = r.gmask; ps.stQMask = r.qMask; ps.stWp = r.Wp; ps.stN = r.n; ps.stDense = r.dense;
        if (useSt16 && didStAct16) *didStAct16 = true;
        auto ks = (r.src == 0)
                ? (useSt16 ? (useStE8 ? (didStOut8 ? atomQkvSt90Ln2K_(0, true, true, false, true, true)
                                                   : atomQkvSt90Ln2K_(0, true, true, false, true, false))
                                      : (didStOut8 ? atomQkvSt90Ln2K_(0, true, true, false, false, true)
                                                   : atomQkvSt90Ln2K_(0, true, true, false, false, false)))
                           : atomQkvSt90Ln2K_(0, false, false, false, false))
                : (useSt16 ? (useStSkip16 ? (useStE8 ? (didStOut8 ? atomQkvSt90Ln2K_(1, true, true, true, true, true)
                                                                  : atomQkvSt90Ln2K_(1, true, true, true, true, false))
                                                     : (didStOut8 ? atomQkvSt90Ln2K_(1, true, true, true, false, true)
                                                                  : atomQkvSt90Ln2K_(1, true, true, true, false, false)))
                                          : (useStE8 ? (didStOut8 ? atomQkvSt90Ln2K_(1, true, true, false, true, true)
                                                                  : atomQkvSt90Ln2K_(1, true, true, false, true, false))
                                                     : (didStOut8 ? atomQkvSt90Ln2K_(1, true, true, false, false, true)
                                                                  : atomQkvSt90Ln2K_(1, true, true, false, false, false))))
                           : (useStSkip16 ? atomQkvSt90Ln2K_(1, false, false, true,  false)
                                          : atomQkvSt90Ln2K_(1, false, false, false, false)));
        if (!fresh8) pdlLaunch(ks.fn, dim3(grid64), dim3(ks.threads), (size_t)ks.smem, ps);
        else         ks.fn<<<grid64, ks.threads, ks.smem, STREAM>>>(ps);
        return;
      }
      bool didOut8_16 = false;
      if (!fp8TriHopper() && !preNormed && FUSEQ.reqOut8 && FUSEQ.reqQBias) {
        p.qBias8 = FUSEQ.reqQBias; p.pvOvf8 = FUSEQ.reqOvf; p.qPreScale8 = FUSEQ.reqQScale;
        FUSEQ.lastOut8 = true; didOut8_16 = true;
      }
      FUSEQ.reqOut8 = false;
      auto k2 = preNormed ? atomQkv90Ln2K_(true, false, false)
              : didOut8_16
                ? (useCond16 ? (useAct16 ? atomQkv90Ln2K_(false, true,  true,  false, true) : atomQkv90Ln2K_(false, true,  false, false, true))
                             : (useAct16 ? atomQkv90Ln2K_(false, false, true,  false, true) : atomQkv90Ln2K_(false, false, false, false, true)))
                : (useCond16 ? (useAct16 ? atomQkv90Ln2K_(false, true,  true) : atomQkv90Ln2K_(false, true,  false))
                             : (useAct16 ? atomQkv90Ln2K_(false, false, true) : atomQkv90Ln2K_(false, false, false)));
      if (useCond16 && useAct16 && fuseQkvRoute(A, q1, qg, kv) != 2) fuseMismatch();
      if (pdl64 && !fresh) pdlLaunch(k2.fn, dim3(grid64), dim3(k2.threads), (size_t)k2.smem, p);
      else k2.fn<<<grid64, k2.threads, k2.smem, STREAM>>>(p);
      return;
    }
    if (stGo) {
      if (!(pdl64 && preNormed) || startRoute(A, q1, qg, kv) != 1) { fprintf(stderr, "atom start fusion: route\n"); lfExit(1); }
      const StartRec r = STARTQ;
      STARTQ.pending = false;
      static const bool e8QEnv1 = fp8TriHopper() && !(getenv("AF3_ATOM_QKV_E8") && !atoi(getenv("AF3_ATOM_QKV_E8")));
      const bool useSt16 = atomSt16On() && qScSh16 != nullptr && kScSh16 != nullptr && stActOut16 != nullptr;
      const bool useStSkip16 = (r.src == 1) && (r.stSkip16 != nullptr);
      const bool useStE8 = e8QEnv1 && lfmath::allowApprox2() && useSt16;
      QkvStParams ps{};
      static_cast<QkvLnParams&>(ps) = p;
      bool fresh8 = fresh;
      if (useStE8) {
        uint8_t*& w8 = packed8[wq];
        fresh8 = fresh || !w8;
        if (!w8) {
          w8 = wpool<uint8_t>((size_t)4 * 128 * 128);
          tri90::transW1e4K<<<(unsigned)(4 * 16384 / 256), 256, 0, STREAM>>>(pw, w8, 1.f, (size_t)4 * 16384);
        }
        ps.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, {128, 128, 4}, {128, 16384}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      }
      ps.stQ = r.stQ; ps.stSkip16 = r.stSkip16; ps.stActOut16 = useSt16 ? stActOut16 : nullptr;
      ps.stX = r.stX; ps.stIdx = r.idx; ps.stGmask = r.gmask; ps.stQMask = r.qMask; ps.stWp = r.Wp; ps.stN = r.n; ps.stDense = r.dense;
      if (useSt16 && didStAct16) *didStAct16 = true;
      auto ks = (r.src == 0)
              ? (useSt16 ? (useStE8 ? atomQkvSt90LnK_(0, true, true, false, true)
                                    : atomQkvSt90LnK_(0, true, true, false, false))
                         : atomQkvSt90LnK_(0, false, false, false, false))
              : (useSt16 ? (useStSkip16 ? (useStE8 ? atomQkvSt90LnK_(1, true, true, true,  true)
                                                   : atomQkvSt90LnK_(1, true, true, true,  false))
                                        : (useStE8 ? atomQkvSt90LnK_(1, true, true, false, true)
                                                   : atomQkvSt90LnK_(1, true, true, false, false)))
                         : (useStSkip16 ? atomQkvSt90LnK_(1, false, false, true,  false)
                                        : atomQkvSt90LnK_(1, false, false, false, false)));
      if (!fresh8) pdlLaunch(ks.fn, dim3(grid64), dim3(ks.threads), (size_t)ks.smem, ps);
      else         ks.fn<<<grid64, ks.threads, ks.smem, STREAM>>>(ps);
      return;
    }
    if (useCond16 && useAct16 && fuseQkvRoute(A, q1, qg, kv) != 1) fuseMismatch();
    if (pdl64 && !fresh) pdlLaunch(k.fn, dim3(grid64), dim3(k.threads), (size_t)k.smem, p);
    else k.fn<<<grid64, k.threads, k.smem, STREAM>>>(p);
    return;
  }
  if (preNormed) { const auto kd = atomQkv90LnK_(true); kd.fn<<<grid64, kd.threads, kd.smem, STREAM>>>(p); }
  else           { const auto kd = atomQkv90LnK_(false); kd.fn<<<grid64, kd.threads, kd.smem, STREAM>>>(p); }
}

inline bool atomFfnLate1AOn() {
  static const bool on = !(getenv("AF3_ATOM_FFN_LATE1A") && !atoi(getenv("AF3_ATOM_FFN_LATE1A")));
  return on;
}
inline bool useLn(int C, int H, size_t A) {
  static const bool on = hopperKernels() && !(getenv("AF3_AFFN90") && !atoi(getenv("AF3_AFFN90")));
  return on && C == 128 && H >= 64 && (H & 63) == 0 && A >= 64;
}

inline bool canAtom64S5Chain(size_t A, size_t q1, const void* qg = nullptr, const void* kv = nullptr) {
  static const int qkvTOn = getenv("AF3_AQKVT") ? atoi(getenv("AF3_AQKVT")) : 1;
  static const int ffnTOn = getenv("AF3_AFFNT") ? atoi(getenv("AF3_AFFNT")) : 1;
  static const bool atom64Opt = !(getenv("AF3_ATOM64_OPT") && !atoi(getenv("AF3_ATOM64_OPT")));
  static const bool s5Env64 = !(getenv("AF3_ATOM_S5") && !atoi(getenv("AF3_ATOM_S5")));
  static const bool foldOn = !(getenv("AF3_ATOM_FOLD") && !atoi(getenv("AF3_ATOM_FOLD")));
  if (!useQkvLn(128, 128, A) || !useLn(128, 256, A)) return false;
  if (!atom64Opt || !s5Env64 || !foldOn) return false;
  if (q1 == 0 || (q1 % 8) != 0 || A != 5 * q1) return false;   // (the S5 kernels test one row of 8 for all: idx0 < A)
  const bool tAsN = atomsAsNRule(A, q1);
  if ((qkvTOn && (qkvTOn == 2 || tAsN)) || (ffnTOn && (ffnTOn == 2 || tAsN))) return false;
  if (qg && (((uintptr_t)qg & 15) != 0)) return false;
  if (kv && (((uintptr_t)kv & 15) != 0)) return false;
  return true;
}


// Armed only inside the final decoder block of a captured step.
struct OrbitDecoderState {
  float* dst = nullptr;
  const float *mask = nullptr, *scale = nullptr, *offset = nullptr, *wp = nullptr;
  int stride = 0;
  bool launched = false;
};
inline LF_TLS OrbitDecoderState orbitDec{};

inline void runLn(float* act, const half* y, const float* gate, const float* scale, const float* shift, half* out,
                  const half* wtr2, const half* wup, const half* wdn,
                  const float* tg, const float* postMask,
                  int A, int q1, int H, float eps, bool up = false, bool roundOut = false, half* act16Out = nullptr,
                  const uint4* scSh16 = nullptr, const half* gate16 = nullptr, const half* tg16 = nullptr,
                  const __nv_bfloat16* actIn16 = nullptr, __nv_bfloat16* actOut16 = nullptr,
                  bool* didActOut16 = nullptr, bool skipAct32 = false, bool* didSkipAct32 = nullptr) {
  if (didActOut16) *didActOut16 = false;
  if (didSkipAct32) *didSkipAct32 = false;
  struct Packed { half *up = nullptr, *dn = nullptr, *u = nullptr; bool hasTr2 = false;
                  uint8_t *up8 = nullptr, *dn8 = nullptr; float* sc8 = nullptr; };      // (atomFfn90Ln2K<E8>'s, made at its first call)
  static std::map<const half*, Packed> packed;
  static const bool hook = (FORGET_HOOKS.push_back([] { packed.clear(); }), true);
  (void)hook;
  const int nChunks = H / 64;
  const bool hasTr2 = wtr2 != nullptr;
  auto& pk = packed[wup];
  const bool fresh = !pk.up;
  if (!pk.up) {
    pk.hasTr2 = hasTr2;
    pk.up = wpool<half>((size_t)(2 * H + (hasTr2 ? 128 : 0)) * 128);
    pk.dn = wpool<half>((size_t)H * 128);
    if (up) {
      pk.u = wpool<half>((size_t)H * 128);
      if (hasTr2) packAtomFfnWAttUp3K<<<(unsigned)(((size_t)(2 * H + 128) * 128 + 255) / 256), 256, 0, STREAM>>>(wtr2, wup, pk.up, pk.u, H);
      else        packAtomFfnWUp3K<<<(unsigned)(((size_t)2 * H * 128 + 255) / 256), 256, 0, STREAM>>>(wup, pk.up, pk.u, H);
    } else {
      if (hasTr2) packAtomFfnWAttUpK<<<(unsigned)(((size_t)(2 * H + 128) * 128 + 255) / 256), 256, 0, STREAM>>>(wtr2, wup, pk.up, H);
      else        packAtomFfnWUpK<<<(unsigned)(((size_t)2 * H * 128 + 255) / 256), 256, 0, STREAM>>>(wup, pk.up, H);
    }
    packAtomFfnWDnK<<<(unsigned)(((size_t)H * 128 + 255) / 256), 256, 0, STREAM>>>(wdn, pk.dn, H);
  }
  LnParams p{};
  p.tm_up = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pk.up, {128, 128, (uint64_t)(nChunks + (hasTr2 ? 1 : 0))}, {256, 32768}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_dn = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pk.dn, {64, 128, (uint64_t)nChunks}, {128, 16384}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_u = up ? tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pk.u, {128, 64, (uint64_t)nChunks}, {256, 16384}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B) : p.tm_dn;
  p.act = act; p.y = y; p.gate = gate; p.scale = scale; p.shift = shift;
  p.scSh16 = scSh16; p.gate16 = gate16; p.tg16 = tg16; p.actIn16 = actIn16; p.actOut16 = actOut16;
  p.out = out; p.tg = tg; p.postMask = postMask;
  p.A = A; p.q1 = q1; p.nChunks = nChunks; p.invQ = q1 > 0 ? (0xffffffffu / (unsigned)q1) : 0u; p.eps = eps; p.roundOut = roundOut; p.act16Out = act16Out;
  p.lnI = (atomLnInterleaved() ? 1 : 0) | (atomPf1On() ? 2 : 0);
  // the atoms-as-N kernel when 80-atom tiles take fewer rows a busiest SM (atomsAsN; AF3_AFFNT=0: never, =2: always)
  static const int tOn = getenv("AF3_AFFNT") ? atoi(getenv("AF3_AFFNT")) : 1;
  static const bool sactOn = !(getenv("AF3_ATOM_SACT") && !atoi(getenv("AF3_ATOM_SACT")));
  static const bool fullEnv = !(getenv("AF3_ATOM_FULL") && !atoi(getenv("AF3_ATOM_FULL")));
  static const bool regActEnv = !(getenv("AF3_ATOM_REGACT") && !atoi(getenv("AF3_ATOM_REGACT")));
  if (!up && tOn && (tOn == 2 || atomsAsNRule((size_t)A, (size_t)(q1 > 0 ? q1 : 0)))) {
    const unsigned gridT = (unsigned)((A + 79) / 80);
    static const bool pdl = !(getenv("AF3_ATOM_PDL") && !atoi(getenv("AF3_ATOM_PDL")));
    const bool useFull = fullEnv && sactOn && ((A % 80) == 0) && (q1 >= 10);
    const bool useRegAct = useFull && regActEnv;
    // (S5: five samples of 16 x grid atoms - a block takes 16 positions in all five; atomffn90t.cuh. AF3_ATOM_S5=0: off)
    static const bool s5Env = !(getenv("AF3_ATOM_S5") && !atoi(getenv("AF3_ATOM_S5")));
    const bool useS5 = s5Env && useRegAct && q1 > 0 && A == 5 * q1 && (q1 % 16) == 0;
    auto k = useS5     ? (hasTr2 ? atomFfn90LnTK_(true, 80, true, true, true, true) : atomFfn90LnTK_(false, 80, true, true, true, true))
           : useRegAct ? (hasTr2 ? atomFfn90LnTK_(true, 80, true, true, true)  : atomFfn90LnTK_(false, 80, true, true, true))
           : useFull   ? (hasTr2 ? atomFfn90LnTK_(true, 80, true, true)        : atomFfn90LnTK_(false, 80, true, true))
           : sactOn    ? (hasTr2 ? atomFfn90LnTK_(true, 80, true, false)       : atomFfn90LnTK_(false, 80, true, false))
                       : (hasTr2 ? atomFfn90LnTK_(true, 80, false, false)      : atomFfn90LnTK_(false, 80, false, false));
    if (pdl && !fresh) pdlLaunch(k.fn, dim3(gridT), dim3(k.threads), (size_t)k.smem, p);
    else k.fn<<<gridT, k.threads, k.smem, STREAM>>>(p);
    return;
  }
  const unsigned grid = (unsigned)((A + 63) / 64);
  if (up) {
    if (hasTr2) { const auto kd = atomFfn90LnK_(true, true); kd.fn<<<grid, kd.threads, kd.smem, STREAM>>>(p); }
    else        { const auto kd = atomFfn90LnK_(true, false); kd.fn<<<grid, kd.threads, kd.smem, STREAM>>>(p); }
  } else {
    static const bool atom64Opt = !(getenv("AF3_ATOM64_OPT") && !atoi(getenv("AF3_ATOM64_OPT")));
    static const bool pdl64 = !(getenv("AF3_ATOM_PDL") && !atoi(getenv("AF3_ATOM_PDL")));
    static const bool s5Env64 = !(getenv("AF3_ATOM_S5") && !atoi(getenv("AF3_ATOM_S5")));
    if (atom64Opt) {
      const bool useS5 = s5Env64 && q1 > 0 && A == 5 * q1 && (q1 % 8) == 0;
      const bool useCond16 = useS5 && hasTr2 && !out && scSh16 != nullptr && gate16 != nullptr && tg16 != nullptr;
      const bool useAct16In  = useS5 && hasTr2 && !out && actIn16 != nullptr;
      const bool useAct16Out = useS5 && hasTr2 && !out && actOut16 != nullptr;
      const bool useG306b = useS5 && hasTr2 && (atomG306bOn() || useCond16 || useAct16In || useAct16Out);
      if (useAct16Out && didActOut16) *didActOut16 = true;
      if (skipAct32 && useG306b && useCond16 && useAct16In && !useAct16Out && !out && act16Out != nullptr) {
        p.act = nullptr;
        if (didSkipAct32) *didSkipAct32 = true;
      }
      auto orbitSelect = [&](bool two, bool e8) {
        const auto& d = orbitDec;
        if (!useCond16 || !useAct16In || useAct16Out || !useG306b || act16Out || !act ||
            up || out || !roundOut || !d.dst || !d.mask || !d.scale || !d.wp ||
            d.stride != 4 || d.launched || FUSEQ.armed ||
            ((uintptr_t)d.dst & 15u) != 0) noKernel("orbitDecoder inputs");
        p.orbitUpd = d.dst;
        p.orbitMask = d.mask;
        p.orbitScale = d.scale;
        p.orbitOffset = d.offset;
        p.orbitWp = d.wp;
        auto instance = orbitDecoderSel(d.stride, two, e8);
        if (!instance.fn) noKernel("orbitDecoderSel");
        CK(instance.err);
        orbitDec.launched = true;
        static const bool decTrace = getenv("AF3_ORBIT_DEC_TRACE") != nullptr;
        if (decTrace)
          fprintf(stderr, "[ORBIT_DEC] stride=%d rows=%d two=%d e8=%d\n", d.stride, A, (int)two, (int)e8);
        return instance;
      };
      auto k = useG306b ? (useCond16
                   ? (useAct16In ? (useAct16Out ? atomFfn90LnK_(false, true, true, true, true, true,  true,  true)
                                                : atomFfn90LnK_(false, true, true, true, true, true,  true,  false))
                                 : (useAct16Out ? atomFfn90LnK_(false, true, true, true, true, true,  false, true)
                                                : atomFfn90LnK_(false, true, true, true, true, true,  false, false)))
                   : (useAct16In ? (useAct16Out ? atomFfn90LnK_(false, true, true, true, true, false, true,  true)
                                                : atomFfn90LnK_(false, true, true, true, true, false, true,  false))
                                 : (useAct16Out ? atomFfn90LnK_(false, true, true, true, true, false, false, true)
                                                : atomFfn90LnK_(false, true, true, true, true, false, false, false))))
               : useS5  ? (hasTr2 ? atomFfn90LnK_(false, true, true, true)  : atomFfn90LnK_(false, false, true, true))
                        : (hasTr2 ? atomFfn90LnK_(false, true, true, false) : atomFfn90LnK_(false, false, true, false));
      // (fable 12-19: atomFfn90Ln2K, two blocks an SM, when the tiles are more than one wave. AF3_ATOM_2X=0: never, 1: all 4 modes, 2: always, 3: bf16-input calls only, 4: --approx cond16 calls (default, keeps plain 8b/16b bit-exact))
      static const int twoX = getenv("AF3_ATOM_2X") ? atoi(getenv("AF3_ATOM_2X")) : 4;
      static const int sms2 = [] { int d, n; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d)); return n; }();
      if (useG306b && nChunks == 4 && twoX && (twoX == 2 || grid > (unsigned)sms2) && (twoX != 3 || useAct16In) && (twoX != 4 || useCond16)) {
        // (fable 12-19, level 2 only and never under --no-fp8: the up and down products e4m3. AF3_ATOM_FFN_E8=0: the f16 form; AF3_ATOM_FFN_HS: the
        //  scale of the hidden tile, a power of two)
        static const bool e8Env = fp8TriHopper() && !(getenv("AF3_ATOM_FFN_E8") && !atoi(getenv("AF3_ATOM_FFN_E8")));
        const bool e8On = e8Env && lfmath::allowApprox2() && !atomFfnKeepsF16((size_t)A) && !(atomFfnLate1AOn() && lfmath::DIFF_LATE_1A);  // (the level is a job's, not the process's: asked at every dispatch)
        if (e8On && useCond16) {
          lfmath::ATOM_FFN_E8_USED = true;
          static const float hS = [] {                    // (a power of two from 1/16 to 64; anything else is the default)
            const float v = getenv("AF3_ATOM_FFN_HS") ? (float)atof(getenv("AF3_ATOM_FFN_HS")) : 4.f;
            for (float t = 0.0625f; t <= 64.f; t *= 2.f) if (v == t) return v;
            return 4.f;
          }();
          const bool fresh8 = fresh || !pk.up8;          // (the packers run before this launch: no early start beside them)
          if (!pk.up8) {
            const int nUp = nChunks * 128 * 128, nDn = nChunks * 128 * 64;
            const half* upCh = pk.up + (hasTr2 ? (size_t)128 * 128 : 0);
            pk.up8 = wpool<uint8_t>((size_t)nUp); pk.dn8 = wpool<uint8_t>((size_t)nDn);
            pk.sc8 = wpool<float>(8);
            unsigned* mx = reinterpret_cast<unsigned*>(pk.sc8 + 4);
            CK(cudaMemsetAsync(pk.sc8, 0, 8 * sizeof(float), STREAM));
            tri90::absMaxHK<<<(unsigned)((nUp + 255) / 256), 256, 0, STREAM>>>(upCh, (size_t)nUp, mx);
            tri90::absMaxHK<<<(unsigned)((nDn + 255) / 256), 256, 0, STREAM>>>(pk.dn, (size_t)nDn, mx + 1);
            packAtomFfnE8K<<<(unsigned)((nUp + nDn + 255) / 256), 256, 0, STREAM>>>(upCh, pk.dn, pk.up8, pk.dn8, mx, pk.sc8, nUp, nDn, 1.f, hS);
          }
          p.tm_u  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, pk.up8, {128, 128, (uint64_t)nChunks}, {128, 16384}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
          p.tm_dn = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, pk.dn8, {64, 128, (uint64_t)nChunks}, {64, 8192}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
          p.e8sc = pk.sc8; p.e8h = hS;
          if (FUSEQ.armed && !p.out && !p.act16Out && useCond16 && useAct16Out && pdl64 && !fresh8 && actOut16 == FUSEQ.a.act16 &&
              fuseQkvRoute(A, q1, FUSEQ.a.qg, FUSEQ.a.kv) == 3 && QKV_PACKED8 && QKV_PACKED8->count(FUSEQ.a.wq) && (*QKV_PACKED8)[FUSEQ.a.wq]) {
            LnQParams pq{};
            static_cast<LnParams&>(pq) = p;
            pq.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, (*QKV_PACKED8)[FUSEQ.a.wq], {128, 128, 4}, {128, 16384}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
            pq.qScSh16 = FUSEQ.a.qScSh16; pq.kScSh16 = FUSEQ.a.kScSh16; pq.qg = FUSEQ.a.qg; pq.kv = FUSEQ.a.kv; pq.qEps = eps;
            bool didOut8 = false;
            if (FUSEQ.nextOut8 && FUSEQ.nextQBias) {
              pq.qBias8 = FUSEQ.nextQBias; pq.pvOvf8 = FUSEQ.nextOvf; pq.qPreScale8 = FUSEQ.nextQScale;
              didOut8 = true;
            }
            FUSEQ.nextOut8 = false;
            auto kq = didOut8 ? (useAct16In ? atomFfnQkv90Ln2K_(true, true, true)  : atomFfnQkv90Ln2K_(false, true, true))
                              : (useAct16In ? atomFfnQkv90Ln2K_(true, true, false) : atomFfnQkv90Ln2K_(false, true, false));
            pdlLaunch(kq.fn, dim3(grid), dim3(kq.threads), (size_t)kq.smem, pq);
            FUSEQ.f = FUSEQ.a; FUSEQ.f.A = A; FUSEQ.f.q1 = q1; FUSEQ.f.route = 3; FUSEQ.f.eps = eps; FUSEQ.f.out8 = didOut8; FUSEQ.armed = false; FUSEQ.done = true; FUSEQ.age = 0;
            return;
          }
          auto k8 = useAct16In ? (useAct16Out ? atomFfn90Ln2K_(true, true, true,  true,  true) : atomFfn90Ln2K_(true, true, true,  false, true))
                               : (useAct16Out ? atomFfn90Ln2K_(true, true, false, true,  true) : atomFfn90Ln2K_(true, true, false, false, true));
          if (orbitDec.stride) k8 = orbitSelect(true, true);
          if (pdl64 && !fresh8) pdlLaunch(k8.fn, dim3(grid), dim3(k8.threads), (size_t)k8.smem, p);
          else k8.fn<<<grid, k8.threads, k8.smem, STREAM>>>(p);
          return;
        }
        // Bit-exact FP16 FFN + E8 QKV fusion (DIFF_LATE_1A fine-sigma steps & atomFfnKeepsF16 lengths). AF3_ATOM_LATE_FQ=0: off.
        static const bool lateFqOn = !(getenv("AF3_ATOM_LATE_FQ") && !atoi(getenv("AF3_ATOM_LATE_FQ")));
        if (lateFqOn && fp8TriHopper() && FUSEQ.armed && !p.out && !p.act16Out && useCond16 && useAct16Out && pdl64 && !fresh &&
            actOut16 == FUSEQ.a.act16 && fuseQkvRoute(A, q1, FUSEQ.a.qg, FUSEQ.a.kv) == 3 &&
            QKV_PACKED8 && QKV_PACKED8->count(FUSEQ.a.wq) && (*QKV_PACKED8)[FUSEQ.a.wq]) {
          LnQParams pq{};
          static_cast<LnParams&>(pq) = p;
          pq.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, (*QKV_PACKED8)[FUSEQ.a.wq], {128, 128, 4}, {128, 16384}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
          pq.qScSh16 = FUSEQ.a.qScSh16; pq.kScSh16 = FUSEQ.a.kScSh16; pq.qg = FUSEQ.a.qg; pq.kv = FUSEQ.a.kv; pq.qEps = eps;
          bool didOut8 = false;
          if (FUSEQ.nextOut8 && FUSEQ.nextQBias) {
            pq.qBias8 = FUSEQ.nextQBias; pq.pvOvf8 = FUSEQ.nextOvf; pq.qPreScale8 = FUSEQ.nextQScale;
            didOut8 = true;
          }
          FUSEQ.nextOut8 = false;
          auto kq = didOut8 ? (useAct16In ? atomFfnQkv90Ln2K_(true, false, true,  true) : atomFfnQkv90Ln2K_(false, false, true,  true))
                            : (useAct16In ? atomFfnQkv90Ln2K_(true, false, false, true) : atomFfnQkv90Ln2K_(false, false, false, true));
          pdlLaunch(kq.fn, dim3(grid), dim3(kq.threads), (size_t)kq.smem, pq);
          FUSEQ.f = FUSEQ.a; FUSEQ.f.A = A; FUSEQ.f.q1 = q1; FUSEQ.f.route = 3; FUSEQ.f.eps = eps; FUSEQ.f.out8 = didOut8; FUSEQ.armed = false; FUSEQ.done = true; FUSEQ.age = 0;
          return;
        }
        if (FUSEQ.armed && !p.out && !p.act16Out && useCond16 && useAct16Out && pdl64 && !fresh && actOut16 == FUSEQ.a.act16 &&
            fuseQkvRoute(A, q1, FUSEQ.a.qg, FUSEQ.a.kv) == 2 && QKV_PACKED && QKV_PACKED->count(FUSEQ.a.wq) && (*QKV_PACKED)[FUSEQ.a.wq]) {
          LnQParams pq{};
          static_cast<LnParams&>(pq) = p;
          pq.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, (*QKV_PACKED)[FUSEQ.a.wq], {128, 128, 4}, {256, 32768}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
          pq.qScSh16 = FUSEQ.a.qScSh16; pq.kScSh16 = FUSEQ.a.kScSh16; pq.qg = FUSEQ.a.qg; pq.kv = FUSEQ.a.kv; pq.qEps = eps;
          bool didOut8 = false;
          if (!fp8TriHopper() && FUSEQ.nextOut8 && FUSEQ.nextQBias) {
            pq.qBias8 = FUSEQ.nextQBias; pq.pvOvf8 = FUSEQ.nextOvf; pq.qPreScale8 = FUSEQ.nextQScale;
            didOut8 = true;
          }
          FUSEQ.nextOut8 = false;
          auto kq = didOut8 ? (useAct16In ? atomFfnQkv90Ln2K_(true, false, true)  : atomFfnQkv90Ln2K_(false, false, true))
                            : (useAct16In ? atomFfnQkv90Ln2K_(true, false, false) : atomFfnQkv90Ln2K_(false, false, false));
          pdlLaunch(kq.fn, dim3(grid), dim3(kq.threads), (size_t)kq.smem, pq);
          FUSEQ.f = FUSEQ.a; FUSEQ.f.A = A; FUSEQ.f.q1 = q1; FUSEQ.f.route = 2; FUSEQ.f.eps = eps; FUSEQ.f.out8 = didOut8; FUSEQ.armed = false; FUSEQ.done = true; FUSEQ.age = 0;
          return;
        }
        auto k2 = useCond16
                ? (useAct16In ? (useAct16Out ? atomFfn90Ln2K_(true, true,  true,  true)  : atomFfn90Ln2K_(true, true,  true,  false))
                              : (useAct16Out ? atomFfn90Ln2K_(true, true,  false, true)  : atomFfn90Ln2K_(true, true,  false, false)))
                : (useAct16In ? (useAct16Out ? atomFfn90Ln2K_(true, false, true,  true)  : atomFfn90Ln2K_(true, false, true,  false))
                              : (useAct16Out ? atomFfn90Ln2K_(true, false, false, true)  : atomFfn90Ln2K_(true, false, false, false)));
        if (orbitDec.stride) k2 = orbitSelect(true, false);
        if (pdl64 && !fresh) pdlLaunch(k2.fn, dim3(grid), dim3(k2.threads), (size_t)k2.smem, p);
        else k2.fn<<<grid, k2.threads, k2.smem, STREAM>>>(p);
        return;
      }
      // (fable 12-19: atomFfn90Ln2XK, the byte-exact two-block form, for the f32 calls the block above leaves on the 64-row
      //  kernel. AF3_ATOM_2XE=0: never, 2: also at one wave of tiles)
      static const int twoE = getenv("AF3_ATOM_2XE") ? atoi(getenv("AF3_ATOM_2XE")) : 1;
      if (useG306b && nChunks == 4 && twoE && (twoE == 2 || grid > (unsigned)sms2) && !useCond16 && !useAct16In && !useAct16Out && act) {
        if (pdl64 && !fresh) { const auto kd = atomFfn90Ln2XK_(true); pdlLaunch(kd.fn, dim3(grid), dim3(kd.threads), (size_t)kd.smem, p); }
        else { const auto kd = atomFfn90Ln2XK_(true); kd.fn<<<grid, kd.threads, kd.smem, STREAM>>>(p); }
        return;
      }
      if (FUSEQ.armed && !p.out && !p.act16Out && useCond16 && useAct16Out && nChunks == 4 && pdl64 && !fresh && grid <= (unsigned)sms2 &&
          actOut16 == FUSEQ.a.act16 && fuseQkvRoute(A, q1, FUSEQ.a.qg, FUSEQ.a.kv) == 1 &&
          QKV_PACKED && QKV_PACKED->count(FUSEQ.a.wq) && (*QKV_PACKED)[FUSEQ.a.wq]) {
        LnQParams pq{};
        static_cast<LnParams&>(pq) = p;
        pq.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, (*QKV_PACKED)[FUSEQ.a.wq], {128, 128, 4}, {256, 32768}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
        pq.qScSh16 = FUSEQ.a.qScSh16; pq.kScSh16 = FUSEQ.a.kScSh16; pq.qg = FUSEQ.a.qg; pq.kv = FUSEQ.a.kv; pq.qEps = eps;
        FUSEQ.nextOut8 = false;
        if (useAct16In) { const auto kd = atomFfnQkv90LnK_(true); pdlLaunch(kd.fn, dim3(grid), dim3(kd.threads), (size_t)kd.smem, pq); }
        else            { const auto kd = atomFfnQkv90LnK_(false); pdlLaunch(kd.fn, dim3(grid), dim3(kd.threads), (size_t)kd.smem, pq); }
        FUSEQ.f = FUSEQ.a; FUSEQ.f.A = A; FUSEQ.f.q1 = q1; FUSEQ.f.route = 1; FUSEQ.f.eps = eps; FUSEQ.f.out8 = false; FUSEQ.armed = false; FUSEQ.done = true; FUSEQ.age = 0;
        return;
      }
      if (orbitDec.stride) k = orbitSelect(false, false);
      if (pdl64 && !fresh) pdlLaunch(k.fn, dim3(grid), dim3(k.threads), (size_t)k.smem, p);
      else k.fn<<<grid, k.threads, k.smem, STREAM>>>(p);
      return;
    }
    if (hasTr2) { const auto kd = atomFfn90LnK_(false, true); kd.fn<<<grid, kd.threads, kd.smem, STREAM>>>(p); }
    else        { const auto kd = atomFfn90LnK_(false, false); kd.fn<<<grid, kd.threads, kd.smem, STREAM>>>(p); }
  }
}


}  // namespace affn90
