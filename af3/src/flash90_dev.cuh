// flash90_dev.cuh - flash90's types, device helpers and the declarations of the kernels compiled apart (flash90_stream16.cuh, flash90_stream8.cuh, flash90_core.cuh). No host state, no __device__ variable.
// flash90.cuh - the dense 32-wide grid (triangle) attention on Hopper (sm_90a): flashGrid2R's contract and arithmetic - q and the
// gate f16 out of qkvg ([row][pos][4W]: q, k, v, gate), the pair bias f16 (already times log2 e) seeding f16 scores, the speculative
// softmax in f16 pairs, P's row sums by the tensor cores, O in f32 - with the tiles by TMA and the products by wgmma.
//
// A block: one head, 64 queries, R grid rows sharing the bias tile. Warpgroup r (threads 128 r ..) is row r's softmax: Q in registers
// (the A operand of Q K^T), per 64-key tile the scores seeded from the bias tile by ldmatrix (an 8x8 matrix's thread layout is the
// accumulator's), S += Q K^T (wgmma m64n64k16, f16 accumulators, K as TMA laid it: 64-byte rows, 64B swizzle), P = 2^(S - ref) in
// f16 pairs - which ARE the A fragments of O += P V (m64n32k16, V N-major as TMA laid it, the instruction's transposed B) and of the
// row sum (m64n8k16 against ones). One more warp issues the loads through a ring of NST stages (the bias tile, R K tiles, R V tiles).
#pragma once
#include <cuda.h>

#include <map>
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
#include "flash90_sp_long64.h"
#endif
namespace fl90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_FL90 1
#else
#define LF_FL90 0
#endif
constexpr int BQ = 64, BK = 64;
constexpr int BIAS_B = BQ * BK * 2;                           // a bias tile 8 KB
// D: the head's width - 32 (the trunk's), or 16 (the template stack's): a K or V tile is 64 keys of D halves, 4 KB or 2
template <int R, int NST, int D = 32> struct Lay {
  static constexpr int KV_B = BK * D * 2;
  static constexpr int STAGE = BIAS_B + R * 2 * KV_B;          // bias | K r, V r ...
  static constexpr int QG = R * 2 * KV_B;                      // a work item's queries and gates: Q r, G r ... (two slots)
  static constexpr int ONES = NST * STAGE, QGS = ONES + 2048, YS = QGS + 2 * QG, BARS = YS + R * BQ * D * 2;
  static constexpr int BYTES = BARS + (2 * NST + 4) * 8 + 1024;
  static constexpr int THREADS = R * 128 + 32;
};
static_assert(Lay<4, 3>::BYTES <= 232448, "flash90 shared memory");
static_assert(Lay<2, 3, 64>::BYTES <= 232448, "flash90 shared memory, 64-wide heads");
// (#771, from Zhen Cao's report: the softmax reads a stage's bias / keys with ordinary loads, the next TMA write to that stage goes
//  through the async proxy. The barrier orders the threads, a fence in the issuing thread (after `barWait(empty + s, ..)`) orders the two proxies. GH200, 8-bit
//  4x4 kernel, 800-1,400 tokens: -0.6 .. +1.3 ms a fold, level; same bytes.)
struct GateOut {
  bool want = false, in = false, att = false, out = false;
  bool sparseOk = false;     // (block-sparse pair attention: Pairformer blocks >= skipB)
  int spKey = -1;            // (#1244: 2 x Pairformer block + ending: the attention's own mask slot)
  bool out8Want = false, out8 = false;   // (#438B: gathered written directly as e4m3 [n][n][128])
  bool qh = false;           // (QH: the f16 queries were written times qs)
  float qs = 0.f; bool q8 = false;   // (the caller's score scale times log2 e, armed with `want`; q8: gin90 wrote the queries e4m3 at qs / 4)
  bool k8 = false;           // (gin90 wrote the keys e4m3 at x4, bytes at the head of their quarter; flash90 must take them so)
  float vScale = 1.f;        // (V written as vScale x V for PV_HACC headroom, undone in flash90 PV_HACC write-out; 1 whenever unscaled)
  float vShift = 0.f;        // (V written as V + vShift, gout90::qkvVShift: subtracted in the PV_HACC write-outs; 0 whenever the producer folded none)
  const half* Wq = nullptr; const float* gamma = nullptr; const float* beta = nullptr; const float* qb = nullptr;
};
constexpr size_t SP_SMP_HALVES = (size_t)4 * 32 * 4 * 2048;     // [head][query tile][sample][key]
// (#1244 host-only zero-launch selector reuse, mode 2 only: AF3_FL_SP_SEL = bitmask of sparse passes that run the selector
//  (bit 0 always forced on). On reuse passes launchSpSel skips BOTH selector kernels completely and the attention consumes
//  the slot written by the last select pass via a separate reuse CUDA graph -> zero selector launches, zero PDL bubbles.)
constexpr int SP_SLOTS = 128;
constexpr int SP_CONF_SLOT_BASE = 96;   // (BIO-RAT #1155: slots 96..103 = the confidence blocks, trunk 0..95, MSA stacks 112..)
constexpr int SP_CONF_SLOT_CNT  = 8;
constexpr size_t SP_SLOT_WORDS = 70656;     // header 16 + masks 512 * 4 * 32 + pad, bias LSE 4096 at 65568, bad flags after it
constexpr int SP_GATE_SLOTS = 8;
constexpr size_t SP_GATE_WORDS = 16 + (size_t)512 * 4 * 32;
struct PvHaccPlan {
  int mode = 0;        // 0=FP32 PV, 1=HACC+EF14, 2=HACC+EF16, 3=HACC+#192s/#195 (EF24)
  bool use4x3 = false; // true iff 4x3 runs (requires mode>=1)
  bool use195 = false; // true iff #195: (16P)[V/256 | 1/256], outScale=1.0, threshold=c+9.5 (vs c+5.5)
  int vScaleK = 0;     // 0=unscaled, >0 => V written as 2^-vScaleK (4 plain/EF14/EF16, 8 for #192s/#195 liftK=4)
  int liftK = 0;       // 0=unit P (ONES=1.0), 4=16P (ONES=1/16, or 1/256 under use195)
  bool use246 = false; // true iff #246 (native exp2, mode 2): P[V/256 | 1/16], outScale=16, threshold=+8.5 (AF3_FL_246=1)
  float vScale() const { return mode >= 1 && vScaleK > 0 ? ldexpf(1.f, -vScaleK) : 1.f; }
  float outScale() const {
    const int onesK = use195 ? (liftK + 4) : (use246 ? 4 : liftK);
    return mode >= 1 && vScaleK > onesK ? ldexpf(1.f, vScaleK - onesK) : 1.f;
  }
};

struct Params {
  CUtensorMap mq;            // qkvg f16 [rows][n][4W]: dims {4W, n, rows}, box {32, 64, 1}, 64B swizzle
  CUtensorMap mb;            // bias f16 [heads][n][stride]: dims {stride, n, heads}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mk8;           // K8: qkvg as bytes, box {32, 64, 1}, 32B swizzle: a head's e4m3 keys
  CUtensorMap mq8;           // Q8: the same box unswizzled: an item's e4m3 queries
  CUtensorMap mg;            // qkvg again, box {32, 64, 1} unswizzled: a work item's q and gate tiles, read by plain loads
  bool k8t = false, biasT = false;   // (biasT, #333: the bias is stored [h][key][query] - 4x4 PV8T kernels only)
  // (#1213, DANIAL + ChatGPT: packed into the 62B/126B alignment gap before mk8t; preserves every field offset & 1088/1152 size)
  uint8_t rotMode = 0;
  uint32_t invG = 0, invQ = 0, invF = 0, invS = 0, invH = 0, invRg = 0;
  int fullWaves = 0, tailG0 = 0;
  CUtensorMap mk8t;          // (K8T, #332) the producer's e4m3 K blocks [rg][h][t][4 rows][64 keys][32 B]: box {32, 256, 1}, 32B swizzle
  CUtensorMap mv8t;          // (PV8T, #323) toutGin's e4m3 V^T tiles [row][tile * 128 + h * 32 + d][64 keys, permuted]: box {64, 32, 1}, 64B swizzle
  bool pv8t = false;
  uint8_t qHint = 0;         // (fable #664c: packed dense Q only - 1 = Q requests carry L2 evict_first, 2 = + bias requests evict_last)
  uint8_t qOrd = 0;          // (fable #670: packed dense Q only - 1 = head-major item order in streamRows8_4x4K)
  uint8_t bHint = 0;         // (fable #673: streamRows16_4x4K / 4x3K / streamRows8_4x4K - 1 = bias requests carry L2 evict_last)
  int qHp = 0;               // (fable #664b: packed dense Q - a head's rows start qHp rows after the previous head's; 0: interleaved)
  void* out; const float* qBias;
  size_t outRowStride, outPosStride;
  int n, heads, rows, items; float scale, outSc;
  float vsub = 0.f;          // (the producer's V shift, subtracted by PVAcc::packOut: O x inv - vsub)
  bool noGate;               // (GATE_OUT: no gate tiles, O left ungated)
  bool qPre = false;         // (QH: the queries arrive scaled)
  bool use195 = false;       // (ChatGPT #195 + #230b i1: ONES=1/256, outSc=1.0, threshold=c+9.5)
  bool use246 = false;       // (#246, the native-exp2 half-accumulator kernels: ONES=1/16, V/256, outSc=16, threshold=+8.5; after use195, whose offset stays C116's)
  // (ChatGPT #225c/e / Gemini #225d: byte-exact round-major tail balancing for mixed-size 4x3/4x4 items; tailP=INT_MAX disables)
  int tailP = 0x7fffffff;
  int tailE = 0, tailHA = 0, tailHB = 0, tailTotS = 0;
  int kvf = 0;               // (KV-first: the next item's first kvf stages are issued before the wait for the query slot; AF3_KVF.
                             //  Last field: every older field keeps its offset)
  bool blk32k = false;       // (Gemini C130 Blk32K: p.mk8 is contiguous 32 KiB [rg4*4+h][8*T][64][32] SW64)
  bool kv8p = false;         // (Gemini/ChatGPT #332 KV8P: p.mk8t is packed 16 KiB SW_NONE [4h][RT][8192 K8 SW32 + 8192 V8T SW64])
  int kv8pAtRg = 0;          // (global 4-row group offset at >> 2 for sliced attention)
  unsigned* pvOvf = nullptr; // (#356: canonical device address of LF_FL_PVOVF; fits in trailing 28B padding)
  float pv8Th = 4.5f;        // (claude: the PV8 steps' refresh offset, c + pv8Th + 1; 2.5 in the confidence head's last block, CONF_LAST_BLOCK)
  bool out8 = false;         // (#438B: write gathered directly as e4m3 [rows][n][128], 16B private LDSM order)
  uint8_t mProd = 0;         // (#723: streamRows16_4x4K, tail 33..48: bias / KV / Q from three producer warps, see flMultiProd48; in the tail
                             //  padding: every older field keeps its offset)
  bool q8_16 = false;        // (#1122 BIO-RAT Q8E4: 16a2 pre-scaled Q stored in E4M3, decoded to FP16 in SMEM before every product)
  int nk = 0;                // (#1223b: merged key tile count on TRUNK_COARSE passes; 0 = stock (n + BK - 1) / BK)
};
static_assert(sizeof(CUtensorMap) == 128 &&
              ((alignof(CUtensorMap) == 64 && sizeof(Params) == 1088) ||
               (alignof(CUtensorMap) == 128 && sizeof(Params) == 1152)),
              "fl90::Params size");
#define FL90_DEVI __device__ __forceinline__
#if LF_FL90
FL90_DEVI int tailBalItem(const Params& p, int k, int c, int G, int qtp, int nFull) {
  const int j = k - p.tailP, x = j * G + c;
  const int u = j * p.tailE + min(c, p.tailE), v = x - u;
  const int D = min(u, p.tailHA) + min(v, p.tailHB);
  const int nShort = qtp - nFull;
  if ((c < p.tailE) ? (u < p.tailHA) : (v < p.tailHB))
    return p.tailP * G + D + nShort * (D / nFull);
  const int rr = D + p.tailTotS - 1 - x;
  return p.tailP * G + nFull + rr + nFull * (rr / nShort);
}
FL90_DEVI bool split16Item(const Params& p, int k, int c, int G, int heads, int& q0, int& row0, int& h, bool& isPair) {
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
  const int rg = (heads == 4) ? (grp >> 2) : (int)__umulhi((uint32_t)grp + 1u, p.invH);
  h = grp - rg * heads;
  row0 = rg * 4;
  q0 = qStart * BQ;
  return true;
}
FL90_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
FL90_DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
FL90_DEVI void barArrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory"); }
FL90_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
FL90_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
// (fable #664c: a request with an L2 eviction policy from createpolicy; hint == false is tma3)
FL90_DEVI void tma3H(bool hint, uint64_t pol, uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  if (hint) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
  } else {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  }
}
FL90_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
FL90_DEVI void tma4(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, int c3) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5, %6}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
FL90_DEVI void loadKv4(uint32_t dst, const Params& p, uint64_t* bar, int h, int t, int row0) {
  if (p.blk32k)
    asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                 :: "r"(dst), "l"(&p.mk8), "r"(su(bar)), "r"(0), "r"(0), "r"(t * 8), "r"(row0 + h) : "memory");
  else
    asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                 :: "r"(dst), "l"(&p.mk8), "r"(su(bar)), "r"(h * 32), "r"(t * BK), "r"(1), "r"(row0) : "memory");
}
FL90_DEVI void tma3Mcast(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2), "h"(mask) : "memory");
}
FL90_DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
FL90_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
FL90_DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
template <int N> FL90_DEVI void fenceR(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
template <int N> FL90_DEVI void fenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
// shared-memory operand descriptors: K-major rows of 64 bytes as TMA's 64B swizzle lays them (8-row groups 512 B apart); the same
// tile read N-major (the transposed B: its 8-key groups 512 B apart along K); and 128-byte rows under the 128B swizzle
FL90_DEVI uint64_t desc64(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62); }
// ...and of 32 bytes (a 16-wide head's), the 32B swizzle
FL90_DEVI uint64_t desc32(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62); }
FL90_DEVI uint64_t desc128(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
// S[64 x 64, f16] += A[64 x 32 e4m3, registers] B[32 x 64 e4m3, K-major rows of 32 bytes] (K8)
FL90_DEVI void mmaS8(uint32_t (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]),
                 "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// A short final tile still consumes one whole TMA stage, but only the first 16 keys enter the softmax.
FL90_DEVI void mmaS8Tail(uint32_t (&d)[4], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.f16.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaS8Half(uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaSHalf(uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaS8_48(uint32_t (&d)[12], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaS48(uint32_t (&d)[12], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaSTail(uint32_t (&d)[4], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f16.f16.f16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// S[64 x 64, f16] += A[64 x 16 f16, registers] B[16 x 64 f16, K-major]
FL90_DEVI void mmaS(uint32_t (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]),
                 "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// SS (shared-A, shared-B) variants for streamRows16_4x2K (keeps Q in SMEM to fit 2 accumulators in 112 regs):
FL90_DEVI void mmaS_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]),
                 "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "l"(a), "l"(b));
}
FL90_DEVI void mmaS48_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, 1, 1, 1, 0, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11])
               : "l"(a), "l"(b));
}
FL90_DEVI void mmaSHalf_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1, 0, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "l"(a), "l"(b));
}
FL90_DEVI void mmaSTail_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f16.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "l"(a), "l"(b));
}
// E4M3 SS variants for streamRows8_4x2K (Q & K 32B-swizzled in SMEM, single k32 WGMMA):
FL90_DEVI void mmaS8_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]),
                 "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "l"(a), "l"(b));
}
FL90_DEVI void mmaS8_48_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11])
               : "l"(a), "l"(b));
}
FL90_DEVI void mmaS8Half_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "l"(a), "l"(b));
}
FL90_DEVI void mmaS8Tail_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.f16.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "l"(a), "l"(b));
}
// O[64 x 32, f32] += P[64 x 16 f16, registers] V[16 x 32 f16, N-major: the transposed B]
FL90_DEVI void mmaO(float (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
                 "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// P [V | 1] accumulates D value columns and 8 copies of the row sum in one WGMMA (H100A 731f257 / 162802f, generalized to all D).
FL90_DEVI void mmaOL(float (&l)[4], float (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
                 "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(l[0]), "+f"(l[1]), "+f"(l[2]), "+f"(l[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaOLH(uint32_t (&l)[2], uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(l[0]), "+r"(l[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void fenceH8(uint32_t (&d)[8]) {
  asm volatile("" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]));
}
FL90_DEVI void fenceH2(uint32_t (&d)[2]) { asm volatile("" : "+r"(d[0]), "+r"(d[1])); }
// bits 15 and 31 set where a packed pair's half is not finite: a half is inf or NaN when its five exponent bits are
// all set - + 0x0400 then carries into its sign bit, and the low half's carry stops at bit 15, which the mask cleared
FL90_DEVI uint32_t expCarry2(uint32_t h2) { return (h2 & 0x7c007c00u) + 0x04000400u; }
// (#1122 BIO-RAT PR #468: direct-register unpack of 16x32 E4M3 ldsm4x -> 2x4 FP16 HGMMA_RS A-fragments, +0 B SMEM)
FL90_DEVI void unpackQ8Reg(const uint32_t (&q8)[4], uint32_t (&qReg)[2][4], int g, int tig) {
  const int srcLo = (g << 2) | (tig >> 1), srcHi = srcLo | 2;
  const bool hi16 = (tig & 1) != 0;
#pragma unroll
  for (int kq = 0; kq < 2; ++kq) {
    const uint32_t w0 = __shfl_sync(~0u, q8[2 * kq],     srcLo);
    const uint32_t w1 = __shfl_sync(~0u, q8[2 * kq + 1], srcLo);
    const uint32_t w2 = __shfl_sync(~0u, q8[2 * kq],     srcHi);
    const uint32_t w3 = __shfl_sync(~0u, q8[2 * kq + 1], srcHi);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(qReg[kq][0]) : "h"((uint16_t)(hi16 ? (w0 >> 16) : (w0 & 0xffffu))));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(qReg[kq][1]) : "h"((uint16_t)(hi16 ? (w1 >> 16) : (w1 & 0xffffu))));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(qReg[kq][2]) : "h"((uint16_t)(hi16 ? (w2 >> 16) : (w2 & 0xffffu))));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(qReg[kq][3]) : "h"((uint16_t)(hi16 ? (w3 >> 16) : (w3 & 0xffffu))));
  }
}
template <bool HACC> struct PVAcc;
template <> struct PVAcc<false> {
  float o[16] = {}, l[4] = {};
  FL90_DEVI bool overflowed(int) const { return false; }
  FL90_DEVI uint32_t sideSum(const uint32_t*, int) const { return 0u; }
  FL90_DEVI void fence() { fenceF(o); fenceF(l); }
  FL90_DEVI void scale(float c0, float c1) {
#pragma unroll
    for (int et = 0; et < 4; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
    l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
  }
  FL90_DEVI void mma(const uint32_t* a, uint64_t b) { mmaOL(l, o, a, b); }
  FL90_DEVI float inv(int side, float num = 1.f) const { return num / (side ? l[2] : l[0]); }
  FL90_DEVI uint32_t packOut(int et, int side, float iv, float c = 0.f) const {
    const int pos = 4 * et + 2 * side;
    return asU32(__floats2half2_rn(o[pos] * iv - c, o[pos + 1] * iv - c));
  }
};
template <> struct PVAcc<true> {
  uint32_t o[8] = {}, l[2] = {};
  // not finite, any of a side's ten halves (LF_FL_PVOVF): a half is inf or NaN when its five exponent bits are all set -
  // + 0x0400 then carries into its sign bit, and the low half's carry stops at bit 15, which the mask cleared
  FL90_DEVI bool overflowed(int side) const {
    uint32_t m = (l[side] & 0x7c007c00u) + 0x04000400u;
#pragma unroll
    for (int et = 0; et < 4; ++et) { m |= (o[2 * et + side] & 0x7c007c00u) + 0x04000400u; }
    return (m & 0x80008000u) != 0u;
  }
  // a side's four output words (packOut's) and its '|1' sum, added (LF_FL_PVOVF)
  FL90_DEVI uint32_t sideSum(const uint32_t* r, int side) const {
    return asU32(__hadd2(__hadd2(__hadd2(asH2(r[0]), asH2(r[1])), __hadd2(asH2(r[2]), asH2(r[3]))), asH2(l[side])));
  }
  FL90_DEVI void fence() { fenceH8(o); fenceH2(l); }
  FL90_DEVI void scale(float c0, float c1) {
    const __half2 c0h = __float2half2_rn(c0), c1h = __float2half2_rn(c1);
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), c0h));
      o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), c1h));
    }
    l[0] = asU32(__hmul2(asH2(l[0]), c0h));
    l[1] = asU32(__hmul2(asH2(l[1]), c1h));
  }
  FL90_DEVI void scaleH(__half2 c0h, __half2 c1h) {   // (the factors already in half, a row each)
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), c0h));
      o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), c1h));
    }
    l[0] = asU32(__hmul2(asH2(l[0]), c0h));
    l[1] = asU32(__hmul2(asH2(l[1]), c1h));
  }
  FL90_DEVI void mma(const uint32_t* a, uint64_t b) { mmaOLH(l, o, a, b); }
  FL90_DEVI float inv(int side, float num = 1.f) const { return num / __low2float(asH2(side ? l[1] : l[0])); }
  FL90_DEVI uint32_t packOut(int et, int side, float iv, float c = 0.f) const {
    const float2 fv = __half22float2(asH2(o[2 * et + side]));
    return asU32(__floats2half2_rn(fv.x * iv - c, fv.y * iv - c));
  }
};
// O[64 x 64, f32] += P[64 x 16 f16, registers] V[16 x 64 f16, N-major] (a 64-wide head: chai-1's)
FL90_DEVI void mmaO64(float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
               "{%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
                 "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]),
                 "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaOL64(float (&l)[4], float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
               "{%36,%37,%38,%39}, %40, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
                 "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]),
                 "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(l[0]), "+f"(l[1]), "+f"(l[2]), "+f"(l[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// O[64 x 16, f32] += P[64 x 16 f16, registers] V[16 x 16 f16, N-major] (a 16-wide head)
// O[64 x 48, f32] += P[64 x 16 f16, registers] V[16 x 48 f16 under SW128]: the n32 and the n16 product in one instruction
// (d0 = columns 0..31, d1 = columns 32..47, the same registers the two instructions wrote).
FL90_DEVI void mmaO48(float (&d0)[16], float* d1, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, "
               "{%24,%25,%26,%27}, %28, 1, 1, 1, 1;\n"
               : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]), "+f"(d0[4]), "+f"(d0[5]), "+f"(d0[6]), "+f"(d0[7]), "+f"(d0[8]), "+f"(d0[9]),
                 "+f"(d0[10]), "+f"(d0[11]), "+f"(d0[12]), "+f"(d0[13]), "+f"(d0[14]), "+f"(d0[15]),
                 "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3]), "+f"(d1[4]), "+f"(d1[5]), "+f"(d1[6]), "+f"(d1[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaO16(float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaOL16(float (&l)[4], float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(l[0]), "+f"(l[1]), "+f"(l[2]), "+f"(l[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// l[64 x 8, f32] += P[64 x 16] 1[16 x 8]
FL90_DEVI void mmaL(float (&d)[4], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void ldsm4xT(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
FL90_DEVI void ldsm4x(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
// FA4-style pure-FP16x2 (HFMA2+ALU) exp2(x) for offloading saturated XU pipe (MUFU.EX2.F16) onto idle HFMA2+ALU pipes.
// Domain [-inf, +15.0]: clamps <=-26 -> n=-26 -> exact +0.0 for -inf & x<=-25.
// Magic 1566.0f (0x661e, ChatGPT) has +30 built into the low mantissa bits for the two-normal-factor subnormal split
// (floor((n+30)/2), floor((n+31)/2)); first scale uses exact ALU IADD3 (p + e1 - 0x3C003C00), degree-3 Taylor on [-0.5, 0.5]:
// max 1 ULP vs MUFU.EX2.F16 across all [-inf,+8], subnormal maxAbsErr 5.54e-8 (< hw 5.95e-8).
FL90_DEVI uint32_t ex2h2Fma(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-26.0f));
  const __half2 magic = __float2half2_rn(1566.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  const uint32_t zu = asU32(z);
  const uint32_t e1 = (zu << 9) & 0x7C007C00u;
  const uint32_t e2 = ((zu + 0x00010001u) << 9) & 0x7C007C00u;
  __half2 p = __hfma2(f, __float2half2_rn(0.05550411f), __float2half2_rn(0.24022651f));
  p = __hfma2(f, p, __float2half2_rn(0.69314718f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  const uint32_t r1 = asU32(p) + e1 - 0x3C003C00u;
  return asU32(__hmul2(asH2(r1), asH2(e2)));
}
// Single-factor pure-FP16x2 exp2(x) for common-shifted stepPipe (peaks stored as max - 6.0, so d = S - peaks <= +14.0):
// drops subnormal e2+HMUL2 split via magic=1039.0 (1024+15, 0x640F), clamp -15.0 (orig -21.0 -> exact +0.0), Chebyshev deg-2
// with exact p(0)=1 (0x3C00): normal-range [-14,+14] max rel err 0.00285 (2.92 x 2^-10), tail max abs err / 64 = 2^-21 (4.77e-7).
FL90_DEVI uint32_t ex2h2Fast(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-15.0f));
  const __half2 magic = __float2half2_rn(1039.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  __half2 p = __hfma2(f, __float2half2_rn(0.242641f), __float2half2_rn(0.703554f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  // Fable NOAND identity: z in [1024, 1055] has constant high exponent 25 (0x6400>>10), so (z<<10) - (25<<20) == (z<<10)&0x7C007C00.
  return asU32(p) + (asU32(z) << 10) - 0x3D903C00u;
}
// Fable EXP_FMA = 3: single-factor form (peaks stored as max - 6, clamp -15) with fitted deg-3 polynomial in f16
// (0x2b0b, 0x33c1, 0x398c): max 0.79 ULP / 5.6e-4 rel on [-14, 14].
FL90_DEVI uint32_t ex2h2Fast3(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-15.0f));
  const __half2 magic = __float2half2_rn(1039.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  __half2 p = __hfma2(f, __float2half2_rn(0.055023193359375f), __float2half2_rn(0.2423095703125f));
  p = __hfma2(f, p, __float2half2_rn(0.693359375f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  return asU32(p) + (asU32(z) << 10) - 0x3D903C00u;
}
// Fable EXP_FMA = 5: NO peak shift (peaks, threshold=8, and the 12 SFU lanes stay bit-identical to EXP_FMA=0).
// Clamp -22 (ChatGPT): masked -inf gives exact +0; magic 1046 = 1024 + 22 scales to p * 2^(n+7) (normal for n>=-20),
// then one HMUL2 by 2^-7 rounds subnormals in hardware: max 0.82 ULP on [-20, 8], exact rounding on 96.7% of f16 inputs.
FL90_DEVI uint32_t ex2h2Mid(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-22.0f));
  const __half2 magic = __float2half2_rn(1046.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  __half2 p = __hfma2(f, __float2half2_rn(0.055023193359375f), __float2half2_rn(0.2423095703125f));
  p = __hfma2(f, p, __float2half2_rn(0.693359375f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  return asU32(__hmul2(asH2(asU32(p) + (asU32(z) << 10) - 0x3D903C00u), __float2half2_rn(0.0078125f)));
}
// 8-instruction minimax degree-2 quadratic on [-0.5, 0.5] (no HMUL2, no peak shift, clamp -15 -> exact +0 on -inf,
// p(0)=1 exact, max rel err 0.24% on [-13.5, 8], zero negative/non-finite outputs on all fp16 inputs <= 8):
FL90_DEVI uint32_t ex2h2Quad8(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-15.0f));
  const __half2 magic = __float2half2_rn(1039.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  __half2 p = __hfma2(f, __float2half2_rn(0.2410888671875f), __float2half2_rn(0.70361328125f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  return asU32(p) + (asU32(z) << 10) - 0x3D903C00u;
}
template <int EXP_FMA, int KK, int J>
FL90_DEVI constexpr bool useExpFma() {
  if constexpr (EXP_FMA == 0) return false;
  if constexpr (EXP_FMA == 6) return J == ((KK & 1) ? 2 : 1); // ChatGPT/Fable alternating off-diagonal quadrants (4/16 = 25%)
  if constexpr (EXP_FMA == 14) return (KK & 1) ? (J == 1 || J == 2) : (J == ((KK & 2) ? 2 : 1)); // 6/16 = 37.5% (3/side)
  if constexpr (EXP_FMA == 16) return J == 1 || J == 2; // 8/16 = 50% (4/side)
  return J == 3;  // 4/16 (25%) XU->FMA offload
}
template <int EXP_FMA, int KK, int J>
FL90_DEVI uint32_t evalExpH2(uint32_t d) {
  if constexpr (!useExpFma<EXP_FMA, KK, J>()) return ex2h2(d);
  else if constexpr (EXP_FMA == 1) return ex2h2Fma(d);
  else if constexpr (EXP_FMA == 3) return ex2h2Fast3(d);
  else if constexpr (EXP_FMA == 5 || EXP_FMA == 6) return ex2h2Mid(d);
  else if constexpr (EXP_FMA == 14 || EXP_FMA == 16) return ex2h2Quad8(d);
  else return ex2h2Fast(d);
}
// #192s/#230b k=4 folded exp2 (strictly behind --approx): 2 SASS instructions total (HFMA2.RELU + SHF.L.U32, zero HSUB2, zero MUFU).
// Computes 16 * 2^(S - (c + 1)) directly from raw score pair S and exact b = fma.rn.f16x2(-c, 2^-18, 1152*2^-24) (0x0480, c = ceil(max)).
// Fable S1: explicit shf.l.clamp.b32 routes all 16 shifts to Unit L (SHF.L.U32.HI) instead of ptxas emitting 12 IMAD.SHL on Unit M
// (100% bit-identical to r << 4; -20.6/-15.5/-22.3 ms on 1000/1200/1400 GH200 #2).
// (#745/#1161 P8, compile-time literal variant): P6=true uses FP16 arithmetic rounded to 2 mantissa bits (P8: 0x0004, << 8)
// on 16-bit --approx=2 (AF3_P8_16=0 or AF3_P6_16=0 restores P4); P6=false is exact P4 (6 mantissa bits) everywhere else.
template <bool P6 = false>
FL90_DEVI uint32_t ex2h2Fold192sP8(uint32_t s, uint32_t b) {
  uint32_t r, q;
  if constexpr (P6) {
    asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00040004u), "r"(b));
    asm("shf.l.clamp.b32 %0, 0, %1, 8;" : "=r"(q) : "r"(r));
  } else {
    asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00400040u), "r"(b));
    asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(q) : "r"(r));
  }
  return q;
}
template <bool P6 = false>
FL90_DEVI uint32_t ex2h2Fold192s(uint32_t s, uint32_t b) {
  uint32_t r, q;
  if constexpr (P6) {
    asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00020002u), "r"(b));
    asm("shf.l.clamp.b32 %0, 0, %1, 9;" : "=r"(q) : "r"(r));
  } else {
    asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00400040u), "r"(b));
    asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(q) : "r"(r));
  }
  return q;
}
// Fable / ChatGPT #230 (integer peak): x is the row's INTEGER peak c = ceil(row maximum), and the addend is 1216 - 64 = 0x0480, so the
// fold sits one unit above c (1..2 above the true maximum: fewer rescales) and b = (1152 - 64 c) x 2^-24 is exact for every |c| <= 1025
// (a multiple of 64; the old 0x04be on a raw peak rounded). For P8 (#1161), b = (48 or 72 - 4 c) x 2^-24 is exact for all |c| <= 1025.
template <bool P6 = false>
FL90_DEVI uint32_t foldB192s(uint32_t x, bool p6D4 = false) {
  uint32_t b;
  if constexpr (P6) {
    const uint32_t add = p6D4 ? 0x00180018u : 0x00240024u;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(x), "r"(0x80028002u), "r"(add));
  } else
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(x), "r"(0x80408040u), "r"(0x04800480u));
  return b;
}
// ChatGPT #279: 4-op two-phase piecewise-linear exp2 for FP32-accum flash90K / streamRows16_D16_4x2K (0.655 pp interior TV).
// Intercept 0x0500 gives b = (1280 - 64*c) * 2^-24 exact for |c| <= 1025; for d <= 9.5, r <= 1888 (0x760), p <= 0x7600, q <= 0x7800 (no carry).
// First FMA is non-FTZ; final FMA is FTZ so masked -inf (r=0, p=0, q=0x0200 subnormal) flushes both contributions to exact 0.0.
FL90_DEVI uint32_t foldB279(uint32_t x) {
  uint32_t b;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(x), "r"(0x80408040u), "r"(0x05000500u));
  return b;
}
FL90_DEVI uint32_t ex2h2Fold279(uint32_t s, uint32_t b) {
  uint32_t r, p, q, out;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00400040u), "r"(b));
  asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(p) : "r"(r));
  q = p + 0x02000200u;
  asm("fma.rn.ftz.f16x2 %0, %1, %2, %3;" : "=r"(out) : "r"(q), "r"(0x39a839a8u), "r"(p));
  return out;
}
// ONE_FENCE (Fable F1, the 16-bit stream kernels): all 16 exps first, then ONE wgmma fence and the step's 4 PV wgmmas, instead of
// a fence + wgmma after each quartet. Same instructions otherwise and the same math: byte-identical. Three fewer WARPGROUP.ARRIVE
// a softmax step (140 -> 56 in streamRows16_4x4K), HGMMA / DEPBAR unchanged. GH200 warm trunk, --approx 16b: 1400 -0.28%,
// 1000 -0.56%, 600 -0.15%. The 8-bit kernels were neutral (left as they were), and the same change LOSES with the native exps
// (plain 1400 16b +0.38%, 1000 +0.78%): their longer exps want the per-quartet overlap.
template <bool IS_FIRST, int N, bool ONE_FENCE = false, bool P6 = false, bool HRANGE = false>
FL90_DEVI void softmaxPV192s(int s, uint32_t (&S)[16], PVAcc<true>& acc,
                             __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad,
                             uint32_t startBaseS, uint32_t startStepS, float thOff = 4.5f, bool p6D4 = false) {
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < N / 8; ++nb) {
    x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
    x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
  }
  if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
    // Integer peak (Fable, with ChatGPT's #230b scale and low guard). The folded peak is c = ceil(the row's running maximum), with the
    // fold one unit above it (foldB192s). Then:
    //   - the threshold is c + thOff + 1, exact in half (|c| <= 1024, rejected above 1000), and c_old is the threshold minus that
    //     constant: no raw peak is carried ('peaks' is written for the callers only and is dead);
    //   - a logit is at most thOff above the fold, as before (the bound on l and O in the header is unchanged), and the next
    //     rescale needs a jump of thOff + 1 .. thOff + 2 over the maximum, not thOff;
    //   - the rescale factor 2^(c_old - c_new) is an exact power of two, made by the fold's own trick in four packed
    //     instructions: no conversions, no MUFU.EX2;
    //   - a row with no finite logit yet keeps threshold -inf (its first finite logit comes through here) and needs no select: it
    //     counts as -1025 in the fold and in the difference, its P are relu(-inf) = 0.
    // The path is 48 instructions where it was 71 (4x4 LAST64 EF24); the dispatched RH=true 16b 4x4 LAST64 EF24 kernel no longer spills (0 LDL/0 STL, STACK:0; RH=false 32->8).
    __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
    const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
    __half2 cOld = kLow;
    if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }   // the row's running maximum
    const float2 nf = __half22float2(both);
    // Rejected (the second run) on the running maximum BEFORE the ceil: NaN, above 1000 (c + thOff + 1 must stay exact), and
    // finite below -1024 (under the clamp a finite row would underflow unevenly with nothing going inf: ChatGPT's witness).
    if constexpr (HRANGE) {
      // The same reject on both halves at once: in half, x in [-1024, 1000] <=> |x + 12| <= 1012 (x + 12 is exact or rounds
      // monotonically past the representable bounds -1012 / 1012), NaN fails the unordered compare, -inf is let through.
      const uint32_t outR = __hgtu2_mask(__habs2(__hadd2(both, __float2half2_rn(12.f))), __float2half2_rn(1012.f));
      ovfBad |= outR & ~__heq2_mask(both, __float2half2_rn(-INFINITY)) & 0x80008000u;
    } else {
      if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
      if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
    }
    const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
    if constexpr (!IS_FIRST) {
      // d = c_new - c_old >= 0, an integer. Codes 64 x max(0, 25 - d) -> shifted: 2^(10 - d) -> times 2^-10: 2^-d, subnormal
      // results rounded by the multiply, 0 from d = 25 (non-FTZ half arithmetic throughout). Empty to empty is d = 0 (1 x zeros).
      uint32_t sc;
      asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
          : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
      asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
      const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
      acc.scaleH(__low2half2(sch), __high2half2(sch));
    }
    threshold = __hadd2(cNew, kOff);
    bFold = foldB192s<P6>(asU32(__hmax2(cNew, kLow)), p6D4);
    peaks = cNew;
  }
  const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
  const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
  const uint32_t start = startBaseS + (uint32_t)s * startStepS;
  acc.fence();
  auto doKk = [&](auto kkTag) __attribute__((always_inline)) {
    constexpr int kk = decltype(kkTag)::value;
    S[4 * kk + 0] = ex2h2Fold192s<P6>(S[4 * kk + 0], b0);
    S[4 * kk + 2] = ex2h2Fold192s<P6>(S[4 * kk + 2], b0);
    S[4 * kk + 1] = ex2h2Fold192s<P6>(S[4 * kk + 1], b1);
    S[4 * kk + 3] = ex2h2Fold192s<P6>(S[4 * kk + 3], b1);
    asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
    if constexpr (!ONE_FENCE) {
      wgFence();
      const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
      acc.mma(S + 4 * kk, vd);
    }
  };
  doKk(std::integral_constant<int, 0>{});
  if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
  if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
  if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
  if constexpr (ONE_FENCE) {
    wgFence();
#pragma unroll
    for (int kk = 0; kk < N / 16; ++kk) {
      const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
      acc.mma(S + 4 * kk, vd);
    }
  }
  wgCommit();
}
// (claude, PV8: AF3_PV8=1, 8-bit --approx; the 4x4 8-bit stream kernels, and with AF3_PV8=2 also streamRows8_4x2K) P x V in e4m3: m64n40k32 e4m3 wgmmas with f16
// accumulators, half as many PV wgmmas. P is made directly as its e4m3 CODE by one HFMA2.RELU a pair: code = round(8 (d + 4) + 56)
// for P = 2^(d + 4), d = s - c - 1 (the #192s Schraudolph form with a 3-bit mantissa; c = the integer peak), threshold c + 5.5
// (the non-#195 offset 4.5, so d <= 4.5 and the code <= 124 < 126 = 448), normal down to d = -10. V is converted per KV tile by
// its own warpgroup (ldmatrix.trans of the f16 V/256 stage, x16 -> e4m3(V/16)), into a K-major 64B-swizzled [40][64] e4m3 tile
// whose rows 32..39 hold the '|1' column (2^-4): O = sum 2^d V, l = sum 2^d, output scale 1 (= #195's). The keys inside each
// 16 are permuted (0 1 8 9 2 3 10 11 ..) so the f16 score layout packs into the k32 A fragment with one PRMT per four.
template <bool PV8_E5 = false>
FL90_DEVI uint32_t foldBpv8(uint32_t c, float thOff) {   // (#1103d PV8_E5: e5m2 A=32 (32 - 4c) x 2^-24 at thOff=12.5; e4m3: (64/80 - 8c) x 2^-24)
  uint32_t b;
  if constexpr (PV8_E5) {
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(c), "r"(0x80048004u), "r"(0x00200020u));
  } else {
    const uint32_t add = (thOff > 4.5f) ? 0x00400040u : 0x00500050u;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(c), "r"(0x80088008u), "r"(add));
  }
  return b;
}
template <bool PV8_E5 = false>
FL90_DEVI uint32_t pv8Code(uint32_t s, uint32_t b) {
  uint32_t r;
  if constexpr (PV8_E5) {
    asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00040004u), "r"(b));
  } else {
    asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00080008u), "r"(b));
  }
  return r;
}
FL90_DEVI uint32_t prmt6420(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, 0x6240;" : "=r"(r) : "r"(a), "r"(b));   // (#411: keys 2t, 2t + 8, 2t + 1, 2t + 9 - the V^T packers' order; the name kept)
  return r;
}
template <bool PV8_E5 = false>
FL90_DEVI void mmaOLH8(uint32_t (&l)[2], uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  if constexpr (PV8_E5) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k32.f16.e5m2.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1;\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(l[0]), "+r"(l[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1;\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(l[0]), "+r"(l[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
}
template <bool IS_FIRST, int N, bool PV8_E5 = false>
FL90_DEVI void softmaxPV8(uint32_t (&S)[16], PVAcc<true>& acc, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad, uint32_t v8,
                          uint64_t v8Hi = ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62), float thOff = 4.5f) {
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < N / 8; ++nb) {
    x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
    x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
  }
  if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
    __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
    const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
    __half2 cOld = kLow;
    if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
    const float2 nf = __half22float2(both);
    if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
    if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
    const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
    if constexpr (!IS_FIRST) {
      uint32_t sc;
      asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
          : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
      asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
      const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
      acc.scaleH(__low2half2(sch), __high2half2(sch));
    }
    threshold = __hadd2(cNew, kOff);
    bFold = foldBpv8<PV8_E5>(asU32(__hmax2(cNew, kLow)), thOff);
  }
  const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
  const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
  acc.fence();
#pragma unroll
  for (int i = 0; i < 2 * (N / 8); ++i) S[i] = pv8Code<PV8_E5>(S[i], (i & 1) ? b1 : b0);
  {   // (ChatGPT: pack BEFORE the wgmma fence, into S itself, so the A words live where the f16 path's do until the wait)
    uint32_t w[8];
    w[0] = prmt6420(S[0], S[2]); w[1] = prmt6420(S[1], S[3]);
    w[2] = N >= 32 ? prmt6420(S[4], S[6]) : 0u; w[3] = N >= 32 ? prmt6420(S[5], S[7]) : 0u;
    w[4] = N >= 48 ? prmt6420(S[8], S[10]) : 0u; w[5] = N >= 48 ? prmt6420(S[9], S[11]) : 0u;
    w[6] = N >= 64 ? prmt6420(S[12], S[14]) : 0u; w[7] = N >= 64 ? prmt6420(S[13], S[15]) : 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) S[i] = w[i];
  }
  fenceR(S);
  wgFence();
  mmaOLH8<PV8_E5>(acc.l, acc.o, S, (uint64_t)((v8 >> 4) & 0x3fffu) | v8Hi);
  if constexpr (N >= 48) mmaOLH8<PV8_E5>(acc.l, acc.o, S + 4, (uint64_t)(((v8 + 32u) >> 4) & 0x3fffu) | v8Hi);
  wgCommit();
}
// H100A 87f3d05 / neon 777ba7d: one warp computes 16 rows of P [V | 1] for the 1..16-live-query tail tile, keeping mmaOL FP32 order.
template <int N>
FL90_DEVI void warpPV16(float* o, float* l, const uint32_t* p, uint32_t vS, int lane) {
  auto mma = [](float* c, const uint32_t* q, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(b0), "r"(b1));
  };
#pragma unroll
  for (int kk = 0; kk < N / 16; ++kk) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      uint32_t v[4];
      const int row = lane % 16, col = 2 * j + lane / 16;
      const uint32_t addr = vS + kk * 1024 + row * 64 + 16 * (col ^ ((row >> 1) & 3));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr) : "memory");
      mma(o + 8 * j, p + 4 * kk, v[0], v[1]);
      mma(o + 8 * j + 4, p + 4 * kk, v[2], v[3]);
    }
    mma(l, p + 4 * kk, 0x3c003c00, 0x3c003c00);
  }
}

// Shared bias-only Hopper block-sparse tile selector body (per-QT adaptive smooth b_lse + per-row tile rescue, tiles in [4, 32], N <= 2048).
// Shared buffer layout at spBufDev() (1,048,640 B = (16 + 512 * 16 * 32) * 4 B):
//   buf[0..15]         : header {spMode (1=per-head qtMaskG, 2=per-rg4 itemMask, 9=all-ones), spDiag, tiles, heads, headDenseMask(reserved, 0 at alloc), ...}
//   mode 1 (per-head)  : buf + 16 holds qtMaskG[h * 32 + qt] (H <= 16 -> 512 u32); tail past buf + 16 + 16 * 32 free for per-head stats
//   mode 2 (per-rg4)   : buf + 16 holds itemMask[(g * heads + h) * 32 + qt] (g = row0 >> 2, rg4 <= 512, H <= 16, qt < 32);
//                        this selector NEVER writes past buf + 16 + 16 * 32 and never overwrites buf[4].
// NOTE (cross-CTA ordering & persistent spBuf): streamRows_spSelK launches `heads * tiles` independent CTAs (e.g. 13..22
// CTAs/head at L=800..1,400); PDL_WAIT does NOT order sibling CTAs and spBuf persists across consecutive calls / graph
// replays without implicit clearing. Any per-head dense-bypass bit in buf[4] (headDenseMask) or tail stats MUST either be
// computed per-CTA from already-complete Q/K/bias inputs OR written by a stream-ordered predecessor kernel before
// streamRows_spSelK launches (never cross-CTA published by one selector CTA and consumed by another).
// spMode == 9 runs the full selector pass and writes fullM to qtMaskG (all-ones bit-exact & structural-overhead control).
template <bool BT>
FL90_DEVI void spSelBody(const Params& p, half* lmBiasOut, int bStride, int lmAlphaPct) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n = p.n, tiles = (n + 63) / 64;
  uint32_t* buf = reinterpret_cast<uint32_t*>(p.out);
  uint32_t* qtMaskG = buf + 16;
  const int spMode = p.tailE, spK = p.tailHA, spDiag = p.tailHB;
  const bool softOnly = (spMode == 2 && p.qBias != nullptr && lmBiasOut == nullptr && (lmAlphaPct == -2 || lmAlphaPct == -3));
  const int smpStep = (lmBiasOut == nullptr && lmAlphaPct <= -3) ? 1 : 2;     // (#1269: -3 / -4 = positions 24 and 56 too)
  const float spTau = p.pv8Th, rowTileFrac = p.scale;
  auto warpMax = [](float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, off));
    return v;
  };
  auto warpSum = [](float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(~0u, v, off);
    return v;
  };
  const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
  const int h = (int)blockIdx.x / tiles, qt = (int)blockIdx.x - h * tiles;
  const int qcnt = (qt * 64 + 64 <= n) ? 64 : (n - qt * 64);
  uint64_t* sBar  = reinterpret_cast<uint64_t*>(smem + 65536);
  float* sLse     = reinterpret_cast<float*>(smem + 65536 + 64);      // [32] tile-level true-mass log2 LSE
  uint32_t* sMeta = reinterpret_cast<uint32_t*>(smem + 65536 + 256);  // [0]=badFlag, [1]=baseMask, [2]=rescueMask
  constexpr int rowPitch = 33;                                         // pad stride 32 -> 33 for bank-conflict-free reads (512 + 64*33*4 = 8960 <= 9216)
  float* sRowLse  = reinterpret_cast<float*>(smem + 65536 + 512);     // [64][33] per-query-row tile log2 LSE
  if (tid == 0) {
    barInit(sBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    sMeta[0] = 0u; sMeta[1] = 0u; sMeta[2] = 0u;
  }
  __syncthreads();
  PDL_WAIT();
  uint32_t ph = 0u, localBad = 0u, localMixed = 0u;
  for (int kt0 = 0; kt0 < tiles; kt0 += 8, ph ^= 1u) {
    const int cnt = (tiles - kt0 < 8) ? (tiles - kt0) : 8;
    if (tid == 0) {
      barExpect(sBar, (uint32_t)(cnt * 8192));
      for (int j = 0; j < cnt; ++j) {
        if constexpr (BT) { tma3(su(smem) + (uint32_t)(j * 8192), &p.mb, sBar, qt * 64, (kt0 + j) * 64, h); }
        else              { tma3(su(smem) + (uint32_t)(j * 8192), &p.mb, sBar, (kt0 + j) * 64, qt * 64, h); }
      }
    }
    barWait(sBar, ph);
    if (warp < cnt) {
      const int kt = kt0 + warp;
      const int kcnt = (kt * 64 + 64 <= n) ? 64 : (n - kt * 64);
      const uint8_t* tPtr = smem + warp * 8192;
      if (p.qBias != nullptr) {     // (#1247)
        half* smp = reinterpret_cast<half*>(const_cast<float*>(p.qBias));
        for (int q = 0; q < 4; q += smpStep) {
          const int ql = (q * 16 + 8 < qcnt) ? q * 16 + 8 : qcnt - 1;
          for (int e = 0; e < 2; ++e) {
            const int kl = lane * 2 + e;
            if (kl >= kcnt) break;
            half v;
            if constexpr (BT) v = *reinterpret_cast<const half*>(tPtr + kl * 128 + ((((ql >> 3) ^ (kl & 7)) << 4) + ((ql & 7) << 1)));
            else              v = *reinterpret_cast<const half*>(tPtr + ql * 128 + ((((kl >> 3) ^ (ql & 7)) << 4) + ((kl & 7) << 1)));
            smp[((size_t)((h * 32 + qt) * 4 + q)) * 2048u + (size_t)(kt * 64 + kl)] = v;
          }
        }
      }
      if (softOnly) {
        // Exact bitwise FP16 NaN/+Inf check across all live cells (keeps -Inf 0xfc00 valid; ignores padding for both BT layouts).
        auto isBadH = [](uint16_t u) -> uint32_t { return ((u & 0x7fffu) > 0x7c00u) | (u == 0x7c00u); };
        auto checkU4 = [&](uint4 v) -> uint32_t {
          return isBadH((uint16_t)(v.x & 0xffffu)) | isBadH((uint16_t)(v.x >> 16)) |
                 isBadH((uint16_t)(v.y & 0xffffu)) | isBadH((uint16_t)(v.y >> 16)) |
                 isBadH((uint16_t)(v.z & 0xffffu)) | isBadH((uint16_t)(v.z >> 16)) |
                 isBadH((uint16_t)(v.w & 0xffffu)) | isBadH((uint16_t)(v.w >> 16));
        };
        const int nRows = BT ? kcnt : qcnt;
        const int nCols = BT ? qcnt : kcnt;
        uint32_t b = 0u;
        if (nCols == 64) {
          // 128B swizzle is a bijection within each 64-half SMEM row, so all nRows*8 uint4s are valid live cells.
          const uint4* p4 = reinterpret_cast<const uint4*>(tPtr);
          const int tot4 = nRows * 8;
          for (int idx = lane; idx < tot4; idx += 32) b |= checkU4(p4[idx]);
        } else {
          const int tig = lane & 3;
          for (int r0 = 0; r0 < nRows; r0 += 8) {
            const int r = r0 + (lane >> 2);
            if (r < nRows) {
              for (int sub = 0; sub < 2; ++sub) {
                const int colBlk = tig * 2 + sub;
                const int col0 = colBlk * 8;
                if (col0 >= nCols) continue;
                const uint4 v = *reinterpret_cast<const uint4*>(tPtr + r * 128 + ((colBlk ^ (r & 7)) << 4));
                if (col0 + 8 <= nCols) {
                  b |= checkU4(v);
                } else {
                  const uint16_t* h16 = reinterpret_cast<const uint16_t*>(&v);
                  const int rem = nCols - col0;
                  for (int e = 0; e < rem; ++e) b |= isBadH(h16[e]);
                }
              }
            }
          }
        }
        if (b) localBad = 1u;
      } else if constexpr (!BT) {
        // 4 lanes per query row (tig = lane & 3), all 32 lanes stay converged across warp shuffles.
        const int tig = lane & 3;
        for (int r0 = 0; r0 < qcnt; r0 += 8) {
          const int q_loc = r0 + (lane >> 2);
          const bool qValid = (q_loc < qcnt);
          const int c0 = tig * 2, c1 = tig * 2 + 1;
          uint4 u0{}, u1{};
          if (qValid) {
            u0 = *reinterpret_cast<const uint4*>(tPtr + q_loc * 128 + ((c0 ^ (q_loc & 7)) << 4));
            u1 = *reinterpret_cast<const uint4*>(tPtr + q_loc * 128 + ((c1 ^ (q_loc & 7)) << 4));
          }
          const half* h0 = reinterpret_cast<const half*>(&u0);
          const half* h1 = reinterpret_cast<const half*>(&u1);
          float rmx = -1e30f;
          float sFin = 0.f;
          int hasFin = 0, cFin = 0, subBad = 0;
          if (qValid) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              if (c0 * 8 + e < kcnt) {
                const float v = __half2float(h0[e]);
                if (isnan(v) || (isinf(v) && v > 0.f)) { localBad = 1u; subBad = 1; }
                else if (!isinf(v)) { rmx = fmaxf(rmx, v); hasFin = 1; sFin += v; ++cFin; }
              }
              if (c1 * 8 + e < kcnt) {
                const float v = __half2float(h1[e]);
                if (isnan(v) || (isinf(v) && v > 0.f)) { localBad = 1u; subBad = 1; }
                else if (!isinf(v)) { rmx = fmaxf(rmx, v); hasFin = 1; sFin += v; ++cFin; }
              }
            }
          }
          const float rmxSub = fmaxf(rmx, __shfl_xor_sync(~0u, rmx, 1));
          const int hasFinSub = hasFin | __shfl_xor_sync(~0u, hasFin, 1);
          const float sFinSub = sFin + __shfl_xor_sync(~0u, sFin, 1);
          const int cFinSub = cFin + __shfl_xor_sync(~0u, cFin, 1);
          const int subBadSub = subBad | __shfl_xor_sync(~0u, subBad, 1);
          float esumSub = 0.f;
          if (qValid && hasFinSub) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              if (c0 * 8 + e < kcnt) {
                const float v = __half2float(h0[e]);
                if (!isnan(v) && !isinf(v)) esumSub += exp2f(v - rmxSub);
              }
              if (c1 * 8 + e < kcnt) {
                const float v = __half2float(h1[e]);
                if (!isnan(v) && !isinf(v)) esumSub += exp2f(v - rmxSub);
              }
            }
          }
          esumSub += __shfl_xor_sync(~0u, esumSub, 1);
          if (lmBiasOut != nullptr && qValid && ((tig & 1) == 0)) {
            const int subIdx = kt * 2 + (tig >> 1);
            const int subCnt = (subIdx * 32 + 32 <= n) ? 32 : max(0, n - subIdx * 32);
            half bh;
            if (subCnt <= 0 || (!subBadSub && (!hasFinSub || cFinSub == 0 || esumSub <= 0.f))) {
              bh = __ushort_as_half(0xfc00u);
            } else if (subBadSub) {
              bh = __ushort_as_half(0x7e00u);
            } else {
              if (cFinSub < subCnt) localMixed |= (1u << kt);
              const float bLse = rmxSub + log2f(esumSub);
              const float bMean = sFinSub / (float)cFinSub + log2f((float)subCnt);
              const float alpha = (float)lmAlphaPct * 0.01f;
              bh = __float2half_rn(alpha * bLse + (1.f - alpha) * bMean);
            }
            lmBiasOut[((size_t)h * (size_t)n + (size_t)(qt * 64 + q_loc)) * 64u + (size_t)subIdx] = bh;
          }
          const float rmxFull = fmaxf(rmxSub, __shfl_xor_sync(~0u, rmxSub, 2));
          const int hasFinFull = hasFinSub | __shfl_xor_sync(~0u, hasFinSub, 2);
          const float eScaled = (hasFinSub && esumSub > 0.f) ? (esumSub * exp2f(rmxSub - rmxFull)) : 0.f;
          const float esumFull = eScaled + __shfl_xor_sync(~0u, eScaled, 2);
          if (qValid && tig == 0) {
            sRowLse[q_loc * rowPitch + kt] = (hasFinFull && esumFull > 0.f) ? (rmxFull + log2f(esumFull)) : -1e30f;
          }
        }
      } else {
        // BT == true: SMEM row is key k_loc, SMEM col is query q_loc.
        for (int s = 0; s < 2; ++s) {
          const int q_loc = lane + s * 32;
          if (q_loc >= qcnt) continue;
          const int qBlk = q_loc >> 3, qEl = q_loc & 7;
          float rmx0 = -1e30f, rmx1 = -1e30f, sFin0 = 0.f, sFin1 = 0.f;
          int hasFin0 = 0, hasFin1 = 0, cFin0 = 0, cFin1 = 0, bad0 = 0, bad1 = 0;
          const int kMid = (kcnt < 32) ? kcnt : 32;
          for (int k_loc = 0; k_loc < kMid; ++k_loc) {
            const half hv = *reinterpret_cast<const half*>(tPtr + k_loc * 128 + (((qBlk ^ (k_loc & 7)) << 4) + (qEl << 1)));
            const float v = __half2float(hv);
            if (isnan(v) || (isinf(v) && v > 0.f)) { localBad = 1u; bad0 = 1; }
            else if (!isinf(v)) { rmx0 = fmaxf(rmx0, v); hasFin0 = 1; sFin0 += v; ++cFin0; }
          }
          for (int k_loc = 32; k_loc < kcnt; ++k_loc) {
            const half hv = *reinterpret_cast<const half*>(tPtr + k_loc * 128 + (((qBlk ^ (k_loc & 7)) << 4) + (qEl << 1)));
            const float v = __half2float(hv);
            if (isnan(v) || (isinf(v) && v > 0.f)) { localBad = 1u; bad1 = 1; }
            else if (!isinf(v)) { rmx1 = fmaxf(rmx1, v); hasFin1 = 1; sFin1 += v; ++cFin1; }
          }
          float esum0 = 0.f, esum1 = 0.f;
          if (hasFin0) {
            for (int k_loc = 0; k_loc < kMid; ++k_loc) {
              const half hv = *reinterpret_cast<const half*>(tPtr + k_loc * 128 + (((qBlk ^ (k_loc & 7)) << 4) + (qEl << 1)));
              const float v = __half2float(hv);
              if (!isnan(v) && !isinf(v)) esum0 += exp2f(v - rmx0);
            }
          }
          if (hasFin1) {
            for (int k_loc = 32; k_loc < kcnt; ++k_loc) {
              const half hv = *reinterpret_cast<const half*>(tPtr + k_loc * 128 + (((qBlk ^ (k_loc & 7)) << 4) + (qEl << 1)));
              const float v = __half2float(hv);
              if (!isnan(v) && !isinf(v)) esum1 += exp2f(v - rmx1);
            }
          }
          if (lmBiasOut != nullptr) {
            const float alpha = (float)lmAlphaPct * 0.01f;
            auto wrSub = [&](int subIdx, int subCnt, int bad, int hf, int cf, float rmxS, float sFS, float eS) {
              half bh;
              if (subCnt <= 0 || (!bad && (!hf || cf == 0 || eS <= 0.f))) bh = __ushort_as_half(0xfc00u);
              else if (bad) bh = __ushort_as_half(0x7e00u);
              else {
                if (cf < subCnt) localMixed |= (1u << kt);
                const float bLse = rmxS + log2f(eS);
                const float bMean = sFS / (float)cf + log2f((float)subCnt);
                bh = __float2half_rn(alpha * bLse + (1.f - alpha) * bMean);
              }
              lmBiasOut[((size_t)h * 64u + (size_t)subIdx) * (size_t)bStride + (size_t)(qt * 64 + q_loc)] = bh;
            };
            wrSub(kt * 2,     kMid,            bad0, hasFin0, cFin0, rmx0, sFin0, esum0);
            wrSub(kt * 2 + 1, kcnt - kMid,     bad1, hasFin1, cFin1, rmx1, sFin1, esum1);
          }
          const int hasFin = hasFin0 | hasFin1;
          const float rmx = fmaxf(rmx0, rmx1);
          const float esum = (hasFin0 ? esum0 * exp2f(rmx0 - rmx) : 0.f) + (hasFin1 ? esum1 * exp2f(rmx1 - rmx) : 0.f);
          sRowLse[q_loc * rowPitch + kt] = (hasFin && esum > 0.f) ? (rmx + log2f(esum)) : -1e30f;
        }
      }
    }
    __syncthreads();
  }
  if (lmBiasOut != nullptr && 2 * tiles < 64) {
    const int nPadS = 64 - 2 * tiles;
    const int totPad = qcnt * nPadS;
    for (int idx = tid; idx < totPad; idx += 640) {
      const int ql = idx / nPadS;
      const int s = 2 * tiles + (idx - ql * nPadS);
      if constexpr (!BT) {
        lmBiasOut[((size_t)h * (size_t)n + (size_t)(qt * 64 + ql)) * 64u + (size_t)s] = __ushort_as_half(0xfc00u);
      } else {
        lmBiasOut[((size_t)h * 64u + (size_t)s) * (size_t)bStride + (size_t)(qt * 64 + ql)] = __ushort_as_half(0xfc00u);
      }
    }
  }
  if (localBad) atomicOr(&sMeta[0], 1u);
  if (localMixed) atomicOr(&sMeta[2], localMixed);
  __syncthreads();

  if (softOnly) {
    if (tid == 0) {
      uint32_t* biasBadG = buf + 65568u + 4096u;
      biasBadG[h * 32 + qt] = (sMeta[0] != 0u) ? 1u : 0u;
    }
    return;
  }

  // Tile-level true-mass log2 LSE: log2(sum_{r,k} 2^{B[r,k]} / (qcnt * 64)).
  for (int kt = warp; kt < tiles; kt += 20) {
    float mxR = -1e30f;
    for (int r = lane; r < qcnt; r += 32) mxR = fmaxf(mxR, sRowLse[r * rowPitch + kt]);
    mxR = warpMax(mxR);
    float sumR = 0.f;
    if (mxR > -1e20f) {
      for (int r = lane; r < qcnt; r += 32) {
        const float v = sRowLse[r * rowPitch + kt];
        if (v > -1e20f) sumR += exp2f(v - mxR);
      }
      sumR = warpSum(sumR);
    }
    if (lane == 0) {
      const float massDen = (float)(qcnt > 0 ? (qcnt * 64) : 1);
      sLse[kt] = (mxR > -1e20f && sumR > 0.f) ? (mxR + log2f(sumR / massDen + 1e-12f)) : -1e30f;
    }
  }
  __syncthreads();

  // Mode 2 Stage 1: publish per-(h, qt, kt) bias log2 LSE + per-(h, qt) bad flag to spBuf tail (zero cross-CTA race) and return.
  if (spMode == 2 && lmBiasOut == nullptr) {
    float* biasLseG = reinterpret_cast<float*>(buf + 65568u);
    uint32_t* biasBadG = buf + 65568u + 4096u;
    if (tid < tiles) biasLseG[(h * 32 + qt) * 32 + tid] = sLse[tid];
    if (tid == 0) biasBadG[h * 32 + qt] = (sMeta[0] != 0u) ? 1u : 0u;
    return;
  }

  // Initial tile-level mask (warp 0).
  if (warp == 0) {
    const float myLse = (lane < tiles) ? sLse[lane] : -1e30f;
    const float gMaxLse = warpMax(myLse);
    const float relLse2 = (lane < tiles && myLse > -1e20f && gMaxLse > -1e20f) ? (myLse - gMaxLse) : -1e30f;
    int rk = 0;
    for (int j = 0; j < tiles; ++j) {
      const float vj = __shfl_sync(~0u, myLse, j);
      rk += (vj > myLse) || (vj == myLse && j < lane);
    }
    const bool lmMode = (lmBiasOut != nullptr);
    const int effK = (spK > 0) ? spK : (lmMode ? 1 : 3);
    const bool keep = (lane < tiles) && ((spTau > 0.f && relLse2 >= -spTau) || (rk < effK));
    uint32_t m = __ballot_sync(~0u, keep);
    if (spDiag & 1) m |= (1u << qt);
    if (spDiag & 4) { if (qt > 0) m |= (1u << (qt - 1)); if (qt + 1 < tiles) m |= (1u << (qt + 1)); }
    m &= fullM;
    if (!lmMode && __popc(m) < 3) m = (m | 7u) & fullM;
    if (lmMode && m == 0u) m = (1u << qt) & fullM;
    if (sMeta[0] != 0u || !(gMaxLse > -1e20f)) m = fullM;
    if (lane == 0) sMeta[1] = m;
  }
  __syncthreads();

  // Per-row tile rescue: keep every tile carrying >= rowTileFrac of any live query row's bias-only softmax mass,
  // using each row's own max before exp2f (zero FP32 underflow); fall back dense on non-finite or empty live rows.
  const uint32_t baseM = sMeta[1];
  if (baseM != fullM && rowTileFrac > 0.f && rowTileFrac < 1.f) {
    uint32_t myRescue = 0u;
    for (int r = warp; r < qcnt; r += 20) {
      const float rl = (lane < tiles) ? sRowLse[r * rowPitch + lane] : -1e30f;
      const int badLane = (lane < tiles) && (isnan(rl) || isinf(rl));
      const float rowMax = warpMax(rl);
      const float w = (lane < tiles && rl > -1e20f && rowMax > -1e20f) ? exp2f(rl - rowMax) : 0.f;
      const float zAll = warpSum(w);
      if (__any_sync(~0u, badLane) || !(rowMax > -1e20f) || !(zAll > 0.f) || isnan(zAll) || isinf(zAll)) {
        myRescue = fullM;
        break;
      }
      myRescue |= __ballot_sync(~0u, (lane < tiles) && (w >= rowTileFrac * zAll));
    }
    if (lane == 0 && myRescue != 0u) atomicOr(&sMeta[2], myRescue);
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t m = (sMeta[1] | sMeta[2]) & fullM;
    if (lmBiasOut == nullptr && __popc(m) < 3) m = (m | 7u) & fullM;
    if (lmBiasOut != nullptr && m == 0u) m = (1u << qt) & fullM;
    if (spMode == 9 || ((buf[4] >> h) & 1u)) m = fullM;
    qtMaskG[h * 32 + qt] = m;
    if (blockIdx.x == 0) {
      buf[0] = (uint32_t)spMode; buf[1] = (uint32_t)spDiag;
      buf[2] = (uint32_t)tiles;  buf[3] = (uint32_t)p.heads;
      buf[5] = 0u;   // reset dynamic item-claiming ticket slot per replay (buf[4] stays headDenseMask)
      buf[6] = (lmBiasOut != nullptr) ? 1u : 0u;
    }
  }
}
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
// 64-tile (N = 2049..4096, tiles = 33..64) Stage-1 bias selector body.
// Writes sampled bias to spSmp64Dev() ([h][64 qt][4 samples][4096 keys]), auxiliary biasLse64/biasBad64 to aux64,
// and uint64_t qtMaskG[h * 64 + qt] to (uint64_t*)(buf + 16) for Mode 1/9. LM64 is disabled for tiles > 32.
template <bool BT>
FL90_DEVI void spSelBody64(const Params& p, uint32_t* aux64, int selKInfo) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n = p.n, tiles = (n + 63) / 64;
  uint32_t* buf = reinterpret_cast<uint32_t*>(p.out);
  uint64_t* qtMaskG = reinterpret_cast<uint64_t*>(buf + 16);
  const int spMode = p.tailE, spK = p.tailHA, spDiag = p.tailHB;
  const bool softOnly = (spMode == 2 && p.qBias != nullptr && (selKInfo == -2 || selKInfo == -3));
  const int smpStep = (selKInfo <= -3) ? 1 : 2;
  const float spTau = p.pv8Th, rowTileFrac = p.scale;
  auto warpMax = [](float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, off));
    return v;
  };
  auto warpSum = [](float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(~0u, v, off);
    return v;
  };
  const uint64_t fullM = sp64::fullMask(tiles);
  const int h = (int)blockIdx.x / tiles, qt = (int)blockIdx.x - h * tiles;
  const int qcnt = (qt * 64 + 64 <= n) ? 64 : (n - qt * 64);
  uint64_t* sBar  = reinterpret_cast<uint64_t*>(smem + 65536);
  float* sLse     = reinterpret_cast<float*>(smem + 65536 + 64);       // [64] tile-level log2 LSE (256 B)
  uint32_t* sMeta = reinterpret_cast<uint32_t*>(smem + 65536 + 320);   // [0]=bad, [1..2]=baseM lo/hi, [3..4]=rescueM lo/hi
  constexpr int rowPitch = 65;                                         // 512 + 64*65*4 = 17152 <= 17408
  float* sRowLse  = reinterpret_cast<float*>(smem + 65536 + 512);      // [64][65]
  if (tid == 0) {
    barInit(sBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    for (int i = 0; i < 5; ++i) sMeta[i] = 0u;
  }
  __syncthreads();
  PDL_WAIT();
  uint32_t ph = 0u, localBad = 0u;
  for (int kt0 = 0; kt0 < tiles; kt0 += 8, ph ^= 1u) {
    const int cnt = (tiles - kt0 < 8) ? (tiles - kt0) : 8;
    if (tid == 0) {
      barExpect(sBar, (uint32_t)(cnt * 8192));
      for (int j = 0; j < cnt; ++j) {
        if constexpr (BT) { tma3(su(smem) + (uint32_t)(j * 8192), &p.mb, sBar, qt * 64, (kt0 + j) * 64, h); }
        else              { tma3(su(smem) + (uint32_t)(j * 8192), &p.mb, sBar, (kt0 + j) * 64, qt * 64, h); }
      }
    }
    barWait(sBar, ph);
    if (warp < cnt) {
      const int kt = kt0 + warp;
      const int kcnt = (kt * 64 + 64 <= n) ? 64 : (n - kt * 64);
      const uint8_t* tPtr = smem + warp * 8192;
      if (p.qBias != nullptr) {
        half* smp = reinterpret_cast<half*>(const_cast<float*>(p.qBias));
        for (int q = 0; q < 4; q += smpStep) {
          const int ql = (q * 16 + 8 < qcnt) ? q * 16 + 8 : qcnt - 1;
          for (int e = 0; e < 2; ++e) {
            const int kl = lane * 2 + e;
            if (kl >= kcnt) break;
            half v;
            if constexpr (BT) { v = *reinterpret_cast<const half*>(tPtr + kl * 128 + ((((ql >> 3) ^ (kl & 7)) << 4) + ((ql & 7) << 1))); }
            else              { v = *reinterpret_cast<const half*>(tPtr + ql * 128 + ((((kl >> 3) ^ (ql & 7)) << 4) + ((kl & 7) << 1))); }
            smp[((size_t)((h * 64 + qt) * 4 + q)) * 4096u + (size_t)(kt * 64 + kl)] = v;
          }
        }
      }
      if (softOnly) {
        auto isBadH = [](uint16_t u) -> uint32_t { return ((u & 0x7fffu) > 0x7c00u) | (u == 0x7c00u); };
        auto checkU4 = [&](uint4 v) -> uint32_t {
          return isBadH((uint16_t)(v.x & 0xffffu)) | isBadH((uint16_t)(v.x >> 16)) |
                 isBadH((uint16_t)(v.y & 0xffffu)) | isBadH((uint16_t)(v.y >> 16)) |
                 isBadH((uint16_t)(v.z & 0xffffu)) | isBadH((uint16_t)(v.z >> 16)) |
                 isBadH((uint16_t)(v.w & 0xffffu)) | isBadH((uint16_t)(v.w >> 16));
        };
        const int nRows = BT ? kcnt : qcnt;
        const int nCols = BT ? qcnt : kcnt;
        uint32_t b = 0u;
        if (nCols == 64) {
          const uint4* p4 = reinterpret_cast<const uint4*>(tPtr);
          const int tot4 = nRows * 8;
          for (int idx = lane; idx < tot4; idx += 32) b |= checkU4(p4[idx]);
        } else {
          const int tig = lane & 3;
          for (int r0 = 0; r0 < nRows; r0 += 8) {
            const int r = r0 + (lane >> 2);
            if (r < nRows) {
              for (int sub = 0; sub < 2; ++sub) {
                const int colBlk = tig * 2 + sub;
                const int col0 = colBlk * 8;
                if (col0 >= nCols) continue;
                const uint4 v = *reinterpret_cast<const uint4*>(tPtr + r * 128 + ((colBlk ^ (r & 7)) << 4));
                if (col0 + 8 <= nCols) {
                  b |= checkU4(v);
                } else {
                  const uint16_t* h16 = reinterpret_cast<const uint16_t*>(&v);
                  const int rem = nCols - col0;
                  for (int e = 0; e < rem; ++e) b |= isBadH(h16[e]);
                }
              }
            }
          }
        }
        if (b) localBad = 1u;
      } else if constexpr (!BT) {
        const int tig = lane & 3;
        for (int r0 = 0; r0 < qcnt; r0 += 8) {
          const int q_loc = r0 + (lane >> 2);
          const bool qValid = (q_loc < qcnt);
          const int c0 = tig * 2, c1 = tig * 2 + 1;
          uint4 u0{}, u1{};
          if (qValid) {
            u0 = *reinterpret_cast<const uint4*>(tPtr + q_loc * 128 + ((c0 ^ (q_loc & 7)) << 4));
            u1 = *reinterpret_cast<const uint4*>(tPtr + q_loc * 128 + ((c1 ^ (q_loc & 7)) << 4));
          }
          const half* h0 = reinterpret_cast<const half*>(&u0);
          const half* h1 = reinterpret_cast<const half*>(&u1);
          float rmx = -1e30f;
          int hasFin = 0;
          if (qValid) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              if (c0 * 8 + e < kcnt) {
                const float v = __half2float(h0[e]);
                if (isnan(v) || (isinf(v) && v > 0.f)) localBad = 1u;
                else if (!isinf(v)) { rmx = fmaxf(rmx, v); hasFin = 1; }
              }
              if (c1 * 8 + e < kcnt) {
                const float v = __half2float(h1[e]);
                if (isnan(v) || (isinf(v) && v > 0.f)) localBad = 1u;
                else if (!isinf(v)) { rmx = fmaxf(rmx, v); hasFin = 1; }
              }
            }
          }
          const float rmxSub = fmaxf(rmx, __shfl_xor_sync(~0u, rmx, 1));
          const int hasFinSub = hasFin | __shfl_xor_sync(~0u, hasFin, 1);
          float esumSub = 0.f;
          if (qValid && hasFinSub) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              if (c0 * 8 + e < kcnt) {
                const float v = __half2float(h0[e]);
                if (!isnan(v) && !isinf(v)) esumSub += exp2f(v - rmxSub);
              }
              if (c1 * 8 + e < kcnt) {
                const float v = __half2float(h1[e]);
                if (!isnan(v) && !isinf(v)) esumSub += exp2f(v - rmxSub);
              }
            }
          }
          esumSub += __shfl_xor_sync(~0u, esumSub, 1);
          const float rmxFull = fmaxf(rmxSub, __shfl_xor_sync(~0u, rmxSub, 2));
          const int hasFinFull = hasFinSub | __shfl_xor_sync(~0u, hasFinSub, 2);
          const float eScaled = (hasFinSub && esumSub > 0.f) ? (esumSub * exp2f(rmxSub - rmxFull)) : 0.f;
          const float esumFull = eScaled + __shfl_xor_sync(~0u, eScaled, 2);
          if (qValid && tig == 0) {
            sRowLse[q_loc * rowPitch + kt] = (hasFinFull && esumFull > 0.f) ? (rmxFull + log2f(esumFull)) : -1e30f;
          }
        }
      } else {
        for (int s = 0; s < 2; ++s) {
          const int q_loc = lane + s * 32;
          if (q_loc >= qcnt) continue;
          const int qBlk = q_loc >> 3, qEl = q_loc & 7;
          float rmx = -1e30f;
          int hasFin = 0;
          for (int k_loc = 0; k_loc < kcnt; ++k_loc) {
            const half hv = *reinterpret_cast<const half*>(tPtr + k_loc * 128 + (((qBlk ^ (k_loc & 7)) << 4) + (qEl << 1)));
            const float v = __half2float(hv);
            if (isnan(v) || (isinf(v) && v > 0.f)) localBad = 1u;
            else if (!isinf(v)) { rmx = fmaxf(rmx, v); hasFin = 1; }
          }
          float esum = 0.f;
          if (hasFin) {
            for (int k_loc = 0; k_loc < kcnt; ++k_loc) {
              const half hv = *reinterpret_cast<const half*>(tPtr + k_loc * 128 + (((qBlk ^ (k_loc & 7)) << 4) + (qEl << 1)));
              const float v = __half2float(hv);
              if (!isnan(v) && !isinf(v)) esum += exp2f(v - rmx);
            }
          }
          sRowLse[q_loc * rowPitch + kt] = (hasFin && esum > 0.f) ? (rmx + log2f(esum)) : -1e30f;
        }
      }
    }
    __syncthreads();
  }
  if (localBad) atomicOr(&sMeta[0], 1u);
  __syncthreads();

  if (softOnly) {
    if (tid == 0 && aux64 != nullptr) {
      aux64[sp64::AUX_BAD_OFF + (size_t)h * 64u + (size_t)qt] = (sMeta[0] != 0u) ? 1u : 0u;
    }
    return;
  }

  for (int kt = warp; kt < tiles; kt += 20) {
    float mxR = -1e30f;
    for (int r = lane; r < qcnt; r += 32) mxR = fmaxf(mxR, sRowLse[r * rowPitch + kt]);
    mxR = warpMax(mxR);
    float sumR = 0.f;
    if (mxR > -1e20f) {
      for (int r = lane; r < qcnt; r += 32) {
        const float v = sRowLse[r * rowPitch + kt];
        if (v > -1e20f) sumR += exp2f(v - mxR);
      }
      sumR = warpSum(sumR);
    }
    if (lane == 0) {
      const float massDen = (float)(qcnt > 0 ? (qcnt * 64) : 1);
      sLse[kt] = (mxR > -1e20f && sumR > 0.f) ? (mxR + log2f(sumR / massDen + 1e-12f)) : -1e30f;
    }
  }
  __syncthreads();

  // Mode 2 Stage 1 (non-fast): publish per-(h, qt, kt) bias log2 LSE + per-(h, qt) bad flag to aux64.
  if (spMode == 2) {
    if (aux64 != nullptr) {
      float* biasLseG = reinterpret_cast<float*>(aux64);
      if (tid < tiles) biasLseG[((size_t)h * 64u + (size_t)qt) * 64u + (size_t)tid] = sLse[tid];
      if (tid == 0) aux64[sp64::AUX_BAD_OFF + (size_t)h * 64u + (size_t)qt] = (sMeta[0] != 0u) ? 1u : 0u;
    }
    return;
  }

  // Initial 64-tile bias rank + tau mask (warp 0, two tiles per lane: t0 = lane, t1 = lane + 32).
  if (warp == 0) {
    const int t0 = lane, t1 = lane + 32;
    const float v0 = (t0 < tiles) ? sLse[t0] : -1e30f;
    const float v1 = (t1 < tiles) ? sLse[t1] : -1e30f;
    const float gMaxLse = warpMax(fmaxf(v0, v1));
    int rk0 = 0, rk1 = 0;
    for (int j = 0; j < tiles; ++j) {
      const float vj = sLse[j];
      if (t0 < tiles) rk0 += (vj > v0) || (vj == v0 && j < t0);
      if (t1 < tiles) rk1 += (vj > v1) || (vj == v1 && j < t1);
    }
    const int effK = (spK > 0) ? spK : 3;
    const float rel0 = (t0 < tiles && v0 > -1e20f && gMaxLse > -1e20f) ? (v0 - gMaxLse) : -1e30f;
    const float rel1 = (t1 < tiles && v1 > -1e20f && gMaxLse > -1e20f) ? (v1 - gMaxLse) : -1e30f;
    const bool keep0 = (t0 < tiles) && ((spTau > 0.f && rel0 >= -spTau) || (rk0 < effK));
    const bool keep1 = (t1 < tiles) && ((spTau > 0.f && rel1 >= -spTau) || (rk1 < effK));
    uint64_t m = (uint64_t)__ballot_sync(~0u, keep0) | ((uint64_t)__ballot_sync(~0u, keep1) << 32);
    if (spDiag & 1) m |= (1ull << qt);
    if (spDiag & 4) {
      if (qt > 0) m |= (1ull << (qt - 1));
      if (qt + 1 < tiles) m |= (1ull << (qt + 1));
    }
    m &= fullM;
    if (__popcll(m) < 3) m = (m | 7ull) & fullM;
    if (sMeta[0] != 0u || !(gMaxLse > -1e20f)) m = fullM;
    if (lane == 0) {
      sMeta[1] = (uint32_t)m;
      sMeta[2] = (uint32_t)(m >> 32);
    }
  }
  __syncthreads();

  // Per-row tile rescue across all 64 tiles.
  const uint64_t baseM = (uint64_t)sMeta[1] | ((uint64_t)sMeta[2] << 32);
  if (baseM != fullM && rowTileFrac > 0.f && rowTileFrac < 1.f) {
    uint64_t myRescue = 0ull;
    const int t0 = lane, t1 = lane + 32;
    for (int r = warp; r < qcnt; r += 20) {
      const float rl0 = (t0 < tiles) ? sRowLse[r * rowPitch + t0] : -1e30f;
      const float rl1 = (t1 < tiles) ? sRowLse[r * rowPitch + t1] : -1e30f;
      const int badLane = ((t0 < tiles) && (isnan(rl0) || isinf(rl0))) ||
                          ((t1 < tiles) && (isnan(rl1) || isinf(rl1)));
      const float rowMax = warpMax(fmaxf(rl0, rl1));
      const float w0 = (t0 < tiles && rl0 > -1e20f && rowMax > -1e20f) ? exp2f(rl0 - rowMax) : 0.f;
      const float w1 = (t1 < tiles && rl1 > -1e20f && rowMax > -1e20f) ? exp2f(rl1 - rowMax) : 0.f;
      const float zAll = warpSum(w0 + w1);
      if (__any_sync(~0u, badLane) || !(rowMax > -1e20f) || !(zAll > 0.f) || isnan(zAll) || isinf(zAll)) {
        myRescue = fullM;
        break;
      }
      myRescue |= (uint64_t)__ballot_sync(~0u, (t0 < tiles) && (w0 >= rowTileFrac * zAll));
      myRescue |= ((uint64_t)__ballot_sync(~0u, (t1 < tiles) && (w1 >= rowTileFrac * zAll)) << 32);
    }
    if (lane == 0 && myRescue != 0ull) {
      atomicOr(&sMeta[3], (uint32_t)myRescue);
      atomicOr(&sMeta[4], (uint32_t)(myRescue >> 32));
    }
  }
  __syncthreads();

  if (tid == 0) {
    const uint64_t rescM = (uint64_t)sMeta[3] | ((uint64_t)sMeta[4] << 32);
    uint64_t m = (baseM | rescM) & fullM;
    if (__popcll(m) < 3) m = (m | 7ull) & fullM;
    if (spMode == 9 || ((buf[4] >> h) & 1u)) m = fullM;
    qtMaskG[(size_t)h * 64u + (size_t)qt] = m;
    if (blockIdx.x == 0) {
      buf[0] = (uint32_t)spMode; buf[1] = (uint32_t)spDiag;
      buf[2] = (uint32_t)tiles;  buf[3] = (uint32_t)p.heads;
      buf[5] = 0u;
      buf[6] = 0u;
      buf[7] = sp64::MAGIC_W64;
    }
  }
}
#endif
#endif

// (claude #1247) Mode 2 stage 2 from true softmax rows: 2 queries of every 64-query tile (8, 40) of row 0 of every 4 against EVERY key, one
// m64n64k32 product a key tile; the kept mass is the mean of the sampled rows' own. A block takes head h and every gridDim.x-th
// group of 8 rows, so the head's sampled bias rows (written by stage 1) are read once a block and stay in shared memory.
struct SpwLay { int tiles; bool fit; int pitch, kb, qb, total; };
__host__ __device__ inline SpwLay spwLay(int n) {
  SpwLay l; l.tiles = (n + 63) / 64; l.fit = l.tiles <= 26; l.pitch = (l.fit ? l.tiles * 64 : 512) + 8;     // + 8: a warp's 32 reads fall on 32 banks (ChatGPT)
  l.kb = ((l.fit ? l.tiles * 2 : 64) * l.pitch * 2 + 1023) & ~1023; l.qb = l.kb + 32768; l.total = l.qb + 4096; return l;
}

// K8 (D 32, no gate): the keys e4m3 from gin90's K8 - a 2 KB tile, one k32 product for the scores, Q e4m3 x1/4 in registers
// QQ (with four warpgroups): two rows x two query tiles a block where it was four rows x one
// Q8 (with K8): the queries arrive e4m3 at the fragment's scale (gin90's Q8) and are loaded as they lie, a 2 KB tile a row
// RB (to 512 tokens): the BIAS RESIDENT. The bias of a (head, query-tile / pair) is the same for every row group, and a block
// loads its bias tiles once (<= 128 KB) instead of streaming them every stage. Tightening K8's slot to 2 KB (KV_ROW = 6,144 B,
// all tiles >= 2 KB aligned) lets RB run NST = 4 stages for both AF3 (Q8) and AF2 (f16 Q, noGate), and 1-slot QG lets gated
// D = 32 models (Protenix-2 / IntelliFold-2 / OpenDDE / Mol-1) run RB too. SPLIT_TAIL handles odd query-tile counts (QQ = false,
// e.g. 5CAJ n = 261, qt = 5) with 4-head lockstep + tail-steal so zero padded query tiles are computed.
template <int R, int NST, int D, bool K8, bool QQ, bool Q8, bool RB, bool GATED = false, int BT = 8, int TQ_OV = 0, bool NO_GATE = false, bool KEEP_KV = false, bool LONG_BIAS = false, bool MIXED = false, int YB = 2, bool PIPE = false, int TAIL_K = 16>
struct RBLay {
  static constexpr int KV_B = BK * D * 2;
  static constexpr int K_B = K8 ? (BK * D) : KV_B;
  static constexpr int KV_ROW = K_B + KV_B;
  // In the resident K/V schedule each consumer takes a different query tile of one row.
  // TQ_OV > 0 overrides the query-tile sharing factor (e.g. 3 or 4 query tiles sharing one row's K/V on D=64).
  static_assert(!KEEP_KV || (R == 4 && D == 32 && !RB && !QQ && !GATED &&
                             K8 == Q8 && NO_GATE == !K8 && BT == (K8 ? 16 : 12)));
  static_assert(!LONG_BIAS || (R == 4 && (D == 32 || D == 16) && RB && (!QQ || (D == 32 && BT <= 10)) && !GATED &&
                               (D == 16 ? (!K8 && !Q8 && !NO_GATE) : (K8 == Q8 && NO_GATE == !K8)) && !KEEP_KV));
  static constexpr int TQ = KEEP_KV ? R : (TQ_OV > 0 ? TQ_OV : (QQ ? (R == 3 ? 3 : 2) : 1));
  static constexpr int RR = R / TQ;
  static constexpr int STG = (RB ? 0 : TQ * BIAS_B) + (KEEP_KV ? 0 : RR * KV_ROW);
  static constexpr int Q_B = Q8 ? (BQ * D) : KV_B;
  static constexpr int G_B = (GATED && K8 && Q8) ? (BQ * D) : KV_B;
  static constexpr int QSTR = (GATED || (!K8 && !NO_GATE)) ? (Q_B + G_B) : Q_B;
  static constexpr int QGB = R * QSTR;
  static constexpr bool ZERO_Y = (YB == 2 && (D == 16 || D == 32 || D == 64));
  static constexpr int QSLOTS = (LONG_BIAS || KEEP_KV || ((RB || TQ >= 3) && !K8 && !(RB && QQ && NO_GATE && BT <= 4))) ? 1 : 2;
  // Nine tiles (513..528) and five tiles (257..272) use fixed ring slots plus a dedicated fifth tail slot (H100A ebe663a8 / FIXED16 / FIXED5).
  // E8 9-tile (FIXED8) uses 5 full slots; 16-bit 9-tile (FIXED16) uses 4 full slots + compact 16-key tail K/V & bias;
  // 5-tile (FIXED5, 8-bit & 16-bit) uses 4 full slots + compact 16-key tail K/V with full bias (stays in 164/196 KiB carveouts).
  static constexpr bool FIXED8       = MIXED &&  K8 && NST == 4 && BT == 18 && TAIL_K == 16;
  static constexpr bool FIXED16      = MIXED && !K8 && NST == 4 && BT == 18 && TAIL_K == 16;
  static constexpr bool FIXED5       = MIXED &&        NST == 4 && BT == 10 && TAIL_K == 16;
  static constexpr bool FIXED        = FIXED8 || FIXED16 || FIXED5;
  static constexpr bool COMPACT_KV   = FIXED16 || FIXED5;
  static constexpr bool COMPACT_BIAS = FIXED16;
  static constexpr int SLOTS = NST + (FIXED ? 1 : 0);
  static constexpr int K_B_T = K8 ? (16 * D) : (16 * D * 2);
  static constexpr int V_B_T = 16 * D * 2;
  static constexpr int KV_ROW_T = K_B_T + V_B_T;
  static constexpr int BIAS_T = BQ * 16 * 2;
  static constexpr int BIAS_PLANE = COMPACT_BIAS ? (8 * BIAS_B + BIAS_T) : ((BT / 2) * BIAS_B);
  // Paired queries use two K/V rows and two bias planes. A singleton uses four rows and one plane (H100A 0a86c84).
  static constexpr int MIXED_P = COMPACT_KV
      ? (NST * 2 * KV_ROW + 2 * KV_ROW_T + 2 * BIAS_PLANE)
      : (SLOTS * 2 * KV_ROW + BT * BIAS_B + (BT == 10 && !K8 ? 8192 : 0));
  static constexpr int MIXED_S = COMPACT_KV
      ? (NST * 4 * KV_ROW + 4 * KV_ROW_T + BIAS_PLANE)
      : (SLOTS * 4 * KV_ROW + (BT / 2) * BIAS_B);
  static constexpr int MIXED_RING = MIXED_P >= MIXED_S ? MIXED_P : MIXED_S;
  static_assert(!MIXED || MIXED_S <= MIXED_RING);
  static_assert(!FIXED8  || MIXED_S <= MIXED_P);
  static_assert(!FIXED16 || MIXED_RING == 206848);
  static_assert(!FIXED5  || (K8 ? MIXED_RING == 145408 : MIXED_RING == 180224));
  static constexpr int O_ONES = MIXED ? MIXED_RING : NST * STG + (KEEP_KV ? BT * KV_ROW : 0);
  static constexpr int O_QGS = O_ONES + 2048;
  static constexpr int O_YS = O_QGS + QSLOTS * QGB;
  static constexpr int O_BIASR = O_YS + (ZERO_Y ? 0 : R * BQ * D * (LONG_BIAS && !K8 ? 1 : YB));
  static constexpr int BIASR_T = TQ * BT;
  static constexpr int O_BARS = RB && !MIXED ? O_BIASR + BIASR_T * BIAS_B : O_BIASR;
  static constexpr int BYTES = O_BARS + (2 * SLOTS + 2 * QSLOTS + 2) * 8;
  // H100A 31bcd0bd / 7e005126: streamed half (NST=4) and streamed E4M3 (NST>=5) layouts.
  static constexpr bool STREAM_HALF = NO_GATE && !RB && !KEEP_KV;
  static constexpr bool STREAM_E8 = K8 && Q8 && !GATED && !RB && !KEEP_KV && D == 32 && NST >= 5;
  static_assert(!STREAM_HALF || (R == 4 && (TQ == 1 || TQ == 2) && (NST == 3 || NST == 4)));
  // (five consumer groups, MIXED PIPE, STREAM_HALF, pipelined LONG_BIAS, or pipelined FP16 RB 2Q: full producer WG for setmaxnreg;
  //  STREAM_E8 keeps 32-thr producer so ptxas stays out of C7511 WGMMA serialization on looped E8 streams)
  static constexpr bool BIG_PROD = (R == 5 || (PIPE && MIXED) || STREAM_HALF || (PIPE && LONG_BIAS) || (PIPE && RB && QQ && ((NO_GATE && !K8) || (K8 && Q8 && !GATED)) && BT <= 4) || (PIPE && D == 16));
  static constexpr int THREADS = R * 128 + (BIG_PROD ? 128 : 32);
};
static_assert(RBLay<4, 4, 32, true, true, true, true>::BYTES <= 232448, "flash90 RB 4s (Q8) smem");
static_assert(RBLay<4, 3, 32, true, false, true, true>::BYTES <= 232448, "flash90 RB 1Q (Q8) smem");
static_assert(RBLay<4, 4, 32, true, true, true, false>::BYTES <= 232448, "flash90 QQ 4s (Q8) smem");
static_assert(RBLay<4, 4, 32, true, true, false, true>::BYTES <= 232448, "flash90 RB 4s (AF2) smem");
static_assert(RBLay<4, 4, 32, true, true, false, false>::BYTES <= 232448, "flash90 QQ 4s (AF2) smem");
static_assert(RBLay<4, 3, 32, false, true, false, true>::BYTES <= 232448, "flash90 RB (D=32 gated) smem");
static_assert(RBLay<4, 4, 32, true, true, true, true, true>::BYTES <= 232448, "flash90 RB 4s 2Q (D=32 Q8/G8 gated) smem");
static_assert(RBLay<4, 4, 32, true, false, true, true, true>::BYTES <= 232448, "flash90 RB 1Q 4s 2Q (D=32 Q8/G8 gated) smem");
static_assert(RBLay<4, 4, 32, true, true, true, false, true>::BYTES <= 232448, "flash90 QQ 4s (D=32 Q8/G8 gated) smem");
static_assert(RBLay<2, 4, 64, true, false, true, true, true>::BYTES <= 232448, "flash90 RB 4s 2Q (D=64 Q8/G8 gated) smem");
static_assert(RBLay<2, 4, 64, true, false, true, false, true>::BYTES <= 232448, "flash90 4s (D=64 Q8/G8 gated) smem");
template <int NST_ = 5>
struct LayQ6Fold {
  static constexpr int NST = NST_, R = 4, D = 32, TILES = 7;
  static constexpr int KV_B = BK * D * 2;          // 4,096
  static constexpr int KV_ROW = 2 * KV_B;          // 8,192
  static constexpr int STAGE_BYTES = 2 * KV_ROW;   // 16,384
  static constexpr int BIAS_B = BQ * BK * 2;       // 8,192
  static constexpr int BIAS6_B = 16 * BK * 2;      // 2,048
  static constexpr int O_BIAS = NST * STAGE_BYTES; // 65,536 (NST=4) / 81,920 (NST=5)
  static constexpr int O_B6   = O_BIAS + 14 * BIAS_B; // 180,224 / 196,608
  static constexpr int O_ONES = O_B6 + TILES * BIAS6_B; // 194,560 / 210,944
  static constexpr int O_Q    = O_ONES + 2048;     // 196,608 / 212,992
  static constexpr int O_Q6   = O_Q + R * KV_B;    // 212,992 / 229,376
  static constexpr int O_BARS = O_Q6 + 2048;       // 215,040 / 231,424
  static constexpr int BYTES  = O_BARS + 256;      // 215,296 / 231,680 <= 232,448
  static constexpr int THREADS = 640;
  static_assert(NST == 4 || NST == 5, "LayQ6Fold NST must be 4 or 5");
  static_assert(O_ONES < (1 << 18), "LayQ6Fold O_ONES must fit 14-bit WGMMA LDO");
  static_assert(BYTES <= 232448, "LayQ6Fold shared memory");
};
#ifndef AF3_BS16
#define AF3_BS16 1   // (gemini: bias-stationary EF24 quads in streamRows16_4x2K and streamRows16_4x4K LAST 48/64 [full-hold !SPLIT, half-hold SPLIT]; 0 = pre-C147 layout)
#endif
template <int LAST, bool ROW_HEADS, int EXP_FMA = 0, bool ODD_SOLO = false, bool PV_HACC = false>
__global__ void __launch_bounds__(640, 1) streamRows16_4x2K(const __grid_constant__ Params p);
template <int LAST, bool ROW_HEADS, int EXPF = 16>
__global__ void __launch_bounds__(640, 1) streamRows16_4x3K(const __grid_constant__ Params p);
template <int LAST, bool ROW_HEADS, int EXPF = 16, bool SPLIT = false, bool BT = false, bool HPAIR = false, bool QPK = false>
__global__ void __launch_bounds__(640, 1) streamRows16_4x4K(const __grid_constant__ Params p);
template <int LAST, bool ROW_HEADS, int EXP_FMA = 0, bool ODD_SOLO = false, bool PV_HACC = false, bool PV8 = false, bool V8T = false, bool PV8_E5 = false>
__global__ void __launch_bounds__(640, 1) streamRows8_4x2K(const __grid_constant__ Params p);
template <int LAST, bool ROW_HEADS, int EXP_FMA = 16>
__global__ void __launch_bounds__(640, 1) streamRows8_4x3K(const __grid_constant__ Params p);
#ifndef AF3_BS8
#define AF3_BS8 1   // (claude: bias-stationary 4x4 quads in streamRows8_4x4K, PV8 V8T forms; 0 = C146 layout)
#endif
#ifndef AF3_PREB_NEXT
#define AF3_PREB_NEXT 1   // (claude) streamRows8_4x4K PV8: the last tile of a step loads the next step's first bias tile early (PreB form)
#endif
// (claude, ChatGPT #154) 8-bit 4 rows x 4 query tiles: streamRows8_4x3K with a fourth tile, NST=3 (56 KiB stages)
template <bool V> struct HintTag { static constexpr bool value = V; };
template <int LAST, bool ROW_HEADS, int EXPF = 16, bool SPLIT = false, bool PV8 = false, bool V8T = false, bool BT = false, int QSL = 1, bool PV8_E5 = false>
__global__ void __launch_bounds__(640, 1) streamRows8_4x4K(const __grid_constant__ Params p);
extern "C" __attribute__((weak)) bool spSoftWgmmaSelect(
    const void* smpPtr, const void* qPtr, const void* kPtr,
    int qLayout, int kInfo, int kvRg4, uint32_t* spBuf,
    int n, int heads, int spDiag, int minKeep,
    uint32_t shKey, uint32_t shAll, int poolPct, int thrPct,
    float massFloor, float qkScale, bool is8, cudaStream_t stream, int nr, int stag);
#if defined(LF_FL_SP_LONG64) && LF_FL_SP_LONG64
extern "C" __attribute__((weak)) bool spSoftWgmmaPrealloc64(cudaStream_t stream);
extern "C" __attribute__((weak)) void spSoftWgmmaForget64();
extern "C" __attribute__((weak)) bool spSoftWgmmaSelect64(
    const void* smpPtr, const void* qPtr, const void* kPtr,
    int qLayout, int kInfo, int kvRg4, uint32_t* spBuf, const uint32_t* aux64,
    int n, int heads, int spDiag, int minKeep,
    uint64_t shKey, uint64_t shAll, int poolPct, int thrPct,
    float massFloor, float qkScale, bool is8, cudaStream_t stream, int nr, int stag);
#endif

__device__ __forceinline__ int tkV8tOff(int r, int d, int k) {
  const int kChunk = k >> 4;
  const int kInChunk = ((k & 7) << 1) | ((k >> 3) & 1);
  const int col = ((kChunk ^ ((d >> 1) & 3)) << 4) | kInChunk;
  return 8192 + (d >> 3) * 2048 + r * 512 + (d & 7) * 64 + col;
}
// the kernels of flash90_core.cuh (units: flash90_core*_tu.cu)
template <int R, int NST, class OT, int MB = 1, int D = 32, bool K8 = false, bool QQ = false, bool Q8 = false, bool RB = false, bool SPLIT_TAIL = false, bool GATED = false, bool SHORT_K = false, int BT = 8, bool ROW_HEADS = false, int TQ_OV = 0, int TAIL_K = 16, bool NO_GATE = false, bool KEEP_KV = false, bool LONG_BIAS = false, bool MIXED = false, bool CL2 = false, bool PIPE = false, bool PEAKS = false, int EXP_FMA = 0, bool EARLY_REL = false, bool HACC_PV_T = false>
__global__ void __launch_bounds__(R * 128 + ((R == 5 || (PIPE && MIXED) || (NO_GATE && !RB && !KEEP_KV) || (PIPE && LONG_BIAS) || (PIPE && RB && QQ && ((NO_GATE && !K8) || (K8 && Q8 && !GATED)) && BT <= 4) || (PIPE && D == 16)) ? 128 : 32), MB) flash90K(const __grid_constant__ Params p);
template <int Q6_MODE, int NST = 5>
__global__ void __launch_bounds__(640, 1) flash90K_q6Fold(const __grid_constant__ Params p);
template <int LAST, int EXP_FMA = 0>
__global__ void __launch_bounds__(640, 1) streamRows16_D16_4x2K(const __grid_constant__ Params p);
template <int LAST, int EXP_FMA = 27>
__global__ void __launch_bounds__(640, 1) streamRows16_D16_4x4K(const __grid_constant__ Params p);
}  // namespace fl90
