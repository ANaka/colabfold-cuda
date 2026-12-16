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

// The gate taken OUT of the attention, for a chunk whose three kernels are all Hopper's: the caller arms `want`; gin90 then writes no
// gate quarter (a quarter of qkvg's bytes, and of its own products) and says so (`in`, leaving what the gate is made of); flash90
// then reads no gate tiles and leaves O ungated (`att`); and gout90 makes the gate itself - LN(pair) Wg from the pair tile it
// already loads for the residual - and applies it to its gathered tile before the output product (`out`). A kernel that did not
// run its Hopper form leaves its flag down: the caller checks the chain is whole.
struct GateOut {
  bool want = false, in = false, att = false, out = false;
  float qs = 0.f; bool q8 = false;   // (the caller's score scale times log2 e, armed with `want`; q8: gin90 wrote the queries e4m3 at qs / 4)
  bool k8 = false;           // (gin90 wrote the keys e4m3 at x4, bytes at the head of their quarter; flash90 must take them so)
  const half* Wq = nullptr; const float* gamma = nullptr; const float* beta = nullptr; const float* qb = nullptr;
};
inline LF_TLS GateOut GATE_OUT;

struct Params {
  CUtensorMap mq;            // qkvg f16 [rows][n][4W]: dims {4W, n, rows}, box {32, 64, 1}, 64B swizzle
  CUtensorMap mb;            // bias f16 [heads][n][stride]: dims {stride, n, heads}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mk8;           // K8: qkvg as bytes, box {32, 64, 1}, 32B swizzle: a head's e4m3 keys
  CUtensorMap mq8;           // Q8: the same box unswizzled: an item's e4m3 queries
  CUtensorMap mg;            // qkvg again, box {32, 64, 1} unswizzled: a work item's q and gate tiles, read by plain loads
  void* out; const float* qBias;
  size_t outRowStride, outPosStride;
  int n, heads, rows, items; float scale, outSc;
  bool noGate;               // (GATE_OUT: no gate tiles, O left ungated)
};

#define FL90_DEVI __device__ __forceinline__
#if LF_FL90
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
FL90_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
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
FL90_DEVI void ldsm4x(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
// OPUS 8ddb0da9: pure-FP16x2 (HFMA2+ALU) exp2(x) offloading 25% of saturated XU pipe (MUFU.EX2.F16) onto idle HFMA2+ALU pipes.
// max 1 ULP vs MUFU.EX2.F16 across [-inf, +8], subnormal maxAbsErr 5.54e-8 (< hw 5.95e-8).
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
// drops subnormal e2+HMUL2 split via magic=1039.0 (1024+15, 0x640F), clamp -15.0 (orig -21.0 -> exact +0.0).
FL90_DEVI uint32_t ex2h2Fast(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-15.0f));
  const __half2 magic = __float2half2_rn(1039.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  const uint32_t e = (asU32(z) << 10) & 0x7C007C00u;
  __half2 p = __hfma2(f, __float2half2_rn(0.242641f), __float2half2_rn(0.703554f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  return asU32(p) + e - 0x3C003C00u;
}
template <int EXP_FMA, int J>
FL90_DEVI constexpr bool useExpFma() {
  if constexpr (EXP_FMA == 0) return false;
  return J == 3;
}
template <int EXP_FMA, int J>
FL90_DEVI uint32_t evalExpH2(uint32_t d) {
  if constexpr (!useExpFma<EXP_FMA, J>()) return ex2h2(d);
  else if constexpr (EXP_FMA == 1) return ex2h2Fma(d);
  else return ex2h2Fast(d);
}
// H100A 87f3d05: one warp computes 16 rows of P [V | 1] for the 1..16-live-query ninth tile, keeping mmaOL FP32 order.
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
#endif

// K8 (D 32, no gate): the keys e4m3 from gin90's K8 - a 2 KB tile, one k32 product for the scores, Q e4m3 x1/4 in registers
// QQ (with four warpgroups): two rows x two query tiles a block where it was four rows x one
// Q8 (with K8): the queries arrive e4m3 at the fragment's scale (gin90's Q8) and are loaded as they lie, a 2 KB tile a row
// RB (to 512 tokens): the BIAS RESIDENT. The bias of a (head, query-tile / pair) is the same for every row group, and a block
// loads its bias tiles once (<= 128 KB) instead of streaming them every stage. Tightening K8's slot to 2 KB (KV_ROW = 6,144 B,
// all tiles >= 2 KB aligned) lets RB run NST = 4 stages for both AF3 (Q8) and AF2 (f16 Q, noGate), and 1-slot QG lets gated
// D = 32 models (Protenix-2 / IntelliFold-2 / OpenDDE / Mol-1) run RB too. SPLIT_TAIL handles odd query-tile counts (QQ = false,
// e.g. 5CAJ n = 261, qt = 5) with 4-head lockstep + tail-steal so zero padded query tiles are computed.
template <int R, int NST, int D, bool K8, bool QQ, bool Q8, bool RB, bool GATED = false, int BT = 8, int TQ_OV = 0, bool NO_GATE = false, bool KEEP_KV = false, bool LONG_BIAS = false, bool MIXED = false, int YB = 2, int LAST = BK>
struct RBLay {
  static constexpr int KV_B = BK * D * 2;
  static constexpr int K_B = K8 ? (BK * D) : KV_B;
  static constexpr int KV_ROW = K_B + KV_B;
  // In the resident K/V schedule each consumer takes a different query tile of one row.
  // TQ_OV > 0 overrides the query-tile sharing factor (e.g. 3 or 4 query tiles sharing one row's K/V on D=64).
  static_assert(!KEEP_KV || (R == 4 && D == 32 && !RB && !QQ && !GATED &&
                             K8 == Q8 && NO_GATE == !K8 && BT == (K8 ? 16 : 12)));
  static_assert(!LONG_BIAS || (R == 4 && D == 32 && RB && !QQ && !GATED &&
                               K8 == Q8 && NO_GATE == !K8 && !KEEP_KV));
  static constexpr int TQ = KEEP_KV ? R : (TQ_OV > 0 ? TQ_OV : (QQ ? (R == 3 ? 3 : 2) : 1));
  static constexpr int RR = R / TQ;
  static constexpr int STG = (RB ? 0 : TQ * BIAS_B) + (KEEP_KV ? 0 : RR * KV_ROW);
  static constexpr int Q_B = Q8 ? (BQ * D) : KV_B;
  static constexpr int G_B = (GATED && K8 && Q8) ? (BQ * D) : KV_B;
  static constexpr int QSTR = (GATED || (!K8 && !NO_GATE)) ? (Q_B + G_B) : Q_B;
  static constexpr int QGB = R * QSTR;
  static constexpr bool HALF_Y = (LONG_BIAS && !K8) || (D == 64 && R == 4 && MIXED && !RB && YB == 2) || (D == 64 && R == 4 && !K8 && NST >= 3);
  static constexpr bool ZERO_Y = (YB == 2 && (D == 32 || D == 64));
  static constexpr bool MIXED_S2 = (MIXED && !RB && D == 64 && !K8);
  static constexpr bool MG = MIXED && RB && (GATED || (!K8 && !NO_GATE));
  static constexpr int QSLOTS = (MG || (MIXED && (BT == 22 || (!RB && D == 64))) || LONG_BIAS || KEEP_KV || ((RB || TQ >= 3) && !K8) || (D == 64 && R == 4 && (!K8 || NST >= 4))) ? 1 : 2;
  // Nine tiles (513..528) and five tiles (257..272) use fixed ring slots plus a dedicated fifth tail slot (H100A ebe663a8, OPUS a13cd97f/5dc727b0/765f0560).
  // E8 9-tile (FIXED8) uses 5 full slots; 16-bit 9-tile (FIXED16) uses 4 full slots + compact 16-key tail K/V & bias;
  // 5-tile (FIXED5, 8-bit & 16-bit) uses 4 full slots + compact 16-key tail K/V (V-first 1024B-aligned) with full bias.
  static constexpr bool FIXED8       = MIXED && RB &&  K8 && !GATED  && NST == 4 && BT == 18 && LAST == 16;
  static constexpr bool FIXED16      = MIXED && RB && !K8 && NO_GATE && NST == 4 && BT == 18 && LAST == 16;
  static constexpr bool FIXED5       = MIXED && RB && !MG            && NST == 4 && BT == 10 && LAST == 16;
  static constexpr bool FIXED        = FIXED8 || FIXED16 || FIXED5;
  static constexpr bool COMPACT_KV   = FIXED16 || FIXED5;
  static constexpr bool COMPACT_BIAS = FIXED16 || (MG && !K8 && BT == 18 && LAST == 16);
  // H100A 115d4ef6: 13 tiles (769..784) do 4 exact laps of a 3-stage ring plus a dedicated 4th tail slot (16-key K/V for 16-bit).
  static constexpr bool THIRTEEN = LONG_BIAS && BT == 13 && (LAST == 16 || K8);
  static_assert(!THIRTEEN || NST == 3, "flash90 THIRTEEN requires 3 stages");
  static constexpr int EXTRA = THIRTEEN ? (K8 ? STG : (STG / 4)) : 0;
  static constexpr int SLOTS = NST + (FIXED ? 1 : 0) + (THIRTEEN ? 1 : 0);
  static constexpr int K_B_T = K8 ? (16 * D) : (16 * D * 2);
  static constexpr int V_B_T = 16 * D * 2;
  static constexpr int KV_ROW_T = K_B_T + V_B_T;
  static constexpr int BIAS_T = BQ * 16 * 2;
  static constexpr int BIAS_PLANE = COMPACT_BIAS ? (8 * BIAS_B + BIAS_T) : ((BT / 2) * BIAS_B);
  // Paired queries use two K/V rows and two bias planes. A singleton uses four rows and one plane (H100A 0a86c84).
  // For D=64 streaming MIXED (!RB), paired CTAs run 2Q x 2R (NST stages) and singleton CTAs run 1Q x 4R (3s 8-bit / 2s 16-bit).
  static constexpr int MIXED_P = COMPACT_KV
      ? (NST * 2 * KV_ROW + 2 * KV_ROW_T + 2 * BIAS_PLANE)
      : COMPACT_BIAS
      ? (SLOTS * 2 * KV_ROW + 2 * BIAS_PLANE)
      : (SLOTS * 2 * KV_ROW + (RB ? BT * BIAS_B + (!MG && BT == 10 && !K8 ? 8192 : 0) : NST * 2 * BIAS_B));
  static constexpr int MIXED_S = COMPACT_KV
      ? (NST * 4 * KV_ROW + 4 * KV_ROW_T + BIAS_PLANE)
      : COMPACT_BIAS
      ? (SLOTS * 4 * KV_ROW + BIAS_PLANE)
      : ((RB ? SLOTS : (MIXED_S2 ? 2 : 3)) * 4 * KV_ROW + (RB ? BT / 2 * BIAS_B : (MIXED_S2 ? 2 : 3) * BIAS_B));
  static constexpr int MIXED_RING = (MIXED_P > MIXED_S ? MIXED_P : MIXED_S);
  static_assert(!MIXED || !RB || MIXED_S <= MIXED_RING);
  static_assert(!FIXED8  || MIXED_S <= MIXED_P);
  static_assert(!FIXED16 || MIXED_RING == 206848);
  static_assert(!FIXED5  || (K8 ? MIXED_RING == 145408 : MIXED_RING == 180224));
  static constexpr int O_ONES = MIXED ? MIXED_RING : NST * STG + EXTRA + (KEEP_KV ? BT * KV_ROW : 0);
  static constexpr int O_QGS = O_ONES + 2048;
  static constexpr int O_YS = O_QGS + QSLOTS * QGB;
  static constexpr int O_BIASR = O_YS + (ZERO_Y ? 0 : R * BQ * D * (HALF_Y ? (YB / 2) : YB));
  static constexpr int BIASR_T = TQ * BT;
  static constexpr int O_BARS = RB && !MIXED ? O_BIASR + BIASR_T * BIAS_B : O_BIASR;
  static constexpr int BYTES = O_BARS + (2 * SLOTS + 2 * QSLOTS + 2) * 8;
  // H100A 7e005126: streamed E4M3 grids use a full 128-thread producer warpgroup and overlap PV across 16-key groups.
  static constexpr bool STREAM_E8 = K8 && Q8 && !GATED && !RB && !KEEP_KV && D == 32 && NST >= 5;
  // H100A 31bcd0bd: stream all four rows with a single 4-row Q box and a single 4-row K/V 4D box + 128-thread producer WG.
  static constexpr bool STREAM_HALF = NO_GATE && !RB && !KEEP_KV;
  static_assert(!STREAM_HALF || (R == 4 && TQ == 1 && NST == 4));
  // H100A ddd922a + OPUS 8d6a55f4 + H100A 31bcd0bd + 7e005126: 4-stage mixed grids, 3-stage 16-bit gated MG, STREAM_HALF, and STREAM_E8.
  static constexpr bool PIPE = STREAM_E8 || STREAM_HALF || (MIXED && RB && ((NST == 4 && LAST < BK && (K8 || LAST == 16)) || (MG && !K8 && NST == 3 && LAST == 16)));
  // (five consumer groups, R=4 D=64, or PIPE: the loads a whole warpgroup, so setmaxnreg moves registers to the consumers)
  static constexpr int THREADS = R * 128 + ((R == 5 || (R == 4 && D == 64) || PIPE) ? 128 : 32);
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

template <int R, int NST, class OT, int MB = 1, int D = 32, bool K8 = false, bool QQ = false, bool Q8 = false, bool RB = false, bool SPLIT_TAIL = false, bool GATED = false, bool SHORT_K = false, int BT = 8, bool ROW_HEADS = false, int TQ_OV = 0, int TAIL_K = 16, bool NO_GATE = false, bool KEEP_KV = false, bool LONG_BIAS = false, bool MIXED = false, bool CL2 = false, bool PEAKS = false, int EXP_FMA = 0>
__global__ void __launch_bounds__(R * 128 + ((R == 5 || (R == 4 && D == 64) || (K8 && Q8 && !GATED && !RB && !KEEP_KV && D == 32 && NST >= 5) || (NO_GATE && !RB && !KEEP_KV) || (MIXED && RB && ((NST == 4 && TAIL_K < BK && (K8 || TAIL_K == 16)) || (!K8 && !NO_GATE && NST == 3 && TAIL_K == 16)))) ? 128 : 32), MB) flash90K(const __grid_constant__ Params p) {
#if LF_FL90
  static_assert(!NO_GATE || (!GATED && !K8 && D == 32));
  static_assert(!CL2 || (MIXED && RB), "flash90 CL2 requires MIXED RB");
  using L = RBLay<R, NST, D, K8, QQ, Q8, RB, GATED, BT, TQ_OV, NO_GATE, KEEP_KV, LONG_BIAS, MIXED, (int)sizeof(OT), TAIL_K>;
  constexpr bool fixed = L::FIXED, fixed5 = L::FIXED5, compactKV = L::COMPACT_KV, compactBias = L::COMPACT_BIAS, mg = L::MG;
  constexpr bool long13 = L::THIRTEEN, long13Tail16 = long13 && !K8;
  constexpr bool stream32 = (R == 4 && D == 32 && !RB && !KEEP_KV && !LONG_BIAS && !MIXED && (NO_GATE || (K8 && Q8 && !GATED)));
  // H100A d378f349: 6-stage streamed FP8 keeps 4 cycling slots + 2 dedicated tail slots so full tiles have constant ring offsets.
  constexpr int panel = (NST == 6 && stream32 && K8) ? BT : 0;
  static_assert(!panel || (panel == 16 || panel == 20));
  constexpr bool reloadBias = SPLIT_TAIL || mg;
  constexpr int tailT = fixed5 ? 4 : 8;
  constexpr int KV_B = L::KV_B, K_B = L::K_B, KV_ROW = L::KV_ROW;
  constexpr int RR = L::RR, TQ = L::TQ, STG = L::STG, QSTR = L::QSTR, QGB = L::QGB, QSLOTS = L::QSLOTS;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::O_BARS);
  uint64_t* empty = full + L::SLOTS;
  uint64_t* qFull = empty + L::SLOTS;
  uint64_t* qEmpty = qFull + QSLOTS;
  uint64_t* bBar = qEmpty + QSLOTS;
  uint64_t* bEmpty = bBar + 1;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31, n = p.n;
  const int QT = ((n + BQ - 1) / BQ + TQ - 1) / TQ, RG = (p.rows + RR - 1) / RR;
  const int tiles = long13 ? 13 : ((MIXED && RB && TAIL_K == 16) ? (BT / 2) : ((n + BK - 1) / BK));
  const int Wd = (MIXED && RB && !mg ? 4 : p.heads) * D;
  const int qt1All = (n + BQ - 1) / BQ;
  const int queries = (MIXED && RB && TAIL_K == 16) ? (BT / 2) : QT;
  const int pairedB = BT == 22 ? 5 : (queries == 5 ? 11 : queries == 7 ? 8 : 6);
  const int singleB = BT == 22 ? 3 : (queries == 5 ? 6 : 4);
  const int boundary = (MIXED && (!RB || mg)) ? (p.items > 0 ? p.items : (int)gridDim.x) : ((queries >> 1) * 4 * pairedB);
  const bool paired = MIXED && (int)blockIdx.x < boundary;
  const int queryTiles = paired ? 2 : TQ;
  const int biasPlaneBytes = compactBias ? L::BIAS_PLANE : (tiles * BIAS_B);
  if (tid == 0) {
    for (int s = 0; s < L::SLOTS; ++s) { barInit(full + s, 1); barInit(empty + s, 4 * R); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 4 * R); }
    if constexpr (RB) { barInit(bBar, 1); if constexpr (reloadBias) barInit(bEmpty, 4 * R); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (CL2) barExpect(bBar, queryTiles * biasPlaneBytes);
  }
  {   // the ones operand (any layout: every element is 1)
    uint32_t* o = reinterpret_cast<uint32_t*>(smem + L::O_ONES);
    for (int i = tid; i < 512; i += L::THREADS) o[i] = 0x3C003C00u;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
  PDL_WAIT();
  PDL_TRIGGER();
  // the block's k-th work item: (query tile or pair, first row, head)
  const int NC = RB ? p.heads * QT : 1, cmb0 = RB ? (int)(blockIdx.x % NC) : 0, jj0 = RB ? (int)(blockIdx.x / NC) : 0;
  const int JJ0 = RB ? ((int)gridDim.x - cmb0 + NC - 1) / NC : 1;
  const int G = SPLIT_TAIL ? ((int)gridDim.x / QT) : 1;
  const int qtFix = SPLIT_TAIL ? ((int)blockIdx.x % QT) : 0;
  const int grp = SPLIT_TAIL ? ((int)blockIdx.x / QT) : 0;
  const int Q = SPLIT_TAIL ? (G / p.heads) : 1;
  const int rem = SPLIT_TAIL ? (G - Q * p.heads) : 0;
  const int mainPerF = (SPLIT_TAIL && rem > 0) ? (int)(((long long)p.heads * RG) / G) : 0;
  const int mainPerC = (SPLIT_TAIL && rem > 0) ? ((mainPerF + 1 <= RG / Q) ? (mainPerF + 1) : mainPerF) : 0;
  const int tailMaxF = (SPLIT_TAIL && rem > 0) ? (p.heads * (RG - Q * mainPerF) + rem - 1) / rem : 0;
  const int tailMaxC = (SPLIT_TAIL && rem > 0) ? (p.heads * (RG - Q * mainPerC) + rem - 1) / rem : 0;
  const int mainPer = (SPLIT_TAIL && rem > 0) ? ((mainPerC > tailMaxC ? mainPerC : tailMaxC) < (mainPerF > tailMaxF ? mainPerF : tailMaxF) ? mainPerC : mainPerF) : 0;
  const int mainEnd = (SPLIT_TAIL && rem > 0) ? (Q * mainPer) : RG;
  const int tailPerH = (SPLIT_TAIL && rem > 0) ? (RG - mainEnd) : 0;
  const int tailTot = (SPLIT_TAIL && rem > 0) ? (p.heads * tailPerH) : 0;
  const int tIdx = SPLIT_TAIL ? (grp - Q * p.heads) : 0;
  const int tIt0 = (SPLIT_TAIL && rem > 0) ? (tailTot * tIdx) / rem : 0;
  const int tIt1 = (SPLIT_TAIL && rem > 0) ? (tailTot * (tIdx + 1)) / rem : 0;
  // Spread complete (query tile, head) sets across the card (H100A 04f2748).
  const int pairs = p.heads * QT, sets = LONG_BIAS ? (int)gridDim.x / pairs : 0;
  const int mainBlocks = sets * pairs, spare = (int)gridDim.x - mainBlocks;
  const int chunk = LONG_BIAS ? min(RG / sets, (RG * pairs + 2 * spare + (int)gridDim.x - 1) / (int)gridDim.x) : 0;
  const int left = RG - chunk * sets;
  const int j = (int)blockIdx.x - mainBlocks;
  const int lo = LONG_BIAS && spare ? j * left * pairs / spare : 0;
  const int hi = LONG_BIAS && spare ? (j + 1) * left * pairs / spare : 0;
  // Pair adjacent query tiles over two rows, then use four rows for the odd tile (H100A 0a86c84 / 782c29d / e7792a9).
  // For D=64 streaming MIXED (!RB), p.items carries the paired/singleton CTA boundary for any grid and any length.
  static_assert(!MIXED || (RB ? (R == 4 && D == 32 && !QQ && !SPLIT_TAIL &&
                                 Q8 == K8 && (!GATED || K8) && (BT == 10 || BT == 14 || BT == 18 || (BT == 22 && K8 && !GATED && NST == 2)) &&
                                 SHORT_K == (TAIL_K < BK) && !LONG_BIAS && !KEEP_KV)
                              : (R == 4 && D == 64 && !QQ && !SPLIT_TAIL &&
                                 Q8 == K8 && GATED == K8 && !LONG_BIAS && !KEEP_KV)));
  const int rowCount = paired ? 2 : ((MIXED && !RB) ? R : RR);
  const int stageBytes = MIXED ? ((RB ? 0 : queryTiles * BIAS_B) + rowCount * KV_ROW) : STG;
  const int tailOff = compactKV ? (NST * stageBytes) : 0;
  const int biasOffset = compactKV ? (tailOff + rowCount * L::KV_ROW_T) : (MIXED ? L::SLOTS * stageBytes : L::O_BIASR);
  const unsigned mId = (unsigned)blockIdx.x - (paired ? 0u : (unsigned)boundary);
  const unsigned mBlk = (unsigned)(paired ? pairedB : singleB);
  const unsigned mGroup = (MIXED && RB && !mg) ? (mId / mBlk) : 0u;
  const int mPart0 = (MIXED && RB && !mg) ? (int)(mId - mGroup * mBlk) : 0;
  // General-heads gated MIXED RB (MG): LONG_BIAS-style balanced main + spare CTA split across all SMs for any head count.
  const int mgGroups = mg ? (paired ? ((queries >> 1) * p.heads) : p.heads) : 1;
  const int mgCTAs   = mg ? (paired ? boundary : ((int)gridDim.x - boundary)) : 1;
  const int mgBid    = mg ? (int)mId : 0;
  const int mgRG     = mg ? ((p.rows + rowCount - 1) / rowCount) : 1;
  const int mgSets   = mg ? (mgCTAs / mgGroups) : 1;
  const int mgMainB  = mg ? (mgSets * mgGroups) : 0;
  const int mgSpare  = mg ? (mgCTAs - mgMainB) : 0;
  const int mgChunk  = mg ? min(mgRG / mgSets, (mgRG * mgGroups + 2 * mgSpare + mgCTAs - 1) / mgCTAs) : 0;
  const int mgLeft   = mg ? (mgRG - mgChunk * mgSets) : 0;
  const int mgJ      = mg ? (mgBid - mgMainB) : 0;
  const int mgLo     = (mg && mgSpare) ? (mgJ * mgLeft * mgGroups / mgSpare) : 0;
  const int mgHi     = (mg && mgSpare) ? ((mgJ + 1) * mgLeft * mgGroups / mgSpare) : 0;
  auto itemAt = [&](uint32_t kk, int& qt, int& row0, int& h, int& cmb) -> bool {
    if constexpr (MIXED && !RB) {
      if (paired) {
        const int nPairQ = qt1All / 2;
        const long long nPairIt = (long long)nPairQ * ((p.rows + 1) / 2) * p.heads;
        const long long it = (long long)blockIdx.x + (long long)kk * (long long)boundary;
        if (it >= nPairIt) return false;
        qt = (int)(it % nPairQ) * 2;
        const int rest = (int)(it / nPairQ);
        row0 = (rest / p.heads) * 2;
        h = rest % p.heads;
        cmb = h;
        return true;
      } else {
        const long long nOddIt = (qt1All & 1) ? (long long)((p.rows + 3) / 4) * p.heads : 0;
        const int nSing = (int)gridDim.x - boundary;
        const long long it = (long long)((int)blockIdx.x - boundary) + (long long)kk * (long long)nSing;
        if (it >= nOddIt) return false;
        qt = qt1All - 1;
        row0 = (int)(it / p.heads) * 4;
        h = (int)(it % p.heads);
        cmb = h;
        return true;
      }
    } else if constexpr (mg) {
      int g, rg;
      if (mgSpare == 0) {
        const int s = mgBid / mgGroups;
        const int r0 = (mgRG * s) / mgSets, r1 = (mgRG * (s + 1)) / mgSets;
        if (r0 + (int)kk >= r1) return false;
        g = mgBid % mgGroups;
        rg = r0 + (int)kk;
      } else if (mgJ < 0) {
        if ((int)kk >= mgChunk) return false;
        g = mgBid % mgGroups;
        rg = (mgBid / mgGroups) * mgChunk + (int)kk;
      } else {
        const int it = mgLo + (int)kk;
        if (!mgLeft || it >= mgHi) return false;
        g = it / mgLeft;
        rg = mgSets * mgChunk + it - g * mgLeft;
      }
      qt = paired ? ((g / p.heads) * 2) : (queries - 1);
      h = g % p.heads;
      cmb = g;
      row0 = rg * rowCount;
      return row0 < p.rows;
    } else if constexpr (MIXED) {
      qt = paired ? ((int)(mGroup >> 2) * 2) : (BT == 22 ? 10 : (queries - 1));
      h = (int)(mGroup & 3u);
      cmb = h;
      row0 = rowCount * ((int)kk * (int)mBlk + mPart0);
      return row0 < p.rows;
    } else if constexpr (LONG_BIAS) {
      if (j < 0) {
        if ((int)kk >= chunk) return false;
        cmb = (int)blockIdx.x % pairs;
        row0 = ((int)blockIdx.x / pairs * chunk + (int)kk) * RR;
      } else {
        const int it = lo + (int)kk;
        if (it >= hi) return false;
        cmb = it / left;
        row0 = (sets * chunk + it - cmb * left) * RR;
      }
      qt = cmb / p.heads; h = cmb % p.heads;
      return true;
    } else if constexpr (KEEP_KV) {
      qt = (int)kk;
      row0 = (int)(blockIdx.x / 4);
      h = (int)(blockIdx.x % 4);
      cmb = 0;
      return (int)kk < QT;
    } else if constexpr (RB && SPLIT_TAIL) {
      if (grp >= G) return false;
      if (rem == 0) {
        const int set = grp / p.heads;
        h = grp - set * p.heads;
        const int r0 = (RG * set) / Q, r1 = (RG * (set + 1)) / Q;
        const int rg = r0 + (int)kk;
        if (rg >= r1) return false;
        qt = qtFix; row0 = rg * RR; cmb = h;
        return true;
      }
      if (grp < Q * p.heads) {
        if ((int)kk >= mainPer) return false;
        const int set = grp / p.heads;
        h = grp - set * p.heads;
        const int rg = set * mainPer + (int)kk;
        qt = qtFix; row0 = rg * RR; cmb = h;
        return true;
      } else {
        const int it = tIt0 + (int)kk;
        if (it >= tIt1) return false;
        h = it / tailPerH;
        const int rg = mainEnd + (it - h * tailPerH);
        qt = qtFix; row0 = rg * RR; cmb = h;
        return true;
      }
    } else if constexpr (RB) {
      const int rg = jj0 + (int)kk * JJ0;
      qt = cmb0 % QT; h = cmb0 / QT; row0 = rg * RR; cmb = cmb0;
      return rg < RG;
    } else {
      const long long it = (long long)blockIdx.x + (long long)kk * (long long)gridDim.x;
      if (it >= p.items) return false;
      qt = (int)(it % QT); const int rest = (int)(it / QT);
      if constexpr (ROW_HEADS) {
        row0 = (rest / p.heads) * RR; h = rest % p.heads;
      } else {
        row0 = (rest % RG) * RR; h = rest / RG;
      }
      cmb = h * QT + qt;
      return true;
    }
  };
  // a persistent block: work items blockIdx.x, + gridDim.x, ... - (head, row group, query tile), the query tile fastest, so the
  // blocks in flight share their rows' K and V - and the ring runs on across them: an item's queries, gates and first tiles
  // are in shared memory before the one ahead of it is done
  if (wg == R) {                          // ---- the loads
    if constexpr (R == 5) { asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory"); }
    if constexpr (R == 4 && D == 64) { asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory"); }
    if constexpr (L::PIPE) { asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory"); }
    if ((tid & 127) == 0) {
      auto runProd = [&](auto msMode) {
      constexpr int MS = decltype(msMode)::value;
      constexpr int PNST = (MS == 2) ? (L::MIXED_S2 ? 2 : 3) : NST;
      constexpr int PQT = (MS == 1) ? 2 : ((MS == 2) ? 1 : TQ);
      constexpr int PRR = (MS == 1) ? 2 : ((MS == 2) ? R : RR);
      constexpr int PSTG = (MS > 0) ? (PQT * BIAS_B + PRR * KV_ROW) : STG;
      auto pItemAt = [&](uint32_t kk, int& qt, int& row0, int& h, int& cmb) -> bool {
        if constexpr (MS == 1) {
          const int nPairQ = qt1All / 2;
          const long long nPairIt = (long long)nPairQ * ((p.rows + 1) / 2) * p.heads;
          const long long it = (long long)blockIdx.x + (long long)kk * (long long)boundary;
          if (it >= nPairIt) return false;
          qt = (int)(it % nPairQ) * 2;
          const int rest = (int)(it / nPairQ);
          row0 = (rest / p.heads) * 2; h = rest % p.heads; cmb = h;
          return true;
        } else if constexpr (MS == 2) {
          const long long nOddIt = (qt1All & 1) ? (long long)((p.rows + 3) / 4) * p.heads : 0;
          const int nSing = (int)gridDim.x - boundary;
          const long long it = (long long)((int)blockIdx.x - boundary) + (long long)kk * (long long)nSing;
          if (it >= nOddIt) return false;
          qt = qt1All - 1; row0 = (int)(it / p.heads) * 4; h = (int)(it % p.heads); cmb = h;
          return true;
        } else {
          return itemAt(kk, qt, row0, h, cmb);
        }
      };
      uint32_t u = 0, k = 0;
      uint32_t bPhase = 0; (void)bPhase;
      int curCmb = -1; (void)curCmb;
      auto issueQG = [&](uint32_t kk) {
        int qt, row0, h, cmb;
        if (!pItemAt(kk, qt, row0, h, cmb)) return;
        const int q0 = qt * TQ * BQ;
        const int qs = (QSLOTS == 1) ? 0 : (int)(kk & 1);
        if (kk >= (uint32_t)QSLOTS) barWait(qEmpty + qs, ((kk / (uint32_t)QSLOTS) - 1u) & 1u);
        const uint32_t qg = su(smem) + L::O_QGS + qs * QGB;
        barExpect(qFull + qs, (GATED || (!K8 && !NO_GATE && !p.noGate)) ? R * (L::Q_B + L::G_B) : R * L::Q_B);
        constexpr bool Q_LDSM = (MIXED || long13) && TAIL_K == 16 && D == 32 && (K8 == Q8);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const int dq = (MS > 0) ? (r / PRR) : (paired ? r / 2 : r / RR);
          const int dr = (MS > 0) ? (r % PRR) : (paired ? r % 2 : r % RR);
          if constexpr (L::STREAM_HALF) {
            if (!r) tma3(qg, &p.mq8, qFull + qs, h * D, q0, row0);
          } else if constexpr (Q8) tma3(qg + r * QSTR, Q_LDSM ? &p.mk8 : &p.mq8, qFull + qs, h * D, q0 + dq * BQ, row0 + dr);
          else tma3(qg + r * QSTR, Q_LDSM ? &p.mq : &p.mg, qFull + qs, h * D, q0 + dq * BQ, row0 + dr);
          if constexpr (GATED && K8 && Q8) {
            tma3(qg + r * QSTR + L::Q_B, &p.mq8, qFull + qs, 6 * Wd + h * D, q0 + dq * BQ, row0 + dr);
          } else if constexpr (GATED) {
            tma3(qg + r * QSTR + L::Q_B, &p.mg, qFull + qs, 3 * Wd + h * D, q0 + dq * BQ, row0 + dr);
          } else if constexpr (!K8 && !NO_GATE) {
            if (!p.noGate) { tma3(qg + r * QSTR + KV_B, &p.mg, qFull + qs, 3 * Wd + h * D, q0 + dq * BQ, row0 + dr); }
          }
        }
      };
      int qt, row0, h, cmb;
      if constexpr (RB && !reloadBias) {   // the pair's bias, once
        if (pItemAt(0, qt, row0, h, cmb)) {
          if constexpr (CL2) {
            const int rank = (int)(blockIdx.x & 1u);
            const bool pairOk = (unsigned)(mPart0 + (rank ? -1 : 1)) < mBlk;
            if (pairOk) {
              for (int tq = 0; tq < queryTiles; ++tq)
                for (int t = ((rank + tq * tiles) & 1); t < tiles; t += 2)
                  tma3Mcast(su(smem) + biasOffset + tq * biasPlaneBytes + t * BIAS_B,
                            (compactBias && t == 8) ? &p.mq8 : &p.mb, bBar, t * BK, (qt * TQ + tq) * BQ, h, 3u);
            } else {
              for (int tq = 0; tq < queryTiles; ++tq)
                for (int t = 0; t < tiles; ++t)
                  tma3(su(smem) + biasOffset + tq * biasPlaneBytes + t * BIAS_B,
                       (compactBias && t == 8) ? &p.mq8 : &p.mb, bBar, t * BK, (qt * TQ + tq) * BQ, h);
            }
          } else {
            barExpect(bBar, queryTiles * biasPlaneBytes);
            for (int tq = 0; tq < queryTiles; ++tq)
              for (int t = 0; t < tiles; ++t)
                tma3(su(smem) + biasOffset + tq * biasPlaneBytes + t * BIAS_B,
                     (compactBias && t == 8) ? &p.mq8 : &p.mb, bBar, t * BK, (qt * TQ + tq) * BQ, h);
          }
        }
      }
      issueQG(0);
      const int tIssueQ = (tiles > 2) ? 2 : (tiles - 1);
      for (; pItemAt(k, qt, row0, h, cmb); ++k) {
        const int q0 = qt * TQ * BQ;
        if constexpr (RB && reloadBias) {
          if (cmb != curCmb) {
            if (curCmb != -1) barWait(bEmpty, (bPhase - 1u) & 1u);
            barExpect(bBar, queryTiles * biasPlaneBytes);
            for (int tq = 0; tq < queryTiles; ++tq)
              for (int t = 0; t < tiles; ++t)
                tma3(su(smem) + biasOffset + tq * biasPlaneBytes + t * BIAS_B,
                     (compactBias && t == 8) ? &p.mq8 : &p.mb, bBar, t * BK, (qt * TQ + tq) * BQ, h);
            curCmb = cmb; ++bPhase;
          }
        }
        if constexpr (QSLOTS == 2) issueQG(k + 1);
        auto prodTile = [&](int t) {
          const int s = panel ? (t < panel ? (t & 3) : (t - panel + 4))
                      : long13 ? (t == 12 ? 3 : (t % 3))
                      : (fixed ? (t == tailT ? 4 : (t & 3)) : (int)(u % PNST));
          const bool reuse = panel ? (k > 0 || (t >= 4 && t < panel))
                           : long13 ? (k > 0 || (t >= 3 && t < 12))
                           : fixed5 ? (k > 0)
                           : fixed ? (k > 0 || (t >= 4 && t < 8))
                           : (u >= (uint32_t)PNST);
          if (reuse) {
            const uint32_t ph = panel ? ((t < panel ? ((uint32_t)(t >> 2) + k * (uint32_t)((panel >> 2) & 1)) : k) - 1u)
                              : long13 ? (t == 12 ? (k - 1u) : (uint32_t)(t / 3 - 1))
                              : fixed5 ? (k - 1u)
                              : fixed ? (t == 8 ? (k - 1u) : (uint32_t)(t < 4))
                              : ((u / PNST) - 1u);
            barWait(empty + s, ph & 1u);
          }
          if constexpr (long13Tail16) {
            if (t == 12) {
              barExpect(full + 3, 4 * L::KV_ROW_T);
#pragma unroll
              for (int r = 0; r < PRR; ++r) {
                const uint32_t dst = su(smem) + (uint32_t)(NST * STG + r * L::KV_ROW_T);
                asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                             "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                             :: "r"(dst), "l"(&p.mg), "r"(su(full + 3)),
                                "r"(h * D), "r"(12 * BK), "r"(1), "r"(row0 + r) : "memory");
              }
              if constexpr (QSLOTS == 1) { if (t == tIssueQ) issueQG(k + 1); }
              return;
            }
          }
          if constexpr (compactKV) {
            if (t == tailT) {
              barExpect(full + 4, rowCount * L::KV_ROW_T);
#pragma unroll
              for (int r = 0; r < PRR; ++r) {
                if (r >= rowCount) continue;
                if constexpr (K8) {
                  const uint32_t dstV = su(smem) + (uint32_t)(tailOff + r * L::V_B_T);
                  const uint32_t dstK = su(smem) + (uint32_t)(tailOff + rowCount * L::V_B_T + r * L::K_B_T);
                  tma3(dstK, &p.mq8, full + 4, 2 * Wd + h * D, tailT * BK, row0 + r);
                  tma3(dstV, &p.mg,  full + 4, 2 * Wd + h * D, tailT * BK, row0 + r);
                } else {
                  // H100A 615b126f: 4D combined K+V transfer ({32, 16, 2, 1} SW64) in idle p.mg slot; K then V adjacent per row.
                  const uint32_t dst = su(smem) + (uint32_t)(tailOff + r * L::KV_ROW_T);
                  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                               "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                               :: "r"(dst), "l"(&p.mg), "r"(su(full + 4)),
                                  "r"(h * D), "r"(tailT * BK), "r"(1), "r"(row0 + r) : "memory");
                }
              }
            } else {
              const uint32_t st = su(smem) + s * (2 * KV_ROW);
              barExpect(full + s, stageBytes);
#pragma unroll
              for (int r = 0; r < PRR; ++r) {
                if (r >= rowCount) continue;
                const int row = (r >= 2) ? (r - 2 + 2 * NST) : r;
                if constexpr (K8) {
                  tma3(st + row * KV_ROW,       &p.mk8, full + s, 2 * Wd + h * D, t * BK, row0 + r);
                  tma3(st + row * KV_ROW + K_B, &p.mq,  full + s, 2 * Wd + h * D, t * BK, row0 + r);
                } else {
                  // H100A 04b3289e / 615b126f: 4D combined K+V transfer ({32, 64, 2, 1} SW64) in idle p.mk8 slot.
                  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                               "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                               :: "r"(st + row * KV_ROW), "l"(&p.mk8), "r"(su(full + s)),
                                  "r"(h * D), "r"(t * BK), "r"(1), "r"(row0 + r) : "memory");
                }
              }
            }
            if constexpr (QSLOTS == 1) { if (t == tIssueQ) issueQG(k + 1); }
            return;
          }
          const int sb = (MS > 0) ? PSTG : stageBytes;
          const uint32_t st = su(smem) + s * (fixed ? 2 * KV_ROW : sb);
          barExpect(full + s, sb + (KEEP_KV && !k ? KV_ROW : 0));
          if constexpr (KEEP_KV) {
            if (!k) {
              const uint32_t kv = su(smem) + NST * STG + t * KV_ROW;
              if constexpr (K8) tma3(kv, &p.mk8, full + s, 2 * Wd + h * D, t * BK, row0);
              else tma3(kv, &p.mq, full + s, Wd + h * D, t * BK, row0);
              tma3(kv + K_B, &p.mq, full + s, 2 * Wd + h * D, t * BK, row0);
            }
          }
          constexpr int KVO = RB ? 0 : PQT * BIAS_B;
          if constexpr (!RB) {
#pragma unroll
            for (int tq = 0; tq < PQT; ++tq) tma3(st + tq * BIAS_B, &p.mb, full + s, t * BK, q0 + tq * BQ, h);
          }
#pragma unroll
          for (int r = 0; r < (KEEP_KV ? 0 : PRR); ++r) {
            if constexpr (MS == 0 && MIXED) { if (r >= rowCount) continue; }
            if constexpr (L::STREAM_HALF) { if (r != 0) continue; }
            const int row = (fixed && r >= 2) ? (r - 2 + 2 * L::SLOTS) : r;
            if constexpr (long13Tail16 || L::STREAM_HALF || (MIXED && !K8 && TAIL_K == 16 && (BT == 14 || (mg && BT >= 14)))) {
              // H100A 04b3289e / 115d4ef6 / 31bcd0bd: one head's half K and V (or 4 rows for STREAM_HALF) via rank-4 TMA in idle mk8 slot.
              asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                           "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                           :: "r"(st + KVO + row * KV_ROW), "l"(&p.mk8), "r"(su(full + s)),
                              "r"(h * D), "r"(t * BK), "r"(1), "r"(row0 + r) : "memory");
            } else {
              if constexpr (K8) tma3(st + KVO + row * KV_ROW, &p.mk8, full + s, 2 * Wd + h * D, t * BK, row0 + r);
              else tma3(st + KVO + row * KV_ROW, &p.mq, full + s, Wd + h * D, t * BK, row0 + r);
              tma3(st + KVO + row * KV_ROW + K_B, &p.mq, full + s, 2 * Wd + h * D, t * BK, row0 + r);
            }
          }
          if constexpr (QSLOTS == 1) { if (t == tIssueQ) issueQG(k + 1); }
        };
        if constexpr (long13) {
#pragma unroll
          for (int t = 0; t < 13; ++t, ++u) prodTile(t);
        } else if constexpr (fixed) {
#pragma unroll
          for (int t = 0; t < BT / 2; ++t, ++u) prodTile(t);
        } else {
#pragma unroll 1
          for (int t = 0; t < tiles; ++t, ++u) prodTile(t);
        }
      }
      };
      if constexpr (MIXED && !RB) {
        if (paired) runProd(std::integral_constant<int, 1>{});
        else runProd(std::integral_constant<int, 2>{});
      } else {
        runProd(std::integral_constant<int, 0>{});
      }
    }
    return;
  }
  // ---- row wg's softmax: this thread rows g and g + 8 of the warp's 16 queries, columns 2 tig (+1) of each 8-key block
  if constexpr (R == 5) { asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory"); }
  if constexpr (R == 4 && D == 64) { asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory"); }
  if constexpr (L::PIPE) { asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory"); }
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  static_assert(L::O_ONES < (1 << 18), "flash90 O_ONES must fit 14-bit WGMMA LDO");
  // the bias tile's rows for ldmatrix: matrix m = lane >> 3 is (rows 8 (m & 1) .., key block m >> 1 of a pair)
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  OT* Ys = reinterpret_cast<OT*>(smem + L::O_YS) + (size_t)(wg * 4 + warp) * (L::HALF_Y ? 8 : 16) * D;
  auto runConsumer = [&](auto msMode, auto shortTag) {
  constexpr int MS = decltype(msMode)::value;
  constexpr bool shortQuery = decltype(shortTag)::value;
  constexpr int CNST = (MS == 2) ? (L::MIXED_S2 ? 2 : 3) : NST;
  constexpr int CQT = (MS == 1) ? 2 : ((MS == 2) ? 1 : TQ);
  constexpr int CRR = (MS == 1) ? 2 : ((MS == 2) ? R : RR);
  constexpr int CSTG = (MS > 0) ? (CQT * BIAS_B + CRR * KV_ROW) : STG;
  constexpr bool BROAD_KV = MIXED || LONG_BIAS || (D == 64 && ROW_HEADS);
  constexpr int bankStride = compactKV ? (2 * NST) : (2 * L::SLOTS);
  const int bankRow = (wg & 1) + (!paired && wg >= 2 ? bankStride : 0);
  const uint32_t kvOff = fixed ? __shfl_sync(~0u, (uint32_t)(bankRow * KV_ROW), 0)
                               : BROAD_KV ? __shfl_sync(~0u, (uint32_t)(((MS > 0) ? (wg % CRR) : (paired ? wg % 2 : wg % RR)) * KV_ROW), 0)
                                          : (uint32_t)(((MS > 0) ? (wg % CRR) : (paired ? wg % 2 : wg % RR)) * KV_ROW);
  const uint32_t v0Fixed = fixed ? (su(smem) + kvOff + K_B) : 0u;
  const uint32_t startBaseFixed = fixed ? ((v0Fixed >> 4) + ((su(smem + L::O_ONES) - v0Fixed) << 12)) : 0u;
  uint32_t u = 0, k = 0;
  uint32_t bPhase = 0; (void)bPhase;
  int curCmb = -1; (void)curCmb;
  bool biasIn = false; (void)biasIn;
  // H100A 058b6996: mask padded keys once per resident bias load (excludes BT==22 and !RB streaming).
  constexpr bool PRE_MASK = (MIXED && RB && BT <= 18) || LONG_BIAS || (D == 16 && RB && SHORT_K);
  auto maskBias = [&] {
    const int valid = n - (tiles - 1) * BK;
    const int r = tid / 16;
    const int c = TAIL_K - 16 + (tid & 15);
    if constexpr (compactBias) {
      const int off = biasOffset + 8 * BIAS_B + r * 32 + ((c * 2) ^ (((r >> 2) & 1) << 4));
      if (c >= valid) {
        *reinterpret_cast<uint16_t*>(smem + off) = 0xfc00;
        *reinterpret_cast<uint16_t*>(smem + off + L::BIAS_T / 2) = 0xfc00;
        if (paired) {
          *reinterpret_cast<uint16_t*>(smem + off + biasPlaneBytes) = 0xfc00;
          *reinterpret_cast<uint16_t*>(smem + off + biasPlaneBytes + L::BIAS_T / 2) = 0xfc00;
        }
      }
    } else {
      const int off = biasOffset + (tiles - 1) * BIAS_B + r * 128 + ((c * 2) ^ ((r & 7) << 4));
      if (c >= valid) {
        *reinterpret_cast<uint16_t*>(smem + off) = 0xfc00;
        *reinterpret_cast<uint16_t*>(smem + off + BIAS_B / 2) = 0xfc00;
        if (paired) {
          *reinterpret_cast<uint16_t*>(smem + off + tiles * BIAS_B) = 0xfc00;
          *reinterpret_cast<uint16_t*>(smem + off + tiles * BIAS_B + BIAS_B / 2) = 0xfc00;
        }
      }
    }
    asm volatile("bar.sync 1, 512;" ::: "memory");
  };
  constexpr bool earlyMask = MIXED && RB && !mg && BT <= 18 && SHORT_K && (K8 || BT == 18);
  if constexpr (earlyMask) {
    barWait(bBar, 0);
    maskBias();
  }
  for (;; ++k) {
    const int wr = (MS > 0) ? (wg % CRR) : (paired ? wg % 2 : wg % RR);
    const int wq = (MS > 0) ? (wg / CRR) : (paired ? wg / 2 : wg / RR);
    int qt, row0, h, cmb;
    if constexpr (MS == 1) {
      const int nPairQ = qt1All / 2;
      const long long nPairIt = (long long)nPairQ * ((p.rows + 1) / 2) * p.heads;
      const long long it = (long long)blockIdx.x + (long long)k * (long long)boundary;
      if (it >= nPairIt) break;
      qt = (int)(it % nPairQ) * 2;
      const int rest = (int)(it / nPairQ);
      row0 = (rest / p.heads) * 2; h = rest % p.heads; cmb = h;
    } else if constexpr (MS == 2) {
      const long long nOddIt = (qt1All & 1) ? (long long)((p.rows + 3) / 4) * p.heads : 0;
      const int nSing = (int)gridDim.x - boundary;
      const long long it = (long long)((int)blockIdx.x - boundary) + (long long)k * (long long)nSing;
      if (it >= nOddIt) break;
      qt = qt1All - 1; row0 = (int)(it / p.heads) * 4; h = (int)(it % p.heads); cmb = h;
    } else {
      if (!itemAt(k, qt, row0, h, cmb)) break;
    }
    if constexpr (RB && reloadBias) {
      if (cmb != curCmb) {
        barWait(bBar, bPhase & 1u);
        if constexpr (PRE_MASK) maskBias();
        curCmb = cmb; ++bPhase;
      }
    } else if constexpr (RB && !earlyMask) {
      if (!biasIn) {
        barWait(bBar, 0);
        if constexpr (PRE_MASK) maskBias();
        biasIn = true;
      }
    }
    const int q0 = (qt * TQ + wq) * BQ;
    const bool live = row0 + wr < p.rows;
    // the queries (scaled: the A operand of Q K^T) and the gates, out of the item's slot
    const int qsl = (QSLOTS == 1) ? 0 : (int)(k & 1);
    barWait(qFull + qsl, (k / (uint32_t)QSLOTS) & 1u);
    const half* Qs = reinterpret_cast<const half*>(smem + L::O_QGS + qsl * QGB + wg * QSTR);
    const int ql = warp * 16 + g;
    auto q2 = [&](int r, int e) -> uint32_t {
      float2 f = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e));
      if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
      return pack2(f.x * qs, f.y * qs);
    };
    constexpr bool Q_LDSM = (MIXED || long13) && TAIL_K == 16 && D == 32 && (K8 == Q8);
    uint32_t qa[K8 ? (D / 32) : (D / 16)][4];
    if constexpr (Q_LDSM && K8 && Q8) {
      const int rr = warp * 16 + (lane & 15);
      const int sw = (rr >> 2) & 1;
      ldsm4x(qa[0], su(Qs) + (uint32_t)(rr * 32 + 16 * ((lane >> 4) ^ sw)));
    } else if constexpr (Q_LDSM && !K8) {
      const int rr = warp * 16 + (lane & 15);
      const int sw = (rr >> 1) & 3;
#pragma unroll
      for (int ks = 0; ks < D / 16; ++ks) {
        uint32_t v[4];
        ldsm4x(v, su(Qs) + (uint32_t)(rr * 64 + 16 * ((ks * 2 + (lane >> 4)) ^ sw)));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(v[j]));
          const int e = ks * 16 + tig * 2 + (j >= 2 ? 8 : 0);
          if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
          qa[ks][j] = pack2(f.x * qs, f.y * qs);
        }
      }
    } else if constexpr (K8) {            // (a register four k of one row: position 16 hh + 4 tig + j of each 32-byte chunk)
      if constexpr (Q8) {          // (the bytes as gin90 / gin256 wrote them: a register four k of one row)
        const uint8_t* Q8s = reinterpret_cast<const uint8_t*>(Qs);
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) {
          const int e0 = ks * 32 + 4 * tig;
          qa[ks][0] = *reinterpret_cast<const uint32_t*>(Q8s + ql * D + e0);
          qa[ks][1] = *reinterpret_cast<const uint32_t*>(Q8s + (ql + 8) * D + e0);
          qa[ks][2] = *reinterpret_cast<const uint32_t*>(Q8s + ql * D + e0 + 16);
          qa[ks][3] = *reinterpret_cast<const uint32_t*>(Q8s + (ql + 8) * D + e0 + 16);
        }
      } else {
        auto q8 = [&](int r, int e0) -> uint32_t {
          const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e0)), f1 = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e0 + 2));
          float v[4] = {f0.x, f0.y, f1.x, f1.y};
          if (p.qBias) { for (int j = 0; j < 4; ++j) v[j] += p.qBias[h * D + e0 + j]; }
          const float s4 = qs * 0.25f;
          const __nv_fp8x2_e4m3 a(make_float2(v[0] * s4, v[1] * s4)), b(make_float2(v[2] * s4, v[3] * s4));
          return (uint32_t)(*reinterpret_cast<const uint16_t*>(&a)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&b)) << 16);
        };
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) {
          const int e0 = ks * 32 + 4 * tig;
          qa[ks][0] = q8(ql, e0); qa[ks][1] = q8(ql + 8, e0); qa[ks][2] = q8(ql, e0 + 16); qa[ks][3] = q8(ql + 8, e0 + 16);
        }
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < D / 16; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[ks][0] = q2(ql, e); qa[ks][1] = q2(ql + 8, e); qa[ks][2] = q2(ql, e + 8); qa[ks][3] = q2(ql + 8, e + 8);
      }
    }
    constexpr bool PACK_G8 = (GATED && K8 && Q8);
    uint32_t ga[D / 8], gb[PACK_G8 ? 1 : (D / 8)]; (void)gb;
    auto loadGate = [&] {
      if constexpr (PACK_G8) {
        const uint8_t* G8s = reinterpret_cast<const uint8_t*>(Qs) + L::Q_B;
#pragma unroll
        for (int et = 0; et < D / 8; ++et) {
          const int e = et * 8 + tig * 2;
          const uint32_t lo = (uint32_t)(*reinterpret_cast<const uint16_t*>(G8s + ql * D + e));
          const uint32_t hi = (uint32_t)(*reinterpret_cast<const uint16_t*>(G8s + (ql + 8) * D + e));
          ga[et] = lo | (hi << 16);
        }
      } else if constexpr (GATED || (!K8 && !NO_GATE)) {
        if (GATED || !p.noGate) {
          const half* Gs = reinterpret_cast<const half*>(reinterpret_cast<const uint8_t*>(Qs) + L::Q_B);
#pragma unroll
          for (int et = 0; et < D / 8; ++et) {
            const int e = et * 8 + tig * 2;
            ga[et] = *reinterpret_cast<const uint32_t*>(Gs + ql * D + e);
            gb[et] = *reinterpret_cast<const uint32_t*>(Gs + (ql + 8) * D + e);
          }
        }
      }
    };
    loadGate();
    if constexpr (QSLOTS == 1 || !MIXED || fixed5) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
    }
    if (lane == 0) barArrive(qEmpty + qsl);
    float o[D / 2 < 16 ? 16 : D / 2], l[4];
#pragma unroll
    for (int i = 0; i < (D / 2 < 16 ? 16 : D / 2); ++i) o[i] = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) l[i] = 0.f;
    __half2 hn0 = __float2half2_rn(-INFINITY), hn1 = hn0, th0{}, th1{};
    __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
    // Peel a short key tile off the end so the main loop also loses its mask. Keep the same
    // running max, accumulation order, and producer/consumer phase for every live key.
    static_assert(!SHORT_K || D == 16 || D == 32 || D == 64, "short keys need 16-, 32-, or 64-wide heads");
    static_assert(TAIL_K == 16 || D == 32 || D == 64, "32/48-key tails need D=32 or D=64");
    constexpr bool overlap = L::PIPE && !shortQuery && (SHORT_K || L::STREAM_E8);
    // H100A cc41d5f9: resident bias already passed bBar, so defer K/V barWait until after bias ldmatrix and PV drain.
    constexpr bool lateWait = RB && (MIXED || LONG_BIAS);
    auto attend = [&](int t, auto width, bool lastStreamTile = false) {
      constexpr int N = decltype(width)::value;
      const int s = panel ? (t < panel ? (t & 3) : (t - panel + 4))
                  : long13 ? (t == 12 ? 3 : (t % 3))
                  : (fixed ? (t == tailT ? 4 : (t & 3)) : (int)(u % CNST));
      const uint32_t fullPh = panel ? (t < panel ? ((uint32_t)(t >> 2) + k * (uint32_t)((panel >> 2) & 1)) : k)
                            : long13 ? (t == 12 ? k : (uint32_t)(t / 3))
                            : (fixed5 ? k : fixed ? (t == 8 ? k : (uint32_t)(t >> 2)) : (u / CNST));
      if constexpr (!lateWait) barWait(full + s, fullPh & 1u);
      const uint32_t st = su(smem) + s * (fixed ? 2 * KV_ROW : (MS > 0 ? CSTG : stageBytes));
      const uint32_t bt = RB ? su(smem) + (uint32_t)(biasOffset + wq * biasPlaneBytes + t * BIAS_B) : st + (uint32_t)(wq * BIAS_B);
      uint32_t S[N / 4];
      if (!shortQuery || warp == 0) {
        if constexpr (compactBias && N == 16) {
          uint32_t r4[4];
          ldsm4x(r4, bt + brow * 32 + (((bkb ^ ((brow >> 2) & 1))) << 4));
          S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
        } else {
#pragma unroll
          for (int nb = 0; nb < N / 8; nb += 2) {
            uint32_t r4[4];
            ldsm4x(r4, bt + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
            S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
          }
        }
        if constexpr (!PRE_MASK) {
          // H100A 7d9c4b8d + 0ce3d792: streamed E4M3 rounds the last tile up to 16 keys so only the last two 8-key groups can hold padding.
          constexpr int firstMask = L::STREAM_E8 ? (N / 8 - 2) : ((stream32 && !SHORT_K) ? (K8 ? 4 : 6) : 0);
          if (N < BK || (!SHORT_K && (stream32 ? lastStreamTile : t == tiles - 1))) {                 // keys past n: -inf
#pragma unroll
            for (int nb = firstMask; nb < N / 8; ++nb) {
              const int jg = t * BK + nb * 8 + tig * 2;
              if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
              if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
            }
          }
        }
      } else {
#pragma unroll
        for (int j = 0; j < N / 4; ++j) { S[j] = 0u; }
      }
      const uint32_t addr = (long13Tail16 && N == 16)
          ? (su(smem) + (uint32_t)(NST * STG + wr * L::KV_ROW_T))
          : (compactKV && N == 16)
              ? (su(smem) + (uint32_t)(K8 ? (tailOff + rowCount * L::V_B_T + wr * L::K_B_T) : (tailOff + wr * L::KV_ROW_T)))
              : fixed ? (su(smem) + kvOff + s * (2 * KV_ROW))
                      : (st + (RB ? 0 : CQT * BIAS_B) + kvOff);
      const uint32_t kS = KEEP_KV ? (su(smem) + NST * STG + t * KV_ROW)
                                  : ((BROAD_KV && !long13 && (!fixed || (compactKV && N == 16))) ? __shfl_sync(~0u, addr, 0) : addr);
      const uint32_t vS = (long13Tail16 && N == 16) ? (kS + L::K_B_T)
          : (compactKV && N == 16)
              ? (K8 ? __shfl_sync(~0u, su(smem) + (uint32_t)(tailOff + wr * L::V_B_T), 0) : (kS + L::K_B_T))
              : fixed ? (v0Fixed + (uint32_t)s * (2u * KV_ROW)) : (kS + K_B);
      // H100A ddd922a + 7e005126: overlap PV with next tile's bias ldmatrix & mask; drain PV and retire prev K/V before QK.
      if constexpr (overlap) {
        if (t > 0) {
          wgWait0();
          fenceF(o); fenceF(l);
          if (lane == 0) {
            const int prevS = panel ? ((t - 1) < panel ? ((t - 1) & 3) : ((t - 1) - panel + 4))
                            : (fixed ? ((t - 1) & 3) : (s ? s - 1 : CNST - 1));
            barArrive(empty + prevS);
          }
        }
      }
      if constexpr (lateWait) barWait(full + s, fullPh & 1u);
      fenceR(S);
      wgFence();
      if constexpr (N == 16 && !K8) {
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks)
          mmaSTail(S, qa[ks], D == 64 ? desc128(kS + ks * 32) : D == 32 ? desc64(kS + ks * 32) : desc32(kS + ks * 32));
      } else if constexpr (N == 16) {
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) mmaS8Tail(S, qa[ks], D == 64 ? desc64(kS + ks * 32) : desc32(kS));
      } else if constexpr (N == 32 && !K8) {
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) mmaSHalf(S, qa[ks], D == 64 ? desc128(kS + ks * 32) : desc64(kS + ks * 32));
      } else if constexpr (N == 48 && K8) {
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) mmaS8_48(S, qa[ks], D == 64 ? desc64(kS + ks * 32) : desc32(kS));
      } else if constexpr (N == 48) {
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) mmaS48(S, qa[ks], D == 64 ? desc128(kS + ks * 32) : desc64(kS + ks * 32));
      } else if constexpr (N == 32) {
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) mmaS8Half(S, qa[ks], D == 64 ? desc64(kS + ks * 32) : desc32(kS));
      } else if constexpr (K8) {
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) mmaS8(S, qa[ks], D == 64 ? desc64(kS + ks * 32) : desc32(kS));
      } else {
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) mmaS(S, qa[ks], D == 64 ? desc128(kS + ks * 32) : D == 32 ? desc64(kS + ks * 32) : desc32(kS + ks * 32));
      }
      wgCommit();
      wgWait0();
      fenceR(S);
      if constexpr (shortQuery) {
        if (warp != 0) {
          if (lane == 0) barArrive(empty + s);
          return;
        }
      }
      // Speculative softmax with packed half2 running maxima (H100A 38a2f23 generalized to all D & FP8/FP16):
      // scores are half, so strict > against round-down half(mx + 8) is exact; keep maxima packed in hn0/hn1.
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      if constexpr (PEAKS) {
        constexpr bool shift6 = (EXP_FMA >= 2);
        // H100A 22143724: vote on x0/x1 against threshold halves BEFORE packing both rows into one half2.
        if (t == 0 || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
          __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
          if constexpr (shift6) { both = __hsub2(both, __float2half2_rn(6.0f)); }
          both = __hmax2(both, peaks);
          const float2 nf = __half22float2(both);
          if (t > 0) {
            const float2 of = __half22float2(peaks);
            const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
            for (int et = 0; et < D / 8; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
            l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
          }
          constexpr float thOff = shift6 ? 14.f : 8.f;
          threshold = __halves2half2(__float2half_rd(nf.x + thOff), __float2half_rd(nf.y + thOff));
          peaks = both;
        }
      } else {
        bool fullStep = true;
        if (t > 0) fullStep = __any_sync(~0u, __hgt2_mask(x0, th0) | __hgt2_mask(x1, th1));
        if (fullStep) {
          __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
          const float t0 = __low2float(both), t1 = __high2float(both);
          float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
          if (t == 0) {
            mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1));
          } else {
            const float n0 = __half2float(__float2half(fmaxf(mx0, t0))), n1 = __half2float(__float2half(fmaxf(mx1, t1)));
            const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
            mx0 = n0; mx1 = n1;
#pragma unroll
            for (int et = 0; et < D / 8; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
            l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
          }
          th0 = __half2half2(__float2half_rd(mx0 + 8.f));
          th1 = __half2half2(__float2half_rd(mx1 + 8.f));
          hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
        }
      }
      const __half2 p0 = PEAKS ? __low2half2(peaks) : hn0, p1 = PEAKS ? __high2half2(peaks) : hn1;
      // Joined P[V | 1] WGMMA (m64n24/40/72k16 via B leading-dim offset to O_ONES, H100A 731f257/162802f).
      // For FP8 (K8) and D==64, overlap 4-way SFU (ex2h2) with Tensor (mmaOL) using in-place S[4*kk+j] and 1 wgCommit.
      // For 16-bit D<=32 (!K8 && D<=32, R=4 96-reg budget), batch ex2h2 before mmaOL so ptxas stays at 0 spills.
      const uint32_t start = (fixed && !(compactKV && N == 16))
          ? (startBaseFixed + (uint32_t)s * ((2u * KV_ROW >> 4) - (2u * KV_ROW << 12)))
          : ((vS >> 4) + ((su(smem + L::O_ONES) - vS) << 12));
      auto issueOL = [&](int kk) {
        if constexpr (D == 64) {
          const uint64_t vd = (1ull << 62) | (64ull << 32) | (start + (uint32_t)kk * (128u - (128u << 16)));
          mmaOL64(l, o, S + 4 * kk, vd);
        } else if constexpr (D == 32) {
          const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
          mmaOL(l, o, S + 4 * kk, vd);
        } else {
          const uint64_t vd = (3ull << 62) | (16ull << 32) | (start + (uint32_t)kk * (32u - (32u << 16)));
          mmaOL16(l, o, S + 4 * kk, vd);
        }
      };
      if constexpr (shortQuery) {
#pragma unroll
        for (int nb = 0; nb < N / 8; ++nb) {
          S[2 * nb] = ex2h2(asU32(__hsub2(asH2(S[2 * nb]), p0)));
          S[2 * nb + 1] = ex2h2(asU32(__hsub2(asH2(S[2 * nb + 1]), p1)));
        }
        warpPV16<N>(o, l, S, vS, lane);
        __syncwarp();
        if (lane == 0) barArrive(empty + s);
        return;
      }
      if constexpr (K8 || D == 64 || (D == 16 && RB) || (MIXED && RB && TAIL_K == 16 && (NST == 4 || (mg && BT >= 14))) || long13 || L::STREAM_HALF) {
        fenceF(o); fenceF(l);
#pragma unroll
        for (int kk = 0; kk < N / 16; ++kk) {
          const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
          const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
          const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
          const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
          S[4 * kk + 0] = evalExpH2<EXP_FMA, 0>(d0);
          S[4 * kk + 2] = evalExpH2<EXP_FMA, 2>(d2);
          S[4 * kk + 1] = evalExpH2<EXP_FMA, 1>(d1);
          S[4 * kk + 3] = evalExpH2<EXP_FMA, 3>(d3);
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          wgFence();
          issueOL(kk);
        }
      } else {
#pragma unroll
        for (int nb = 0; nb < N / 8; ++nb) {
          S[2 * nb] = ex2h2(asU32(__hsub2(asH2(S[2 * nb]), p0)));
          S[2 * nb + 1] = ex2h2(asU32(__hsub2(asH2(S[2 * nb + 1]), p1)));
        }
        fenceR(S); fenceF(o); fenceF(l);
        wgFence();
#pragma unroll
        for (int kk = 0; kk < N / 16; ++kk) issueOL(kk);
      }
      wgCommit();
      if constexpr (!overlap || N < BK) {
        wgWait0();
        fenceF(o); fenceF(l);
        if (lane == 0) barArrive(empty + s);
      } else if (lastStreamTile) {
        wgWait0();
        fenceF(o); fenceF(l);
        if (lane == 0) barArrive(empty + s);
      }
    };
    if constexpr (SHORT_K || stream32) {
      // H100A e29aded4 / 115d4ef6 / d378f349 / 7d9c4b8d: fold exact tile counts, panel prefixes, and streamed t==0 / last-tile peels.
      if constexpr (panel) {
#pragma unroll 4
        for (int t = 0; t < panel; ++t, ++u) attend(t, std::integral_constant<int, BK>{});
        if (tiles > panel + 1) {
          attend(panel, std::integral_constant<int, BK>{});
          ++u;
        }
      } else if constexpr (long13) {
#pragma unroll
        for (int t = 0; t < 12; ++t, ++u) attend(t, std::integral_constant<int, BK>{});
      } else if constexpr (MIXED && RB && TAIL_K == 16 && BT <= 18 && !shortQuery) {
#pragma unroll
        for (int t = 0; t < BT / 2 - 1; ++t, ++u) attend(t, std::integral_constant<int, BK>{});
      } else {
        // H100A b308f4af: peel t==0 init before steady loop for long streamed grids.
        if (tiles > 1) {
          attend(0, std::integral_constant<int, BK>{});
          ++u;
#pragma unroll 1
          for (int t = 1; t < tiles - 1; ++t, ++u) attend(t, std::integral_constant<int, BK>{});
        }
      }
      attend(tiles - 1, std::integral_constant<int, TAIL_K>{}, true);
      ++u;
    } else {
      for (int t = 0; t < tiles; ++t, ++u) attend(t, std::integral_constant<int, BK>{});
    }
    if constexpr (RB && reloadBias) {
      int nqt, nrow0, nh, ncmb;
      if (!itemAt(k + 1, nqt, nrow0, nh, ncmb) || ncmb != curCmb) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) barArrive(bEmpty);
      }
    }
    if constexpr (shortQuery) { if (warp != 0) continue; }
    // o / l under the gate, staged in the warp's slice and stored as whole 16-byte pieces
    const float inv0 = (std::is_same_v<OT, uint8_t> ? p.outSc : 1.f) / l[0];
    const float inv1 = (std::is_same_v<OT, uint8_t> ? p.outSc : 1.f) / l[2];
    if constexpr (L::ZERO_Y) {
      // Zero-SMEM 4-shuffle register-to-global transpose (100% bit-exact, 0 SMEM, 0 __syncwarp, unlocks NST=4 for 522 16-bit!).
      auto cv = [](float x, float y) -> uint32_t {
        if constexpr (std::is_same_v<OT, half>) {
          const half2 h = __floats2half2_rn(x, y);
          return *reinterpret_cast<const uint32_t*>(&h);
        } else {
          const __nv_bfloat162 b = __floats2bfloat162_rn(x, y);
          return *reinterpret_cast<const uint32_t*>(&b);
        }
      };
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = q0 + warp * 16 + side * 8 + g;
#pragma unroll
        for (int blk = 0; blk < D / 32; ++blk) {
          uint32_t r[4];
#pragma unroll
          for (int e4 = 0; e4 < 4; ++e4) {
            const int et = blk * 4 + e4;
            const int pos = 4 * et + 2 * side;
            if constexpr ((K8 && !GATED) || NO_GATE) {
              r[e4] = cv(o[pos] * inv, o[pos + 1] * inv);
            } else if constexpr (PACK_G8) {
              auto e4toF2 = [](uint32_t u16) -> float2 {
                uint32_t h2;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)u16));
                return __half22float2(asH2(h2));
              };
              auto sg16 = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.03125f * v)); return fmaf(0.5f, th, 0.5f); };
              const float2 gv = e4toF2(side ? (ga[et] >> 16) : (ga[et] & 0xFFFFu));
              r[e4] = cv(o[pos] * inv * sg16(gv.x), o[pos + 1] * inv * sg16(gv.y));
            } else {
              auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
              if (!GATED && p.noGate) {
                r[e4] = cv(o[pos] * inv, o[pos + 1] * inv);
              } else {
                const float2 gv = __half22float2(asH2(side ? gb[et] : ga[et]));
                r[e4] = cv(o[pos] * inv * sg(gv.x), o[pos + 1] * inv * sg(gv.y));
              }
            }
          }
          // Paired-lane 2-XOR-1 register-to-global transpose (H100A 1a09ba0: half the shuffles of 4-XOR, 0 SMEM, bit-exact).
          const size_t dst = (size_t)(row0 + wr) * p.outRowStride + (size_t)i * p.outPosStride + h * D + blk * 32;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const bool odd = (tig & 1) != 0;
            const uint32_t other = __shfl_xor_sync(0xffffffffu, odd ? r[2 * j] : r[2 * j + 1], 1);
            const uint2 pair = odd ? make_uint2(other, r[2 * j + 1]) : make_uint2(r[2 * j], other);
            if (live && i < n) {
              *reinterpret_cast<uint2*>(reinterpret_cast<OT*>(p.out) + dst + j * 16 + (tig & 1) * 8 + (tig & 2) * 2) = pair;
            }
          }
        }
      }
    } else if constexpr (L::HALF_Y) {
      // Stage eight rows per warp at a time, halving O_YS SMEM (LONG_BIAS 16-bit and D=64 R=4 16-bit/half-out).
      constexpr int ELEMS16 = 16 / (int)sizeof(OT);
      constexpr int PIECES = D / ELEMS16;
      constexpr int ITERS8 = (8 * PIECES) / 32;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
#pragma unroll
        for (int et = 0; et < D / 8; ++et) {
          const int e = et * 8 + tig * 2;
          const int pos = 4 * et + 2 * side;
          auto cv = [](float x, float y) {
            if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
            else return __floats2bfloat162_rn(x, y);
          };
          using OT2 = decltype(cv(0.f, 0.f));
          if constexpr ((K8 && !GATED) || NO_GATE) {
            *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[pos] * inv, o[pos + 1] * inv);
          } else if constexpr (PACK_G8) {
            auto e4toF2 = [](uint32_t u16) -> float2 {
              uint32_t h2;
              asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)u16));
              return __half22float2(asH2(h2));
            };
            auto sg16 = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.03125f * v)); return fmaf(0.5f, th, 0.5f); };
            const float2 gv = e4toF2(side ? (ga[et] >> 16) : (ga[et] & 0xFFFFu));
            *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[pos] * inv * sg16(gv.x), o[pos + 1] * inv * sg16(gv.y));
          } else {
            auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
            if (!GATED && p.noGate) {
              *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[pos] * inv, o[pos + 1] * inv);
            } else {
              const float2 gv = __half22float2(asH2(side ? gb[et] : ga[et]));
              *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[pos] * inv * sg(gv.x), o[pos + 1] * inv * sg(gv.y));
            }
          }
        }
        __syncwarp();
#pragma unroll
        for (int kk = 0; kk < ITERS8; ++kk) {
          const int uu = kk * 32 + lane, r = uu / PIECES, c = (uu % PIECES) * ELEMS16;
          const int i = q0 + warp * 16 + side * 8 + r;
          if (live && i < n) {
            *reinterpret_cast<uint4*>(reinterpret_cast<OT*>(p.out) + (size_t)(row0 + wr) * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
                *reinterpret_cast<const uint4*>(Ys + r * D + c);
          }
        }
        __syncwarp();
      }
    } else {
#pragma unroll
      for (int et = 0; et < D / 8; ++et) {
        const int e = et * 8 + tig * 2;
        auto cv = [](float x, float y) {
          if constexpr (std::is_same_v<OT, uint8_t>) {
            uint16_t r;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(y), "f"(x));
            return r;
          } else if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
          else return __floats2bfloat162_rn(x, y);
        };
        using OT2 = decltype(cv(0.f, 0.f));
        if constexpr ((K8 && !GATED) || NO_GATE) {
          *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[4 * et] * inv0, o[4 * et + 1] * inv0);
          *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(o[4 * et + 2] * inv1, o[4 * et + 3] * inv1);
        } else if constexpr (PACK_G8) {
          auto e4toF2 = [](uint32_t u16) -> float2 {
            uint32_t h2;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)u16));
            return __half22float2(asH2(h2));
          };
          auto sg16 = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.03125f * v)); return fmaf(0.5f, th, 0.5f); };
          const float2 a = e4toF2(ga[et] & 0xFFFFu), b = e4toF2(ga[et] >> 16);
          *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[4 * et] * inv0 * sg16(a.x), o[4 * et + 1] * inv0 * sg16(a.y));
          *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(o[4 * et + 2] * inv1 * sg16(b.x), o[4 * et + 3] * inv1 * sg16(b.y));
        } else {
          // (the gate's sigmoid one special-function operation, (1 + tanh(g / 2)) / 2, where 1 / (1 + e^-g) is two: the softmax's
          // exponentials have that unit to themselves otherwise, and a 64-key tile's worth of them is what a block's gates cost)
          auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
          if (!GATED && p.noGate) {
            *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[4 * et] * inv0, o[4 * et + 1] * inv0);
            *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(o[4 * et + 2] * inv1, o[4 * et + 3] * inv1);
          } else {
            const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
            *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[4 * et] * inv0 * sg(a.x), o[4 * et + 1] * inv0 * sg(a.y));
            *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(o[4 * et + 2] * inv1 * sg(b.x), o[4 * et + 3] * inv1 * sg(b.y));
          }
        }
      }
      __syncwarp();
      constexpr int ELEMS16 = 16 / (int)sizeof(OT);
      constexpr int PIECES = D / ELEMS16;
      constexpr int ITERS = (16 * PIECES) / 32;
#pragma unroll
      for (int kk = 0; kk < ITERS; ++kk) {        // (a row is PIECES pieces of 16 bytes)
        const int uu = kk * 32 + lane, r = uu / PIECES, c = (uu % PIECES) * ELEMS16, i = q0 + warp * 16 + r;
        if (live && i < n) {
          *reinterpret_cast<uint4*>(reinterpret_cast<OT*>(p.out) + (size_t)(row0 + wr) * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c);
        }
      }
      __syncwarp();
    }
  }
  };
  if constexpr (MIXED && !RB) {
    if (paired) runConsumer(std::integral_constant<int, 1>{}, std::false_type{});
    else runConsumer(std::integral_constant<int, 2>{}, std::false_type{});
  } else if constexpr (MIXED && RB && SHORT_K && TAIL_K == 16) {
    if (!paired) runConsumer(std::integral_constant<int, 0>{}, std::true_type{});
    else runConsumer(std::integral_constant<int, 0>{}, std::false_type{});
  } else {
    runConsumer(std::integral_constant<int, 0>{}, std::false_type{});
  }
#endif
}

// where it runs: a compute capability 9.0 card in a build that holds the kernels, and a grid big enough to fill the persistent
// blocks (at 70 tokens flashGrid2R's many small blocks are ahead: 13 against 15 us)
inline bool use(int n, size_t rows) { static const bool on = hopperKernels(); return on && n >= h90Min() && rows >= 64; }

// (the H100A agent's shortened last key tile - 1 to 16 live keys on m64n16k32 - where it was measured: its H100 PCIe's 114 SMs,
// and a GH200's 132. AF3_FLASH_TAIL=0 / 1 forces it off / on)
inline bool shortTail(int sms) {
  static const int forced = getenv("AF3_FLASH_TAIL") ? atoi(getenv("AF3_FLASH_TAIL")) : -1;
  return forced >= 0 ? forced != 0 : (sms == 114 || sms == 132);
}
// Above the resident bias limit (833..1400 tokens on 114 SMs, H100A 82bbbee / d378f349), share one streamed
// bias tile over four rows with 16- or 32-key tail trimming and optional 6-stage panel prefix.
template <bool GATED, int LAST, int PREFIX = 0>
inline void streamRows8(const Params& p, int sms) {
  constexpr int stages = PREFIX ? 6 : (GATED ? 4 : 5);
  constexpr int cap = PREFIX ? PREFIX : 8;
  static_assert(!PREFIX || !GATED);
  using OT = std::conditional_t<GATED, uint8_t, half>;
  using Layout = RBLay<4, stages, 32, true, false, true, false, GATED, cap, 0, false, false, false, false, (int)sizeof(OT)>;
  static_assert(Layout::BYTES <= 232448, "flash90 streamRows8 smem");
  constexpr bool usePeaks = (!GATED && (LAST == 32 || LAST == 48));
  auto kernel = flash90K<4, stages, OT, 1, 32, true, false, true, false, false, GATED, LAST < BK, cap, false, 0, LAST, false, false, false, false, false, usePeaks, 0>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  trunkPdlLaunch<3>(kernel, dim3((unsigned)std::min(p.items, sms)), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
}
// Pair adjacent query tiles over two rows and give four rows to the singleton odd tile (H100A 0a86c84 / ddd922a; OPUS 777ded7 CL2).
template <bool E8, int TILES, int LAST = 16>
inline void mixedQueries(const Params& p) {
  constexpr bool fits4 = TILES != 11 && RBLay<4, 4, 32, E8, false, E8, true, false, 2 * TILES, 0, !E8, false, false, true, 2, LAST>::BYTES <= 232448;
  constexpr int stages = TILES == 11 ? 2 : (fits4 ? 4 : 3);
  using Layout = RBLay<4, stages, 32, E8, false, E8, true, false, 2 * TILES, 0, !E8, false, false, true, 2, LAST>;
  static_assert(Layout::BYTES <= 232448, "flash90 mixedQueries smem");
  auto kernel = flash90K<4, stages, half, 1, 32, E8, false, E8, true, false, false, LAST < BK, 2 * TILES, false, 0, LAST, !E8, false, false, true, false>;
  if constexpr (stages == 4) {
    static const bool cl2Env = !(getenv("AF3_FL_CL2") && !atoi(getenv("AF3_FL_CL2")));
    static const bool peaksEnv = !(getenv("AF3_FL_PEAKS") && !atoi(getenv("AF3_FL_PEAKS")));
    static const bool peaks5Env = !(getenv("AF3_FL_PEAKS5") && !atoi(getenv("AF3_FL_PEAKS5")));
    static const int expFmaEnv = getenv("AF3_FL90_EXPFMA") ? atoi(getenv("AF3_FL90_EXPFMA")) : 2;
    if (cl2Env) {
      auto launchCl2 = [&](auto peaksTag, auto expTag) -> bool {
        constexpr bool usePeaks = decltype(peaksTag)::value;
        constexpr int expFma = decltype(expTag)::value;
        auto kCl2 = flash90K<4, stages, half, 1, 32, E8, false, E8, true, false, false, LAST < BK, 2 * TILES, false, 0, LAST, !E8, false, false, true, true, usePeaks, expFma>;
        static LF_TLS int cl2Ok = -1;
        if (cl2Ok < 0) {
          int dev = 0, clSup = 0; CK(cudaGetDevice(&dev));
          CK(cudaDeviceGetAttribute(&clSup, cudaDevAttrClusterLaunch, dev));
          cl2Ok = 0;
          if (clSup) {
            CK(cudaFuncSetAttribute(kCl2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
            cudaLaunchConfig_t ocfg{};
            ocfg.gridDim = dim3(112u); ocfg.blockDim = dim3(Layout::THREADS);
            ocfg.dynamicSmemBytes = Layout::BYTES; ocfg.stream = STREAM;
            cudaLaunchAttribute oa[1]{};
            oa[0].id = cudaLaunchAttributeClusterDimension;
            oa[0].val.clusterDim.x = 2; oa[0].val.clusterDim.y = 1; oa[0].val.clusterDim.z = 1;
            ocfg.attrs = oa; ocfg.numAttrs = 1;
            int active = 0;
            if (cudaOccupancyMaxActiveClusters(&active, kCl2, &ocfg) == cudaSuccess && active >= 56)
              cl2Ok = 1;
          }
        }
        if (cl2Ok != 1) return false;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(112u); cfg.blockDim = dim3(Layout::THREADS);
        cfg.dynamicSmemBytes = Layout::BYTES; cfg.stream = STREAM;
        cudaLaunchAttribute at[2]{};
        at[0].id = cudaLaunchAttributeClusterDimension;
        at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
        at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[1].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = at;
        cfg.numAttrs = (trunkPdlMask() & (1 << 3)) ? 2 : 1;
        CK(cudaLaunchKernelEx(&cfg, kCl2, p));
        return true;
      };
      auto dispatchExp = [&](auto peaksTag) -> bool {
        if constexpr (decltype(peaksTag)::value) {
          if (expFmaEnv >= 2) return launchCl2(peaksTag, std::integral_constant<int, 2>{});
          if (expFmaEnv == 1) return launchCl2(peaksTag, std::integral_constant<int, 1>{});
        }
        return launchCl2(peaksTag, std::integral_constant<int, 0>{});
      };
      if constexpr (TILES >= 7 && LAST == 16) {
        if (peaksEnv ? dispatchExp(std::true_type{}) : launchCl2(std::false_type{}, std::integral_constant<int, 0>{})) return;
      } else if constexpr (TILES == 5 && LAST == 16) {
        if ((peaksEnv && peaks5Env) ? dispatchExp(std::true_type{}) : launchCl2(std::false_type{}, std::integral_constant<int, 0>{})) return;
      } else {
        if (launchCl2(std::false_type{}, std::integral_constant<int, 0>{})) return;
      }
    }
  }
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  trunkPdlLaunch<3>(kernel, dim3(112u), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
}
template <bool E8, class OT, int TILES>
inline bool mixedQueriesGated(const Params& p, int sms) {
  constexpr int NST = (E8 || TILES < 9) ? 4 : 3;
  constexpr bool PEAKS = (TILES >= 7);
  using Layout = RBLay<4, NST, 32, E8, false, E8, true, E8, 2 * TILES, 0, false, false, false, true, (int)sizeof(OT), 16>;
  static_assert(Layout::BYTES <= 232448, "flash90 mixedQueriesGated smem");
  const int pairGroups = (TILES >> 1) * p.heads;
  const int singGroups = p.heads;
  if (pairGroups + singGroups > sms) return false;
  const int rg2 = (p.rows + 1) / 2, rg4 = (p.rows + 3) / 4;
  const long long nP = (long long)pairGroups * rg2;
  const long long nS = (long long)singGroups * rg4;
  const int pairedCTAs = std::max(pairGroups, std::min(sms - singGroups,
      (int)((sms * nP * 100 + (nP * 100 + nS * 115) / 2) / (nP * 100 + nS * 115))));
  const int singCTAs = sms - pairedCTAs;
  if (rg2 < pairedCTAs / pairGroups || rg4 < singCTAs / singGroups) return false;
  Params q = p;
  q.items = pairedCTAs;
  auto kernel = flash90K<4, NST, OT, 1, 32, E8, false, E8, true, false, E8, true, 2 * TILES, false, 0, 16, false, false, false, true, false, PEAKS, 0>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  trunkPdlLaunch<3>(kernel, dim3((unsigned)sms), dim3(Layout::THREADS), (size_t)Layout::BYTES, q);
  return true;
}
template <bool E8>
inline void oddQueries(const Params& p, int tiles) {
  const int last = (p.n - 1) % BK + 1;
  if (last > 48) mixedQueries<E8, 9, BK>(p);
  else if (last > 32) mixedQueries<E8, 9, 48>(p);
  else if (last > 16) mixedQueries<E8, 9, 32>(p);
  else if (tiles == 5) mixedQueries<E8, 5>(p);
  else if (tiles == 7) mixedQueries<E8, 7>(p);
  else mixedQueries<E8, 9>(p);
}
// Resident bias for 769..832 (13 half tiles) and 833..896 (14 E4M3 tiles) on 114 SMs (H100A 04f2748 / 115d4ef6).
template <bool E8, int LAST, int TILES = E8 ? 14 : 13>
inline void longBias(const Params& p, int sms) {
  using Layout = RBLay<4, 3, 32, E8, false, E8, true, false, TILES, 0, !E8, false, true, false, 2, LAST>;
  static_assert(Layout::BYTES <= 232448, "flash90 longBias smem");
  constexpr bool usePeaks = (TILES == 13 && LAST == 16);
  static const int expFmaEnv = getenv("AF3_FL90_EXPFMA") ? atoi(getenv("AF3_FL90_EXPFMA")) : 2;
  auto goLong = [&](auto expTag) {
    constexpr int expFma = decltype(expTag)::value;
    auto kernel = flash90K<4, 3, half, 1, 32, E8, false, E8, true, true, false, LAST < BK, TILES, false, 0, LAST, !E8, false, true, false, false, usePeaks, expFma>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
      ready = true;
    }
    trunkPdlLaunch<3>(kernel, dim3((unsigned)sms), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
  };
  if constexpr (usePeaks) {
    if (expFmaEnv >= 2) goLong(std::integral_constant<int, 2>{});
    else if (expFmaEnv == 1) goLong(std::integral_constant<int, 1>{});
    else goLong(std::integral_constant<int, 0>{});
  } else {
    goLong(std::integral_constant<int, 0>{});
  }
}
// At ten query tiles, keep the 110-block grid and its original
// K/V staging. Trim the last product to 32 or 48 live columns (H100A 86af215).
template <bool E8, int LAST>
inline void tenTiles(const Params& p, int sms) {
  constexpr int cap = E8 ? 13 : 10;
  using Layout = RBLay<4, 3, 32, E8, false, E8, true, false, cap, !E8>;
  static_assert(Layout::BYTES <= 232448, "flash90 tenTiles smem");
  auto kernel = flash90K<4, 3, half, 1, 32, E8, false, E8, true, true, false, true, cap, false, E8, LAST, !E8>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  trunkPdlLaunch<3>(kernel, dim3((unsigned)(sms / 10 * 10)), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
}

// Balance complete (query, head) sets and split the remaining rows (H100A 86af215).
template <bool E8>
inline void balancedQueries(const Params& p, int sms) {
  const int last = (p.n - 1) % BK + 1;
  if constexpr (E8) {
    if (p.n > 784 && p.n <= 13 * BK) {
      if (last <= 32) longBias<true, 32, 13>(p, sms);
      else if (last <= 48) longBias<true, 48, 13>(p, sms);
      else longBias<true, BK, 13>(p, sms);
      return;
    }
  }
  if (p.n >= 769 && p.n <= 784) longBias<E8, 16, 13>(p, sms);
  else if (last <= 16) longBias<E8, 16>(p, sms);
  else if (last <= 32) longBias<E8, 32>(p, sms);
  else if (last <= 48) longBias<E8, 48>(p, sms);
  else longBias<E8, BK>(p, sms);
}

// D=64 four-warpgroup streaming (setmaxnreg 32/112): paired CTAs run 2Q x 2R (4s 8-bit / 3s 16-bit) and
// singleton CTAs cover an odd final query tile as 1Q x 4R (3s 8-bit / 2s 16-bit) in one launch, zero wasted QTs.
template <bool E8, class OT, int LAST>
inline void mixedStream64(const Params& p, int sms) {
  constexpr int NST = E8 ? 4 : 3;
  using Layout = RBLay<4, NST, 64, E8, false, E8, false, E8, 8, 0, false, false, false, true, (int)sizeof(OT)>;
  static_assert(Layout::BYTES <= 232448, "flash90 D=64 mixedStream64 smem");
  auto kernel = flash90K<4, NST, OT, 1, 64, E8, false, E8, false, false, E8, LAST < BK, 8, false, 0, LAST, false, false, false, true>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  Params q = p;
  const int qt1 = (q.n + BQ - 1) / BQ;
  const int nPQ = qt1 / 2, rg2 = (q.rows + 1) / 2, rg4 = (q.rows + 3) / 4;
  const long long nP = (long long)nPQ * rg2 * q.heads;
  const long long nO = (qt1 & 1) ? (long long)rg4 * q.heads : 0;
  const int blocks = (int)std::min<long long>(nP + nO, sms);
  constexpr int oddPct = E8 ? 100 : 115;
  q.items = (nO == 0) ? blocks
                      : std::max(1, std::min(blocks - 1, (int)((blocks * nP * 100 + (nP * 100 + nO * oddPct) / 2) / (nP * 100 + nO * oddPct))));
  trunkPdlLaunch<3>(kernel, dim3((unsigned)blocks), dim3(Layout::THREADS), (size_t)Layout::BYTES, q);
}

template <bool E8, class OT>
inline void launchMixedStream64(const Params& p, int sms) {
  const int last = (p.n - 1) % BK + 1;
  if (last <= 16) mixedStream64<E8, OT, 16>(p, sms);
  else if (last <= 32) mixedStream64<E8, OT, 32>(p, sms);
  else if (last <= 48) mixedStream64<E8, OT, 48>(p, sms);
  else mixedStream64<E8, OT, BK>(p, sms);
}

// Four query tiles per round. Keep the keys and values from the first
// round in shared memory and stream only the bias for later rounds (H100A 37ba35e).
template <bool E8, int LAST>
inline void keepKV(const Params& p) {
  constexpr int tiles = E8 ? 16 : 12;
  using Layout = RBLay<4, 3, 32, E8, false, E8, false, false, tiles, 0, !E8, true>;
  static_assert(Layout::BYTES <= 232448, "flash90 keepKV smem");
  auto kernel = flash90K<4, 3, half, 1, 32, E8, false, E8, false, false, false, LAST < BK, tiles, false, 0, LAST, !E8, true>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  trunkPdlLaunch<3>(kernel, dim3((unsigned)(4 * p.rows)), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
}
// H100A 8d9bb074: two adjacent query tiles share K/V over two rows on streamed E4M3 (18/20/22 tiles, 0 B spill).
template <int TILES, int LAST>
inline void streamPair8(const Params& p, int sms) {
  constexpr int stages = (TILES == 20) ? 5 : 6;
  constexpr int cap = (TILES == 20) ? 8 : (TILES - 2);
  using Layout = RBLay<4, stages, 32, true, true, true, false, false, cap, 0, false, false, false, false, 2, LAST>;
  static_assert(Layout::BYTES <= 232448, "flash90 streamPair8 smem");
  auto kernel = flash90K<4, stages, half, 1, 32, true, true, true, false, false, false, LAST < BK, cap, false, 0, LAST, false, false, false, false, false, true>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  trunkPdlLaunch<3>(kernel, dim3((unsigned)std::min(p.items, sms)), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
}
template <int TILES>
inline void streamPairGrid8(const Params& p, int sms) {
  static_assert(TILES % 2 == 0 && TILES >= 18 && TILES <= 22);
  const int last = p.n - (TILES - 1) * BK;
  if (last <= 16) streamPair8<TILES, 16>(p, sms);
  else if (last <= 32) streamPair8<TILES, 32>(p, sms);
  else if (last <= 48) streamPair8<TILES, 48>(p, sms);
  else streamPair8<TILES, BK>(p, sms);
}

// The output projection owns the gate. Removing its shared memory
// reservation from both query buffers makes room for a fourth stage (H100A 663f837).
template <int LAST>
inline void streamRows16(const Params& p, int sms) {
  using Layout = RBLay<4, 4, 32, false, false, false, false, false, 8, 0, true>;
  static_assert(Layout::BYTES <= 232448, "flash90 streamRows16 smem");
  static const bool s16Peaks = !(getenv("AF3_FL_S16_PEAKS") && !atoi(getenv("AF3_FL_S16_PEAKS")));
  auto go = [&](auto pkTag) {
    constexpr bool PK = decltype(pkTag)::value;
    auto kernel = flash90K<4, 4, half, 1, 32, false, false, false, false, false, false, LAST < BK, 8, false, 0, LAST, true, false, false, false, false, PK>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
      ready = true;
    }
    trunkPdlLaunch<3>(kernel, dim3((unsigned)std::min(p.items, sms)), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
  };
  if (s16Peaks) go(std::true_type{});
  else          go(std::false_type{});
}
template <int R, int NST, class OT, int MB = 1, int D = 32>
void runR(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, const float* qBias,
          size_t ors, size_t ops, size_t irs = 0, size_t ips = 0) {
  using L = RBLay<R, NST, D, false, false, false, false>;
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "flash90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute((flash90K<R, NST, OT, MB, D>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); attr = true; }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static const long perEnv = getenv("AF3_FL_PER") ? atol(getenv("AF3_FL_PER")) : -1L;
  const bool canSlice = (D == 32 && R == 4 && NST == 3 && MB == 1 && std::is_same_v<OT, half> &&
                         sms >= 114 && heads == 4 && rows == (size_t)n && GATE_OUT.in);
  const bool slice8 = canSlice && GATE_OUT.k8 && GATE_OUT.q8;
  const bool slice16 = canSlice && !GATE_OUT.k8;
  const size_t autoPer = (slice8 && n >= 960 && n <= 1200) ? (size_t)256
                       : ((slice8 || slice16) && n > 1200 && n <= 1400) ? (size_t)360
                       : ((size_t)1 << 20);
  const size_t per = perEnv > 0 ? (size_t)perEnv : (perEnv == 0 ? ((size_t)1 << 20) : autoPer);
  const size_t posS = ips ? ips : 4 * W;
  const size_t rowS = irs ? irs : (size_t)n * 4 * W;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    Params p;
    const std::array<uint64_t, 3> dims = { (uint64_t)4 * W, (uint64_t)n, r };
    const std::array<uint64_t, 2> strides = { (uint64_t)posS * 2, (uint64_t)rowS * 2 };
    p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS, dims, strides, { (uint32_t)D, 64, 1 }, D == 64 ? CU_TENSOR_MAP_SWIZZLE_128B : D == 32 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_32B);
    p.mg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                      { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.out = out + at * ors; p.qBias = qBias; p.outRowStride = ors; p.outPosStride = ops;
    p.n = n; p.heads = heads; p.rows = (int)r; p.scale = scale; p.outSc = 1.f;
    p.noGate = false;
    if constexpr (D == 32 && std::is_same_v<OT, half>) { if (GATE_OUT.in) { p.noGate = true; GATE_OUT.att = true; } }
    p.items = (int)(((size_t)n + BQ - 1) / BQ * ((r + R - 1) / R) * heads);
    if constexpr (D == 32 && R == 4 && NST == 3 && MB == 1) {
      static const bool rb = !(getenv("AF3_FL_RB") && !atoi(getenv("AF3_FL_RB")));
      const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2, nc = heads * qtp;
      const int rg2 = (int)((r + 1) / 2), rg4 = (int)((r + 3) / 4);
      if constexpr (std::is_same_v<OT, half>) {
        static const bool mixedOn = !(getenv("AF3_FL_MIXED") && !atoi(getenv("AF3_FL_MIXED")));
        const bool mixed = mixedOn && rb && sms == 114 && heads == 4 && r == (size_t)n &&
                           (qt1 == 5 || qt1 == 7 || qt1 == 9);
        const bool long13Half = sms == 114 && heads == 4 && n >= 769 && n <= 784;
        const cuuint64_t shape[] = {W, (cuuint64_t)n, 4, r};
        const cuuint64_t pitch[] = {8 * W, 2 * W, 8 * W * n};
        auto kv4 = [&](CUtensorMap& map, cuuint32_t height, cuuint32_t depth = 1) {
          const cuuint32_t box[] = {32, height, 2, depth}, step[] = {1, 1, 1, 1};
          const CUresult rc = tc5a::encoder()(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
              const_cast<half*>(qkvg + at * n * 4 * W), shape, pitch, box, step,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
              CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
          if (rc != CUDA_SUCCESS) { fprintf(stderr, "flash90 K/V tensor map failed (%d)\n", (int)rc); lfExit(1); }
        };
        if ((mixed || long13Half) && p.noGate && !GATE_OUT.k8) {
          if ((n - 1) % BK < 16) {
            // H100A 04b3289e / 615b126f / 115d4ef6: 4D combined K+V transfer ({32, height, 2, 1} SW64) in idle mk8 (full) and mg (16-key tail).
            kv4(p.mk8, BK);
            if (long13Half || qt1 == 5 || qt1 == 9) kv4(p.mg, 16);
            if (!long13Half && qt1 == 9) {
              p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                                 { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
            }
          }
          if (long13Half) balancedQueries<false>(p, sms);
          else oddQueries<false>(p, qt1);
          continue;
        }
        if (rb && sms == 114 && p.noGate && heads == 4 && r == (size_t)n &&
            n >= 593 && n <= 624 && !GATE_OUT.k8) {
          if (n <= 608) tenTiles<false, 32>(p, sms);
          else tenTiles<false, 48>(p, sms);
          continue;
        }
        if (sms == 114 && p.noGate && !GATE_OUT.k8 && heads == 4 && n > 640 && n <= 1400) {
          const int last = (n - 1) % BK + 1;
          if (n >= 769 && n <= 832) {
            balancedQueries<false>(p, sms);
            continue;
          }
          if (n >= 705 && n <= 768) {
            if (last <= 16) keepKV<false, 16>(p);
            else if (last <= 32) keepKV<false, 32>(p);
            else if (last <= 48) keepKV<false, 48>(p);
            else keepKV<false, BK>(p);
            continue;
          }
          // H100A 31bcd0bd: pack all 4 rows of Q into mq8 ({32, 64, 4}) and 4 rows of K/V into mk8 ({32, BK, 2, 4}).
          kv4(p.mk8, BK, 4);
          p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W,
                             dims, strides, {32, 64, 4}, CU_TENSOR_MAP_SWIZZLE_NONE);
          if (last <= 16) streamRows16<16>(p, sms);
          else if (last <= 32) streamRows16<32>(p, sms);
          else if (last <= 48) streamRows16<48>(p, sms);
          else streamRows16<BK>(p, sms);
          continue;
        }
        if (p.noGate && GATE_OUT.k8) {       // (the keys e4m3: their bytes at the head of the k quarter)
          const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
          const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
          p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
          if (GATE_OUT.q8) {             // (the queries e4m3 at this scale over four: no bias, and the scale gin90 was told)
            if (qBias || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) { fprintf(stderr, "flash90: e4m3 queries written for another scale or under a query bias\n"); lfExit(1); }
            p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
            if (mixedOn && rb && sms == 114 && heads == 4 && r == (size_t)n && qt1 == 11 && n <= 688) {
              if (n <= 656) mixedQueries<true, 11>(p);
              else if (n <= 672) mixedQueries<true, 11, 32>(p);
              else mixedQueries<true, 11, 48>(p);
              continue;
            }
            if (mixed) {
              if (qt1 == 5 && (n - 1) % BK < 16) {
                // OPUS 765f0560 FIXED5 (K8 && Q8): MIXED Q uses p.mk8, so reuse unused p.mq8 (tail K {32,16,1} SW32) and p.mg (tail V {32,16,1} SW64).
                p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8,   qkvg + at * n * 4 * W, dims8, strides8, { 32, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
                p.mg  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims,  strides,  { (uint32_t)D, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
              }
              oddQueries<true>(p, qt1);
              continue;
            }
            if (rb && n <= 512) {
              // Measured on H100 PCIe. Both schedules use the same TMA boxes for a short final
              // key tile. Keep a separate dynamic shared-memory attribute for each specialization.
              auto resident = [&](auto paired, unsigned blocks) {
                constexpr bool two = decltype(paired)::value;
                constexpr int stages = two ? 4 : 3;
                using Layout = RBLay<4, stages, 32, true, two, true, true>;
                auto launch = [&](auto shortKeys) {
                  constexpr bool tail = decltype(shortKeys)::value;
                  auto kernel = flash90K<4, stages, OT, 1, 32, true, two, true, true, !two, false, tail>;
                  static LF_TLS bool ready = false;
                  if (!ready) {
                    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
                    ready = true;
                  }
                  trunkPdlLaunch<3>(kernel, dim3(blocks), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
                };
                if (shortTail(sms) && n >= 128 && (n - 1) % BK < 16) launch(std::true_type{});
                else launch(std::false_type{});
              };
              // odd query-tile counts (e.g. 261 -> qt=5): 1Q RB eliminates the 20% padded tile (SPLIT_TAIL balances SMs)
              const int g1 = std::min(heads * rg4, sms / qt1);
              if ((qt1 & 1) && qt1 >= 3 && g1 >= heads && heads * rg4 >= g1) {
                resident(std::false_type{}, (unsigned)(g1 * qt1));
                continue;
              }
              if (nc <= sms && rg2 >= 1) {
                resident(std::true_type{}, (unsigned)std::min((long long)nc * rg2, (long long)sms));
                continue;
              }
            }
            // Resident bias past 512 tokens to 832 (GH200 a46c225 / H100A 72d8ae5; AF3_FL_RBL=0 off)
            static const bool rbLong = !(getenv("AF3_FL_RBL") && !atoi(getenv("AF3_FL_RBL")));
            if (rb && rbLong && n > 512 && n <= 13 * BK) {
              if (sms == 114 && heads == 4 && r == (size_t)n && n >= 593 && n <= 624) {
                if (n <= 608) tenTiles<true, 32>(p, sms);
                else tenTiles<true, 48>(p, sms);
                continue;
              }
              if (sms == 114 && heads == 4 && n >= 721 && r >= 96) {
                balancedQueries<true>(p, sms);
                continue;
              }
              const int g1 = std::min(heads * rg4, sms / qt1);
              if (g1 >= heads && heads * rg4 >= g1) {
                using LL = RBLay<4, 3, 32, true, false, true, true, false, 13>;
                static_assert(LL::BYTES <= 232448, "flash90 RB long smem");
                auto launch = [&](auto shortKeys) {
                  constexpr bool tail = decltype(shortKeys)::value;
                  auto kernel = flash90K<4, 3, OT, 1, 32, true, false, true, true, true, false, tail, 13>;
                  static LF_TLS bool ready = false;
                  if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LL::BYTES)); ready = true; }
                  kernel<<<(unsigned)(g1 * qt1), LL::THREADS, LL::BYTES, STREAM>>>(p);
                };
                if (shortTail(sms) && (n - 1) % BK < 16) launch(std::true_type{});
                else launch(std::false_type{});
                continue;
              }
            }
            if (sms == 114 && heads == 4 && n > 13 * BK && n <= 1400) {
              const int last = (n - 1) % BK + 1;
              if (n >= 833 && n <= 896) {
                if (last <= 16) longBias<true, 16>(p, sms);
                else if (last <= 32) longBias<true, 32>(p, sms);
                else longBias<true, BK>(p, sms);
                continue;
              }
              if (n >= 961 && n <= 1024) {
                if (last <= 16) keepKV<true, 16>(p);
                else if (last <= 32) keepKV<true, 32>(p);
                else keepKV<true, BK>(p);
                continue;
              }
              // H100A 8d9bb074: pair adjacent query tiles on 8b for 18/20 tiles and 22 tiles with tail <= 48 (1393..1400 stays 1Q on 114 SMs).
              static const bool pair8On = !(getenv("AF3_FL_PAIR8") && !atoi(getenv("AF3_FL_PAIR8")));
              if (pair8On && (qt1 == 18 || qt1 == 20 || (qt1 == 22 && last <= 48))) {
                p.items = qtp * rg2 * heads;
                if (qt1 == 18) streamPairGrid8<18>(p, sms);
                else if (qt1 == 20) streamPairGrid8<20>(p, sms);
                else streamPairGrid8<22>(p, sms);
                continue;
              }
              auto stream8 = [&](auto prefix) {
                constexpr int full = decltype(prefix)::value;
                if (last <= 16) streamRows8<false, 16, full>(p, sms);
                else if (last <= 32) streamRows8<false, 32, full>(p, sms);
                else if (last <= 48) streamRows8<false, 48, full>(p, sms);
                else streamRows8<false, BK, full>(p, sms);
              };
              if (qt1 == 17 || qt1 == 18) stream8(std::integral_constant<int, 16>{});
              else if (qt1 == 21 || qt1 == 22) stream8(std::integral_constant<int, 20>{});
              else stream8(std::integral_constant<int, 0>{});
              continue;
            }
            // n > 512 (or AF3_FL_RB=0): 2 rows x 2 qt, 4 stages, ROW_HEADS=true + shortTail (bit-exact)
            p.items = qtp * rg2 * heads;
            using LS = RBLay<4, 4, 32, true, true, true, false>;
            auto launchS = [&](auto shortKeys) {
              constexpr bool tail = decltype(shortKeys)::value;
              auto kernel = flash90K<4, 4, OT, 1, 32, true, true, true, false, false, false, tail, 8, true>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LS::BYTES)); ready = true; }
              kernel<<<(unsigned)std::min(p.items, sms), LS::THREADS, LS::BYTES, STREAM>>>(p);
            };
            if (shortTail(sms) && n >= 128 && (n - 1) % BK < 16) launchS(std::true_type{});
            else launchS(std::false_type{});
            continue;
          }
          // K8 with f16 queries (AF2, or AF3_Q8=0): RB 4-stage to 512 tokens at even query-tile counts, else 2 rows x 2 qt 4-stage
          if (rb && n <= 512 && nc <= sms && rg2 >= 1 && (qt1 & 1) == 0) {
            using LA = RBLay<4, 4, 32, true, true, false, true>;
            static LF_TLS bool attrRBA = false;
            if (!attrRBA) { CK(cudaFuncSetAttribute((flash90K<4, 4, OT, 1, 32, true, true, false, true, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LA::BYTES)); attrRBA = true; }
            flash90K<4, 4, OT, 1, 32, true, true, false, true, false><<<(unsigned)std::min((long long)nc * rg2, (long long)sms), LA::THREADS, LA::BYTES, STREAM>>>(p);
            continue;
          }
          p.items = qtp * rg2 * heads;
          using LA4 = RBLay<4, 4, 32, true, true, false, false>;
          static LF_TLS bool attr8S = false;
          if (!attr8S) { CK(cudaFuncSetAttribute((flash90K<4, 4, OT, 1, 32, true, true, false, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LA4::BYTES)); attr8S = true; }
          flash90K<4, 4, OT, 1, 32, true, true, false, false, false><<<(unsigned)std::min(p.items, sms), LA4::THREADS, LA4::BYTES, STREAM>>>(p);
          continue;
        }
      }
      // Gated Q8/K8/G8 D=32 models (Protenix-2 / IntelliFold-2 / OpenDDE / Mol-1 from gin256K<8, true>, both half and bf16 out)
      if (!p.noGate && GATE_OUT.k8 && GATE_OUT.q8) {
        if (qBias || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) { fprintf(stderr, "flash90: gated e4m3 queries written for another scale or under a query bias\n"); lfExit(1); }
        GATE_OUT.att = true;
        const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
        const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
        p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
        p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        static const bool mixedGOn = !(getenv("AF3_FL_MIXED_G") && !atoi(getenv("AF3_FL_MIXED_G")));
        if (mixedGOn && rb && sms >= 114 && (n - 1) % BK < 16 && (qt1 == 5 || qt1 == 7 || qt1 == 9)) {
          const bool ok = (qt1 == 5) ? mixedQueriesGated<true, OT, 5>(p, sms)
                        : (qt1 == 7) ? mixedQueriesGated<true, OT, 7>(p, sms)
                                     : mixedQueriesGated<true, OT, 9>(p, sms);
          if (ok) continue;
        }
        if (rb && n <= 512) {
          auto residentG = [&](auto paired, unsigned blocks) {
            constexpr bool two = decltype(paired)::value;
            using Layout = RBLay<4, 4, 32, true, two, true, true, true>;
            auto launch = [&](auto shortKeys) {
              constexpr bool tail = decltype(shortKeys)::value;
              auto kernel = flash90K<4, 4, OT, 1, 32, true, two, true, true, !two, true, tail>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES)); ready = true; }
              kernel<<<blocks, Layout::THREADS, Layout::BYTES, STREAM>>>(p);
            };
            if (shortTail(sms) && n >= 128 && (n - 1) % BK < 16) launch(std::true_type{});
            else launch(std::false_type{});
          };
          const int g1 = std::min(heads * rg4, sms / qt1);
          if ((qt1 & 1) && qt1 >= 3 && g1 >= heads && heads * rg4 >= g1) {
            residentG(std::false_type{}, (unsigned)(g1 * qt1));
            continue;
          }
          if (nc <= sms && rg2 >= 1) {
            residentG(std::true_type{}, (unsigned)std::min((long long)nc * rg2, (long long)sms));
            continue;
          }
        }
        static const bool rbLongG = !(getenv("AF3_FL_RBL") && !atoi(getenv("AF3_FL_RBL")));
        if (rb && rbLongG && n > 512 && n <= 13 * BK) {
          const int g1 = std::min(heads * rg4, sms / qt1);
          if (g1 >= heads && heads * rg4 >= g1) {
            using LLG = RBLay<4, 3, 32, true, false, true, true, true, 13>;
            static_assert(LLG::BYTES <= 232448, "flash90 RB long gated smem");
            auto launch = [&](auto shortKeys) {
              constexpr bool tail = decltype(shortKeys)::value;
              auto kernel = flash90K<4, 3, OT, 1, 32, true, false, true, true, true, true, tail, 13>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LLG::BYTES)); ready = true; }
              kernel<<<(unsigned)(g1 * qt1), LLG::THREADS, LLG::BYTES, STREAM>>>(p);
            };
            if (shortTail(sms) && (n - 1) % BK < 16) launch(std::true_type{});
            else launch(std::false_type{});
            continue;
          }
        }
        p.items = qtp * rg2 * heads;
        using LGS = RBLay<4, 4, 32, true, true, true, false, true>;
        auto launchGS = [&](auto shortKeys) {
          constexpr bool tail = decltype(shortKeys)::value;
          auto kernel = flash90K<4, 4, OT, 1, 32, true, true, true, false, false, true, tail, 8, true>;
          static LF_TLS bool ready = false;
          if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LGS::BYTES)); ready = true; }
          kernel<<<(unsigned)std::min(p.items, sms), LGS::THREADS, LGS::BYTES, STREAM>>>(p);
        };
        if (shortTail(sms) && n >= 128 && (n - 1) % BK < 16) launchGS(std::true_type{});
        else launchGS(std::false_type{});
        continue;
      }
      // Gated f16 D=32 models (OpenDDE / Mol-1 / Protenix-2 / IntelliFold-2, both half and bf16 out):
      // general-heads MIXED RB at odd query-tile counts (qt1 = 5, 7, 9) with 16-key tail, else resident bias to 512 at even qt1.
      if constexpr (!std::is_same_v<OT, uint8_t>) {
        static const bool mixedGOn16 = !(getenv("AF3_FL_MIXED_G") && !atoi(getenv("AF3_FL_MIXED_G")));
        if (mixedGOn16 && rb && sms >= 114 && !p.noGate && !GATE_OUT.k8 && (n - 1) % BK < 16 && (qt1 == 5 || qt1 == 7 || qt1 == 9)) {
          if (qt1 >= 7) {
            const cuuint64_t shape[] = {(uint64_t)W, (uint64_t)n, 4, r};
            const cuuint64_t pitch[] = {(uint64_t)4 * W * 2, (uint64_t)W * 2, (uint64_t)n * 4 * W * 2};
            const cuuint32_t box[] = {32, BK, 2, 1}, step[] = {1, 1, 1, 1};
            const CUresult rc = tc5a::encoder()(&p.mk8, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
                const_cast<half*>(qkvg + at * n * 4 * W), shape, pitch, box, step,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            if (rc != CUDA_SUCCESS) { fprintf(stderr, "flash90 MG K/V tensor map failed (%d)\n", (int)rc); lfExit(1); }
          }
          if (qt1 == 9) {
            p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                               { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
          }
          const bool ok = (qt1 == 5) ? mixedQueriesGated<false, OT, 5>(p, sms)
                        : (qt1 == 7) ? mixedQueriesGated<false, OT, 7>(p, sms)
                                     : mixedQueriesGated<false, OT, 9>(p, sms);
          if (ok) continue;
        }
      }
      if (rb && n <= 512 && nc <= sms && rg2 >= 1 && (qt1 & 1) == 0) {
        using LP = RBLay<4, 3, 32, false, true, false, true>;
        static LF_TLS bool attrRBP = false;
        if (!attrRBP) { CK(cudaFuncSetAttribute((flash90K<4, 3, OT, 1, 32, false, true, false, true, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LP::BYTES)); attrRBP = true; }
        flash90K<4, 3, OT, 1, 32, false, true, false, true, false><<<(unsigned)std::min((long long)nc * rg2, (long long)sms), LP::THREADS, LP::BYTES, STREAM>>>(p);
        continue;
      }
    }
    if constexpr (D == 64 && R == 2 && NST == 3 && MB == 1) {
      static const bool rb = !(getenv("AF3_FL_RB") && !atoi(getenv("AF3_FL_RB")));
      static const bool group64 = !(getenv("AF3_FL_GROUP64") && !atoi(getenv("AF3_FL_GROUP64")));
      static const bool m64 = !(getenv("AF3_FL_M64") && !atoi(getenv("AF3_FL_M64")));
      const int qt1 = (n + BQ - 1) / BQ, rg2 = (int)((r + 1) / 2);
      if (!p.noGate && GATE_OUT.k8 && GATE_OUT.q8) {
        if (qBias || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) { fprintf(stderr, "flash90: gated D=64 e4m3 queries written for another scale or under a query bias\n"); lfExit(1); }
        GATE_OUT.att = true;
        const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
        const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
        p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
        p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        if (sms >= 114 && m64 && qt1 >= 2 && (int)r >= 4) {
          launchMixedStream64<true, OT>(p, sms);
          continue;
        }
        const bool useShort = shortTail(sms) && n >= 128 && (n - 1) % BK < 16;
        // Share K8+V16 across 3 query tiles (qt=5,6,8,9,12,...) or 2 rows x 2 query tiles (qt=4,7,10,13,17,...) with ROW_HEADS=true.
        if (sms >= 114 && group64 && qt1 >= 4) {
          const bool use3Q = (qt1 % 3 == 0) || (qt1 == 5) || (qt1 == 8);
          if (use3Q) {
            p.items = ((qt1 + 2) / 3) * (int)r * heads;
            using L3 = RBLay<3, 4, 64, true, true, true, false, true, 8, 3>;
            static_assert(L3::BYTES <= 232448, "flash90 D=64 FP8 3Q smem");
            auto launch = [&](auto shortKeys) {
              constexpr bool tail = decltype(shortKeys)::value;
              auto kernel = flash90K<3, 4, OT, 1, 64, true, true, true, false, false, true, tail, 8, true, 3>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L3::BYTES)); ready = true; }
              kernel<<<(unsigned)std::min(p.items, sms), L3::THREADS, L3::BYTES, STREAM>>>(p);
            };
            if (useShort) launch(std::true_type{}); else launch(std::false_type{});
          } else {
            p.items = ((qt1 + 1) / 2) * rg2 * heads;
            using L2 = RBLay<4, 3, 64, true, true, true, false, true, 8, 2>;
            static_assert(L2::BYTES <= 232448, "flash90 D=64 FP8 2x2 smem");
            auto launch = [&](auto shortKeys) {
              constexpr bool tail = decltype(shortKeys)::value;
              auto kernel = flash90K<4, 3, OT, 1, 64, true, true, true, false, false, true, tail, 8, true, 2>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L2::BYTES)); ready = true; }
              kernel<<<(unsigned)std::min(p.items, sms), L2::THREADS, L2::BYTES, STREAM>>>(p);
            };
            if (useShort) launch(std::true_type{}); else launch(std::false_type{});
          }
          continue;
        }
        if (rb && n <= 512) {
          const int g1 = std::min(heads * rg2, sms / qt1);
          if (g1 >= heads && heads * rg2 >= g1) {
            using L64R = RBLay<2, 4, 64, true, false, true, true, true>;
            auto launch = [&](auto shortKeys) {
              constexpr bool tail = decltype(shortKeys)::value;
              auto kernel = flash90K<2, 4, OT, 1, 64, true, false, true, true, true, true, tail>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L64R::BYTES)); ready = true; }
              kernel<<<(unsigned)(g1 * qt1), L64R::THREADS, L64R::BYTES, STREAM>>>(p);
            };
            if (useShort) launch(std::true_type{}); else launch(std::false_type{});
            continue;
          }
        }
        using L64S = RBLay<2, 4, 64, true, false, true, false, true>;
        static LF_TLS bool attr64S = false;
        if (!attr64S) { CK(cudaFuncSetAttribute((flash90K<2, 4, OT, 1, 64, true, false, true, false, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L64S::BYTES)); attr64S = true; }
        flash90K<2, 4, OT, 1, 64, true, false, true, false, false, true><<<(unsigned)std::min(p.items, sms), L64S::THREADS, L64S::BYTES, STREAM>>>(p);
        continue;
      }
      // D=64 FP16 (--no-fp8 Chai-1): four-warpgroup streaming 2Q x 2R + odd 1Q x 4R (AF3_FL_M64=0 for legacy 3Q/2R).
      if (sms >= 114 && m64 && qt1 >= 2 && (int)r >= 4) {
        launchMixedStream64<false, OT>(p, sms);
        continue;
      }
      // D=64 FP16 (--no-fp8 Chai-1, H100A f074383): share K/V across 3 query tiles when qt >= 6 (else 2R) with ROW_HEADS=true.
      if (sms >= 114 && group64 && n >= 193) {
        const bool shortKeys = (n - 1) % BK < 16;
        const bool triple = qt1 >= 6 && (qt1 % 3 != 1 || qt1 >= 12);
        if (triple) {
          p.items = ((qt1 + 2) / 3) * (int)r * heads;
          using L3F = RBLay<3, 3, 64, false, true, false, false, false, 8, 3>;
          static_assert(L3F::BYTES <= 232448, "flash90 D=64 FP16 3Q smem");
          auto launch = [&](auto shortTailTag) {
            constexpr bool tail = decltype(shortTailTag)::value;
            auto kernel = flash90K<3, 3, OT, 1, 64, false, true, false, false, false, false, tail, 8, true, 3>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L3F::BYTES)); ready = true; }
            kernel<<<(unsigned)std::min(p.items, sms), L3F::THREADS, L3F::BYTES, STREAM>>>(p);
          };
          if (shortKeys) launch(std::true_type{}); else launch(std::false_type{});
        } else {
          using L2F = RBLay<2, 3, 64, false, false, false, false, false, 8>;
          auto launch = [&](auto shortTailTag) {
            constexpr bool tail = decltype(shortTailTag)::value;
            auto kernel = flash90K<2, 3, OT, 1, 64, false, false, false, false, false, false, tail, 8, true>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L2F::BYTES)); ready = true; }
            kernel<<<(unsigned)std::min(p.items, sms), L2F::THREADS, L2F::BYTES, STREAM>>>(p);
          };
          if (shortKeys) launch(std::true_type{}); else launch(std::false_type{});
        }
        continue;
      }
    }
    // (opus-55-opt-h100 ce54290) 16-bit D=32 resident bias at R=5 where 5 key tiles hold the bias (<= 320 tokens):
    // 21 warps/SM for 17 via setmaxnreg producer group (24 / 88 regs). AF3_FL_R5=0 for the 4-group form.
    if constexpr (D == 32 && R == 4 && NST == 3 && MB == 1 && !std::is_same_v<OT, uint8_t>) {
      static const bool r5 = !(getenv("AF3_FL_R5") && !atoi(getenv("AF3_FL_R5")));
      static const bool rb5 = !(getenv("AF3_FL_RB") && !atoi(getenv("AF3_FL_RB")));
      const int qt = (n + BK - 1) / BK;
      const int groups = std::min(heads * (int)((r + 4) / 5), sms / qt);
      if (r5 && rb5 && sms == 114 && r >= 64 && n >= 193 && qt <= 5 && groups >= heads) {
        p.items = (int)(((size_t)n + BQ - 1) / BQ * ((r + 4) / 5) * heads);
        auto launch = [&](auto tail) {
          using Layout = RBLay<5, 3, 32, false, false, false, true, false, 5>;
          static_assert(Layout::BYTES <= 232448, "flash90 FP16 five-group shared memory");
          auto kernel = flash90K<5, 3, OT, 1, 32, false, false, false, true, true, false, decltype(tail)::value, 5>;
          static LF_TLS bool ready = false;
          if (!ready) {
            CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
            ready = true;
          }
          kernel<<<(unsigned)(groups * qt), Layout::THREADS, Layout::BYTES, STREAM>>>(p);
        };
        if ((n - 1) % BK < 16) launch(std::true_type{});
        else launch(std::false_type{});
        continue;
      }
    }
    if constexpr ((D == 32 || D == 64) && R * D == 128 && NST == 3 && MB == 1) {
      // H100A 9f03227: pin up to 10 FP16 bias tiles for odd D=32 query counts and shorten
      // 1-16 key tails via m64n16k16 on D=32 & D=64 FP16 grid attention.
      constexpr bool resident = D == 32;
      constexpr int capacity = 10;
      static const bool rb = !(getenv("AF3_FL_RB") && !atoi(getenv("AF3_FL_RB")));
      const int qt = (n + BK - 1) / BK;
      const int groups = std::min(heads * (int)((r + R - 1) / R), sms / qt);
      const bool shortKeys = (n - 1) % BK < 16;
      if (sms >= 114 && r >= 64 && n >= 193 && qt <= capacity &&
          (resident ? (rb && groups >= heads) : shortKeys)) {
        auto launch = [&](auto tail) {
          using Layout = RBLay<R, NST, D, false, false, false, resident, false, capacity>;
          static_assert(Layout::BYTES <= 232448, "flash90 FP16 shared memory");
          auto kernel = flash90K<R, NST, OT, MB, D, false, false, false, resident, resident, false, decltype(tail)::value, capacity>;
          static LF_TLS bool ready = false;
          if (!ready) {
            CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
            ready = true;
          }
          const int blocks = resident ? groups * qt : std::min(p.items, sms);
          kernel<<<(unsigned)blocks, Layout::THREADS, Layout::BYTES, STREAM>>>(p);
        };
        if (shortKeys) launch(std::true_type{});
        else if constexpr (resident) launch(std::false_type{});
        continue;
      }
    }
    if constexpr (D == 16 && R == 4 && NST == 3 && MB == 1) {
      // Template-stack D=16 attention: resident bias (BT=10, up to 640 tokens, R=4 NST=4) + SPLIT_TAIL + SHORT_K + PEAKS + PRE_MASK.
      static const bool d16Rb = !(getenv("AF3_FL_D16_RB") && !atoi(getenv("AF3_FL_D16_RB")));
      static const bool rb16 = !(getenv("AF3_FL_RB") && !atoi(getenv("AF3_FL_RB")));
      constexpr int capacity = 10;
      const int qt = (n + BK - 1) / BK;
      const int groups = std::min(heads * (int)((r + 3) / 4), sms / qt);
      if (rb16 && d16Rb && sms >= 114 && n >= 128 && qt <= capacity && groups >= heads) {
        const bool shortKeys = (n - 1) % BK < 16;
        auto go = [&](auto tailTag) {
          constexpr bool tail = decltype(tailTag)::value;
          using Layout = RBLay<4, 4, 16, false, false, false, true, false, capacity>;
          static_assert(Layout::BYTES <= 232448, "flash90 D=16 RB shared memory");
          auto kernel = flash90K<4, 4, OT, 1, 16, false, false, false, true, true, false, tail, capacity, false, 0, 16, false, false, false, false, false, true>;
          static LF_TLS bool ready = false;
          if (!ready) {
            CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
            ready = true;
          }
          kernel<<<(unsigned)(groups * qt), Layout::THREADS, Layout::BYTES, STREAM>>>(p);
        };
        if (shortKeys) go(std::true_type{}); else go(std::false_type{});
        continue;
      }
    }
    flash90K<R, NST, OT, MB, D><<<(unsigned)std::min(p.items, sms * MB), L::THREADS, L::BYTES, STREAM>>>(p);
  }
}
// the shipped form: four rows a block, a ring of three, one block an SM - on a GH200, against flashGrid2R's 64-key form (ms a call,
// rows = tokens; 2,048 at 512 rows; test_flash90): 256 0.070 / 0.083, 384 0.179 / 0.205, 512 0.351 / 0.419, 768 0.983 / 1.202,
// 1,024 2.139 / 2.622, 2,048 3.840 / 5.247 - the outputs identical to the bit. (One to three rows a block and two to four blocks
// an SM were level or behind at every length: 512 0.367-0.391, 1,024 2.33-2.49; a ring of two at four rows 0.391 / 2.40.)
template <class OT, int D = 32>
void run(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, const float* qBias,
         size_t ors, size_t ops) {
  // (64-wide heads - chai-1's: an 8 KB K or V tile, two rows a block)
  if constexpr (D == 64) runR<2, 3, OT, 1, D>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops);
  else runR<4, 3, OT, 1, D>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops);
}

// Gated Q8/K8/G8 direct e4m3 output (for fp8GemmTN output projection on PAIR16 wide/256-channel models).
template <int D>
void runGated8(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
               size_t ors, size_t ops, float outSc) {
  static_assert(D == 32 || D == 64, "runGated8 expects D=32 or D=64");
  if (stride % 8) { fprintf(stderr, "flash90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  if (!GATE_OUT.k8 || !GATE_OUT.q8 || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) {
    fprintf(stderr, "flash90: runGated8 requires gated Q8/K8/G8 from gin256/ginw90\n"); lfExit(1);
  }
  GATE_OUT.att = true;
  const size_t W = (size_t)heads * D;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static const bool rb = !(getenv("AF3_FL_RB") && !atoi(getenv("AF3_FL_RB")));
  constexpr int R = D == 64 ? 2 : 4;
  static const long perEnv8 = getenv("AF3_FL_PER") ? atol(getenv("AF3_FL_PER")) : -1L;
  const size_t per = perEnv8 > 0 ? (size_t)perEnv8 : ((size_t)1 << 20);
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    Params p{};
    const std::array<uint64_t, 3> dims = { (uint64_t)4 * W, (uint64_t)n, r };
    const std::array<uint64_t, 2> strides = { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 };
    p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims, strides, { (uint32_t)D, 64, 1 }, D == 64 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B);
    p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                      { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
    const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
    p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { (uint32_t)D, 64, 1 }, D == 64 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_32B);
    p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.out = out + at * ors; p.qBias = nullptr; p.outRowStride = ors; p.outPosStride = ops;
    p.n = n; p.heads = heads; p.rows = (int)r; p.scale = scale; p.outSc = outSc; p.noGate = false;
    p.items = (int)(((size_t)n + BQ - 1) / BQ * ((r + R - 1) / R) * heads);
    const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2, nc = heads * qtp;
    const int rg2 = (int)((r + 1) / 2), rg4 = (int)((r + 3) / 4);
    const bool useShort = shortTail(sms) && n >= 128 && (n - 1) % BK < 16;
    if constexpr (D == 32) {
      static const bool mixedGOn8 = !(getenv("AF3_FL_MIXED_G") && !atoi(getenv("AF3_FL_MIXED_G")));
      if (mixedGOn8 && rb && sms >= 114 && (n - 1) % BK < 16 && (qt1 == 5 || qt1 == 7 || qt1 == 9)) {
        const bool ok = (qt1 == 5) ? mixedQueriesGated<true, uint8_t, 5>(p, sms)
                      : (qt1 == 7) ? mixedQueriesGated<true, uint8_t, 7>(p, sms)
                                   : mixedQueriesGated<true, uint8_t, 9>(p, sms);
        if (ok) continue;
      }
      if (rb && n <= 512) {
        auto residentG8 = [&](auto paired, unsigned blocks) {
          constexpr bool two = decltype(paired)::value;
          using Layout = RBLay<4, 4, 32, true, two, true, true, true, 8, 0, false, false, false, false, 1>;
          auto launch = [&](auto shortKeys) {
            constexpr bool tail = decltype(shortKeys)::value;
            auto kernel = flash90K<4, 4, uint8_t, 1, 32, true, two, true, true, !two, true, tail>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES)); ready = true; }
            kernel<<<blocks, Layout::THREADS, Layout::BYTES, STREAM>>>(p);
          };
          if (useShort) launch(std::true_type{}); else launch(std::false_type{});
        };
        const int g1 = std::min(heads * rg4, sms / qt1);
        if ((qt1 & 1) && qt1 >= 3 && g1 >= heads && heads * rg4 >= g1) {
          residentG8(std::false_type{}, (unsigned)(g1 * qt1));
          continue;
        }
        if (nc <= sms && rg2 >= 1) {
          residentG8(std::true_type{}, (unsigned)std::min((long long)nc * rg2, (long long)sms));
          continue;
        }
      }
      static const bool rbLongG = !(getenv("AF3_FL_RBL") && !atoi(getenv("AF3_FL_RBL")));
      if (rb && rbLongG && n > 512 && n <= 13 * BK) {
        const int g1 = std::min(heads * rg4, sms / qt1);
        if (g1 >= heads && heads * rg4 >= g1) {
          using LL = RBLay<4, 3, 32, true, false, true, true, true, 13, 0, false, false, false, false, 1>;
          static_assert(LL::BYTES <= 232448, "flash90 RB long gated smem");
          auto launch = [&](auto shortKeys) {
            constexpr bool tail = decltype(shortKeys)::value;
            auto kernel = flash90K<4, 3, uint8_t, 1, 32, true, false, true, true, true, true, tail, 13>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LL::BYTES)); ready = true; }
            kernel<<<(unsigned)(g1 * qt1), LL::THREADS, LL::BYTES, STREAM>>>(p);
          };
          if (useShort) launch(std::true_type{}); else launch(std::false_type{});
          continue;
        }
      }
      if (sms == 114 && heads == 12 && n > 13 * BK && n <= 1400 && (n - 1) % BK / 16 == 1) {
        streamRows8<true, 32>(p, sms);
        continue;
      }
      p.items = qtp * rg2 * heads;
      using LGS = RBLay<4, 4, 32, true, true, true, false, true, 8, 0, false, false, false, false, 1>;
      auto launchS = [&](auto shortKeys) {
        constexpr bool tail = decltype(shortKeys)::value;
        auto kernel = flash90K<4, 4, uint8_t, 1, 32, true, true, true, false, false, true, tail, 8, true>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LGS::BYTES)); ready = true; }
        kernel<<<(unsigned)std::min(p.items, sms), LGS::THREADS, LGS::BYTES, STREAM>>>(p);
      };
      if (useShort) launchS(std::true_type{}); else launchS(std::false_type{});
    } else {
      static const bool m64 = !(getenv("AF3_FL_M64") && !atoi(getenv("AF3_FL_M64")));
      if (sms >= 114 && m64 && qt1 >= 2 && (int)r >= 4) {
        launchMixedStream64<true, uint8_t>(p, sms);
        continue;
      }
      static const bool group64 = !(getenv("AF3_FL_GROUP64") && !atoi(getenv("AF3_FL_GROUP64")));
      if (sms >= 114 && group64 && qt1 >= 4) {
        const bool use3Q = (qt1 % 3 == 0) || (qt1 == 5) || (qt1 == 8);
        if (use3Q) {
          p.items = ((qt1 + 2) / 3) * (int)r * heads;
          using L3 = RBLay<3, 4, 64, true, true, true, false, true, 8, 3, false, false, false, false, 1>;
          static_assert(L3::BYTES <= 232448, "flash90 D=64 FP8 3Q smem");
          auto launch = [&](auto shortKeys) {
            constexpr bool tail = decltype(shortKeys)::value;
            auto kernel = flash90K<3, 4, uint8_t, 1, 64, true, true, true, false, false, true, tail, 8, true, 3>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L3::BYTES)); ready = true; }
            kernel<<<(unsigned)std::min(p.items, sms), L3::THREADS, L3::BYTES, STREAM>>>(p);
          };
          if (useShort) launch(std::true_type{}); else launch(std::false_type{});
        } else {
          p.items = ((qt1 + 1) / 2) * rg2 * heads;
          using L2 = RBLay<4, 3, 64, true, true, true, false, true, 8, 2, false, false, false, false, 1>;
          static_assert(L2::BYTES <= 232448, "flash90 D=64 FP8 2x2 smem");
          auto launch = [&](auto shortKeys) {
            constexpr bool tail = decltype(shortKeys)::value;
            auto kernel = flash90K<4, 3, uint8_t, 1, 64, true, true, true, false, false, true, tail, 8, true, 2>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L2::BYTES)); ready = true; }
            kernel<<<(unsigned)std::min(p.items, sms), L2::THREADS, L2::BYTES, STREAM>>>(p);
          };
          if (useShort) launch(std::true_type{}); else launch(std::false_type{});
        }
        continue;
      }
      if (rb && n <= 512) {
        const int g1 = std::min(heads * rg2, sms / qt1);
        if (g1 >= heads && heads * rg2 >= g1) {
          using L64R = RBLay<2, 4, 64, true, false, true, true, true, 8, 0, false, false, false, false, 1>;
          auto launch = [&](auto shortKeys) {
            constexpr bool tail = decltype(shortKeys)::value;
            auto kernel = flash90K<2, 4, uint8_t, 1, 64, true, false, true, true, true, true, tail>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L64R::BYTES)); ready = true; }
            kernel<<<(unsigned)(g1 * qt1), L64R::THREADS, L64R::BYTES, STREAM>>>(p);
          };
          if (useShort) launch(std::true_type{}); else launch(std::false_type{});
          continue;
        }
      }
      using L64S = RBLay<2, 4, 64, true, false, true, false, true, 8, 0, false, false, false, false, 1>;
      auto launchS = [&](auto shortKeys) {
        constexpr bool tail = decltype(shortKeys)::value;
        auto kernel = flash90K<2, 4, uint8_t, 1, 64, true, false, true, false, false, true, tail>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L64S::BYTES)); ready = true; }
        kernel<<<(unsigned)std::min(p.items, sms), L64S::THREADS, L64S::BYTES, STREAM>>>(p);
      };
      if (useShort) launchS(std::true_type{}); else launchS(std::false_type{});
    }
  }
}
}  // namespace fl90
