// tc8_90.cuh - (opus) the triangle multiplication's e4m3 contraction on Hopper, in place of cuBLASLt's batched GEMM:
//   p[c][r][s] = alpha sum_k a[c][r][k] b[c][s][k]  (a, b e4m3 [C][np][np], K contiguous; p bf16 [C][np][np]; f32 accumulation)
// One block a channel (np <= 288): b's whole plane resident in shared memory - K in tiles of 128, 128 and 32 bytes (the last
// under the 32-byte swizzle, so the products cover K = 288, not 384) - and a streamed in 64-row blocks, one two-stage ring for
// each pair of consumer warpgroups: each warpgroup one half of a block's columns (m64n144k32), its product staged in its own
// buffer and stored by TMA while the next block's product runs. Every plane byte is read from memory once and p written
// once (cuBLASLt's 288x64 tiles read b again for each column tile), and it overlaps tin90 before it and tout90 after it by PDL.
#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include "flash_tc5.cuh"   // tc5a::map3

namespace tc8 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_TC8 1
#else
#define LF_TC8 0
#endif
constexpr int NPMAX = 288, BROWS = 144, NWG = 4, NTHR = 128 * NWG;
constexpr int B_T = NPMAX * 128, B_T2 = NPMAX * 32, B_ALL = 2 * B_T + B_T2;       // b: two 128-byte K tiles and the 32-byte one
constexpr int A_T = 64 * 128, A_T2 = 64 * 32, A_STAGE = 2 * A_T + A_T2;           // one 64-row block of a
constexpr int C_BUF = 64 * BROWS * 2;                                              // a warpgroup's staged product
constexpr int SMEM = B_ALL + 4 * A_STAGE + NWG * C_BUF + 16 * 8 + 1024;
static_assert(SMEM <= 232448, "tc8 shared memory");
struct Params { CUtensorMap ma, ma2, mb, mb2, mp; int np; float alpha; };
#define TC8_DEVI __device__ __forceinline__
#if LF_TC8
TC8_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
TC8_DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
TC8_DEVI void barArrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory"); }
TC8_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
TC8_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
TC8_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
// K-major descriptors: 128-byte rows under the 128B swizzle (8-row groups 1,024 B apart), 32-byte rows under the 32B one (256 B)
TC8_DEVI uint64_t desc128(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
TC8_DEVI uint64_t desc32(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62); }
TC8_DEVI uint32_t packB(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
TC8_DEVI void mma0(float (&d)[72], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n144k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, %72, %73, 0, 1, 1;\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63]), "=f"(d[64]), "=f"(d[65]), "=f"(d[66]), "=f"(d[67]), "=f"(d[68]), "=f"(d[69]), "=f"(d[70]), "=f"(d[71])
    : "l"(da), "l"(db));
}
TC8_DEVI void mma1(float (&d)[72], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n144k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, %72, %73, 1, 1, 1;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
    : "l"(da), "l"(db));
}
#endif

__global__ void __launch_bounds__(NTHR, 1) contractK(const __grid_constant__ Params p) {
#if LF_TC8
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sB = smem;                                        // [tile0 288 x 128][tile1 288 x 128][tile2 288 x 32]
  uint8_t* sA = sB + B_ALL;                                  // [2 pairs][2 stages][A_STAGE]
  uint8_t* sC = sA + 4 * A_STAGE;                            // [NWG][C_BUF]
  uint64_t* bFull = reinterpret_cast<uint64_t*>(sC + NWG * C_BUF);   // [3]
  uint64_t* aFull = bFull + 4;                               // [2 pairs][2 stages]
  uint64_t* aEmpty = aFull + 4;                              // [2 pairs][2 stages], one arrive a warpgroup of the pair
  const int tid = threadIdx.x, wg = tid >> 7, c = blockIdx.x;
  const int R = (p.np + 63) / 64;
  if (tid == 0) {
    for (int i = 0; i < 3; ++i) barInit(bFull + i, 1);
    for (int i = 0; i < 4; ++i) { barInit(aFull + i, 1); barInit(aEmpty + i, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  // (thread 0 the producer as well: every block of a whose stage is free at the start, b, then - after warpgroup 0's first
  // block - the fifth block into the stage the first one freed)
  auto issueA = [&](int rb) {
    const int pr = rb & 1, idx = rb >> 1, st = idx & 1;
    if (idx >= 2) barWait(aEmpty + 2 * pr + st, ((idx >> 1) - 1) & 1);
    uint64_t* bar = aFull + 2 * pr + st;
    barExpect(bar, (uint32_t)A_STAGE);
    const uint32_t dst = su(sA) + (uint32_t)((2 * pr + st) * A_STAGE);
    tma3(dst, &p.ma, bar, 0, rb * 64, c);
    tma3(dst + A_T, &p.ma, bar, 128, rb * 64, c);
    tma3(dst + 2 * A_T, &p.ma2, bar, 256, rb * 64, c);
  };
  if (tid == 0) {
    for (int rb = 0; rb < R && rb < 2; ++rb) issueA(rb);
    for (int kt = 0; kt < 3; ++kt) {
      const uint32_t tb = kt < 2 ? (uint32_t)B_T : (uint32_t)B_T2, rowB = kt < 2 ? 128u : 32u;
      barExpect(bFull + kt, tb);
      const CUtensorMap* m = kt < 2 ? &p.mb : &p.mb2;
      tma3(su(sB) + kt * B_T, m, bFull + kt, kt * 128, 0, c);
      tma3(su(sB) + kt * B_T + BROWS * rowB, m, bFull + kt, kt * 128, BROWS, c);
    }
    for (int rb = 2; rb < R && rb < 4; ++rb) issueA(rb);
  }
  const int pr = wg >> 1, h = wg & 1, lane = tid & 31, wiw = (tid >> 5) & 3, g = lane >> 2, q = lane & 3;
  const bool issuer = (tid & 127) == 0;
  uint8_t* myC = sC + wg * C_BUF;
  const uint32_t bh = su(sB) + (uint32_t)(h * BROWS * 128), bh2 = su(sB) + (uint32_t)(2 * B_T + h * BROWS * 32);
  const int colOk = p.np - h * BROWS;               // (the columns this half has: the rest is not stored)
  for (int idx = 0, rb = pr; rb < R; ++idx, rb += 2) {
    const int st = idx & 1;
    barWait(aFull + 2 * pr + st, (idx >> 1) & 1);
    const uint32_t a0 = su(sA) + (uint32_t)((2 * pr + st) * A_STAGE);
    float d[72];
    if (idx == 0) barWait(bFull, 0);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mma0(d, desc128(a0), desc128(bh));
#pragma unroll
    for (int ks = 1; ks < 4; ++ks) mma1(d, desc128(a0 + ks * 32), desc128(bh + ks * 32));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    if (idx == 0) barWait(bFull + 1, 0);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) mma1(d, desc128(a0 + A_T + ks * 32), desc128(bh + B_T + ks * 32));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    if (idx == 0) barWait(bFull + 2, 0);
    mma1(d, desc32(a0 + 2 * A_T), desc32(bh2));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    // (the previous block's store has read the staging buffer by now - waited while the products ran)
    if (idx > 0) {
      if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
    for (int i = 0; i < 72; ++i) { asm volatile("" : "+f"(d[i]) :: "memory"); }
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory");    // (the stage read by every warp's products; the staging free)
    if (issuer) barArrive(aEmpty + 2 * pr + st);
    if (tid == 0 && idx == 0 && R > 4) issueA(4);
    const uint32_t rr = (uint32_t)(16 * wiw + g);
#pragma unroll
    for (int j = 0; j < 18; ++j) {
      *reinterpret_cast<uint32_t*>(myC + rr * 288 + (8 * j + 2 * q) * 2) = packB(p.alpha * d[4 * j], p.alpha * d[4 * j + 1]);
      *reinterpret_cast<uint32_t*>(myC + (rr + 8) * 288 + (8 * j + 2 * q) * 2) = packB(p.alpha * d[4 * j + 2], p.alpha * d[4 * j + 3]);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    if (issuer) {
      if (colOk > 0)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(myC)), "r"(h * BROWS), "r"(rb * 64), "r"(c) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

// p = alpha a b^T per channel, as triContractTN(fp8) - false where it does not apply (then cuBLASLt)
inline bool contract(int np, size_t cs, int C, float alpha, const void* a, const void* b, __nv_bfloat16* p) {
  static const int env = getenv("AF3_TC8") ? atoi(getenv("AF3_TC8")) : 1;
  static const bool hopper = hopperKernels();
  if (!env || !hopper || np > NPMAX || np < 160 || np % 16 || cs != (size_t)np * np) return false;
  Params pr;
  const std::array<uint64_t, 3> dims = { (uint64_t)np, (uint64_t)np, (uint64_t)C };
  const std::array<uint64_t, 2> str = { (uint64_t)np, (uint64_t)cs };
  pr.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, a, dims, str, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  pr.ma2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, a, dims, str, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  pr.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, b, dims, str, { 128, (uint32_t)BROWS, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  pr.mb2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, b, dims, str, { 32, (uint32_t)BROWS, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  pr.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, dims, { (uint64_t)np * 2, (uint64_t)cs * 2 },
                     { (uint32_t)BROWS, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  pr.np = np; pr.alpha = alpha;
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(contractK, (size_t)SMEM, "tc8::contractK"); attr = true; }
  if (env == 2) contractK<<<(unsigned)C, NTHR, (size_t)SMEM, STREAM>>>(pr);
  else pdlLaunch(contractK, dim3((unsigned)C), dim3(NTHR), (size_t)SMEM, pr);
  return true;
}
}  // namespace tc8

// (opus) tc16: the same contraction for the bf16 planes (the 16-bit path), ne <= 272 rows, columns and K, rows ld apart: b resident
// (K in four 128-byte tiles and a 32-byte one, rows padded to 288: 153 KB), a through two 64-row stages; three consumer warpgroups
// split a block's columns 96 | 96 | 80 (every half's rows start on a 32-byte sector), and the block's product is staged back into the
// stage it came through ([64][96] [64][96] [64][80] bf16 is the stage's 34,816 B) and stored by TMA while the other stage's block
// runs. Rows, columns and K past ne: TMA's bounds (zeros in, clipped out).
namespace tc16 {
using namespace tc8;
constexpr int NEMAX = 272, BRP = 288, NWG = 3, NTHR = 128 * NWG;
constexpr int B_T = BRP * 128, B_T4 = BRP * 32, B_ALL = 4 * B_T + B_T4;
constexpr int A_T = 64 * 128, A_T4 = 64 * 32, A_STAGE = 4 * A_T + A_T4;
constexpr int SMEM = B_ALL + 2 * A_STAGE + 8 * 8 + 1024;
static_assert(SMEM <= 232448 && 64 * (96 + 96 + 80) * 2 == A_STAGE, "tc16 shared memory");
struct Params { CUtensorMap ma, ma4, mb, mb4, mp96, mp80; int ne; float alpha; };
#if LF_TC8
TC8_DEVI void m96a(float (&d)[48], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, 0, 1, 1, 0, 0;\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47])
    : "l"(da), "l"(db));
}
TC8_DEVI void m96b(float (&d)[48], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
    : "l"(da), "l"(db));
}
TC8_DEVI void m80a(float (&d)[40], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, 0, 1, 1, 0, 0;\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39])
    : "l"(da), "l"(db));
}
TC8_DEVI void m80b(float (&d)[40], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
    : "l"(da), "l"(db));
}

// a block's product for one warpgroup's N columns, staged at myC as [64][N] bf16
template <int N>
TC8_DEVI void unit16(const Params& p, uint32_t a0, uint32_t bw, uint32_t bw4, uint64_t* bFull, int idx, uint8_t* myC, int wiw, int g, int q) {
  constexpr int NR = N / 2;
  float d[NR];
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint64_t da = desc128(a0 + kt * A_T + ks * 32), db = desc128(bw + kt * B_T + ks * 32);
      if constexpr (N == 96) { if (kt == 0 && ks == 0) m96a(d, da, db); else m96b(d, da, db); }
      else { if (kt == 0 && ks == 0) m80a(d, da, db); else m80b(d, da, db); }
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  }
  if constexpr (N == 96) m96b(d, desc32(a0 + 4 * A_T), desc32(bw4)); else m80b(d, desc32(a0 + 4 * A_T), desc32(bw4));
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
  for (int i = 0; i < NR; ++i) { asm volatile("" : "+f"(d[i]) :: "memory"); }
  asm volatile("bar.sync 1, 384;\n" ::: "memory");     // (every warpgroup's products have read the stage)
  const uint32_t rr = (uint32_t)(16 * wiw + g);
#pragma unroll
  for (int j = 0; j < NR / 4; ++j) {
    *reinterpret_cast<uint32_t*>(myC + rr * (N * 2) + (8 * j + 2 * q) * 2) = packB(p.alpha * d[4 * j], p.alpha * d[4 * j + 1]);
    *reinterpret_cast<uint32_t*>(myC + (rr + 8) * (N * 2) + (8 * j + 2 * q) * 2) = packB(p.alpha * d[4 * j + 2], p.alpha * d[4 * j + 3]);
  }
}
#endif
__global__ void __launch_bounds__(NTHR, 1) contractK(const __grid_constant__ Params p) {
#if LF_TC8
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sB = smem;
  uint8_t* sA = sB + B_ALL;                                  // [2 stages][A_STAGE]
  uint64_t* bFull = reinterpret_cast<uint64_t*>(sA + 2 * A_STAGE);   // [5]
  uint64_t* aFull = bFull + 5;                               // [2]
  uint64_t* aEmpty = aFull + 2;                              // [1]: (stage reuse is serialised through thread 0)
  const int tid = threadIdx.x, wg = tid >> 7, c = blockIdx.x;
  const int R = (p.ne + 63) / 64;
  if (tid == 0) {
    for (int i = 0; i < 5; ++i) barInit(bFull + i, 1);
    for (int i = 0; i < 2; ++i) barInit(aFull + i, 1);
    barInit(aEmpty, NWG);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int lane = tid & 31, wiw = (tid >> 5) & 3, g = lane >> 2, q = lane & 3;
  const bool issuer = (tid & 127) == 0;
  auto issueA = [&](int rb) {
    const int st = rb & 1;
    barExpect(aFull + st, (uint32_t)A_STAGE);
    const uint32_t dst = su(sA) + (uint32_t)(st * A_STAGE);
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) tma3(dst + kt * A_T, &p.ma, aFull + st, kt * 64, rb * 64, c);
    tma3(dst + 4 * A_T, &p.ma4, aFull + st, 256, rb * 64, c);
  };
  if (tid == 0) {
    issueA(0);
    for (int kt = 0; kt < 5; ++kt) {
      const uint32_t tb = kt < 4 ? (uint32_t)B_T : (uint32_t)B_T4, rowB = kt < 4 ? 128u : 32u;
      barExpect(bFull + kt, tb);
#pragma unroll
      for (int w = 0; w < 3; ++w) tma3(su(sB) + kt * B_T + w * 96 * rowB, kt < 4 ? &p.mb : &p.mb4, bFull + kt, kt * 64, 96 * w, c);
    }
    if (R > 1) issueA(1);
  }
  const int col0 = 96 * wg;
  const uint32_t bw = su(sB) + (uint32_t)(col0 * 128), bw4 = su(sB) + (uint32_t)(4 * B_T + col0 * 32);
  // (b waited for here, not between the products under rb == 0: that made ptxas serialise every wgmma, C7520 - ChatGPT;
  // -1.7 ms 16-bit trunk on a GH200. tc8's own hoist lost 0.95 ms 8-bit: its first product waits for less of b)
  for (int kt = 0; kt < 5; ++kt) barWait(bFull + kt, 0);
  for (int rb = 0; rb < R; ++rb) {
    const int st = rb & 1;
    barWait(aFull + st, (rb >> 1) & 1);
    uint8_t* stg = sA + st * A_STAGE;
    uint8_t* myC = stg + 64 * col0 * 2;
    if (wg < 2) unit16<96>(p, su(stg), bw, bw4, bFull, rb, myC, wiw, g, q);
    else unit16<80>(p, su(stg), bw, bw4, bFull, rb, myC, wiw, g, q);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
    if (issuer) {
      if (col0 < p.ne)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(wg < 2 ? &p.mp96 : &p.mp80), "r"(su(myC)), "r"(col0), "r"(rb * 64), "r"(c) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (rb + 2 < R) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barArrive(aEmpty);
      }
    }
    if (tid == 0 && rb + 2 < R) {          // (all three stores have read the stage: the block after next into it)
      barWait(aEmpty, rb & 1);
      issueA(rb + 2);
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}
// P[r][s] = alpha sum_k x[r][k] y[s][k] per channel, r, s, k < ne, every row ld apart (bf16, f32 accumulation) - false where it
// does not apply
inline bool contract(int ne, int ld, size_t cs, int C, float alpha, const __nv_bfloat16* x, const __nv_bfloat16* y, __nv_bfloat16* p) {
  static const int env = getenv("AF3_TC16") ? atoi(getenv("AF3_TC16")) : 1;
  static const bool hopper = hopperKernels();
  if (!env || !hopper || ne > NEMAX || ne < 160 || ld % 8 || ld < ne) return false;
  Params pr;
  const std::array<uint64_t, 3> dims = { (uint64_t)ne, (uint64_t)ne, (uint64_t)C };
  const std::array<uint64_t, 2> str = { (uint64_t)ld * 2, (uint64_t)cs * 2 };
  pr.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, dims, str, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  pr.ma4 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, dims, str, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  pr.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, y, dims, str, { 64, 96, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  pr.mb4 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, y, dims, str, { 16, 96, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  pr.mp96 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, dims, str, { 96, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  pr.mp80 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, dims, str, { 80, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  pr.ne = ne; pr.alpha = alpha;
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(contractK, (size_t)SMEM, "tc16::contractK"); attr = true; }
  pdlLaunch(contractK, dim3((unsigned)C), dim3(NTHR), (size_t)SMEM, pr);
  return true;
}
}  // namespace tc16
