// denoisegemm90.cuh - Hopper (sm_90a) TMA + wgmma denoiser GEMM stages that beat cuBLASLt under
// real-fold L2-cold weights (24 rotating blocks >> 50 MB L2):
//   1) FP8 e4m3 outProj  (M x 768  @ 768  x 768^T  -> f16[M, 768])
//   2) FP8 e4m3 downProj (M x 1536 @ 768  x 1536^T -> f16[M, 768])
//   3) FP16     q/k/v/g  (M x 768  @ 3072 x 768^T  -> f16[M, 3072]) via C^T = W @ X^T (96 CTAs = 1 wave)
//   4) FP16     outProj  (M x 768  @ 768  x 768^T  -> f16[M, 768]) for ESMFold2 (attOut8 off)
// Bit-exact (0.0e+00 max diff vs cuBLASLt FP32-accum) and 0 ptxas C751x warnings.
// Modular device phase helpers (fp8TilePhase, fp8CtPhase, f16CtPhase) can also be composed inside a
// persistent/cooperative denoiser kernel.
// Shared by af3/src/diffusion.cuh and ef2/src/diffusion.cuh. AF3_DGEMM90=0 disables; AF3_DGEMM90_MASK
// bitmask (1=fp8Out, 2=fp8Down, 4=f16Qkv, 8=f16Out, default 15) selects individual stages.
#pragma once

namespace dgemm90 {

struct Fp8P {
  CUtensorMap tmX, tmW, tmOut;
  int M, K;
  float alpha;
};

struct CtP {
  CUtensorMap tmW, tmX, tmOut64, tmOutTail;
  int M, N, K;
  float alpha;
};

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(c) : "memory");
}
__device__ __forceinline__ void fence_barrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
               :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(b)), "r"(phase) : "memory");
  }
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void tma_store_2d(const CUtensorMap* m, const void* src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\n"
               :: "l"(m), "r"(smem_u32(src)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void stsm_x4_t(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void stsm_x2_t(uint32_t addr, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared::cta.b16 [%0], {%1, %2};\n"
               :: "r"(addr), "r"(r0), "r"(r1) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_fence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a));
  return r;
}

// --- FP8 e4m3 wgmma atoms ---
template <int SD> __device__ __forceinline__ void wgmma_fp8_n32(float (&d)[16], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, %18, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n64(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, %34, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n96(float (&d)[48], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n96k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, %50, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n128(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, %66, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n192(float (&d)[96], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n192k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, %98, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
      "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
      "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95])
    : "l"(da), "l"(db), "n"(SD));
}

// --- FP16 wgmma atoms ---
template <int SD> __device__ __forceinline__ void wgmma_f16_n64(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, %34, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n96(float (&d)[48], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, %50, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n104(float (&d)[52], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n104k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51}, %52, %53, %54, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n128(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, %66, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n136(float (&d)[68], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n136k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67}, %68, %69, %70, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n152(float (&d)[76], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n152k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75}, %76, %77, %78, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n192(float (&d)[96], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n192k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, %98, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
      "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
      "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n224(float (&d)[112], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n224k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
    "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111}, %112, %113, %114, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
      "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
      "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
      "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
      "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n256(float (&d)[128], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
    "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
    "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, %130, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
      "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
      "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
      "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
      "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
      "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
      "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
    : "l"(da), "l"(db), "n"(SD));
}

template <int SD> __device__ __forceinline__ void wgmma_fp8_n56(float (&d)[28], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n56k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, %28, %29, %30, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n72(float (&d)[36], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35}, %36, %37, %38, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n144(float (&d)[72], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n144k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71}, %72, %73, %74, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n152(float (&d)[76], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n152k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75}, %76, %77, %78, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
      "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n104(float (&d)[52], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n104k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51}, %52, %53, %54, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51])
    : "l"(da), "l"(db), "n"(SD));
}
__device__ __forceinline__ void mbar_arrive_cta(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(bar)) : "memory");
}

template <int BN, int SD>
__device__ __forceinline__ void stepFp8(float (&acc)[BN / 2], uint32_t a0, uint32_t b0) {
  wgmma_fence();
  if constexpr (BN == 32) {
    wgmma_fp8_n32<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n32<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_fp8_n32<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_fp8_n32<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BN == 56) {
    wgmma_fp8_n56<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n56<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_fp8_n56<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_fp8_n56<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BN == 64) {
    wgmma_fp8_n64<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n64<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_fp8_n64<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_fp8_n64<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BN == 72) {
    wgmma_fp8_n72<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n72<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_fp8_n72<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_fp8_n72<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BN == 96) {
    wgmma_fp8_n96<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n96<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_fp8_n96<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_fp8_n96<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BN == 104) {
    wgmma_fp8_n104<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n104<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_fp8_n104<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_fp8_n104<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BN == 128) {
    wgmma_fp8_n128<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n128<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_fp8_n128<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_fp8_n128<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BN == 144) {
    wgmma_fp8_n144<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n144<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_fp8_n144<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_fp8_n144<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BN == 152) {
    wgmma_fp8_n152<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n152<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_fp8_n152<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_fp8_n152<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else {
    wgmma_fp8_n192<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n192<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_fp8_n192<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_fp8_n192<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  }
  wgmma_commit();
}

template <int BM, int SD>
__device__ __forceinline__ void stepF16(float (&acc)[BM / 2], uint32_t a0, uint32_t b0) {
  wgmma_fence();
  if constexpr (BM == 64) {
    wgmma_f16_n64<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n64<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n64<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n64<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BM == 96) {
    wgmma_f16_n96<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n96<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n96<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n96<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BM == 104) {
    wgmma_f16_n104<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n104<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n104<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n104<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BM == 152) {
    wgmma_f16_n152<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n152<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n152<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n152<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BM == 128) {
    wgmma_f16_n128<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n128<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n128<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n128<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BM == 136) {
    wgmma_f16_n136<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n136<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n136<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n136<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BM == 192) {
    wgmma_f16_n192<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n192<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n192<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n192<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BM == 224) {
    wgmma_f16_n224<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n224<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n224<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n224<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else {
    wgmma_f16_n256<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n256<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n256<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n256<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  }
  wgmma_commit();
}

#ifndef DG_LEAD
#define DG_LEAD 1
#endif
// =========================================================================
// Modular device phase 1: FP8 C = X @ W^T (BN=32 or 64, NW=1 or 2, ST=6 or 12)
// =========================================================================
template <int NW, int BN, int ST>
__device__ __forceinline__ void fp8TilePhase(uint8_t* sm, const Fp8P& p, int m0, int n0) {
  constexpr int BM = 64 * NW, BK = 128, AB = BM * BK, BB = BN * BK, SB = AB + BB;
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int nch = p.K >> 7;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(bars + s, 1); }
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
        tma_load_2d(sB + s * BB, &p.tmW, bars + s, s * BK, n0);
      }
    }
  }
  __syncthreads();

  const uint32_t sA_u = smem_u32(sA) + (uint32_t)(wg * 64 * BK), sB_u = smem_u32(sB);
  float acc[BN / 2];
  mbar_wait(bars + 0, 0);
  stepFp8<BN, 0>(acc, sA_u, sB_u);
  for (int ch = 1; ch < nch; ++ch) {
    const int cur = ch % ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    stepFp8<BN, 1>(acc, sA_u + (uint32_t)(cur * AB), sB_u + (uint32_t)(cur * BB));
    // (OPUS 9f1dab6 DG_LEAD: retire ch-1 with wgmma_wait<1> for +1 chunk TMA refill lead)
    const int oldCh = ch - (DG_LEAD ? 1 : 2), nxtCh = oldCh + ST;
    if (oldCh >= 0 && nxtCh < nch) {
      wgmma_wait<DG_LEAD ? 1 : 2>();
      if constexpr (NW > 1) { __syncthreads(); }
      if (tid == 0) {
        const int rslot = oldCh % ST;
        mbar_expect(bars + rslot, SB);
        tma_load_2d(sA + rslot * AB, &p.tmX, bars + rslot, nxtCh * BK, m0);
        tma_load_2d(sB + rslot * BB, &p.tmW, bars + rslot, nxtCh * BK, n0);
      }
    }
  }
  wgmma_wait<0>();
  if constexpr (NW > 1) { __syncthreads(); }

  const float alpha = p.alpha;
  const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
  if constexpr (BN == 64) {
    uint8_t* sOut = sm + wg * 8192;
    const uint32_t sO_u = smem_u32(sOut);
    uint32_t hA[8], hB[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      hA[c] = pack_h2(acc[4 * c] * alpha, acc[4 * c + 1] * alpha);
      hB[c] = pack_h2(acc[4 * c + 2] * alpha, acc[4 * c + 3] * alpha);
    }
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
      stsm_x4(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4),
              hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (wiw == 0 && lane == 0) {
      tma_store_2d(&p.tmOut, sOut, n0, m0 + wg * 64);
      asm volatile("cp.async.bulk.commit_group;\n cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    }
  } else {
    uint8_t* sOut = sm + wg * 4096;
    const uint32_t sO_u = smem_u32(sOut);
    uint32_t hA[4], hB[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      hA[c] = pack_h2(acc[4 * c] * alpha, acc[4 * c + 1] * alpha);
      hB[c] = pack_h2(acc[4 * c + 2] * alpha, acc[4 * c + 3] * alpha);
    }
#pragma unroll
    for (int c2 = 0; c2 < 2; ++c2) {
      const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
      stsm_x4(sO_u + (uint32_t)srow * 64u + ((gran ^ (uint32_t)((srow >> 1) & 3)) << 4),
              hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (wiw == 0 && lane == 0) {
      tma_store_2d(&p.tmOut, sOut, n0, m0 + wg * 64);
      asm volatile("cp.async.bulk.commit_group;\n cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    }
  }
}

// =========================================================================
// Modular device phase 2: FP8 C^T = W @ X^T (BW=64, BM=96/128/192) -> row-major [M, N]
// =========================================================================
template <int BM, int ST, bool PDL = false>
__device__ __forceinline__ void fp8CtPhase(uint8_t* sm, const CtP& p, int n0, int m0) {
  constexpr int BW = 64, BK = 128, WB = BW * BK, XB = BM * BK, SB = WB + XB;
  uint8_t* sW = sm;
  uint8_t* sX = sm + ST * WB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int nch = p.K >> 7;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(bars + s, 1); }
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sW + s * WB, &p.tmW, bars + s, s * BK, n0);
        if constexpr (!PDL) {
          if constexpr (BM <= 160) {
            tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
          } else {
            constexpr int H = BM / 2;
            tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
            tma_load_2d(sX + s * XB + H * BK, &p.tmX, bars + s, s * BK, m0 + H);
          }
        }
      }
    }
  }
  if constexpr (PDL) {
    PDL_WAIT(); PDL_TRIGGER();
    if (tid == 0) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        if (s < nch) {
          if constexpr (BM <= 160) {
            tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
          } else {
            constexpr int H = BM / 2;
            tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
            tma_load_2d(sX + s * XB + H * BK, &p.tmX, bars + s, s * BK, m0 + H);
          }
        }
      }
    }
  }
  __syncthreads();

  const uint32_t sW_u = smem_u32(sW), sX_u = smem_u32(sX);
  float acc[BM / 2];
  mbar_wait(bars + 0, 0);
  stepFp8<BM, 0>(acc, sW_u, sX_u);
  for (int ch = 1; ch < nch; ++ch) {
    const int cur = ch % ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    stepFp8<BM, 1>(acc, sW_u + (uint32_t)(cur * WB), sX_u + (uint32_t)(cur * XB));
    // (OPUS 9f1dab6 DG_LEAD: retire ch-1 with wgmma_wait<1> for +1 chunk TMA refill lead)
    const int oldCh = ch - (DG_LEAD ? 1 : 2), nxtCh = oldCh + ST;
    if (oldCh >= 0 && nxtCh < nch) {
      wgmma_wait<DG_LEAD ? 1 : 2>();
      if (tid == 0) {
        const int rslot = oldCh % ST;
        mbar_expect(bars + rslot, SB);
        tma_load_2d(sW + rslot * WB, &p.tmW, bars + rslot, nxtCh * BK, n0);
        if constexpr (BM <= 160) {
          tma_load_2d(sX + rslot * XB, &p.tmX, bars + rslot, nxtCh * BK, m0);
        } else {
          constexpr int H = BM / 2;
          tma_load_2d(sX + rslot * XB, &p.tmX, bars + rslot, nxtCh * BK, m0);
          tma_load_2d(sX + rslot * XB + H * BK, &p.tmX, bars + rslot, nxtCh * BK, m0 + H);
        }
      }
    }
  }
  wgmma_wait<0>();

  constexpr int NBLK = (BM + 63) / 64;
  const float alpha = p.alpha;
  const int mtx = lane >> 3;
  const uint32_t gran = (uint32_t)(2 * wiw + (mtx & 1));
#pragma unroll
  for (int rb = 0; rb < NBLK; ++rb) {
    const int rOff = rb * 64;
    const int rLim = (BM - rOff) < 64 ? (BM - rOff) : 64;
    const uint32_t sO_u = smem_u32(sm + rb * 8192);
    const int n16 = rLim >> 4;
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      if (c2 < n16) {
        const int g0 = (rOff >> 3) + 2 * c2;
        const uint32_t hA0 = pack_h2(acc[4 * g0] * alpha, acc[4 * g0 + 1] * alpha);
        const uint32_t hB0 = pack_h2(acc[4 * g0 + 2] * alpha, acc[4 * g0 + 3] * alpha);
        const uint32_t hA1 = pack_h2(acc[4 * (g0 + 1)] * alpha, acc[4 * (g0 + 1) + 1] * alpha);
        const uint32_t hB1 = pack_h2(acc[4 * (g0 + 1) + 2] * alpha, acc[4 * (g0 + 1) + 3] * alpha);
        const int srow = 16 * c2 + 8 * (mtx >> 1) + (lane & 7);
        stsm_x4_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), hA0, hB0, hA1, hB1);
      }
    }
    if ((rLim & 15) == 8) {
      const int g0 = (rOff >> 3) + 2 * n16;
      const uint32_t hA0 = pack_h2(acc[4 * g0] * alpha, acc[4 * g0 + 1] * alpha);
      const uint32_t hB0 = pack_h2(acc[4 * g0 + 2] * alpha, acc[4 * g0 + 3] * alpha);
      const int srow = 16 * n16 + (lane & 7);
      stsm_x2_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), hA0, hB0);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  if (wiw == 0 && lane == 0) {
#pragma unroll
    for (int rb = 0; rb < NBLK; ++rb) {
      const int rOff = rb * 64;
      const int rLim = (BM - rOff) < 64 ? (BM - rOff) : 64;
      tma_store_2d(rLim == 64 ? &p.tmOut64 : &p.tmOutTail, sm + rb * 8192, n0, m0 + rOff);
    }
    asm volatile("cp.async.bulk.commit_group;\n cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
}

// =========================================================================
// Modular device phase 3: FP16 C^T = W @ X^T (BW=64*NW, BM=64..256) -> row-major [M, N]
// =========================================================================
template <int NW, int BM, int ST>
__device__ __forceinline__ void f16CtPhase(uint8_t* sm, const CtP& p, int n0, int m0) {
  constexpr int BW = 64 * NW, BK = 64, WB = BW * BK * 2, XB = BM * BK * 2, SB = WB + XB;
  uint8_t* sW = sm;
  uint8_t* sX = sm + ST * WB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int nch = p.K / BK;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(bars + s, 1); }
    fence_barrier_init();
    // the weights first - they do not depend on the previous kernel, so a programmatic launch asks for them before its wait
#pragma unroll
    for (int s = 0; s < ST; ++s)
      if (s < nch) { mbar_expect(bars + s, SB); tma_load_2d(sW + s * WB, &p.tmW, bars + s, s * BK, n0); }
  }
  PDL_WAIT(); PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        if constexpr (BM <= 160) {
          tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
        } else {
          constexpr int H = BM / 2;
          tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
          tma_load_2d(sX + s * XB + H * BK * 2, &p.tmX, bars + s, s * BK, m0 + H);
        }
      }
    }
  }
  __syncthreads();

  const uint32_t sW_u = smem_u32(sW) + (uint32_t)(wg * 64 * BK * 2), sX_u = smem_u32(sX);
  float acc[BM / 2];
  mbar_wait(bars + 0, 0);
  stepF16<BM, 0>(acc, sW_u, sX_u);
  for (int ch = 1; ch < nch; ++ch) {
    const int cur = ch % ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    stepF16<BM, 1>(acc, sW_u + (uint32_t)(cur * WB), sX_u + (uint32_t)(cur * XB));
    // (OPUS 9f1dab6 DG_LEAD: retire ch-1 with wgmma_wait<1> for +1 chunk TMA refill lead)
    const int oldCh = ch - (DG_LEAD ? 1 : 2), nxtCh = oldCh + ST;
    if (oldCh >= 0 && nxtCh < nch) {
      wgmma_wait<DG_LEAD ? 1 : 2>();
      if constexpr (NW > 1) { __syncthreads(); }
      if (tid == 0) {
        const int rslot = oldCh % ST;
        mbar_expect(bars + rslot, SB);
        tma_load_2d(sW + rslot * WB, &p.tmW, bars + rslot, nxtCh * BK, n0);
        if constexpr (BM <= 160) {
          tma_load_2d(sX + rslot * XB, &p.tmX, bars + rslot, nxtCh * BK, m0);
        } else {
          constexpr int H = BM / 2;
          tma_load_2d(sX + rslot * XB, &p.tmX, bars + rslot, nxtCh * BK, m0);
          tma_load_2d(sX + rslot * XB + H * BK * 2, &p.tmX, bars + rslot, nxtCh * BK, m0 + H);
        }
      }
    }
  }
  wgmma_wait<0>();
  if constexpr (NW > 1) { __syncthreads(); }

  constexpr int NBLK = (BM + 63) / 64;
  constexpr int WG_OUT_BYTES = NBLK * 8192;
  uint8_t* sOutBase = sm + wg * WG_OUT_BYTES;
  const int mtx = lane >> 3;
  const uint32_t gran = (uint32_t)(2 * wiw + (mtx & 1));
#pragma unroll
  for (int rb = 0; rb < NBLK; ++rb) {
    const int rOff = rb * 64;
    const int rLim = (BM - rOff) < 64 ? (BM - rOff) : 64;
    const uint32_t sO_u = smem_u32(sOutBase + rb * 8192);
    const int n16 = rLim >> 4;
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      if (c2 < n16) {
        const int g0 = (rOff >> 3) + 2 * c2;
        const uint32_t hA0 = pack_h2(acc[4 * g0], acc[4 * g0 + 1]);
        const uint32_t hB0 = pack_h2(acc[4 * g0 + 2], acc[4 * g0 + 3]);
        const uint32_t hA1 = pack_h2(acc[4 * (g0 + 1)], acc[4 * (g0 + 1) + 1]);
        const uint32_t hB1 = pack_h2(acc[4 * (g0 + 1) + 2], acc[4 * (g0 + 1) + 3]);
        const int srow = 16 * c2 + 8 * (mtx >> 1) + (lane & 7);
        stsm_x4_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), hA0, hB0, hA1, hB1);
      }
    }
    if ((rLim & 15) == 8) {
      const int g0 = (rOff >> 3) + 2 * n16;
      const uint32_t hA0 = pack_h2(acc[4 * g0], acc[4 * g0 + 1]);
      const uint32_t hB0 = pack_h2(acc[4 * g0 + 2], acc[4 * g0 + 3]);
      const int srow = 16 * n16 + (lane & 7);
      stsm_x2_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), hA0, hB0);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  if (wiw == 0 && lane == 0) {
#pragma unroll
    for (int rb = 0; rb < NBLK; ++rb) {
      const int rOff = rb * 64;
      const int rLim = (BM - rOff) < 64 ? (BM - rOff) : 64;
      tma_store_2d(rLim == 64 ? &p.tmOut64 : &p.tmOutTail, sOutBase + rb * 8192, n0 + wg * 64, m0 + rOff);
    }
    asm volatile("cp.async.bulk.commit_group;\n cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
}
#endif

template <int NW, int BN, int ST, int CTA_SM>
__global__ void __launch_bounds__(128 * NW, CTA_SM)
fp8TileK(const __grid_constant__ Fp8P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int BM = 64 * NW;
  const int mTiles = (p.M + BM - 1) / BM;
  const int mt = blockIdx.x % mTiles, nt = blockIdx.x / mTiles;
  fp8TilePhase<NW, BN, ST>(sm, p, mt * BM, nt * BN);
#endif
}

template <int BM, int ST, bool PDL = false>
__global__ void __launch_bounds__(128, 1)
fp8CtK(const __grid_constant__ CtP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t sm[];
  fp8CtPhase<BM, ST, PDL>(sm, p, blockIdx.x * 64, blockIdx.y * BM);
#endif
}

template <int NW, int BM, int ST, int CTA_SM>
__global__ void __launch_bounds__(128 * NW, CTA_SM)
f16CtK(const __grid_constant__ CtP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t sm[];
  f16CtPhase<NW, BM, ST>(sm, p, blockIdx.x * (64 * NW), blockIdx.y * BM);
#endif
}

// Warp-specialized 3-MMA-WG + 1-Producer-Warp FP8 CtK with PDL weight preload and early PDL_TRIGGER:
// Zero C7518, zero spills; extends FP8 hand outProj/downProj to 522 tokens (BM=104 -> 104 CTAs = 1 wave on 114 SMs)
// and chains under PDL with downstream gatedAddAdaLnSamplesK (AF3_FP8_WS=0/1/2).
template <int NW, int BM, int ST>
__global__ void __launch_bounds__(128 * NW + 32, 1)
fp8WsCtK(const __grid_constant__ CtP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BW = 64 * NW, BK = 128, WB = BW * BK, XB = BM * BK, SB = WB + XB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sW = sm;
  uint8_t* sX = sm + ST * WB;
  uint64_t* fullB = reinterpret_cast<uint64_t*>(sm + ST * SB);
  uint64_t* emptyB = fullB + ST;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int n0 = (int)blockIdx.x * BW, m0 = (int)blockIdx.y * BM;
  const int nch = p.K / BK, pre = nch < ST ? nch : ST;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(fullB + s, 1); mbar_init(emptyB + s, NW); }
    for (int s = 0; s < pre; ++s) { mbar_expect(fullB + s, SB); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == NW) {
    if (lane == 0) {
      // Preload constant weights before PDL_WAIT
      for (int s = 0; s < pre; ++s) { tma_load_2d(sW + s * WB, &p.tmW, fullB + s, s * BK, n0); }
    }
    PDL_WAIT(); PDL_TRIGGER();
    if (lane == 0) {
      for (int s = 0; s < pre; ++s) { tma_load_2d(sX + s * XB, &p.tmX, fullB + s, s * BK, m0); }
      for (int ch = ST; ch < nch; ++ch) {
        const int slot = ch % ST, ph = ((ch - ST) / ST) & 1;
        mbar_wait(emptyB + slot, ph);
        mbar_expect(fullB + slot, SB);
        tma_load_2d(sW + slot * WB, &p.tmW, fullB + slot, ch * BK, n0);
        tma_load_2d(sX + slot * XB, &p.tmX, fullB + slot, ch * BK, m0);
      }
    }
    return;
  }

  const uint32_t sW_u = smem_u32(sW) + (uint32_t)(wg * 64 * BK), sX_u = smem_u32(sX);
  float acc[BM / 2];
  PDL_WAIT();
  mbar_wait(fullB + 0, 0);
  stepFp8<BM, 0>(acc, sW_u, sX_u);
  for (int ch = 1; ch < nch; ++ch) {
    const int cur = ch % ST;
    mbar_wait(fullB + cur, (ch / ST) & 1);
    stepFp8<BM, 1>(acc, sW_u + (uint32_t)(cur * WB), sX_u + (uint32_t)(cur * XB));
    const int oldCh = ch - 2;
    if (oldCh >= 0 && oldCh + ST < nch) {
      wgmma_wait<2>();
      if (wiw == 0 && lane == 0) mbar_arrive_cta(emptyB + (oldCh % ST));
    }
  }
  wgmma_wait<0>();
  asm volatile("bar.sync 1, %0;\n" :: "n"(128 * NW) : "memory");

  constexpr int NBLK = (BM + 63) / 64;
  uint8_t* sOutBase = sm + wg * (NBLK * 8192);
  const int mtx = lane >> 3;
  const uint32_t gran = (uint32_t)(2 * wiw + (mtx & 1));
  const float al = p.alpha;
#pragma unroll
  for (int rb = 0; rb < NBLK; ++rb) {
    const int rOff = rb * 64, rLim = (BM - rOff) < 64 ? (BM - rOff) : 64, n16 = rLim >> 4;
    const uint32_t sO_u = smem_u32(sOutBase + rb * 8192);
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      if (c2 < n16) {
        const int g0 = (rOff >> 3) + 2 * c2;
        const uint32_t hA0 = pack_h2(acc[4 * g0] * al, acc[4 * g0 + 1] * al);
        const uint32_t hB0 = pack_h2(acc[4 * g0 + 2] * al, acc[4 * g0 + 3] * al);
        const uint32_t hA1 = pack_h2(acc[4 * (g0 + 1)] * al, acc[4 * (g0 + 1) + 1] * al);
        const uint32_t hB1 = pack_h2(acc[4 * (g0 + 1) + 2] * al, acc[4 * (g0 + 1) + 3] * al);
        const int srow = 16 * c2 + 8 * (mtx >> 1) + (lane & 7);
        stsm_x4_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), hA0, hB0, hA1, hB1);
      }
    }
    if ((rLim & 15) == 8) {
      const int g0 = (rOff >> 3) + 2 * n16;
      const uint32_t hA0 = pack_h2(acc[4 * g0] * al, acc[4 * g0 + 1] * al);
      const uint32_t hB0 = pack_h2(acc[4 * g0 + 2] * al, acc[4 * g0 + 3] * al);
      const int srow = 16 * n16 + (lane & 7);
      stsm_x2_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), hA0, hB0);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync 1, %0;\n" :: "n"(128 * NW) : "memory");
  if (wiw == 0 && lane == 0) {
#pragma unroll
    for (int rb = 0; rb < NBLK; ++rb) {
      const int rOff = rb * 64, rLim = (BM - rOff) < 64 ? (BM - rOff) : 64;
      tma_store_2d(rLim == 64 ? &p.tmOut64 : &p.tmOutTail, sOutBase + rb * 8192, n0 + wg * 64, m0 + rOff);
    }
    asm volatile("cp.async.bulk.commit_group;\n cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
#endif
}

// Zero-producer-warp NW-WG FP8 CtK (114-CTA exact 2-WG tiles: <2,72,6> at 261 tok, <2,144,6> at 522 tok):
// Preloads constant weights before PDL_WAIT(); at K=768 (nch==ST==6) all 6 panels fit in SMEM with ZERO K-loop barriers.
template <int NW, int BM, int ST, bool PDL = true>
__global__ void __launch_bounds__(128 * NW, 1)
fp8NoPwCtK(const __grid_constant__ CtP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BW = 64 * NW, BK = 128, WB = BW * BK, XB = BM * BK, SB = WB + XB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sW = sm;
  uint8_t* sX = sm + ST * WB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int n0 = (int)blockIdx.x * BW, m0 = (int)blockIdx.y * BM;
  const int nch = p.K >> 7;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(bars + s, 1); }
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sW + s * WB, &p.tmW, bars + s, s * BK, n0);
        if constexpr (!PDL) {
          tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
        }
      }
    }
  }
  if constexpr (PDL) {
    PDL_WAIT(); PDL_TRIGGER();
    if (tid == 0) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        if (s < nch) { tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0); }
      }
    }
  }
  __syncthreads();

  const uint32_t sW_u = smem_u32(sW) + (uint32_t)(wg * 64 * BK), sX_u = smem_u32(sX);
  float acc[BM / 2];
  mbar_wait(bars + 0, 0);
  stepFp8<BM, 0>(acc, sW_u, sX_u);
  for (int ch = 1; ch < nch; ++ch) {
    const int cur = ch % ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    stepFp8<BM, 1>(acc, sW_u + (uint32_t)(cur * WB), sX_u + (uint32_t)(cur * XB));
    // (OPUS 9f1dab6 DG_LEAD: retire ch-1 with wgmma_wait<1> for +1 chunk TMA refill lead)
    const int oldCh = ch - (DG_LEAD ? 1 : 2), nxtCh = oldCh + ST;
    if (oldCh >= 0 && nxtCh < nch) {
      wgmma_wait<DG_LEAD ? 1 : 2>();
      if constexpr (NW > 1) { __syncthreads(); }
      if (tid == 0) {
        const int rslot = oldCh % ST;
        mbar_expect(bars + rslot, SB);
        tma_load_2d(sW + rslot * WB, &p.tmW, bars + rslot, nxtCh * BK, n0);
        tma_load_2d(sX + rslot * XB, &p.tmX, bars + rslot, nxtCh * BK, m0);
      }
    }
  }
  wgmma_wait<0>();
  if constexpr (NW > 1) { __syncthreads(); }

  constexpr int NBLK = (BM + 63) / 64;
  uint8_t* sOutBase = sm + wg * (NBLK * 8192);
  const int mtx = lane >> 3;
  const uint32_t gran = (uint32_t)(2 * wiw + (mtx & 1));
  const float al = p.alpha;
#pragma unroll
  for (int rb = 0; rb < NBLK; ++rb) {
    const int rOff = rb * 64, rLim = (BM - rOff) < 64 ? (BM - rOff) : 64, n16 = rLim >> 4;
    const uint32_t sO_u = smem_u32(sOutBase + rb * 8192);
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      if (c2 < n16) {
        const int g0 = (rOff >> 3) + 2 * c2;
        const uint32_t hA0 = pack_h2(acc[4 * g0] * al, acc[4 * g0 + 1] * al);
        const uint32_t hB0 = pack_h2(acc[4 * g0 + 2] * al, acc[4 * g0 + 3] * al);
        const uint32_t hA1 = pack_h2(acc[4 * (g0 + 1)] * al, acc[4 * (g0 + 1) + 1] * al);
        const uint32_t hB1 = pack_h2(acc[4 * (g0 + 1) + 2] * al, acc[4 * (g0 + 1) + 3] * al);
        const int srow = 16 * c2 + 8 * (mtx >> 1) + (lane & 7);
        stsm_x4_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), hA0, hB0, hA1, hB1);
      }
    }
    if ((rLim & 15) == 8) {
      const int g0 = (rOff >> 3) + 2 * n16;
      const uint32_t hA0 = pack_h2(acc[4 * g0] * al, acc[4 * g0 + 1] * al);
      const uint32_t hB0 = pack_h2(acc[4 * g0 + 2] * al, acc[4 * g0 + 3] * al);
      const int srow = 16 * n16 + (lane & 7);
      stsm_x2_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), hA0, hB0);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  if (wiw == 0 && lane == 0) {
#pragma unroll
    for (int rb = 0; rb < NBLK; ++rb) {
      const int rOff = rb * 64, rLim = (BM - rOff) < 64 ? (BM - rOff) : 64;
      tma_store_2d(rLim == 64 ? &p.tmOut64 : &p.tmOutTail, sOutBase + rb * 8192, n0 + wg * 64, m0 + rOff);
    }
    asm volatile("cp.async.bulk.commit_group;\n cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
#endif
}

// Warp-specialized NW-MMA-WG + 1-Producer-Warp FP16 CtK with PDL weight preload and early PDL_TRIGGER:
// Eliminates K-loop __syncthreads() across compute WGs, zero spills, zero C751x, supports optional output scale.
template <int NW, int BM, int ST, bool SCALE = false>
__global__ void __launch_bounds__(128 * NW + 32, 1)
f16WsCtK(const __grid_constant__ CtP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BW = 64 * NW, BK = 64, WB = BW * BK * 2, XB = BM * BK * 2, SB = WB + XB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sW = sm;
  uint8_t* sX = sm + ST * WB;
  uint64_t* fullB = reinterpret_cast<uint64_t*>(sm + ST * SB);
  uint64_t* emptyB = fullB + ST;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int n0 = (int)blockIdx.x * BW, m0 = (int)blockIdx.y * BM;
  const int nch = p.K / BK, pre = nch < ST ? nch : ST;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(fullB + s, 1); mbar_init(emptyB + s, NW); }
    for (int s = 0; s < pre; ++s) { mbar_expect(fullB + s, SB); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == NW) {
    if (lane == 0) {
      for (int s = 0; s < pre; ++s) { tma_load_2d(sW + s * WB, &p.tmW, fullB + s, s * BK, n0); }
    }
    PDL_WAIT(); PDL_TRIGGER();
    if (lane == 0) {
      for (int s = 0; s < pre; ++s) {
        if constexpr (BM <= 160) {
          tma_load_2d(sX + s * XB, &p.tmX, fullB + s, s * BK, m0);
        } else {
          constexpr int H = BM / 2;
          tma_load_2d(sX + s * XB, &p.tmX, fullB + s, s * BK, m0);
          tma_load_2d(sX + s * XB + H * BK * 2, &p.tmX, fullB + s, s * BK, m0 + H);
        }
      }
      for (int ch = ST; ch < nch; ++ch) {
        const int slot = ch % ST, ph = ((ch - ST) / ST) & 1;
        mbar_wait(emptyB + slot, ph);
        mbar_expect(fullB + slot, SB);
        tma_load_2d(sW + slot * WB, &p.tmW, fullB + slot, ch * BK, n0);
        if constexpr (BM <= 160) {
          tma_load_2d(sX + slot * XB, &p.tmX, fullB + slot, ch * BK, m0);
        } else {
          constexpr int H = BM / 2;
          tma_load_2d(sX + slot * XB, &p.tmX, fullB + slot, ch * BK, m0);
          tma_load_2d(sX + slot * XB + H * BK * 2, &p.tmX, fullB + slot, ch * BK, m0 + H);
        }
      }
    }
    return;
  }

  const uint32_t sW_u = smem_u32(sW) + (uint32_t)(wg * 64 * BK * 2), sX_u = smem_u32(sX);
  float acc[BM / 2];
  PDL_WAIT();
  mbar_wait(fullB + 0, 0);
  stepF16<BM, 0>(acc, sW_u, sX_u);
  for (int ch = 1; ch < nch; ++ch) {
    const int cur = ch % ST;
    mbar_wait(fullB + cur, (ch / ST) & 1);
    stepF16<BM, 1>(acc, sW_u + (uint32_t)(cur * WB), sX_u + (uint32_t)(cur * XB));
    const int oldCh = ch - 2;
    if (oldCh >= 0 && oldCh + ST < nch) {
      wgmma_wait<2>();
      if (wiw == 0 && lane == 0) { mbar_arrive_cta(emptyB + (oldCh % ST)); }
    }
  }
  wgmma_wait<0>();
  asm volatile("bar.sync 1, %0;\n" :: "n"(128 * NW) : "memory");

  constexpr int NBLK = (BM + 63) / 64;
  uint8_t* sOutBase = sm + wg * (NBLK * 8192);
  const int mtx = lane >> 3;
  const uint32_t gran = (uint32_t)(2 * wiw + (mtx & 1));
  const float al = p.alpha;
#pragma unroll
  for (int rb = 0; rb < NBLK; ++rb) {
    const int rOff = rb * 64, rLim = (BM - rOff) < 64 ? (BM - rOff) : 64, n16 = rLim >> 4;
    const uint32_t sO_u = smem_u32(sOutBase + rb * 8192);
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      if (c2 < n16) {
        const int g0 = (rOff >> 3) + 2 * c2;
        uint32_t hA0, hB0, hA1, hB1;
        if constexpr (SCALE) {
          hA0 = pack_h2(acc[4 * g0] * al, acc[4 * g0 + 1] * al);
          hB0 = pack_h2(acc[4 * g0 + 2] * al, acc[4 * g0 + 3] * al);
          hA1 = pack_h2(acc[4 * (g0 + 1)] * al, acc[4 * (g0 + 1) + 1] * al);
          hB1 = pack_h2(acc[4 * (g0 + 1) + 2] * al, acc[4 * (g0 + 1) + 3] * al);
        } else {
          hA0 = pack_h2(acc[4 * g0], acc[4 * g0 + 1]);
          hB0 = pack_h2(acc[4 * g0 + 2], acc[4 * g0 + 3]);
          hA1 = pack_h2(acc[4 * (g0 + 1)], acc[4 * (g0 + 1) + 1]);
          hB1 = pack_h2(acc[4 * (g0 + 1) + 2], acc[4 * (g0 + 1) + 3]);
        }
        const int srow = 16 * c2 + 8 * (mtx >> 1) + (lane & 7);
        stsm_x4_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), hA0, hB0, hA1, hB1);
      }
    }
    if ((rLim & 15) == 8) {
      const int g0 = (rOff >> 3) + 2 * n16;
      uint32_t hA0, hB0;
      if constexpr (SCALE) {
        hA0 = pack_h2(acc[4 * g0] * al, acc[4 * g0 + 1] * al);
        hB0 = pack_h2(acc[4 * g0 + 2] * al, acc[4 * g0 + 3] * al);
      } else {
        hA0 = pack_h2(acc[4 * g0], acc[4 * g0 + 1]);
        hB0 = pack_h2(acc[4 * g0 + 2], acc[4 * g0 + 3]);
      }
      const int srow = 16 * n16 + (lane & 7);
      stsm_x2_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), hA0, hB0);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync 1, %0;\n" :: "n"(128 * NW) : "memory");
  if (wiw == 0 && lane == 0) {
#pragma unroll
    for (int rb = 0; rb < NBLK; ++rb) {
      const int rOff = rb * 64, rLim = (BM - rOff) < 64 ? (BM - rOff) : 64;
      tma_store_2d(rLim == 64 ? &p.tmOut64 : &p.tmOutTail, sOutBase + rb * 8192, n0 + wg * 64, m0 + rOff);
    }
    asm volatile("cp.async.bulk.commit_group;\n cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
#endif
}

inline void makeMap2D(CUtensorMap* m, CUtensorMapDataType dt, const void* ptr,
                      int cols, int rows, size_t rowBytes, int boxC, int boxR,
                      CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_128B,
                      CUtensorMapL2promotion l2 = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  cuuint64_t strides[1] = { (cuuint64_t)rowBytes };
  cuuint32_t box[2] = { (cuuint32_t)boxC, (cuuint32_t)boxR };
  cuuint32_t elem[2] = { 1, 1 };
  CUresult r = tc5a::encoder()(m, dt, 2, const_cast<void*>(ptr), dims, strides, box, elem,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
                               l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "dgemm90: cuTensorMapEncodeTiled err %d (box %dx%d)\n", (int)r, boxC, boxR); lfExit(1); }
}

inline int stageMask() {
  static const int m = [] {
    if (!hopperKernels()) return 0;
    if (const char* e = getenv("AF3_DGEMM90"); e && !atoi(e)) return 0;
    if (const char* e = getenv("AF3_DGEMM90_MASK")) return atoi(e);
    return 15;
  }();
  return m;
}

template <int NW, int BN, int ST, int CTA_SM>
inline void launchFp8Tile(const uint8_t* x8, const uint8_t* w8, half* out, int M, int N, int K, float alpha) {
  constexpr int BM = 64 * NW, BK = 128;
  constexpr int smem = ST * (BM + BN) * BK + 128;
  static bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(fp8TileK<NW, BN, ST, CTA_SM>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  Fp8P p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, M, (size_t)K, BK, BM);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, K, N, (size_t)K, BK, BN);
  makeMap2D(&p.tmOut, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, BN, 64,
            BN == 32 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B);
  p.M = M; p.K = K; p.alpha = alpha;
  const unsigned grid = (unsigned)(((M + BM - 1) / BM) * (N / BN));
  fp8TileK<NW, BN, ST, CTA_SM><<<grid, 128 * NW, smem, STREAM>>>(p);
}

template <int BM, int ST, bool PDL = false>
inline void launchFp8Ct(const uint8_t* x8, const uint8_t* w8, half* out, int M, int N, int K, float alpha) {
  constexpr int BW = 64, BK = 128;
  constexpr int smem = ST * (BW + BM) * BK + 128;
  static LF_TLS bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(fp8CtK<BM, ST, PDL>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  const int boxX = (BM <= 160) ? BM : (BM / 2);
  const int tailR = (BM % 64) ? (BM % 64) : 64;
  CtP p{};
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, K, N, (size_t)K, BK, BW,
            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, M, (size_t)K, BK, boxX,
            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  makeMap2D(&p.tmOut64, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, 64);
  makeMap2D(&p.tmOutTail, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, tailR);
  p.M = M; p.N = N; p.K = K; p.alpha = alpha;
  dim3 gr((unsigned)(N / BW), (unsigned)((M + BM - 1) / BM));
  if constexpr (PDL) {
    pdlLaunch(fp8CtK<BM, ST, true>, gr, dim3(128), smem, p);
  } else {
    fp8CtK<BM, ST, false><<<gr, 128, smem, STREAM>>>(p);
  }
}

template <int NW, int BM, int ST, bool SCALE = false>
inline void launchF16Ws(const half* x, const half* wKMajor, half* out, int M, int N, int K, float alpha = 1.f) {
  constexpr int BW = 64 * NW, BK = 64;
  constexpr int smem = ST * (BW + BM) * BK * 2 + 256;
  static LF_TLS bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(f16WsCtK<NW, BM, ST, SCALE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  const int boxX = (BM <= 160) ? BM : (BM / 2);
  const int tailR = (BM % 64) ? (BM % 64) : 64;
  CtP p{};
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajor, K, N, (size_t)K * 2, BK, BW,
            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, boxX,
            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  makeMap2D(&p.tmOut64, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, 64);
  makeMap2D(&p.tmOutTail, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, tailR);
  p.M = M; p.N = N; p.K = K; p.alpha = alpha;
  dim3 gr((unsigned)(N / BW), (unsigned)((M + BM - 1) / BM));
  pdlLaunch(f16WsCtK<NW, BM, ST, SCALE>, gr, dim3(128 * NW + 32), smem, p);
}

inline int f16WsMask() {
  static const int m = getenv("AF3_F16_WS") ? atoi(getenv("AF3_F16_WS")) : 10;
  return m;
}

template <int NW, int BM, int ST, int CTA_SM>
inline void launchF16Ct(const half* x, const half* wKMajor, half* out, int M, int N, int K) {
  constexpr int BW = 64 * NW, BK = 64;
  constexpr int smem = ST * (BW + BM) * BK * 2 + 128;
  static bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(f16CtK<NW, BM, ST, CTA_SM>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  const int boxX = (BM <= 160) ? BM : (BM / 2);
  const int tailR = (BM % 64) ? (BM % 64) : 64;
  CtP p{};
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajor, K, N, (size_t)K * 2, BK, BW);
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, boxX);
  makeMap2D(&p.tmOut64, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, 64);
  makeMap2D(&p.tmOutTail, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, tailR);
  p.M = M; p.N = N; p.K = K; p.alpha = 1.f;
  dim3 gr((unsigned)(N / BW), (unsigned)((M + BM - 1) / BM));
  pdlLaunch(f16CtK<NW, BM, ST, CTA_SM>, gr, dim3(128 * NW), smem, p);
}

template <int NW, int BM, int ST>
inline void launchFp8Ws(const uint8_t* x8, const uint8_t* w8, half* out, int M, int N, int K, float alpha) {
  constexpr int BW = 64 * NW, BK = 128;
  constexpr int smem = ST * (BW + BM) * BK + 256;
  static LF_TLS bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(fp8WsCtK<NW, BM, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  const int tailR = (BM % 64) ? (BM % 64) : 64;
  CtP p{};
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, K, N, (size_t)K, BK, BW);
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, M, (size_t)K, BK, BM);
  makeMap2D(&p.tmOut64, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, 64);
  makeMap2D(&p.tmOutTail, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, tailR);
  p.M = M; p.N = N; p.K = K; p.alpha = alpha;
  dim3 gr((unsigned)(N / BW), (unsigned)((M + BM - 1) / BM));
  static const bool pdl8 = !(getenv("AF3_PDL8") && !atoi(getenv("AF3_PDL8")));
  if (pdl8) pdlLaunch(fp8WsCtK<NW, BM, ST>, gr, dim3(128 * NW + 32), smem, p);
  else fp8WsCtK<NW, BM, ST><<<gr, 128 * NW + 32, smem, STREAM>>>(p);
}

template <int NW, int BM, int ST, bool PDL = true>
inline void launchFp8NoPw(const uint8_t* x8, const uint8_t* w8, half* out, int M, int N, int K, float alpha) {
  constexpr int BW = 64 * NW, BK = 128;
  constexpr int smem = ST * (BW + BM) * BK + 256;
  static LF_TLS bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(fp8NoPwCtK<NW, BM, ST, PDL>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  const int tailR = (BM % 64) ? (BM % 64) : 64;
  CtP p{};
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, K, N, (size_t)K, BK, BW,
            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, M, (size_t)K, BK, BM,
            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  makeMap2D(&p.tmOut64, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, 64);
  makeMap2D(&p.tmOutTail, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, tailR);
  p.M = M; p.N = N; p.K = K; p.alpha = alpha;
  dim3 gr((unsigned)(N / BW), (unsigned)((M + BM - 1) / BM));
  static const bool pdl8 = !(getenv("AF3_PDL8") && !atoi(getenv("AF3_PDL8")));
  if constexpr (PDL) {
    if (pdl8) pdlLaunch(fp8NoPwCtK<NW, BM, ST, true>, gr, dim3(128 * NW), smem, p);
    else      fp8NoPwCtK<NW, BM, ST, true><<<gr, 128 * NW, smem, STREAM>>>(p);
  } else {
    fp8NoPwCtK<NW, BM, ST, false><<<gr, 128 * NW, smem, STREAM>>>(p);
  }
}

inline int fp8WsMode() {
  static const int m = getenv("AF3_FP8_WS") ? atoi(getenv("AF3_FP8_WS")) : 2;
  return m;
}
inline bool fp8Exact114() {
  static const bool on = !(getenv("AF3_FP8_114") && !atoi(getenv("AF3_FP8_114")));
  return on;
}

// --- Stage 1: FP8 outProj (M x 768 @ 768 x 768^T -> f16[M, 768]) ---
inline bool useFp8Out(int M, int K, int N) {
  const int lim = fp8WsMode() >= 1 ? 2736 : 1536;
  return fp8TriHopper() && (stageMask() & 1) && K == 768 && N == 768 && M >= 64 && M <= lim;
}
inline void runFp8Out(const uint8_t* x8, const uint8_t* w8, half* out, int M, float alpha, bool wsSmall = true) {
  if (M <= 128)       launchFp8Tile<1, 32, 6, 2>(x8, w8, out, M, 768, 768, alpha);
  else if (M <= 512)  launchFp8Tile<1, 64, 6, 2>(x8, w8, out, M, 768, 768, alpha);
  else if (M <= 1024) launchFp8Tile<2, 64, 6, 1>(x8, w8, out, M, 768, 768, alpha);
  else if (M <= 1368 && wsSmall && fp8Exact114()) {
    launchFp8NoPw<2, 72, 6, true>(x8, w8, out, M, 768, 768, alpha);
  } else if (M <= 1536) {
    if (wsSmall && fp8WsMode() >= 2) launchFp8Ws<3, 56, 6>(x8, w8, out, M, 768, 768, alpha);
    else                             launchFp8Ct<192, 6, false>(x8, w8, out, M, 768, 768, alpha);
  } else {
    launchFp8Ws<3, 104, 6>(x8, w8, out, M, 768, 768, alpha);
  }
}

// --- Stage 2: FP8 downProj (M x 1536 @ 768 x 1536^T -> f16[M, 768]) ---
inline bool useFp8Down(int M, int K, int N) {
  const int lim = fp8WsMode() >= 1 ? 2736 : 1536;
  return fp8TriHopper() && (stageMask() & 2) && K == 1536 && N == 768 && M >= 192 && M <= lim;
}
inline void runFp8Down(const uint8_t* x8, const uint8_t* w8, half* out, int M, float alpha) {
  static const bool pdlCt8 = !(getenv("AF3_PDL8_CT") && !atoi(getenv("AF3_PDL8_CT")));
  if (M <= 512)       launchFp8Tile<1, 64, 12, 1>(x8, w8, out, M, 768, 1536, alpha);
  else if (M <= 768)  launchFp8Ct<96, 9, false>(x8, w8, out, M, 768, 1536, alpha);
  else if (M <= 1024) launchFp8Ct<128, 8, false>(x8, w8, out, M, 768, 1536, alpha);
  else if (M <= 1368 && fp8Exact114()) {
    if (pdlCt8) launchFp8Ct<152, 6, true>(x8, w8, out, M, 768, 1536, alpha);
    else        launchFp8Ct<152, 6, false>(x8, w8, out, M, 768, 1536, alpha);
  } else if (M <= 1536) {
    if (pdlCt8) launchFp8Ct<192, 6, true>(x8, w8, out, M, 768, 1536, alpha);
    else        launchFp8Ct<192, 6, false>(x8, w8, out, M, 768, 1536, alpha);
  } else {
    launchFp8Ws<3, 104, 6>(x8, w8, out, M, 768, 1536, alpha);
  }
}

// --- Stage 3: FP16 q/k/v/g (M x 768 @ 3072 x 768^T -> f16[M, 3072]) ---
inline bool useF16Qkv(int M, int K, int N) {
  return (stageMask() & 4) && K == 768 && N == 3072 && M >= 64 && M <= 1024;
}
inline void runF16Qkv(const half* x, const half* wKMajor, half* out, int M) {
  if (M <= 128)       launchF16Ct<1,  64, 12, 1>(x, wKMajor, out, M, 3072, 768);
  else if (M <= 208)  launchF16Ct<1, 104,  9, 1>(x, wKMajor, out, M, 3072, 768);
  else if (M <= 272)  launchF16Ct<1, 136,  8, 1>(x, wKMajor, out, M, 3072, 768);
  else if (M <= 384)  launchF16Ct<2,  96,  7, 1>(x, wKMajor, out, M, 3072, 768);
  else if (M <= 512)  launchF16Ct<2, 128,  6, 1>(x, wKMajor, out, M, 3072, 768);
  else if (M <= 768)  launchF16Ct<2, 192,  5, 1>(x, wKMajor, out, M, 3072, 768);
  else                launchF16Ct<2, 256,  4, 1>(x, wKMajor, out, M, 3072, 768);
}

inline bool useF16QkvChai(int M, int K, int N) {
  return hopperKernels() && (stageMask() & 4) && (f16WsMask() & 8) && K == 768 && N == 2304 && M > 1216 && M <= 1344;
}
inline void runF16QkvChai(const half* x, const half* wKMajor, half* out, int M) {
  launchF16Ws<2, 224, 4, false>(x, wKMajor, out, M, 2304, 768);
}

// --- Stage 4: FP16 outProj (M x 768 @ 768 x 768^T -> f16[M, 768], ESMFold2 & AF3 --no-fp8) ---
inline bool useF16Out(int M, int K, int N, bool scaled = false) {
  if (!(stageMask() & 8) || K != 768 || N != 768) return false;
  if (scaled) return (M > 1216 && M <= 1368) && ((f16WsMask() & 2) != 0);
  return (M >= 160 && M <= 512) || (M > 768 && M <= 1536);
}
inline const bool OUT152 = !(getenv("AF3_OUT152") && !atoi(getenv("AF3_OUT152")));
inline void runF16Out(const half* x, const half* wKMajor, half* out, int M, float alpha = 1.f) {
  if (alpha != 1.f) {
    launchF16Ws<1, 152, 5, true>(x, wKMajor, out, M, 768, 768, alpha);
    return;
  }
  if (M <= 512)       launchF16Ct<1,  64, 12, 1>(x, wKMajor, out, M, 768, 768);
  else if (M <= 1024) launchF16Ct<1, 128,  6, 1>(x, wKMajor, out, M, 768, 768);
  else if (M > 1216 && M <= 1368 && OUT152) launchF16Ct<1, 152,  5, 1>(x, wKMajor, out, M, 768, 768);   // (9 row tiles: 108 CTAs, one wave)
  else                launchF16Ct<1, 192,  5, 1>(x, wKMajor, out, M, 768, 768);
}

} // namespace dgemm90
