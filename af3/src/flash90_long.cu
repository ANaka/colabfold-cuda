#include <cuda_fp16.h>
#include <cstdint>
static __device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
static __device__ __forceinline__ uint32_t asU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
static __device__ __forceinline__ uint32_t pack2(float a, float b) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a)); return r;
}
static __device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
  uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
static __device__ __forceinline__ void ldsm4x(uint32_t (&d)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}
// Separate translation unit for long-sequence (n > 640) Hopper triangle attention kernels:
//   - streamRows16 (1Q / 2Q rolled 0-spill, NST=3/4, ROW_HEADS=true/false, PEAKS=true)
//   - streamRows8  (1Q / 2Q, PREFIX=0/16/20, ROW_HEADS=true/false)
//   - balancedQueries / longBias (769..896 including H100A 9fc9478c E8 + 966e2dd1 half WRAP13)
//   - keepKV (705..768 half, 961..1024 E8)
#include "flash90_kern.cuh"
#include "flash90_long.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace fl90 {

template <class K>
static void setSmemOnce(K kernel, bool& ready, size_t bytes) {
  if (!ready) {
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    if (e != cudaSuccess) { fprintf(stderr, "flash90_long smem %zu failed: %s\n", bytes, cudaGetErrorString(e)); exit(1); }
    ready = true;
  }
}

template <class K>
static void launchPdl(K kernel, dim3 grid, dim3 block, size_t smem, const Params& p, cudaStream_t stream, bool usePdl) {
  if (usePdl) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute a[1]{};
    a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = a; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, p);
    if (e != cudaSuccess) { fprintf(stderr, "flash90_long pdl launch failed: %s\n", cudaGetErrorString(e)); exit(1); }
  } else {
    kernel<<<grid, block, smem, stream>>>(p);
  }
}

template <int NST, bool QQ, bool RH, int LAST>
static void runS16(const Params& p, int sms, cudaStream_t stream, bool usePdl) {
  using Layout = RBLay<4, NST, 32, false, QQ, false, false, false, 8, 0, true>;
  static_assert(Layout::BYTES <= 232448, "flash90_long streamRows16 smem");
  auto kernel = flash90K<4, NST, half, 1, 32, false, QQ, false, false, false, false, LAST < BK, 8, RH, 0, LAST, true, false, false, false, false, true>;
  static thread_local bool ready = false;
  setSmemOnce(kernel, ready, Layout::BYTES);
  launchPdl(kernel, dim3((unsigned)std::min(p.items, sms)), dim3(Layout::THREADS), Layout::BYTES, p, stream, usePdl);
}

void launchStreamRows16TU(const Params& p, int sms, int last, bool useQq, bool rowHeads, int nst,
                          cudaStream_t stream, bool usePdl) {
  auto goLast = [&](auto nstTag, auto qqTag, auto rhTag) {
    constexpr int NST = decltype(nstTag)::value;
    constexpr bool QQ = decltype(qqTag)::value, RH = decltype(rhTag)::value;
    if (last <= 16)      runS16<NST, QQ, RH, 16>(p, sms, stream, usePdl);
    else if (last <= 32) runS16<NST, QQ, RH, 32>(p, sms, stream, usePdl);
    else if (last <= 48) runS16<NST, QQ, RH, 48>(p, sms, stream, usePdl);
    else                 runS16<NST, QQ, RH, BK>(p, sms, stream, usePdl);
  };
  auto goRh = [&](auto nstTag, auto qqTag) {
    if (rowHeads) goLast(nstTag, qqTag, std::true_type{});
    else          goLast(nstTag, qqTag, std::false_type{});
  };
  if (useQq) {
    if (nst == 3) goRh(std::integral_constant<int, 3>{}, std::true_type{});
    else          goRh(std::integral_constant<int, 4>{}, std::true_type{});
  } else {
    if (nst == 3) goRh(std::integral_constant<int, 3>{}, std::false_type{});
    else          goRh(std::integral_constant<int, 4>{}, std::false_type{});
  }
}

template <int PREFIX, bool QQ, bool RH, int LAST>
static void runS8(const Params& p, int sms, cudaStream_t stream, bool usePdl) {
  constexpr int stages = PREFIX ? 6 : 5;
  constexpr int cap = PREFIX ? PREFIX : 8;
  using Layout = RBLay<4, stages, 32, true, QQ, true, false, false, cap, 0, false, false, false, false, 2, LAST>;
  static_assert(Layout::BYTES <= 232448, "flash90_long streamRows8 smem");
  constexpr bool usePeaks = QQ || (LAST == 32 || LAST == 48);
  auto kernel = flash90K<4, stages, half, 1, 32, true, QQ, true, false, false, false, LAST < BK, cap, RH, 0, LAST, false, false, false, false, false, usePeaks, 0>;
  static thread_local bool ready = false;
  setSmemOnce(kernel, ready, Layout::BYTES);
  launchPdl(kernel, dim3((unsigned)std::min(p.items, sms)), dim3(Layout::THREADS), Layout::BYTES, p, stream, usePdl);
}

void launchStreamRows8TU(const Params& p, int sms, int last, int prefix, bool useQq, bool rowHeads,
                         cudaStream_t stream, bool usePdl) {
  auto goLast = [&](auto pTag, auto qqTag, auto rhTag) {
    constexpr int PF = decltype(pTag)::value;
    constexpr bool QQ = decltype(qqTag)::value, RH = decltype(rhTag)::value;
    if (last <= 16)      runS8<PF, QQ, RH, 16>(p, sms, stream, usePdl);
    else if (last <= 32) runS8<PF, QQ, RH, 32>(p, sms, stream, usePdl);
    else if (last <= 48) runS8<PF, QQ, RH, 48>(p, sms, stream, usePdl);
    else                 runS8<PF, QQ, RH, BK>(p, sms, stream, usePdl);
  };
  auto goRh = [&](auto pTag, auto qqTag) {
    if (rowHeads) goLast(pTag, qqTag, std::true_type{});
    else          goLast(pTag, qqTag, std::false_type{});
  };
  auto goQq = [&](auto pTag) {
    if (useQq) goRh(pTag, std::true_type{});
    else       goRh(pTag, std::false_type{});
  };
  if (prefix == 16)      goQq(std::integral_constant<int, 16>{});
  else if (prefix == 20) goQq(std::integral_constant<int, 20>{});
  else                   goQq(std::integral_constant<int, 0>{});
}

template <bool E8, int LAST, int TILES>
static void runLongBias(const Params& p, int sms, cudaStream_t stream, bool usePdl) {
  using Layout = RBLay<4, 3, 32, E8, false, E8, true, false, TILES, 0, !E8, false, true, false, 2, LAST>;
  static_assert(Layout::BYTES <= 232448, "flash90_long longBias smem");
  constexpr bool usePeaks = (TILES == 13);
  static const int expFmaEnv = getenv("AF3_FL90_EXPFMA") ? atoi(getenv("AF3_FL90_EXPFMA")) : 2;
  auto goExp = [&](auto expTag) {
    constexpr int expFma = decltype(expTag)::value;
    auto kernel = flash90K<4, 3, half, 1, 32, E8, false, E8, true, true, false, LAST < BK, TILES, false, 0, LAST, !E8, false, true, false, false, usePeaks, expFma>;
    static thread_local bool ready = false;
    setSmemOnce(kernel, ready, Layout::BYTES);
    launchPdl(kernel, dim3((unsigned)sms), dim3(Layout::THREADS), Layout::BYTES, p, stream, usePdl);
  };
  if constexpr (usePeaks && LAST == 16) {
    if (expFmaEnv >= 2) goExp(std::integral_constant<int, 2>{});
    else if (expFmaEnv == 1) goExp(std::integral_constant<int, 1>{});
    else goExp(std::integral_constant<int, 0>{});
  } else {
    goExp(std::integral_constant<int, 0>{});
  }
}

void launchBalancedQueriesTU(const Params& p, int sms, bool e8, cudaStream_t stream, bool usePdl) {
  const int last = (p.n - 1) % BK + 1;
  if (e8) {
    if (p.n >= 769 && p.n <= 13 * BK) {
      if (last <= 16)      runLongBias<true, 16, 13>(p, sms, stream, usePdl);
      else if (last <= 32) runLongBias<true, 32, 13>(p, sms, stream, usePdl);
      else if (last <= 48) runLongBias<true, 48, 13>(p, sms, stream, usePdl);
      else                 runLongBias<true, BK, 13>(p, sms, stream, usePdl);
    } else {
      if (last <= 16)      runLongBias<true, 16, 14>(p, sms, stream, usePdl);
      else if (last <= 32) runLongBias<true, 32, 14>(p, sms, stream, usePdl);
      else if (last <= 48) runLongBias<true, 48, 14>(p, sms, stream, usePdl);
      else                 runLongBias<true, BK, 14>(p, sms, stream, usePdl);
    }
  } else {
    if (last <= 16)      runLongBias<false, 16, 13>(p, sms, stream, usePdl);
    else if (last <= 32) runLongBias<false, 32, 13>(p, sms, stream, usePdl);
    else if (last <= 48) runLongBias<false, 48, 13>(p, sms, stream, usePdl);
    else                 runLongBias<false, BK, 13>(p, sms, stream, usePdl);
  }
}

template <bool E8, int LAST>
static void runKeepKV(const Params& p, cudaStream_t stream, bool usePdl) {
  constexpr int tiles = E8 ? 16 : 12;
  using Layout = RBLay<4, 3, 32, E8, false, E8, false, false, tiles, 0, !E8, true>;
  static_assert(Layout::BYTES <= 232448, "flash90_long keepKV smem");
  auto kernel = flash90K<4, 3, half, 1, 32, E8, false, E8, false, false, false, LAST < BK, tiles, false, 0, LAST, !E8, true>;
  static thread_local bool ready = false;
  setSmemOnce(kernel, ready, Layout::BYTES);
  launchPdl(kernel, dim3((unsigned)(4 * p.rows)), dim3(Layout::THREADS), Layout::BYTES, p, stream, usePdl);
}

void launchKeepKVTU(const Params& p, bool e8, int last, cudaStream_t stream, bool usePdl) {
  if (e8) {
    if (last <= 16)      runKeepKV<true, 16>(p, stream, usePdl);
    else if (last <= 32) runKeepKV<true, 32>(p, stream, usePdl);
    else if (last <= 48) runKeepKV<true, 48>(p, stream, usePdl);
    else                 runKeepKV<true, BK>(p, stream, usePdl);
  } else {
    if (last <= 16)      runKeepKV<false, 16>(p, stream, usePdl);
    else if (last <= 32) runKeepKV<false, 32>(p, stream, usePdl);
    else if (last <= 48) runKeepKV<false, 48>(p, stream, usePdl);
    else                 runKeepKV<false, BK>(p, stream, usePdl);
  }
}
}  // namespace fl90
