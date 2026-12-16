#pragma once
#include "flash90_kern.cuh"
#include "flash90_long.h"

namespace fl90 {

// where it runs: a compute capability 9.0 card in a build that holds the kernels, and a grid big enough to fill the persistent
// blocks (at 70 tokens flashGrid2R's many small blocks are ahead: 13 against 15 us)
inline bool use(int n, size_t rows) { static const bool on = hopperKernels(); return on && n >= h90Min() && rows >= 64; }

// (the H100A agent's shortened last key tile - 1 to 16 live keys on m64n16k32 - where it was measured: its H100 PCIe's 114 SMs,
// and a GH200's 132. AF3_FLASH_TAIL=0 / 1 forces it off / on)
inline bool shortTail(int sms) {
  static const int forced = getenv("AF3_FLASH_TAIL") ? atoi(getenv("AF3_FLASH_TAIL")) : -1;
  return forced >= 0 ? forced != 0 : (sms == 114 || sms == 132);
}
#if !defined(LF_AF3_MAIN_TU)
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
inline CUtensorMapL2promotion l2pEnum(int v) {
  return (v <= 0) ? CU_TENSOR_MAP_L2_PROMOTION_NONE
       : (v == 1) ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B
       : (v == 2) ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                  : CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
}
inline CUtensorMap map3L2p(CUtensorMapDataType t, const void* ptr, std::array<uint64_t, 3> dims,
                           std::array<uint64_t, 2> strides, std::array<uint32_t, 3> box,
                           CUtensorMapSwizzle sw, CUtensorMapL2promotion l2p) {
  CUtensorMap m;
  const cuuint32_t es[3] = { 1, 1, 1 };
  CUresult r = tc5a::encoder()(&m, t, 3, const_cast<void*>(ptr), dims.data(), strides.data(), box.data(), es,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "flash90 map3L2p failed (%d)\n", (int)r); lfExit(1); }
  return m;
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
    static const int flQL2pEnv = getenv("AF3_FL_Q_L2P") ? atoi(getenv("AF3_FL_Q_L2P")) : -1;
    static const int flBL2pEnv = getenv("AF3_FL_B_L2P") ? atoi(getenv("AF3_FL_B_L2P")) : -1;
    p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS, dims, strides, { (uint32_t)D, 64, 1 }, D == 64 ? CU_TENSOR_MAP_SWIZZLE_128B : D == 32 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_32B);
    p.mg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.mb = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                   { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B,
                   l2pEnum(flBL2pEnv >= 0 ? flBL2pEnv : (n > 1024 ? 0 : 3)));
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
        auto kv4 = [&](CUtensorMap& map, cuuint32_t height, cuuint32_t depth = 1,
                       CUtensorMapL2promotion l2p = CU_TENSOR_MAP_L2_PROMOTION_L2_256B) {
          const cuuint32_t box[] = {32, height, 2, depth}, step[] = {1, 1, 1, 1};
          const CUresult rc = tc5a::encoder()(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
              const_cast<half*>(qkvg + at * n * 4 * W), shape, pitch, box, step,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
              l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
          if (rc != CUDA_SUCCESS) { fprintf(stderr, "flash90 K/V tensor map failed (%d)\n", (int)rc); lfExit(1); }
        };
        const bool usePdl3 = pdlOn() && ((trunkPdlMask() & (1 << 3)) != 0);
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
          if (long13Half) {
#if defined(LF_AF3_MAIN_TU) || defined(LF_FLASH90_TU)
            launchBalancedQueriesTU(p, sms, false, STREAM, usePdl3);
#else
            balancedQueries<false>(p, sms);
#endif
          }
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
#if defined(LF_AF3_MAIN_TU) || defined(LF_FLASH90_TU)
            static const int lbL2p = getenv("AF3_FL_LB_L2P") ? atoi(getenv("AF3_FL_LB_L2P")) : 1;
            kv4(p.mk8, BK, 4, lbL2p == 1 ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B : CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
            launchBalancedQueriesTU(p, sms, false, STREAM, usePdl3);
#else
            balancedQueries<false>(p, sms);
#endif
            continue;
          }
          if (n >= 705 && n <= 768) {
#if defined(LF_AF3_MAIN_TU) || defined(LF_FLASH90_TU)
            launchKeepKVTU(p, false, last, STREAM, usePdl3);
#else
            if (last <= 16) keepKV<false, 16>(p);
            else if (last <= 32) keepKV<false, 32>(p);
            else if (last <= 48) keepKV<false, 48>(p);
            else keepKV<false, BK>(p);
#endif
            continue;
          }
#if defined(LF_AF3_MAIN_TU) || defined(LF_FLASH90_TU)
          // OPUS f2c31a65 / fdfea515 / fa6d67a1: 4x2 SS-WGMMA (AF3_FL_S16_4X2) vs rolled 0-spill 2Q, ROW_HEADS (n<=1280), L2_64B/NONE.
          static const int s16QqEnv = getenv("AF3_FL_S16_QQ") ? atoi(getenv("AF3_FL_S16_QQ")) : 1;
          static const int s16_4x2Env = getenv("AF3_FL_S16_4X2") ? atoi(getenv("AF3_FL_S16_4X2")) : 1;
          static const int s16RhEnv = getenv("AF3_FL_S16_RH") ? atoi(getenv("AF3_FL_S16_RH")) : -1;
          static const int s16L2Env = getenv("AF3_FL_S16_L2P") ? atoi(getenv("AF3_FL_S16_L2P")) : -1;
          static const int s16NstEnv = getenv("AF3_FL_S16_NST") ? atoi(getenv("AF3_FL_S16_NST")) : 0;
          const bool use4x2 = (s16_4x2Env != 0) && qt1 >= 4;
          const bool useQq = !use4x2 && (s16QqEnv != 0) && qt1 >= 16 && ((qt1 & 1) == 0);
          const bool rowHeads = (s16RhEnv >= 0) ? (s16RhEnv != 0) : (n <= 1280);
          const int nst = (s16NstEnv == 3 || s16NstEnv == 4) ? s16NstEnv : (useQq ? 4 : 3);
          const CUtensorMapL2promotion l2p = l2pEnum(s16L2Env >= 0 ? s16L2Env : (rowHeads ? 3 : 1));
          const CUtensorMapL2promotion qL2pS16 = l2pEnum(flQL2pEnv >= 0 ? flQL2pEnv : (rowHeads ? 3 : 0));
          if (use4x2) p.items = qtp * rg4 * heads;
          else if (useQq) p.items = qtp * rg2 * heads;
          const cuuint32_t rr4 = (use4x2 || !useQq) ? 4u : 2u;
          kv4(p.mk8, BK, rr4, l2p);
          p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W,
                          dims, strides, {32, 64, rr4},
                          use4x2 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_NONE, qL2pS16);
          if (use4x2) launchStreamRows16_4x2TU(p, sms, last, rowHeads, STREAM, usePdl3);
          else launchStreamRows16TU(p, sms, last, useQq, rowHeads, nst, STREAM, usePdl3);
#else
          kv4(p.mk8, BK, 4);
          p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W,
                             dims, strides, {32, 64, 4}, CU_TENSOR_MAP_SWIZZLE_NONE);
          if (last <= 16) streamRows16<16>(p, sms);
          else if (last <= 32) streamRows16<32>(p, sms);
          else if (last <= 48) streamRows16<48>(p, sms);
          else streamRows16<BK>(p, sms);
#endif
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
#if defined(LF_AF3_MAIN_TU) || defined(LF_FLASH90_TU)
            // OPUS 5b41766c: 8-bit R=4 x TQ=2 (5.0 KiB/unit, NST=4, single k32 SS-WGMMA) for n = 769..1400.
            static const bool s8_4x2Env = !(getenv("AF3_FL_S8_4X2") && !atoi(getenv("AF3_FL_S8_4X2")));
            static const int  s8RhEnv   = getenv("AF3_FL_S8_4X2_RH") ? atoi(getenv("AF3_FL_S8_4X2_RH")) : -1;
            static const int  s8L2pEnv  = getenv("AF3_FL_S8_4X2_L2P") ? atoi(getenv("AF3_FL_S8_4X2_L2P")) : -1;
            if (s8_4x2Env && sms >= 114 && heads == 4 && n >= 769 && n <= 1400 && qt1 >= 4) {
              const int last = (n - 1) % BK + 1;
              const bool useRh8 = (s8RhEnv >= 0) ? (s8RhEnv != 0) : (n <= 1280);
              const auto kvL2 = l2pEnum(s8L2pEnv >= 0 ? s8L2pEnv : (useRh8 ? 3 : 1));
              const auto qL2  = l2pEnum(flQL2pEnv >= 0 ? flQL2pEnv : (useRh8 ? 3 : 0));
              const auto bL2  = l2pEnum(flBL2pEnv >= 0 ? flBL2pEnv : (n > 1024 ? 0 : 3));
              p.mk8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8,   qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, kvL2);
              p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8,   qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2);
              p.mq  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims,  strides,  { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_64B, kvL2);
              p.mb  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                              { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, bL2);
              p.items = qtp * rg4 * heads;
              launchStreamRows8_4x2TU(p, sms, last, useRh8, STREAM, usePdl3);
              continue;
            }
#endif
            // Resident bias past 512 tokens to 832 (GH200 a46c225 / H100A 72d8ae5; AF3_FL_RBL=0 off)
            static const bool rbLong = !(getenv("AF3_FL_RBL") && !atoi(getenv("AF3_FL_RBL")));
            if (rb && rbLong && n > 512 && n <= 13 * BK) {
              if (sms == 114 && heads == 4 && r == (size_t)n && n >= 593 && n <= 624) {
                if (n <= 608) tenTiles<true, 32>(p, sms);
                else tenTiles<true, 48>(p, sms);
                continue;
              }
              if (sms == 114 && heads == 4 && n >= 721 && r >= 96) {
#if defined(LF_AF3_MAIN_TU) || defined(LF_FLASH90_TU)
                launchBalancedQueriesTU(p, sms, true, STREAM, usePdl3);
#else
                balancedQueries<true>(p, sms);
#endif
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
#if defined(LF_AF3_MAIN_TU) || defined(LF_FLASH90_TU)
                launchBalancedQueriesTU(p, sms, true, STREAM, usePdl3);
#else
                if (last <= 16) longBias<true, 16>(p, sms);
                else if (last <= 32) longBias<true, 32>(p, sms);
                else longBias<true, BK>(p, sms);
#endif
                continue;
              }
              if (n >= 961 && n <= 1024) {
#if defined(LF_AF3_MAIN_TU) || defined(LF_FLASH90_TU)
                launchKeepKVTU(p, true, last, STREAM, usePdl3);
#else
                if (last <= 16) keepKV<true, 16>(p);
                else if (last <= 32) keepKV<true, 32>(p);
                else keepKV<true, BK>(p);
#endif
                continue;
              }
              static const bool pair8On = !(getenv("AF3_FL_PAIR8") && !atoi(getenv("AF3_FL_PAIR8")));
              const bool useQq8 = pair8On && (qt1 == 18 || qt1 == 20 || (qt1 == 22 && last <= 48));
              const int prefix8 = (qt1 == 17 || qt1 == 18) ? 16 : ((qt1 == 21 || qt1 == 22) ? 20 : 0);
#if defined(LF_AF3_MAIN_TU) || defined(LF_FLASH90_TU)
              static const bool s8Rh = !(getenv("AF3_FL_S8_RH") && !atoi(getenv("AF3_FL_S8_RH")));
              if (useQq8) p.items = qtp * rg2 * heads;
              launchStreamRows8TU(p, sms, last, prefix8, useQq8, s8Rh, STREAM, usePdl3);
#else
              if (useQq8) {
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
              if (prefix8 == 16) stream8(std::integral_constant<int, 16>{});
              else if (prefix8 == 20) stream8(std::integral_constant<int, 20>{});
              else stream8(std::integral_constant<int, 0>{});
#endif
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
void runImpl(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, const float* qBias,
         size_t ors, size_t ops) {
  // (64-wide heads - chai-1's: an 8 KB K or V tile, two rows a block)
  if constexpr (D == 64) runR<2, 3, OT, 1, D>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops);
  else runR<4, 3, OT, 1, D>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops);
}

// Gated Q8/K8/G8 direct e4m3 output (for fp8GemmTN output projection on PAIR16 wide/256-channel models).
template <int D>
void runGated8Impl(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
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
#if !defined(LF_FLASH90_TU)
template <class OT, int D = 32>
inline void run(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, const float* qBias,
         size_t ors, size_t ops) {
  runImpl<OT, D>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops);
}
template <int D>
inline void runGated8(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
               size_t ors, size_t ops, float outSc) {
  runGated8Impl<D>(qkvg, bias, stride, out, n, heads, rows, scale, ors, ops, outSc);
}
#endif
#else
void tu_run32(bool bf16Out, const half* qkvg, const half* bias, int stride, void* out, int n, int heads, size_t rows, float scale,
              const float* qBias, size_t ors, size_t ops, cudaStream_t stream, bool usePdl3);
void tu_run16(bool bf16Out, const half* qkvg, const half* bias, int stride, void* out, int n, int heads, size_t rows, float scale,
              const float* qBias, size_t ors, size_t ops, cudaStream_t stream, bool usePdl3);
void tu_run64(bool bf16Out, const half* qkvg, const half* bias, int stride, void* out, int n, int heads, size_t rows, float scale,
              const float* qBias, size_t ors, size_t ops, cudaStream_t stream, bool usePdl3);
void tu_runGated8_32(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
                     size_t ors, size_t ops, float outSc, cudaStream_t stream, bool usePdl3);
void tu_runGated8_64(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
                     size_t ors, size_t ops, float outSc, cudaStream_t stream, bool usePdl3);

template <class OT, int D = 32>
void run(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, const float* qBias,
         size_t ors, size_t ops) {
  constexpr bool bf16 = std::is_same_v<OT, __nv_bfloat16>;
  const bool usePdl3 = pdlOn() && ((trunkPdlMask() & (1 << 3)) != 0);
  if constexpr (D == 32) tu_run32(bf16, qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops, STREAM, usePdl3);
  else if constexpr (D == 16) tu_run16(bf16, qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops, STREAM, usePdl3);
  else tu_run64(bf16, qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops, STREAM, usePdl3);
}

template <int D>
void runGated8(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
               size_t ors, size_t ops, float outSc) {
  const bool usePdl3 = pdlOn() && ((trunkPdlMask() & (1 << 3)) != 0);
  if constexpr (D == 32) tu_runGated8_32(qkvg, bias, stride, out, n, heads, rows, scale, ors, ops, outSc, STREAM, usePdl3);
  else tu_runGated8_64(qkvg, bias, stride, out, n, heads, rows, scale, ors, ops, outSc, STREAM, usePdl3);
}
#endif
}  // namespace fl90
