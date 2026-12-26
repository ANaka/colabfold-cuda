// Standalone fixture only. Include once at file scope after fl90::Params.
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace tc5a {
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                              const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                              const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

inline EncodeFn encoder() {
  static thread_local EncodeFn fn = nullptr;
  if (!fn) {
    void* address = nullptr;
    cudaDriverEntryPointQueryResult status{};
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &address, 12000,
                                         cudaEnableDefault, &status) != cudaSuccess ||
        status != cudaDriverEntryPointSuccess || !address) return nullptr;
    fn = reinterpret_cast<EncodeFn>(address);
  }
  return fn;
}

inline CUtensorMapL2promotion map3Promotion() {
  static const int value = getenv("AF3_MAP3_L2P") ? atoi(getenv("AF3_MAP3_L2P")) : 2;
  return value == 0 ? CU_TENSOR_MAP_L2_PROMOTION_NONE
       : value == 1 ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B
       : value == 3 ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B
                    : CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
}
} // namespace tc5a

namespace fl90 {
inline CUtensorMapL2promotion l2pEnum(int value) {
  return value <= 0 ? CU_TENSOR_MAP_L2_PROMOTION_NONE
       : value == 1 ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B
       : value == 2 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                    : CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
}

#include "maps.inc"

inline bool threeParams(Params& p, ThreeMaps& m, const half* data, const half* bias,
                        int stride, const float* qBias, bool qPre, half* out) {
  if (!out || (qPre && qBias) || (reinterpret_cast<std::uintptr_t>(out) & 15) ||
      (reinterpret_cast<std::uintptr_t>(data) & 15) ||
      (reinterpret_cast<std::uintptr_t>(bias) & 15) ||
      (qBias && (reinterpret_cast<std::uintptr_t>(qBias) & 3))) return false;

  // Keep both sides unpublished if any encode, including a stock encode, fails.
  ThreeMaps trial{};
  if (!makeThreeMaps(trial, data, bias, stride)) return false;
  const auto encode = tc5a::encoder();
  if (!encode) return false;
  Params stock{};
  static const int ql = getenv("AF3_FL_Q_L2P") ? atoi(getenv("AF3_FL_Q_L2P")) : -1;
  static const int bl = getenv("AF3_FL_B_L2P") ? atoi(getenv("AF3_FL_B_L2P")) : -1;
  const cuuint64_t ld = static_cast<cuuint64_t>(stride);
  const cuuint64_t dims[] = {512, 200, 200}, pitch[] = {1024, 204800};
  const cuuint64_t bdims[] = {ld, 200, 4}, bpitch[] = {2 * ld, 400 * ld};
  const cuuint32_t steps[] = {1, 1, 1}, box[] = {32, 64, 1}, bbox[] = {64, 64, 1};
  auto stockMap = [&](CUtensorMap& map, const half* ptr, const cuuint64_t* extent,
                      const cuuint64_t* bytes, const cuuint32_t* tile,
                      CUtensorMapSwizzle sw, CUtensorMapL2promotion promote) {
    return encode(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, const_cast<half*>(ptr),
                  extent, bytes, tile, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
                  promote, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
  };
  if (!stockMap(stock.mq, data, dims, pitch, box, CU_TENSOR_MAP_SWIZZLE_64B,
                l2pEnum(ql >= 0 ? ql : 3)) ||
      !stockMap(stock.mg, data, dims, pitch, box, CU_TENSOR_MAP_SWIZZLE_NONE,
                tc5a::map3Promotion()) ||
      !stockMap(stock.mb, bias, bdims, bpitch, bbox, CU_TENSOR_MAP_SWIZZLE_128B,
                l2pEnum(bl >= 0 ? bl : 2))) return false;

  stock.out = out;
  stock.outRowStride = 200 * 128;
  stock.outPosStride = 128;
  stock.qBias = qBias;
  stock.n = stock.rows = 200;
  stock.heads = 4;
  stock.items = 4 * 200;
  stock.scale = 1.f / sqrtf(32.f);
  stock.outSc = 1.f;
  stock.vsub = 0.f;
  stock.noGate = true;
  stock.qPre = qPre;
  p = stock;
  m = trial;
  return true;
}
} // namespace fl90
