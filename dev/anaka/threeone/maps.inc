// Synthetic n=rows=200, 4 heads of 32 channels. Included inside fl90 after l2pEnum.
struct ThreeMaps {
  CUtensorMap q208, q64, q80, kv1, kv2, kvRow, b208;
};

// Split 150 items over 33 blocks per head: 15 pairs of (5,4), then (5,5,5).
__host__ __device__ inline int threeStart(int part) {
  return part < 30 ? 9 * (part / 2) + 5 * (part & 1) : 135 + 5 * (part - 30);
}
__host__ __device__ inline int threeCount(int part) {
  return (part < 30 && (part & 1)) ? 4 : 5;
}
__host__ __device__ inline int threePrimary(int j) {
  const int g = j / 3, i = j % 3;
  // Every split group restarts at i=2 except g=48, which restarts at i=1.
  // In either case the continuation uses D+2, and i=0 always uses D+1.
  return 4 * g + (i == 0 ? 1 : (g == 48 ? i + 1 : 4 - i));
}

inline bool makeThreeMaps(ThreeMaps& m, const void* data, const void* bias, int stride) {
  if (!data || !bias || stride < 200 || (stride & 7)) return false;
  const auto encode = tc5a::encoder();
  if (!encode) return false;
  static const int ql = getenv("AF3_FL_Q_L2P") ? atoi(getenv("AF3_FL_Q_L2P")) : -1;
  static const int bl = getenv("AF3_FL_B_L2P") ? atoi(getenv("AF3_FL_B_L2P")) : -1;
  const cuuint32_t steps[] = {1, 1, 1, 1};
  ThreeMaps result{};
  auto query = [&](CUtensorMap& map, cuuint32_t extent) {
    const cuuint64_t dims[] = {512, 200, 200};
    const cuuint64_t pitch[] = {1024, 204800};
    const cuuint32_t box[] = {32, extent, 1};
    return encode(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, const_cast<void*>(data),
                  dims, pitch, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  CU_TENSOR_MAP_SWIZZLE_NONE, tc5a::map3Promotion(),
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
  };
  auto kv = [&](CUtensorMap& map, cuuint64_t step, cuuint32_t rows) {
    // (32*h,64*t,1,D/step) lands D then primary. A retained D needs
    // only the primary, via kvRow at (32*h,64*t,1,primary) into slot+8192.
    const cuuint64_t dims[] = {128, 200, 4, 200 / step};
    const cuuint64_t pitch[] = {1024, 256, 204800 * step};
    const cuuint32_t box[] = {32, 64, 2, rows};
    return encode(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4, const_cast<void*>(data),
                  dims, pitch, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  CU_TENSOR_MAP_SWIZZLE_64B, l2pEnum(ql >= 0 ? ql : 3),
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
  };
  if (!query(result.q208, 208) || !query(result.q64, 64) || !query(result.q80, 80) ||
      !kv(result.kv1, 1, 2) || !kv(result.kv2, 2, 2) || !kv(result.kvRow, 1, 1)) return false;

  // stride is in half elements. Match the stock physical pitch, including
  // any right-hand padding. The consumer still masks key indices 200..207.
  const cuuint64_t ld = static_cast<cuuint64_t>(stride);
  const cuuint64_t dims[] = {ld, 200, 4};
  const cuuint64_t pitch[] = {ld * 2, ld * 200 * 2};
  const cuuint32_t box[] = {64, 208, 1};
  if (encode(&result.b208, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, const_cast<void*>(bias),
             dims, pitch, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_128B, l2pEnum(bl >= 0 ? bl : 2),
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) return false;
  m = result;
  return true;
}
