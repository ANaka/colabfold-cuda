// Host utilities for a synthetic matrix fixture. Set up functions and maps before timing.
namespace ctl295 {
constexpr auto q = dgemm90::f16Tile192ZeroYK<4, 768, true>;
constexpr auto u = upsw90::upSwigluF16_2Wg192K<4, 768, 1>;
constexpr auto o = dgemm90::f16ZeroY1WgN96K<8, 768, true, true, 4>;
constexpr auto d = dgemm90::f16ZeroY1WgN96K<8, 1536, true, true, 4>;

constexpr int smem = 163968;  // 4*(128+192)*64*2+128 == 8*(64+96)*64*2+128

inline void map(CUtensorMap* m, CUtensorMapDataType dt, const void* ptr,
                int cols, int rows, size_t rowBytes, int boxCols, int boxRows,
                CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_128B) {
  static void* lib = dlopen("libcuda.so.1", RTLD_NOW);
  if (!lib) {
    std::fprintf(stderr, "Tensor map driver unavailable: %s\n", dlerror());
    std::exit(3);
  }
  static auto encode = reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(
      dlsym(lib, "cuTensorMapEncodeTiled"));
  if (!encode) {
    std::fprintf(stderr, "cuTensorMapEncodeTiled unavailable\n");
    std::exit(3);
  }
  const cuuint64_t dims[2] = {cuuint64_t(cols), cuuint64_t(rows)};
  const cuuint64_t strides[1] = {cuuint64_t(rowBytes)};
  const cuuint32_t box[2] = {cuuint32_t(boxCols), cuuint32_t(boxRows)}, elem[2] = {1, 1};
  const CUresult rc = encode(m, dt, 2, const_cast<void*>(ptr), dims, strides, box, elem,
      CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc != CUDA_SUCCESS) {
    std::fprintf(stderr, "cuTensorMapEncodeTiled error %d dims %dx%d stride %zu box %dx%d\n",
                 int(rc), cols, rows, rowBytes, boxCols, boxRows);
    std::exit(3);
  }
}

inline void maps(CUtensorMap* x, CUtensorMap* w, const half* X, const half* W,
                 int k, int n, int bm) {
  map(x, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, X, k, 1008, 2u*k, 64, bm);
  // Two adjacent width-96 loads fetch one N192 tile.
  map(w, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, W, k, n, 2u*k, 64, 96);
}

inline dgemm90::F16N256P Q(const half* X, const half* W, half* Y) {
  dgemm90::F16N256P p{};
  p.warm = W;
  maps(&p.tmX, &p.tmW, X, W, 768, 3072, 128);
  p.out = Y; p.M = 1008; p.N = 3072; p.K = 768; p.mTiles = 8; p.liveM = 1000;
  return p;
}

inline upsw90::PParams U(const half* X, const half* W, half* Y) {
  upsw90::PParams p{};
  maps(&p.tmX, &p.tmW, X, W, 768, 3072, 128);
  p.out8 = reinterpret_cast<uint8_t*>(Y);
  p.T = 1008; p.Hd = 1536; p.K = 768; p.scIn = 1.f; p.scOut = 1.f; p.fast16 = 1;
  p.mTiles = 8; p.nTiles = 16; p.numTiles = 128;
  return p;
}

inline dgemm90::ZeroYP narrow(const half* X, const half* W, half* Y, int k) {
  dgemm90::ZeroYP p{};
  p.warm = W;
  maps(&p.tmX, &p.tmW, X, W, k, 768, 64);
  p.out = Y; p.M = 1008; p.N = 768; p.K = k; p.alpha = 1.f; p.liveM = 1000;
  return p;
}

inline dgemm90::ZeroYP O(const half* X, const half* W, half* Y) {
  return narrow(X, W, Y, 768);
}

inline dgemm90::ZeroYP D(const half* X, const half* W, half* Y) {
  return narrow(X, W, Y, 1536);
}

template<class Kernel>
inline cudaError_t setup(Kernel kernel) {
  return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
}

template<class Kernel, class Params>
inline cudaError_t launch(Kernel kernel, const Params& p, cudaStream_t stream = 0, bool pdl = false) {
  constexpr bool grouped = std::is_same_v<Params, dgemm90::ZeroYP>;
  static_assert(grouped || std::is_same_v<Params, dgemm90::F16N256P>
                        || std::is_same_v<Params, upsw90::PParams>, "Unexpected controls parameter type");
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grouped ? dim3(16,8) : dim3(8,16);
  cfg.blockDim = grouped ? dim3(128) : dim3(256);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attrs[2]{};
  if constexpr (grouped) {
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = 1;
    attrs[0].val.clusterDim.y = 2;
    attrs[0].val.clusterDim.z = 1;
    cfg.numAttrs = 1;
  }
  if (pdl) {
    auto& attr = attrs[cfg.numAttrs++];
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
  }
  cfg.attrs = cfg.numAttrs ? attrs : nullptr;
  return cudaLaunchKernelEx(&cfg, kernel, p);
}
} // namespace ctl295
