// CPU-only driver for tri90.py. The script inserts the production parameter
// structs in place of params.h, then caches this executable separately.
#include <cuda.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "params.h"

static void check(CUresult rc, int line) {
  if (rc == CUDA_SUCCESS) return;
  const char* msg = nullptr;
  cuGetErrorString(rc, &msg);
  std::fprintf(stderr, "tri90.cpp line %d: %s\n", line, msg ? msg : "CUDA error");
  std::exit(1);
}
#define CK(x) check((x), __LINE__)

using Dims = std::array<cuuint64_t, 3>;
using Box = std::array<cuuint32_t, 3>;
static CUtensorMap tiled(CUdeviceptr data, CUtensorMapDataType type, Dims dims, Box box,
                         CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_128B, bool promote = false) {
  CUtensorMap out;
  cuuint64_t bytes = type == CU_TENSOR_MAP_DATA_TYPE_UINT8 ? 1 : 2;
  cuuint64_t strides[] = {dims[0] * bytes, dims[0] * dims[1] * bytes};
  cuuint32_t steps[] = {1, 1, 1};
  CK(cuTensorMapEncodeTiled(&out, type, 3, reinterpret_cast<void*>(data), dims.data(), strides,
      box.data(), steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle,
      promote ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return out;
}

// Finite, signed test data. Vary the low mantissa bits so LN sees nonzero variance.
static CUdeviceptr buffer(size_t bytes, unsigned short bits) {
  CUdeviceptr p;
  CK(cuMemAlloc(&p, bytes));
  if (!bits) {
    CK(cuMemsetD8(p, 0, bytes));
    return p;
  }
  std::vector<unsigned short> data(std::min<size_t>(bytes / 2, 1 << 20));
  unsigned state = 1529;
  for (auto& v : data) {
    state = state * 1664525u + 1013904223u;
    v = bits | ((state >> 16) & (bits == 0x2020 ? 0x8787 : 0x807f));
  }
  for (size_t i = 0; i < bytes; i += data.size() * 2)
    CK(cuMemcpyHtoD(p + i, data.data(), std::min(bytes - i, data.size() * 2)));
  return p;
}

struct Kernel {
  CUmodule mod;
  CUfunction fn;
  int threads, smem;
  std::vector<float> times;
  Kernel(const char* path, int size) {
    CK(cuModuleLoad(&mod, path));
    unsigned count;
    CK(cuModuleGetFunctionCount(&count, mod));
    if (count != 1) { std::fprintf(stderr, "Expected one kernel, found %u\n", count); std::exit(1); }
    CK(cuModuleEnumerateFunctions(&fn, 1, mod));
    CUdeviceptr cfg;
    size_t bytes;
    CK(cuModuleGetGlobal(&cfg, &bytes, mod, "config"));
    int values[3];
    if (bytes != sizeof(values)) std::exit(1);
    CK(cuMemcpyDtoH(values, cfg, bytes));
    if (values[2] != size) { std::fprintf(stderr, "Parameter size mismatch\n"); std::exit(1); }
    threads = values[0];
    smem = values[1];
    CK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem));
  }
};

int main(int argc, char** argv) {
  if (argc != 4 && argc != 5) return 2;
  const std::string name = argv[1];
  const int n = std::atoi(argv[2]);
  const bool fusion = name == "fusion", fp8 = name == "input8";
  if (n < 193 || n > 1400 || !(n % 16)) {
    std::fprintf(stderr, "Use a padded square input of 193-1400 tokens, not divisible by 16\n");
    return 2;
  }
  CK(cuInit(0));
  CUdevice dev;
  CUcontext ctx;
  CK(cuDeviceGet(&dev, 0));
  CK(cuDevicePrimaryCtxRetain(&ctx, dev));
  CK(cuCtxSetCurrent(ctx));
  int sms;
  CK(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
  if (sms != 114) {
    std::fprintf(stderr, "Warning: reported floors are for H100 PCIe (114 SMs) only\n");
  }
  const unsigned L = n;
  unsigned np = (n + 15) / 16 * 16;
  if (fp8) {
    for (unsigned pad : {528u,688u,752u,784u,816u,848u,880u,976u,1008u}) {
      if (np == pad) { np += 16; break; }
    }
  }
  const int rows = (n + 1) / 2, edgeRows = (n + 7) / 8;
  const int full = (fusion || fp8 ? rows : int(np / 2)) * ((n + 63) / 64);
  const int body = (fusion || fp8 ? rows : edgeRows * 4) * (n / 64);
  auto waves = [&](int tiles) { return (tiles + sms - 1) / sms; };
  const bool edge = n % 64 <= 16 && (!fp8 || edgeRows <= sms) && waves(body + edgeRows) < waves(full);
  const int tiles = edge ? body + edgeRows : full;
  const size_t pairBytes = size_t(L) * L * 512;
  CUdeviceptr z = buffer(pairBytes, 0x3f00);
  CUdeviceptr gamma = buffer(1024, 0), beta = buffer(1024, 0);
  CK(cuMemsetD32(gamma, 0x3f800000, 256));
  const auto bf = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, hf = CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
  const auto u8 = CU_TENSOR_MAP_DATA_TYPE_UINT8;
  InEdgeParams a{};
  FEdgeParams f{};
  auto setup = [&](auto& p) {
    p.eps = 1e-5f;
    p.nr = p.nc = n;
    p.num_tiles = tiles;
    p.tiles_j = edge ? n / 64 : (n + 63) / 64;
    p.body_tiles = edge ? body : full;
    p.tm_z = tiled(z, bf, {256,L,L}, {64,64,2}, CU_TENSOR_MAP_SWIZZLE_128B, true);
  };
  CUdeviceptr original = 0;
  if (fusion) {
    setup(f);
    original = buffer(pairBytes, 0x3f00);
    CUdeviceptr x = buffer(size_t(np)*np*512, 0x3f00);
    f.tm_x = tiled(x, bf, {np,np,256}, {64,1,64});
    f.tm_xe = tiled(x, bf, {np,np,256}, {16,4,64}, CU_TENSOR_MAP_SWIZZLE_NONE);
    f.tm_ze = tiled(z, bf, {256,L,L}, {64,16,8}, CU_TENSOR_MAP_SWIZZLE_128B, true);
    f.tm_o = tiled(z, bf, {256,L,L}, {64,64,1});
    f.tm_oe = tiled(z, bf, {256,L,L}, {64,16,4});
    f.tm_w = tiled(buffer(256*512*2, 0x2400), hf, {256,512,1}, {64,32,1});
    f.tm_w1 = tiled(buffer(256*2048*2, 0x2400), hf, {256,2048,1}, {64,64,1});
    f.tm_w2 = tiled(buffer(1024*256*2, 0x2400), hf, {1024,256,1}, {64,256,1});
    f.gi = f.go = f.gt = reinterpret_cast<float*>(gamma);
    f.bi = f.bo = f.bt = reinterpret_cast<float*>(beta);
  } else {
    setup(a);
    auto type = fp8 ? u8 : bf;
    CUdeviceptr ab = buffer(size_t(np)*np*512*(fp8 ? 1 : 2), 0);
    CUdeviceptr w = buffer(256*1024*(fp8 ? 1 : 2), fp8 ? 0x2020 : 0x2400);
    a.tm_t2 = tiled(z, bf, {256,L,L}, {64,16,8}, CU_TENSOR_MAP_SWIZZLE_128B, true);
    a.tm_ab = tiled(ab, type, {np,np,512}, {64,1,64},
                    fp8 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B);
    a.tm_edge = tiled(ab, type, {np,np,512}, {16,4,64}, CU_TENSOR_MAP_SWIZZLE_NONE);
    a.tm_w = tiled(w, fp8 ? u8 : hf, {256,1024,1}, fp8 ? Box{128,256,1} : Box{64,128,1});
    a.gamma = reinterpret_cast<float*>(gamma);
    a.beta = reinterpret_cast<float*>(beta);
    a.inv = 1.f / 16.f;
  }
  void* args[] = {fusion ? static_cast<void*>(&f) : static_cast<void*>(&a)};
  std::vector<Kernel> kernels;
  for (int i = 3; i < argc; ++i) kernels.emplace_back(argv[i], fusion ? sizeof(f) : sizeof(a));
  CUevent start, stop;
  CK(cuEventCreate(&start, 0));
  CK(cuEventCreate(&stop, 0));
  constexpr int reps = 8;
  for (int r = 0; r <= 10; ++r) {
    for (size_t idx = 0; idx < kernels.size(); ++idx) {
      auto& k = kernels[r % 2 ? idx : kernels.size() - 1 - idx];
      if (fusion) CK(cuMemcpyDtoD(z, original, pairBytes));
      CK(cuEventRecord(start, nullptr));
      for (int j = 0; j < reps; ++j)
        CK(cuLaunchKernel(k.fn, std::min(tiles,sms),1,1, k.threads,1,1, k.smem,nullptr,args,nullptr));
      CK(cuEventRecord(stop, nullptr));
      CK(cuEventSynchronize(stop));
      float ms;
      CK(cuEventElapsedTime(&ms, start, stop));
      if (r) k.times.push_back(ms * 1000 / reps);
    }
  }
  std::printf("%s n=%d tiles=%d edge=%d", name.c_str(), n, tiles, edge);
  // H100 PCIe calibration in dev/ef2.md. Minimum useful HBM traffic,
  // full tiles for tensor work and one weight read per tile from L2.
  const double tensor = double(tiles) * 128 * (fusion ? 14 : 4) * 256 * 256 /
                        (fp8 ? 703.3e6 : 371.6e6);
  const int reads = fusion ? 2 : 1, writes = fusion || fp8 ? 1 : 2;
  const double hbm = pairBytes * (reads / 1.949e6 + writes / 1.986e6);
  const double weightBytes = (fusion ? 1792 : fp8 ? 256 : 512) * 1024.;
  const double l2 = (tiles * weightBytes + reads * pairBytes) / (78000. * 114);
  const double floor = std::max({tensor, hbm, l2, 2.07});
  std::printf("  floors(us) tensor=%.1f HBM=%.1f L2=%.1f launch=2.07", tensor, hbm, l2);
  float base = 0;
  for (auto& k : kernels) {
    std::sort(k.times.begin(), k.times.end());
    float median = (k.times[4] + k.times[5]) * 0.5f;
    std::printf("  %.2f us (%.2fx floor)", median, median / floor);
    if (base) std::printf("  %.3fx", base / median);
    base = median;
    CK(cuModuleUnload(k.mod));
  }
  std::puts("");
  CK(cuDevicePrimaryCtxRelease(dev));
}
