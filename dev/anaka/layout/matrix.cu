// Synthetic matrix-layout experiment for Hopper. No model or model data.
// The f16 N96 mma operand order and ring schedule follow the public C285 comparison.
// https://github.com/sokrypton/colabfold-cuda/blob/e149e7ab/af3/src/denoisegemm90.cuh
// Layout 0 uses SW128 for both operands. Bits 0 and 1 select unswizzled
// K-major 8x8 cores for A and B respectively. The writer supplies A only.
#ifdef NDEBUG
#error "This experiment requires assertions for output validation"
#endif

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <dlfcn.h>
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CK(expr)                                                                                       \
  do {                                                                                                 \
    cudaError_t rc = (expr);                                                                           \
    if (rc != cudaSuccess) {                                                                           \
      fprintf(stderr, "CUDA %d %s at line %d\n", int(rc), cudaGetErrorString(rc), __LINE__);           \
      std::exit(2);                                                                                    \
    }                                                                                                  \
  } while (0)
constexpr int K = 1536, N = 768;
constexpr int rounds = 24, count = 24, reps = 12;
using word = uint32_t;
using wide = uint64_t;
using elem = uint16_t;
using Vec = std::vector<elem>;

// Same aligned uint4 input in each lane, one 8x32 tile per warp in both arms.
template <bool packed>
__global__ void writeTile(const word *__restrict__ input, word *__restrict__ out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n / 4)
    return;
  const uint4 v = reinterpret_cast<const uint4 *>(input)[i];
  const int j = i / K, g = i / 4 % 8, k8 = i % K / 32 * 4 + (i & 3);
  const int target = packed ? (j * (K / 8) + k8) * 8 + g : (j * 8 + g) * (K / 8) + k8;
  reinterpret_cast<uint4 *>(out)[target] = v;
}
__device__ __forceinline__ word addr(const void *p) { return (word)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void load(void *dst, const CUtensorMap *map, wide *slot, int x, int y) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, "
               "{%3, %4}], [%2];" ::"r"(addr(dst)),
               "l"(map), "r"(addr(slot)), "r"(x), "r"(y)
               : "memory");
}
__device__ __forceinline__ void ready(wide *slot, int parity) {
  word done;
  do {
    asm volatile(
        "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
        : "=r"(done)
        : "r"(addr(slot)), "r"(parity)
        : "memory");
  } while (!done);
}
// Units of 16 bytes. Both descriptors use SBO=64. Interleaved K-major
// uses LBO=8 and moves 16 units per k16. SW128 moves just 2 units.
template <bool packed> __device__ __forceinline__ wide matrixDesc(word a) {
  return ((a >> 4) & 16383u) | ((packed ? 8ull : 1ull) << 16) | (64ull << 32) |
         (packed ? 0ull : (1ull << 62));
}
template <bool packed, int accumulate>
__device__ __forceinline__ void mma(word (&z)[24], wide a, wide b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n96k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, "
      "%24, %25, %26, 1, 1, %27, 0;"
      : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]), "+r"(z[4]), "+r"(z[5]), "+r"(z[6]), "+r"(z[7]),
        "+r"(z[8]), "+r"(z[9]), "+r"(z[10]), "+r"(z[11]), "+r"(z[12]), "+r"(z[13]), "+r"(z[14]),
        "+r"(z[15]), "+r"(z[16]), "+r"(z[17]), "+r"(z[18]), "+r"(z[19]), "+r"(z[20]), "+r"(z[21]),
        "+r"(z[22]), "+r"(z[23])
      : "l"(a), "l"(b), "n"(accumulate), "n"(0));
}
template <bool packed, bool wpack, int accumulate>
__device__ __forceinline__ void step(word (&z)[24], wide a, wide b) {
  constexpr int off = packed ? 16 : 2, wb = wpack ? 16 : 2;
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
  mma<packed, accumulate>(z, a, b);
  mma<packed, 1>(z, a + off, b + 1 * wb);
  mma<packed, 1>(z, a + 2 * off, b + 2 * wb);
  mma<packed, 1>(z, a + 3 * off, b + 3 * wb);
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

template <int BM, int ST, int layout>
__global__ void __launch_bounds__(BM * 2, 1)
    consumeTile(const __grid_constant__ CUtensorMap X, const __grid_constant__ CUtensorMap B,
                word *__restrict__ output, int m) {
  constexpr bool packed = layout & 1, wpack = layout & 2;
  constexpr int AB = 128 * BM, BB = 128 * 96;
  extern __shared__ __align__(1024) unsigned char sm[];
  wide *barriers = (wide *)(sm + ST * (AB + BB));
  int r = blockIdx.x * BM, c = blockIdx.y * 96, t = threadIdx.x;
  auto issue = [&](int j) {
    const int s = j % ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(addr(barriers + s)),
                 "r"(AB + BB)
                 : "memory");
    load(sm + ST * AB + s * BB, &B, barriers + s, j * (wpack ? 256 : 64), wpack ? c / 8 : c);
    load(sm + s * AB, &X, barriers + s, j * (packed ? 256 : 64), packed ? r / 8 : r);
  };
  if (t == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(addr(barriers + s)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (t == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s)
      issue(s);
  }
  const int wg = t / 128;
  const wide a = matrixDesc<packed>(addr(sm) + wg * 8192), b = matrixDesc<wpack>(addr(sm) + ST * AB);
  word z[24] = {};
  ready(barriers, 0);
  step<packed, wpack, 0>(z, a, b);
#pragma unroll 4
  for (int j = 1; j < K / 64; ++j) {
    const int s = j % ST;
    ready(barriers + s, (j / ST) & 1);
    step<packed, wpack, 1>(z, a + s * (AB / 16), b + s * (BB / 16));
    if (j - 1 + ST < K / 64) {
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      __syncthreads();
      if (t == 0)
        issue(j - 1 + ST);
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = r + 16 * (t / 32) + (t % 32) / 4 + side * 8;
    if (row < m) {
#pragma unroll
      for (int j = 0; j < 12; ++j)
        output[row * (N / 2) + c / 2 + 4 * j + (t & 3)] = z[2 * j + side];
    }
  }
}

static CUtensorMap makeMap(void *base, int w, int h, int bw, int bh, bool wide32) {
  static void *lib = dlopen("libcuda.so.1", RTLD_NOW);
  assert(lib);
  static auto encode =
      reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(dlsym(lib, "cuTensorMapEncodeTiled"));
  assert(encode);
  cuuint64_t dim[] = {(unsigned)w, (unsigned)h}, stride[] = {(unsigned)(w * (wide32 ? 4 : 2))};
  cuuint32_t box[] = {(unsigned)bw, (unsigned)bh}, step[] = {1, 1};
  CUtensorMap t{};
  CUresult rc = encode(&t, wide32 ? CU_TENSOR_MAP_DATA_TYPE_UINT32 : CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2,
                       base, dim, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
                       wide32 ? CU_TENSOR_MAP_SWIZZLE_NONE : CU_TENSOR_MAP_SWIZZLE_128B,
                       CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc) {
    fprintf(stderr, "map %d %d %d %d %d %d\n", w, h, bw, bh, wide32, int(rc));
    std::exit(3);
  }
  return t;
}

struct Buffers {
  word *src, *act, *weights, *dst;
  explicit Buffers(int m) {
    CK(cudaMalloc(&src, 2 * m * K));
    CK(cudaMalloc(&act, 2 * m * K));
    CK(cudaMalloc(&weights, 2 * N * K * count * 2));
    CK(cudaMalloc(&dst, 2 * m * N));
  }
  ~Buffers() {
    CK(cudaFree(src));
    CK(cudaFree(act));
    CK(cudaFree(weights));
    CK(cudaFree(dst));
  }
};
struct Bench {
  cudaGraphExec_t graph;
  cudaEvent_t start, end;
  template <class F> void capture(cudaStream_t stream, F f) {
    CK(cudaEventCreate(&start));
    CK(cudaEventCreate(&end));
    cudaGraph_t g;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < count; ++i)
      f(i);
    CK(cudaStreamEndCapture(stream, &g));
    size_t nodes = 0;
    CK(cudaGraphGetNodes(g, nullptr, &nodes));
    assert(nodes == 2 * count);
    CK(cudaGraphInstantiate(&graph, g, 0));
    CK(cudaGraphDestroy(g));
    CK(cudaGraphLaunch(graph, stream));
    CK(cudaStreamSynchronize(stream));
  }
  float elapsed(cudaStream_t stream) {
    CK(cudaEventRecord(start, stream));
    for (int i = 0; i < reps; ++i)
      CK(cudaGraphLaunch(graph, stream));
    CK(cudaEventRecord(end, stream));
    CK(cudaEventSynchronize(end));
    float ms;
    CK(cudaEventElapsedTime(&ms, start, end));
    return ms * 1000.0f / (count * reps);
  }
  ~Bench() {
    CK(cudaGraphExecDestroy(graph));
    CK(cudaEventDestroy(start));
    CK(cudaEventDestroy(end));
  }
};
static word rng = 8133949;
static int bit() {
  rng = 1664525 * rng + 1013904223;
  return (rng >> 31) ? 1 : -1;
}
static elem fp(int x) { return __half_as_ushort(__int2half_rn(x)); }
static int sign(elem x) { return x == 0x3c00 ? 1 : -1; }
template <int BM, int ST> void run(int m, cudaStream_t stream) {
  assert(m % 8 == 0 && (m == 1008 || m == 2000));
  const int mw = m * K / 2;
  Buffers b(m);
  CUtensorMap a = makeMap(b.act, K, m, 64, BM, false),
              x = makeMap(b.act, 4 * K, m / 8, 256, BM / 8, true);
  // Same 24 logical B matrices in two physical layouts. No timed reordering.
  CUtensorMap weight[2][count];
  // Flip which half of this allocation holds the ordinary layout.
  int bank = 0;
  auto slot = [&](int packed, int i) {
    return b.weights + ((packed ^ bank) * count + i) * (K * N / 2);
  };
  auto makeWeights = [&]() {
    for (int i = 0; i < count; ++i) {
      weight[0][i] = makeMap(slot(0, i), K, N, 64, 96, false);
      weight[1][i] = makeMap(slot(1, i), 4 * K, N / 8, 256, 96 / 8, true);
    }
  };
  makeWeights();
  constexpr int bytes = ST * ((BM + 96) * 128 + 8);
  using fn = decltype(&consumeTile<BM, ST, 0>);
  fn kernels[] = {consumeTile<BM, ST, 0>, consumeTile<BM, ST, 1>, consumeTile<BM, ST, 2>,
                  consumeTile<BM, ST, 3>};
  for (auto f : kernels)
    CK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  cudaLaunchConfig_t cfg{};
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = 1;
  attr.val.clusterDim.y = 2;
  attr.val.clusterDim.z = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  cfg.stream = stream;
  cfg.dynamicSmemBytes = bytes;
  cfg.blockDim = dim3(BM * 2);
  cfg.gridDim = dim3((m + BM - 1) / BM, N / 96);
  auto write = [&](int mode) {
    if (mode)
      writeTile<true><<<(mw / 4 + 255) / 256, 256, 0, stream>>>(b.src, b.act, mw);
    else
      writeTile<false><<<(mw / 4 + 255) / 256, 256, 0, stream>>>(b.src, b.act, mw);
    CK(cudaGetLastError());
  };
  auto read = [&](int mode, int row) {
    CK(cudaLaunchKernelEx(&cfg, kernels[mode], (mode & 1) ? x : a, weight[mode >> 1][row], b.dst, m));
  };
  Vec packed(m * K), src(m * K), normal(m * K), got(m * K), w(N * K), y(m * N), d(m * N);
  auto upload = [&](word *f, const Vec &v) {
    CK(cudaMemcpyAsync(f, v.data(), 2 * v.size(), cudaMemcpyHostToDevice, stream));
    CK(cudaStreamSynchronize(stream));
  };
  auto get = [&](word *f, Vec &v) {
    CK(cudaStreamSynchronize(stream));
    CK(cudaMemcpy(v.data(), f, 2 * v.size(), cudaMemcpyDeviceToHost));
  };
  Vec wr(N * K), wp(N * K), ref(m * N);
  // Slot i is the same dense B rotated by i rows, so every output can
  // be checked against a known rotation of the result at slot zero.
  auto prepare = [&](int i) {
    for (int j = 0; j < N; ++j)
      for (int k = 0; k < K; ++k) {
        elem value = w[((j + i) % N) * K + k];
        wr[j * K + k] = value;
        wp[(j / 8) * K * 8 + (k / 8) * 64 + (j % 8) * 8 + k % 8] = value;
      }
    upload(slot(0, i), wr);
    upload(slot(1, i), wp);
  };
  // Correctness before timing. First two sparse probes together observe every half word.
  for (int i = 0; i < m; ++i)
    for (int k = 0; k < K; ++k) {
      const int signBit = bit();
      const int mag = 1 + int((i * 1693u + k * 823u + rng) % 1023);
      normal[i * K + k] = packed[((i / 8 * (K / 8) + k / 8) * 8 + i % 8) * 8 + k % 8] =
          fp(signBit * mag);
    }
  for (int i = 0; i < m; ++i)
    for (int k = 0; k < K; ++k)
      src[(i / 8 * K + (k / 32) * 32 + (i % 8) * 4 + (k % 32) / 8) * 8 + k % 8] = normal[i * K + k];
  upload(b.src, src);
  for (int mode : {0, 1, 2, 3}) {
    write(mode & 1);
    get(b.act, got);
    assert(got == ((mode & 1) ? packed : normal));
    for (int pass = 0; pass < 2; ++pass) {
      std::fill(w.begin(), w.end(), 0);
      for (int j = 0; j < N; ++j)
        w[j * K + j + N * pass] = fp(1);
      prepare(0);
      CK(cudaMemsetAsync(b.dst, 0xff, 2 * m * N, stream));
      read(mode, 0);
      get(b.dst, y);
      for (int i = 0; i < m; ++i)
        for (int j = 0; j < N; ++j)
          assert(y[i * N + j] == normal[i * K + j + N * pass]);
    }
  }
  for (int i = 0; i < m; ++i)
    for (int k = 0; k < K; ++k)
      normal[i * K + k] = packed[((i / 8 * (K / 8) + k / 8) * 8 + i % 8) * 8 + k % 8] = fp(bit());
  for (auto &e : w)
    e = fp(bit());
  for (int i = 0; i < m; ++i)
    for (int k = 0; k < K; ++k)
      src[(i / 8 * K + (k / 32) * 32 + (i % 8) * 4 + (k % 32) / 8) * 8 + k % 8] = normal[i * K + k];
  upload(b.src, src);

  auto verify = [&](int layout, int index) {
    write(layout & 1);
    get(b.act, got);
    assert(got == ((layout & 1) ? packed : normal));
    read(layout, index);
    get(b.dst, d);
    if (layout == 0 && index == 0) {
      y = d;
      for (int i : {0, 1, 7, 8, 63, 64, m - 2, m - 1})
        for (int j = 0; j < N; ++j) {
          int sum = 0;
          for (int k = 0; k < K; ++k)
            sum += sign(normal[i * K + k]) * sign(w[j * K + k]);
          assert(y[i * N + j] == fp(sum) || (!sum && y[i * N + j] == 32768));
        }
    }
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < N; ++j)
        ref[i * N + j] = y[i * N + (j + index) % N];
    assert(d == ref);
  };
  for (bank = 0; bank < 2; ++bank) {
    makeWeights();
    for (int i = 0; i < count; ++i)
      prepare(i);
    for (int i = 0; i < count; ++i)
      for (int arm : {0, 1, 2, 3})
        verify(arm, i);
    printf("BANK %d %d\n", m, bank);
    printf("PASS %d %d %d %d %d\n", m, m * K, m * N, 8 * N, bytes);
    printf("CYCLIC %d %d %d %d\n", m, count, 2 * K * N * count, 4 * count);
    fflush(stdout);
    // Reverse part order after swapping B storage. Each part has a fresh baseline.
    for (int order = 0; order < 2; ++order) {
      const int part = (bank ^ order) ? 1 : 3;
      Bench harness[2];
      for (int arm = 0; arm < 2; ++arm) {
        const int layout = arm ? part : 0;
        CK(cudaMemsetAsync(b.dst, 0xff, 2 * m * N, stream));
        harness[arm].capture(stream, [&](int i) {
          write(layout & 1);
          read(layout, i);
        });
        // The final slot of the captured graph must agree with the direct run.
        get(b.dst, d);
        assert(d == ref);
      }
      auto clock = [&](int arm) { return harness[arm].elapsed(stream); };
      for (int i = 0; i < 4; ++i)
        clock(i & 1);
      // Eight all-parent quartets, followed by alternating ABBA and BAAB.
      // A here means original kernel, B means changed kernel.
      for (int trial = 0; trial < rounds; ++trial) {
        bool ongoing = trial >= 8;
        for (int p = 0; p < 4; ++p) {
          int arm = ongoing ? ((p == 1 || p == 2) ^ bool(trial & 1)) : 0;
          float us = clock(arm);
          assert(us > 0);
          printf("T %d %d %d %d %d %.8g\n", m, part, trial, p, arm, us);
        }
      }
      get(b.dst, d);
      assert(d == ref);
      verify(0, count - 1);
      verify(part, count - 1);
      fflush(stdout);
    }
  }
  printf("DONE %d\n", m);
}
int main() {
  cudaStream_t stream;
  CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  run<64, 8>(1008, stream);
  run<128, 6>(2000, stream);
  CK(cudaStreamDestroy(stream));
  puts("COMPLETE");
}
