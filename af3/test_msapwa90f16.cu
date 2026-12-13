// FP16 MSA pair-weighted averaging at both changes of tile shape.
// nvcc -O1 -std=c++17 -arch=sm_90a --use_fast_math --default-stream per-thread af3/test_msapwa90f16.cu -o /tmp/test-pwa16 -lcublas -lcublasLt -ldl
#include "src/common.cuh"
#include "src/flash.cuh"
// The model's weight cache and dispatch are unused in this kernel test.
template <class T> T* wpool(size_t);
namespace tri90 { int smCount(); }
#include "src/msapwa90.cuh"

// A sparse projection makes the expected value of every channel known
// independently of the packed layout. Multiples of 1/8 give exact FP32
// sums in either reduction order. Gate weights are zero, so sigmoid = 1/2.
__global__ void checkPwa16(const half* w, const half* x, const half* out,
                           int n, int np, int s, unsigned* first) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 8 * s * n * 32) return;
  int row = i / 32 % n, hs = i / (32 * n), h = hs / s;
  int c = h * 32 + i % 32, kx = (c * 17 + 3) % 64;
  float sum = 0;
  for (int k = 0; k < n; ++k)
    sum += __half2float(w[(h * n + row) * np + k]) * __half2float(x[((hs % s) * n + k) * 64 + kx]);
  half expected = __float2half_rn(sum * (c / 64 + 1) * 0.5f);
  if (__half2float(expected) != __half2float(out[i])) atomicMin(first, i);
}

int main() {
  using namespace mpwa90;
  CK(cudaStreamCreate(&STREAM));
  unsigned state = 17;
  auto data = [&](size_t rows, int n, int stride) {
    std::vector<half> a(rows * stride, __float2half(0.f));
    for (size_t r = 0; r < rows; ++r)
      for (int j = 0; j < n; ++j) {
        state = state * 1664525u + 1013904223u;
        a[r * stride + j] = ((int)(state >> 28) - 7) * 0.125f;
      }
    half* d;
    CK(cudaMalloc(&d, a.size() * sizeof(half)));
    CK(cudaMemcpy(d, a.data(), a.size() * sizeof(half), cudaMemcpyHostToDevice));
    return d;
  };
  std::vector<float> host(3 * 64 * 256, 0.f);
  for (int c = 0; c < 256; ++c) host[((c * 17 + 3) % 64) * 256 + c] = c / 64 + 1;
  float* weights;
  half* packed;
  CK(cudaMalloc(&weights, host.size() * sizeof(float)));
  CK(cudaMalloc(&packed, host.size() * sizeof(half)));
  CK(cudaMemcpy(weights, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
  constexpr int plane = 64 * 256;
  packMsaWeights16K<64><<<1, 256, 0, STREAM>>>(weights, weights + plane, weights + 2 * plane,
                                               packed, packed + plane, packed + 2 * plane);
  constexpr int vgBytes = 2 * 32768 + 2 * 8192 + 18432 + 512;
  smemAttr((msaVg16K<64, true, false>), vgBytes);
  for (int n : {16, 63, 64, 65, 195, 256, 261, 319, 320, 321, 522, 639, 640, 641, 783, 1400}) {
    const int s = 33, chunks = (n + 63) / 64, np = chunks * 64, elems = 8 * s * n * 32;
    const int grid = 8 * ((s + 3) / 4);
    half *w = data(8 * n, n, np), *x = data(s * n, 64, 64), *v, *gate, *out;
    CK(cudaMalloc(&v, 8 * s * 32 * np * sizeof(half)));
    CK(cudaMalloc(&gate, elems * sizeof(half)));
    unsigned *bad, first;
    CK(cudaMalloc(&out, elems * 2)); CK(cudaMalloc(&bad, sizeof(unsigned)));
    CK(cudaMemsetAsync(bad, 0xff, sizeof(unsigned), STREAM));
    PwaParams16 p{};
    p.n = n; p.S = s; p.heads = 8; p.sig16 = gate; p.out16 = out;
    makeMap2D128_F16(&p.tmW, w, 8 * n, np, n > 320 && n <= 640 ? 256 : 128, 64);
    makeMap2D128_F16(&p.tmV, v, 8 * s * 32, np, 128, 64);
    const int bytes = n > 640 ? 65600 : (n <= 320 ? 32768 : 65536) + chunks * 16384 + 64;
    if (n <= 320) smemAttr((pwa90ResV16_K<2, 2>), bytes);
    else if (n <= 640) smemAttr((pwa90ResV16_K<4, 1>), bytes);
    else smemAttr(pwa90Stream16K, bytes);
    for (int rep = 0; rep < 4; ++rep) {
      CK(cudaMemsetAsync(v, 0xff, 8 * s * 32 * np * sizeof(half), STREAM));
      CK(cudaMemsetAsync(gate, 0xff, elems * sizeof(half), STREAM));
      msaVg16K<64, true, false><<<228, 256, vgBytes, STREAM>>>(
          nullptr, x, nullptr, nullptr, nullptr, packed, packed + plane, v, gate, s, n, np);
      CK(cudaMemsetAsync(out, 0xff, elems * 2, STREAM));
      if (n <= 320) pwa90ResV16_K<2, 2><<<grid, 256, bytes, STREAM>>>(p, chunks);
      else if (n <= 640) pwa90ResV16_K<4, 1><<<grid, 512, bytes, STREAM>>>(p, chunks);
      else pwa90Stream16K<<<grid * ((n + 127) / 128), 256, bytes, STREAM>>>(p, chunks);
      checkPwa16<<<blocks(elems), 256, 0, STREAM>>>(w, x, out, n, np, s, bad);
    }
    CK(cudaStreamSynchronize(STREAM));
    CK(cudaMemcpy(&first, bad, sizeof(unsigned), cudaMemcpyDeviceToHost));
    if (first != ~0u) { fprintf(stderr, "%d tokens mismatch at %u\n", n, first); return 1; }
    printf("%d tokens matched\n", n);
    CK(cudaFree(x)); CK(cudaFree(w)); CK(cudaFree(v)); CK(cudaFree(gate)); CK(cudaFree(out)); CK(cudaFree(bad));
  }
  CK(cudaFree(weights)); CK(cudaFree(packed)); CK(cudaStreamDestroy(STREAM));
}
