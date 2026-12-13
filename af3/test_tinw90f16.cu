// Compare every bit of both BF16 planes and the FP16 gate on every launch.
// nvcc -std=c++17 -arch=sm_90a -O2 --use_fast_math --default-stream per-thread af3/test_tinw90f16.cu -o /tmp/test-tinw16 -lcublas -lcublasLt -ldl
// /tmp/test-tinw16 [tokens=783] [repeats=250]
#include "src/common.cuh"
#include "src/triingemm.cuh"

__global__ void comparePlanes(const uint16_t* ref, const uint16_t* got, size_t count, unsigned* first) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count && ref[i] != got[i]) atomicMin(first, (unsigned)i);
}

int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 783, reps = argc > 2 ? atoi(argv[2]) : 250;
  if (n < 64 || n > 1400 || reps < 1) return 2;
  const int np = n >= 640 ? (n + 15) / 16 * 16 : (n + 7) / 8 * 8;
  constexpr int C = 384, weights = 5 * C * C;
  using B = __nv_bfloat16;
  const size_t pp = (size_t)np * np, plane = pp * C;
  CK(cudaStreamCreate(&STREAM));
  unsigned seed = 134;
  auto randomPlane = [&](size_t count, float scale) {
    std::vector<half> h(count);
    for (auto& v : h) {
      seed = 1664525u * seed + 1013904223u;
      v = ((int)(seed >> 16) - 32768) * scale;
    }
    half* d;
    CK(cudaMalloc(&d, count * 2));
    CK(cudaMemcpy(d, h.data(), count * 2, cudaMemcpyHostToDevice));
    return d;
  };
  half* x = randomPlane(plane, 1.f / 16384);
  half* w = randomPlane(weights, 1.f / 655360);
  half *packed[2], *ref, *got;
  CK(cudaMalloc(&ref, plane * 6)); CK(cudaMalloc(&got, plane * 6));
  unsigned* first;
  CK(cudaMalloc(&first, sizeof(unsigned)));
  float* mask;
  std::vector<float> h(n * n);
  for (int i = 0; i < n * n; ++i) h[i] = i % 13 ? 1.f : 0.f;
  CK(cudaMalloc(&mask, h.size() * 4));
  CK(cudaMemcpy(mask, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
  for (int i = 0; i < 2; ++i) {
    CK(cudaMalloc(&packed[i], weights * 2));
    triInGemmPackK<<<blocks(weights), 256, 0, STREAM>>>(w, w + C*C*2, w + C*C*4, C, packed[i], i != 0);
  }
  smemAttr((triInGemmK<C, B>), triInGemmSmem());
  for (int m = 0; m < 2; ++m) {
    CK(cudaMemsetAsync(first, 0xff, sizeof(unsigned), STREAM));
    const float* pm = m ? mask : nullptr;
    triInGemmK<C, B><<<dim3(15, (pp + 127) / 128), 128, triInGemmSmem(), STREAM>>>(
        x, nullptr, pm, packed[0], (B*)ref, (B*)(ref + plane), ref + 2 * plane, n, np, pp);
    for (int r = 0; r < reps; ++r) {
      CK(cudaMemsetAsync(got, 0xff, plane * 6, STREAM));
      tinw90::run16(x, packed[1], pm, got, got + plane, got + 2 * plane, n, np);
      comparePlanes<<<blocks(3 * plane), 256, 0, STREAM>>>((uint16_t*)ref, (uint16_t*)got, 3 * plane, first);
    }
    CK(cudaStreamSynchronize(STREAM));
    unsigned bad;
    CK(cudaMemcpy(&bad, first, sizeof(unsigned), cudaMemcpyDeviceToHost));
    if (bad != ~0u) {
      fprintf(stderr, "mask %d plane %zu mismatch at element %zu\n", m, bad / plane, bad % plane);
      return 1;
    }
    printf("%d tokens mask %d matched %d launches\n", n, m, reps);
  }
}
