#pragma once
// Adapted from GH200 62bbeb0. LF_E8_SAT=1 counts e4m3 bytes at either
// ceiling in selected intermediate buffers. Run after the writer so CUDA
// graph replay counts every call. Ignore padding outside the live square.
namespace ef2sat {
__global__ void e8SatK(const uint8_t* __restrict__ p, size_t n, unsigned long long* __restrict__ out, size_t plane, size_t rowLen, size_t liveRows) {
  unsigned long long c = 0, t = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    if (plane && ((i % plane) / rowLen >= liveRows || i % rowLen >= liveRows)) continue;
    ++t; c += ((p[i] & 0x7Fu) == 0x7Eu);
  }
  for (int o=16; o>0; o/=2) {
    c += __shfl_down_sync(0xffffffffu, c, o);
    t += __shfl_down_sync(0xffffffffu, t, o);
  }
  if (!(threadIdx.x & 31)) {
    if (c) atomicAdd(out, c);
    if (t) atomicAdd(out + 1, t);
  }
}
inline std::map<std::string, unsigned long long*>& e8SatSites() { static LF_TLS std::map<std::string, unsigned long long*> m; return m; }
inline bool e8SatOn() { static const bool on = getenv("LF_E8_SAT") && atoi(getenv("LF_E8_SAT")); return on; }
inline void e8Sat(const char* site, const void* p, size_t n, size_t plane = 0, size_t rowLen = 1, size_t liveRows = 0) {
  if (!e8SatOn() || !p || !n) return;
  unsigned long long*& d = e8SatSites()[site];
  if (!d) { CK(cudaMalloc(&d, 16)); CK(cudaMemsetAsync(d, 0, 16, STREAM)); CK(cudaStreamSynchronize(STREAM)); }
  e8SatK<<<(unsigned)std::min<size_t>((n + 255) / 256, 4096), 256, 0, STREAM>>>(reinterpret_cast<const uint8_t*>(p), n, d, plane, rowLen, liveRows);
}
inline void e8SatReport() {
  if (!e8SatOn()) return;
  CK(cudaStreamSynchronize(STREAM));
  for (auto& [site, d] : e8SatSites()) {
    unsigned long long v[2] = { 0, 0 };
    CK(cudaMemcpy(v, d, 16, cudaMemcpyDeviceToHost));
    fprintf(stderr, "e8sat %-44s %12llu of %14llu bytes at the ceiling (%.3g ppm)%s\n", site.c_str(), v[0], v[1], v[1] ? 1e6 * (double)v[0] / (double)v[1] : 0.0,
            v[0] ? "  <-- CLIPPED" : "");
    CK(cudaMemsetAsync(d, 0, 16, STREAM));
  }
}
}  // namespace ef2sat
