// Exercise the narrow FP16 sparse-grid selector, bias gather and consumer.
// Build from the repository root and set -arch for the target GPU.
// nvcc -O3 -std=c++17 -arch=sm_86 --use_fast_math -Iaf3 \
//   af3/test_sparse_grid80.cu af3/src/sparsegrid80_tu.cu \
//   af3/src/sparsegrid80_s32_tu.cu -o test-sparse-grid80
// ./test-sparse-grid80
// To print a paired-runner record, run ./test-sparse-grid80 grid80 609 9 keep-tail 15
#include "src/sparsegrid80.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
namespace sg = sparsegrid80;
constexpr int heads = sg::HEADS, dims = sg::D_HEAD, width = heads * dims;
constexpr size_t guardBytes = 128;
static_assert(!LF_SPARSE_GRID80_ANISO && !LF_SPARSE_GRID80_QB16 && sg::NK_KEEP == 16,
              "build with the standard narrow sparse-grid shape");

void require(bool condition, const char* message) {
  if (condition) return;
  std::fprintf(stderr, "%s\n", message);
  std::exit(1);
}

void checked(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
  std::exit(1);
}

#define CUDA(call) checked((call), #call)

template <class T>
struct Buffer {
  explicit Buffer(size_t size) : size(size) { CUDA(cudaMalloc(&ptr, size * sizeof(T))); }
  ~Buffer() { CUDA(cudaFree(ptr)); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  void upload(const std::vector<T>& host) {
    CUDA(cudaMemcpy(ptr, host.data(), size * sizeof(T), cudaMemcpyHostToDevice));
  }

  std::vector<T> read() const {
    std::vector<T> host(size);
    CUDA(cudaMemcpy(host.data(), ptr, size * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
  }

  void poison(int byte, cudaStream_t stream) {
    CUDA(cudaMemsetAsync(ptr, byte, size * sizeof(T), stream));
  }

  T* ptr = nullptr;
  size_t size;
};

template <class T>
void checkGuard(const std::vector<T>& host, size_t elements, int poison, const char* name) {
  const auto* first = reinterpret_cast<const unsigned char*>(host.data() + elements);
  const auto* last = reinterpret_cast<const unsigned char*>(host.data() + host.size());
  require(std::all_of(first, last, [&](unsigned char byte) { return byte == poison; }), name);
}

template <class T>
unsigned long long fingerprint(const std::vector<T>& data) {
  unsigned long long hash = 14695981039346656037ull;
  const auto* bytes = reinterpret_cast<const unsigned char*>(data.data());
  for (size_t i = 0; i < data.size() * sizeof(T); ++i) {
    hash = (hash ^ bytes[i]) * 1099511628211ull;
  }
  return hash;
}

int dataOffset(int row, int head, int d) { return row * 7 + head * dims + d; }
int keyValue(int key, int terminal) { return key % 11 + (key / sg::BK == terminal ? 256 : 0); }
float biasShift(int head, int query) {
  constexpr int period = 2 * sg::QB;
  return (head * period + query % period) / 128.f;
}

void run(int n, int rows, bool keepTail, int repeats) {
  const int blocks = (n + sg::BK - 1) / sg::BK, terminal = blocks - 1;
  const int queries = (n + sg::QB - 1) / sg::QB, groups = (rows + sg::RB - 1) / sg::RB;
  const int stride = blocks * sg::BK;
  require(blocks > sg::NK_KEEP && blocks <= sg::MAX_NK_BLK, "invalid narrow key-block count");
  std::fprintf(stderr, "grid80 n=%d rows=%d %s\n", n, rows, keepTail ? "keep-tail" : "omit-tail");

  // Q, K and the gate are zero. Each query has a distinct log2 bias offset
  // within two consecutive tiles. All chosen keys in that query still have equal weight.
  // The expected attention is half of the mean V over the real chosen keys.
  // Poisoned padding must be excluded even when the physical tail wins.
  const size_t outSize = static_cast<size_t>(rows) * n * width;
  std::vector<half> qkvg(outSize * 4, __float2half(0.f));
  for (int r = 0; r < rows; ++r) {
    for (int k = 0; k < n; ++k) {
      half* v = qkvg.data() + (static_cast<size_t>(r) * n + k) * 4 * width + 2 * width;
      for (int h = 0; h < heads; ++h)
        for (int d = 0; d < dims; ++d)
          v[h * dims + d] = __float2half((dataOffset(r, h, d) + keyValue(k, terminal)) / 64.f);
    }
  }
  const size_t listCount = heads * queries;
  std::vector<half> bias(static_cast<size_t>(heads) * n * stride, __float2half(11.f));
  std::vector<int> indices(listCount * sg::NK_KEEP);
  std::vector<double> means(listCount);
  for (int h = 0; h < heads; ++h) {
    for (int q = 0; q < queries; ++q) {
      const int start = (q * 11 + h * 7) % terminal;
      const size_t list = h * queries + q;
      int count = 0, sum = 0, live = 0;
      for (int b = 0; b < blocks; ++b) {
        const bool keep = b == terminal ? keepTail : (b + terminal - start) % terminal < sg::NK_KEEP - keepTail;
        if (!keep) continue;
        indices[list * sg::NK_KEEP + count++] = b;
        for (int k = b * sg::BK; k < std::min(n, (b + 1) * sg::BK); ++k) {
          sum += keyValue(k, terminal);
          ++live;
        }
      }
      require(count == sg::NK_KEEP, "fixture produced the wrong selection budget");
      for (int i = q * sg::QB; i < std::min(n, (q + 1) * sg::QB); ++i) {
        half* biasRow = bias.data() + (static_cast<size_t>(h) * n + i) * stride;
        const float shift = biasShift(h, i);
        std::fill_n(biasRow, n, __float2half(shift - 12.f));
        const half chosen = __float2half(shift);
        for (int index = 0; index < count; ++index) {
          const int first = indices[list * sg::NK_KEEP + index] * sg::BK;
          std::fill(biasRow + first, biasRow + std::min(n, first + sg::BK), chosen);
        }
      }
      means[list] = static_cast<double>(sum) / live;
    }
  }

  cudaStream_t stream;
  CUDA(cudaStreamCreate(&stream));
  const auto layout = sg::layout(n, rows);
  const size_t selectedSize = sg::biasSelElements(n, rows);
  Buffer<half> input(qkvg.size()), pairs(bias.size()), output(outSize + guardBytes / sizeof(half)),
               gathered(selectedSize + guardBytes / sizeof(half));
  Buffer<unsigned char> metadata(layout.totalBytes + guardBytes);
  input.upload(qkvg);
  pairs.upload(bias);

  const auto launch = [&] {
    sg::launch(input.ptr, pairs.ptr, stride, output.ptr, n, rows, 1.f,
               metadata.ptr, gathered.ptr, nullptr, stream);
    CUDA(cudaGetLastError());
  };
  const auto check = [&](int poison) {
    auto actual = output.read();
    const auto meta = metadata.read();
    const auto packed = gathered.read();
    checkGuard(actual, outSize, poison, "output guard changed");
    checkGuard(meta, layout.totalBytes, poison, "metadata guard changed");
    checkGuard(packed, selectedSize, poison, "gathered bias guard changed");
    const size_t listBytes = indices.size() * sizeof(int);
    require(layout.offBidx + groups * listBytes <= layout.totalBytes, "fixture selection exceeds workspace");
    for (int g = 0; g < groups; ++g)
      require(std::memcmp(meta.data() + layout.offBidx + g * listBytes, indices.data(), listBytes) == 0,
              "wrong selected block");
    for (int g = 0; g < groups; ++g) {
      for (int h = 0; h < heads; ++h) {
        for (int q = 0; q < n; ++q) {
          const int* ids = indices.data() + (h * queries + q / sg::QB) * sg::NK_KEEP;
          const half* destination = packed.data() + ((static_cast<size_t>(g) * heads + h) * n + q) * sg::K_KEEP;
          for (int k = 0; k < sg::K_KEEP; ++k) {
            const int key = ids[k / sg::BK] * sg::BK + k % sg::BK;
            require(__half2float(destination[k]) == (key < n ? biasShift(h, q) : -65504.f), "wrong gathered bias");
          }
        }
      }
    }
    actual.resize(outSize);
    return actual;
  };
  const auto fresh = [&](int poison) {
    output.poison(poison, stream);
    metadata.poison(poison, stream);
    gathered.poison(poison, stream);
    launch();
    CUDA(cudaStreamSynchronize(stream));
    return check(poison);
  };

  const auto first = fresh(0x7f);
  double maxAbs = 0., error2 = 0., ref2 = 0.;
  for (int r = 0; r < rows; ++r) {
    for (int q = 0; q < n; ++q) {
      for (int h = 0; h < heads; ++h) {
        for (int d = 0; d < dims; ++d) {
          const double ref = (dataOffset(r, h, d) + means[h * queries + q / sg::QB]) / 128.;
          const float value = __half2float(first[(static_cast<size_t>(r) * n + q) * width + h * dims + d]);
          require(std::isfinite(value), "nonfinite or unwritten output");
          const double delta = value - ref;
          maxAbs = std::max(maxAbs, std::abs(delta));
          error2 += delta * delta;
          ref2 += ref * ref;
        }
      }
    }
  }
  const auto matches = [&](const std::vector<half>& other) {
    require(std::memcmp(other.data(), first.data(), outSize * sizeof(half)) == 0, "output changed across repeats");
  };
  require(maxAbs < 0.002, "attention differs from mean over real keys");
  matches(fresh(0xff));
  if (repeats) {
    cudaEvent_t start, end;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&end));
    for (int i = 0; i < 3; ++i) launch();
    std::vector<float> ms(repeats);
    for (auto& sample : ms) {
      CUDA(cudaEventRecord(start, stream));
      launch();
      CUDA(cudaEventRecord(end, stream));
      CUDA(cudaEventSynchronize(end));
      CUDA(cudaEventElapsedTime(&sample, start, end));
      require(std::isfinite(sample) && sample > 0, "invalid event duration");
    }
    matches(check(0xff));
    matches(fresh(0x5a));
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(end));

    cudaDeviceProp device{};
    int id, driver, runtime;
    CUDA(cudaGetDevice(&id));
    CUDA(cudaGetDeviceProperties(&device, id));
    CUDA(cudaDriverGetVersion(&driver));
    CUDA(cudaRuntimeGetVersion(&runtime));
    std::printf("{\"schema\":1,\"mode\":\"grid80\",\"n\":%d,\"param\":%d,\"fixture\":\"%s\",\"device\":\"",
                n, rows, keepTail ? "keep-tail" : "omit-tail");
    for (unsigned char byte : device.uuid.bytes) std::printf("%02x", static_cast<unsigned>(byte));
    std::printf("\",\"cc\":%d,\"driver\":%d,\"runtime\":%d,\"selection\":\"%016llx\","
                "\"output\":\"%016llx\",\"max_abs\":%.9g,\"rel_rms\":%.9g,\"ms\":[",
                device.major * 10 + device.minor, driver, runtime, fingerprint(indices), fingerprint(first),
                maxAbs, std::sqrt(error2 / ref2));
    for (int i = 0; i < repeats; ++i) std::printf("%s%.9g", i ? "," : "", ms[i]);
    std::puts("]}");
  }
  CUDA(cudaStreamDestroy(stream));
}

int number(const char* text, int min, int max) {
  char* end = nullptr;
  const long value = std::strtol(text, &end, 10);
  require(end != text && *end == '\0' && value >= min && value <= max, "integer argument out of range");
  return static_cast<int>(value);
}
}  // namespace

int main(int argc, char** argv) {
  require(argc == 1 || (argc == 6 && std::strcmp(argv[1], "grid80") == 0),
          "usage: test-sparse-grid80 [grid80 N ROWS {keep-tail|omit-tail} REPEATS]");
  require(sg::ready(), "narrow sparse-grid kernel unavailable on this GPU");
  if (argc == 1) {
    run(607, 1, true, 0);
    run(608, 8, true, 0);
    run(609, 9, true, 0);
    run(609, 9, false, 0);
    run(2048, 1, true, 0);
    run(2049, 1, true, 0);
    run(4095, 1, true, 0);
    run(4096, 1, true, 0);
    std::puts("narrow sparse-grid regression passed");
  } else {
    const bool keepTail = std::strcmp(argv[4], "keep-tail") == 0;
    require(keepTail || std::strcmp(argv[4], "omit-tail") == 0, "unknown fixture");
    run(number(argv[2], sg::K_KEEP + 1, sg::MAX_NK_BLK * sg::BK), number(argv[3], 1, 9),
        keepTail, number(argv[5], 1, 1000));
  }
}
