// Standalone CPU regression for matrixjson::forRanges.
// c++ -std=c++17 -O2 -pthread test_matrixjson_forranges.cpp -o /tmp/test_matrixjson_forranges
// Run with AF3_HOST_POOL=0 and AF3_HOST_POOL=1.
#include "src/matrixjson.cuh"
#include <atomic>
#include <cstdio>
#include <string>
#include <vector>

struct RangeFailure { int k; };

int main() {
  int failures = 0;

  {
    std::atomic<int> seen[4]{};
    std::atomic<int> bad{0};
    matrixjson::forRanges(8, 4, [&](int k, int lo, int hi) {
      const int wantLo = (int)((long long)8 * k / 4);
      const int wantHi = (int)((long long)8 * (k + 1) / 4);
      if (lo != wantLo || hi != wantHi) ++bad;
      ++seen[k];
    });
    if (bad.load() != 0) {
      std::fprintf(stderr, "FAIL forRanges range boundaries\n");
      ++failures;
    }
    for (int k = 0; k < 4; ++k) {
      if (seen[k].load() != 1) {
        std::fprintf(stderr, "FAIL forRanges range %d ran %d times\n", k, seen[k].load());
        ++failures;
      }
    }
  }

  {
    const std::vector<float> values = {0.0f, -0.0f, 1.25f, 99.99f, -1.5f, 12.345f, 0.125f, 0.375f, 42.0f};
    std::string full;
    matrixjson::append(full, values, 3);
    for (int parts = 1; parts <= 4; ++parts) {
      const auto pieces = matrixjson::renderParts(values.data(), 3, parts);
      std::string joined;
      for (const auto& piece : pieces) joined += piece;
      if (joined != full) {
        std::fprintf(stderr, "FAIL renderParts byte parity with parts=%d\n", parts);
        ++failures;
      }
    }
  }

  // With the pool disabled, range 0 is the caller and ranges 1..3 are workers.
  for (int fail = 0; fail < 4; ++fail) {
    std::atomic<int> done{0};
    int caught = -1;
    try {
      matrixjson::forRanges(8, 4, [&](int k, int, int) {
        if (k == fail) throw RangeFailure{k};
        ++done;
      });
    } catch (const RangeFailure& e) { caught = e.k; }
    if (caught != fail || done.load() != 3) {
      std::fprintf(stderr, "FAIL forRanges exception in range %d: caught %d, done %d\n",
                   fail, caught, done.load());
      ++failures;
    }
  }

  {
    int caught = -1;
    try {
      matrixjson::forRanges(8, 4, [&](int k, int, int) { throw RangeFailure{k}; });
    } catch (const RangeFailure& e) { caught = e.k; }
    if (caught < 0 || caught >= 4) {
      std::fprintf(stderr, "FAIL forRanges concurrent exceptions: caught %d\n", caught);
      ++failures;
    }
  }

  if (failures) return 1;
  std::printf("PASS matrixjson_forRanges (%s)\n", matrixjson::hostPoolOn() ? "pool" : "threads");
  return 0;
}
