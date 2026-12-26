// C++17 host-only, include at global scope. All FP16 values are raw binary16 words.
#pragma once
#include <stdint.h>
#include <vector>

namespace fixture {

struct Sample {
  std::vector<uint16_t> x, bias;
  std::vector<float> qbias;
  bool qpre, use_bias;
  int stride;
};

inline constexpr int cases = 9;

inline constexpr int expected_flag(int index) {
  return index < 0 || index >= cases ? -1 : int(index >= 7);
}

namespace detail {
struct Draw {
  uint32_t state;
  uint16_t half_word(int limit) {
    // Four normal exponent bins, |value| < 2^limit. All operations are unsigned.
    uint32_t v = state;
    v ^= v << 13;
    v ^= v >> 17;
    v ^= v << 5;
    state = v;
    const uint32_t exp = uint32_t(14 + limit) - ((v >> 10) & 3u);
    return uint16_t(((v >> 16) & 0x8000u) | (exp << 10) | (v & 1023u));
  }
};

inline constexpr uint16_t tag(int row, int key, int channel) {
  // Odd multipliers make each individual coordinate injective over its extent.
  const int id = (257 * row + 17 * key + 73 * channel) & 4095;
  return uint16_t((0x2c00 + id) | ((id & 1) << 15));
}

inline constexpr uint16_t ladder(int head, int stage) {
  // Two adjacent-half threshold probes, followed by both inclusive peak limits.
  constexpr uint16_t steps[4][4] = {
    {0, 0x48c0, 0x48c1, 0x4ce0},  // 0, 9.5, 9.5078125, 19.5
    {0, 0x48c1, 0x4ce0, 0x4ce1},  // 0, 9.5078125, 19.5, 19.515625
    {0xe400, 0xe400, 0xe400, 0xe400},  // -1024
    {0x63d0, 0x63d0, 0x63d0, 0x63d0},  // +1000
  };
  return steps[head][stage];
}
}  // namespace detail

// Absolute output oracle for cases 3 and 4. -1 means no exact oracle.
// channel is the full 0..127 output channel, including the head offset.
inline int expected_word(int index, const Sample& s, int row, int query, int channel) {
  if (index != 3 && index != 4) return -1;
  const int key = index == 3 ? 0 : (query + 53 * (channel / 32)) % 200;
  return s.x[(row * 200 + key) * 512 + 256 + channel];
}

inline Sample sample(int index) {
  Sample s{};
  if (index < 0 || index >= cases) return s;
  s.qpre = index != 0 && index != 2 && index != 5;
  s.use_bias = index == 2 || index == 5;  // Optional float qBias, separate from s.bias.
  s.stride = index == 2 ? 200 : (index == 5 ? 224 : 208);
  s.x.resize(200 * 200 * 512);
  s.bias.resize(4 * 200 * s.stride);
  s.qbias.resize(128);
  for (int c = 0; c < 128; ++c) {
    const float v = float(128 + c) / 1024.f;
    s.qbias[c] = (c & 1) ? -v : v;
  }

  detail::Draw rng{0x753962d1u + uint32_t(index < 6 ? index : 6) * 0x9e3779b9u};
  for (int r = 0; r < 200; ++r) {
    for (int pos = 0; pos < 200; ++pos) {
      uint16_t* x = s.x.data() + (r * 200 + pos) * 512;
      for (int c = 0; c < 128; ++c) {
        uint16_t q = 0, k = 0, v;
        if (index <= 2) {
          q = rng.half_word(index == 0 ? -3 : (s.qpre ? 0 : 1));
          k = rng.half_word(index == 0 ? -2 : 1);
          v = rng.half_word(index == 0 ? -1 : 1);
        } else {
          v = detail::tag(r, index == 3 ? 0 : pos, c);
          if (index == 4 || index == 5) k = rng.half_word(1);
          if (index == 5) {
            // Exactly -qbias[c], leaving a zero Q after the float addition.
            q = uint16_t((0x3000 + 8 * c) | ((c & 1) ? 0 : 0x8000));
          }
          if (index >= 6 && (r == 192 || r == 199) && pos == 199 && c == 127) {
            q = 0x3c00;  // 1.0, only at the final live query in head 3.
            const bool over = (index == 7 && r == 192) || (index == 8 && r == 199);
            k = over ? 0x63d2 : 0x63d0;  // 1001.0 or 1000.0
          }
        }
        x[c] = q;
        x[128 + c] = k;
        x[256 + c] = v;
        x[384 + c] = uint16_t(0x5800 + c);  // Distinct finite unused field.
      }
    }
  }

  for (int h = 0; h < 4; ++h) {
    for (int i = 0; i < 200; ++i) {
      uint16_t* b = s.bias.data() + (h * 200 + i) * s.stride;
      for (int j = 0; j < s.stride; ++j) {
        if (j >= 200) b[j] = index >= 4 ? 0x6400 : 0;  // +1024, must be masked
        else if (index <= 2) b[j] = rng.half_word(index == 0 ? -2 : 2);
        else if (index == 4) b[j] = j == (i + 53 * h) % 200 ? 0 : 0xdc00;  // -256
        else if (index == 5) b[j] = detail::ladder(h, j / 64);
        else b[j] = 0;
      }
    }
  }
  return s;
}

}  // namespace fixture
