// F16 synthetic projection writers. Source and destination are distinct arrays
// of aligned uint4. Inputs are ordinary row-major groups of eight packed halves.
// Layout 0 is row-major. Layout 1 uses an unswizzled wide UINT32 TMA reader.
namespace wide200 {

// <<<200,160>>>. Allocate 1008*96 vectors per buffer. Rows 1000..1007
// remain untouched, so initialize that suffix identically in both arms.
template<int layout>
__global__ void __launch_bounds__(160,4)
gaaWriter(const uint4* __restrict__ input, uint4* __restrict__ output) {
  static_assert(layout == 0 || layout == 1);
  const unsigned tid = threadIdx.x, lane = tid & 31;
  const unsigned row = (tid >> 5)*200 + blockIdx.x;
  const unsigned src = row*96 + lane;
  // Each warp owns one row. Pre-apply SW128 within aligned 8x64 panels.
  const unsigned dst = (row >> 3)*768 + (lane >> 3)*64
                     + (row & 7)*8 + ((lane ^ row) & 7);
#pragma unroll
  for (unsigned h = 0; h < 3; ++h) {
    const uint4 v = input[src + h*32];
    output[layout ? dst + h*256 : src + h*32] = v;
  }
}

// <<<dim3(8,16),256>>>. Allocate 1008*192 vectors per buffer. Each CTA owns
// 128 rows by 96 output columns, including the 8 physical padding rows.
template<int layout>
__global__ void __launch_bounds__(256,1)
upWriter(const uint4* __restrict__ input, uint4* __restrict__ output) {
  static_assert(layout == 0 || layout == 1);
  const unsigned tid = threadIdx.x, lane = tid & 31;
  const unsigned base = blockIdx.x*128 + (tid >> 5)*16 + (lane >> 2);
  const unsigned vcol = blockIdx.y*12 + (lane & 3);
#pragma unroll
  for (unsigned side = 0; side < 2; ++side) {
    const unsigned row = base + side*8;
    if (row < 1008) {
      const unsigned src = row*192 + vcol;
      // Eight contiguous rows of one 8-wide K group per 128-byte line.
      const unsigned dst = (row >> 3)*1536 + vcol*8 + (row & 7);
#pragma unroll
      for (unsigned j = 0; j < 3; ++j) {
        const uint4 v = input[src + j*4];
        output[layout ? dst + j*32 : src + j*4] = v;
      }
    }
  }
}

// <<<dim3(16,8),384,171008>>> in both arms after setting the dynamic
// limit. The plain arm uses the first 18,432 bytes for 12 private warp tiles.
// Inputs and outputs are 1008*96 vectors, of which 1000*96 are active.
template<int layout>
__global__ void __launch_bounds__(384,1)
outWriter(const uint4* __restrict__ input, uint4* __restrict__ output) {
  static_assert(layout == 0 || layout == 1);
  extern __shared__ __align__(16) unsigned int outScratch[];
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3;
  const int lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int h = blockIdx.x, b = blockIdx.y;
  const int groups = b < 5 ? 3 : (b == 7 ? 1 : 2);
  if (wg >= groups) return;
  const int sample = b < 5 ? b : 2*(b-5)+wg;
  const int tile = b < 5 ? (wg == 2 ? 3 : wg) : 2;
  const int first = tile*64 + warp*16;
  const int base = sample*200 + first;

  // Stand-in for 12 final packed pairs in registers. Same row-major
  // LDG.32 addresses and same masked tail for either store path.
  const auto* src = reinterpret_cast<const unsigned int*>(input);
  unsigned int values[6][2];
#pragma unroll
  for (int j = 0; j < 6; ++j) {
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      unsigned int word = 0;
      if (first + side*8 < 200) {
        const int i = (base + side*8 + g)*384 + h*24 + j*4 + q;
        asm volatile("ld.global.u32 %0, [%1];\n" : "=r"(word) : "l"(src+i) : "memory");
      }
      values[j][side] = word;
    }
  }
  asm volatile("" ::: "memory");
  if constexpr (layout == 1) {
    auto* dst = reinterpret_cast<unsigned int*>(output);
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        if (first + side*8 < 200)
          dst[((base/8+side)*96 + h*6 + j)*32 + lane] = values[j][side];
      }
    }
  } else {
    auto* tileWords = outScratch + (tid >> 5)*384;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      const int col = (j*4 + q) ^ (g & 4);
      tileWords[g*24 + col] = values[j][0];
      tileWords[(g+8)*24 + col] = values[j][1];
    }
    __syncwarp();
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int u = k*32 + lane, r = u/6, v = u%6;
      if (first + r < 200) {
        const int col = v ^ ((r & 4) >> 2);
        output[(base+r)*96 + h*6 + v] = reinterpret_cast<const uint4*>(tileWords)[r*6+col];
      }
    }
  }
}

// Host oracles enumerate logical coordinates independently of CTA geometry.
template<int layout>
inline void gaaReference(const uint4* input, uint4* output) {
  static_assert(layout == 0 || layout == 1);
  for (int r = 0; r < 1000; ++r) {
    for (int c = 0; c < 768; c += 8) {
      const int src = (r*768 + c)/8;
      const int panel = (r/8)*12 + c/64;
      const int raw = panel*64 + (r%8)*8 + c%64/8;
      output[layout ? raw ^ ((raw >> 3) & 7) : src] = input[src];
    }
  }
}

template<int layout>
inline void upReference(const uint4* input, uint4* output) {
  static_assert(layout == 0 || layout == 1);
  for (int r = 0; r < 1008; ++r) {
    for (int c = 0; c < 1536; c += 8) {
      const int src = (r*1536 + c)/8;
      const int core = (r/8)*192 + c/8;
      output[layout ? core*8 + r%8 : src] = input[src];
    }
  }
}
template<int layout>
inline void outReference(const uint4* input, uint4* output) {
  static_assert(layout == 0 || layout == 1);
  for (int r = 0; r < 1000; ++r) {
    for (int c = 0; c < 768; c += 8) {
      const int src = (r*768 + c)/8;
      const int core = (r/8)*96 + c/8;
      output[layout ? core*8 + r%8 : src] = input[src];
    }
  }
}
} // namespace wide200
