// Fixed BF16 [128,400,400] X*Y^T. Launch 132 blocks of 512 threads with SMEM bytes.
// ma, mb: {64,200,1}, SW128. mp: {200,64,1}, no swizzle. dst is the mp base.
namespace sq200 {
struct Params { CUtensorMap ma, mb, mp; uint16_t* dst; float alpha; };
constexpr int Side = 200, Panel = 128 * Side, Stage = 2 * Panel, Slots = 3;
constexpr int Output = Slots * Stage, Bars = Output + 3 * Panel;
// Account for the compiler-reserved static 1 KiB separately.
constexpr int SMEM = Bars + 2 * Slots * 8;
static_assert(SMEM + 1024 <= 232448 && SMEM == 230448 && Panel % 1024 == 0 && (40 + 3 * 152) * 128 <= 65536);

#if LF_TC8
using namespace tc8;

__device__ __forceinline__ void fringe(bool first, float (&d)[4], uint64_t y, uint64_t x) {
  asm volatile("{\n.reg .pred acc;\nsetp.ne.b32 acc, %6, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3}, %4, %5, acc, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "l"(y), "l"(x), "r"(first ? 0 : 1));
}

template<bool Corner, int Steps>
__device__ __forceinline__ void issue(uint32_t x, int w, bool start,
                                     float (&d)[100], float (&edge)[4], float (&tip)[4]) {
  const uint32_t y = x + Panel;
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
  for (int k = 0; k < Steps; ++k) {
    const uint32_t off = 32*k, rows = w * 64*128 + off;
    const bool first = start && k == 0;
    ctrSm::smmaN<200>(first, d, desc128(x + rows), desc128(y + off));
    const auto tail = desc128(x + 192*128 + off);
    fringe(first, edge, desc128(y + rows), tail);
    if constexpr (Corner) fringe(first, tip, desc128(y + 136*128 + off), tail);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ uint32_t scaled(float a, float x, float y) {
  return a == 1.f ? packB(x,y) : packB(a*x,a*y);
}

template<bool Corner>
__device__ __forceinline__ void consume(const Params& p, uint8_t* smem, int w) {
  auto* full = reinterpret_cast<uint64_t*>(smem + Bars);
  auto* empty = full + Slots;
  const int tid = threadIdx.x % 128, row = (tid / 32) * 16 + ((tid / 4) & 7), q = tid & 3;
  uint8_t* out = smem + Output + w * Panel;
  int slot = 0, lap = 0;
  for (int t = blockIdx.x; t < 512; t += gridDim.x) {
    float d[100], edge[4], tip[4];
#pragma unroll 1
    for (int k = 0; k < 6; ++k) {
      barWait(full + slot, lap & 1);
      issue<Corner,4>(su(smem) + slot * Stage, w, k == 0, d, edge, tip);
      if (k) {
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (tid == 0) barArrive(empty + (slot ? slot-1 : Slots-1));
      }
      slot = slot+1 == Slots ? 0 : slot+1;
      lap += slot == 0;
    }
    barWait(full + slot, lap & 1);
    issue<Corner,1>(su(smem) + slot * Stage, w, false, d, edge, tip);
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    if (tid == 0) barArrive(empty + (slot ? slot-1 : Slots-1));
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (tid == 0) barArrive(empty + slot);
    slot = slot+1 == Slots ? 0 : slot+1;
    lap += slot == 0;
#pragma unroll
    for (int j = 0; j < 100; ++j) asm volatile("" : "+f"(d[j]) :: "memory");
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      asm volatile("" : "+f"(edge[j]) :: "memory");
      if constexpr (Corner) asm volatile("" : "+f"(tip[j]) :: "memory");
    }
    const int c = t / 4, x = ((t >> 1) & 1) * Side, y = (t & 1) * Side;
    // WGMMA rows index Y for these products. Each lane writes two distinct X rows.
    auto* dst = p.dst + c*160000 + (x + 192 + 2*q)*400 + y;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int col = w*64 + row + h*8;
      const auto pair = scaled(p.alpha, edge[2*h], edge[2*h+1]);
      dst[col] = uint16_t(pair);
      dst[col+400] = uint16_t(pair >> 16);
    }
    if constexpr (Corner) {
      // Only rows 56..63 of the shifted Y panel are new, in warp 3's second half.
      if (row >= 48) {
        const auto pair = scaled(p.alpha, tip[2], tip[3]);
        dst[136+row+8] = uint16_t(pair);
        dst[136+row+8+400] = uint16_t(pair >> 16);
      }
    }
    if (t >= gridDim.x && tid == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1+w) : "memory");
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      auto* ptr = reinterpret_cast<uint32_t*>(out) + (row + 8*h) * (Side/2) + q;
#pragma unroll
      for (int j = 0; j < Side/8; ++j) {
        ptr[4*j] = scaled(p.alpha, d[4*j+2*h], d[4*j+2*h+1]);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1+w) : "memory");
    if (tid == 0) {
      asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                   :: "l"(&p.mp), "r"(su(out)), "r"(y), "r"(x + 64*w), "r"(c) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (tid == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
}

__global__ void __launch_bounds__(512, 1) squareK(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  auto* full = reinterpret_cast<uint64_t*>(smem + Bars);
  auto* empty = full + Slots;
  const int tid = threadIdx.x, w = __shfl_sync(~0u, tid >> 7, 0);
  if (tid == 0) {
    pfTmaps(&p.ma, &p.mb, &p.mp);
    for (int i = 0; i < Slots; ++i) { barInit(full+i, 1); barInit(empty+i, 3); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  if (w == 3) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 384) {
      int slot = 0, lap = 0;
      for (int t = blockIdx.x; t < 512; t += gridDim.x) {
        const int c = t / 4, x = ((t >> 1) & 1) * Side, y = (t & 1) * Side;
        for (int k = 0; k < 7; ++k) {
          if (lap) barWait(empty + slot, (lap-1) & 1);
          const uint32_t base = su(smem) + slot*Stage;
          barExpect(full + slot, Stage);
          tma3(base, &p.ma, full + slot, k*64, x, c);
          tma3(base+Panel, &p.mb, full + slot, k*64, y, c);
          slot = slot+1 == Slots ? 0 : slot+1;
          lap += slot == 0;
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 152;\n" ::: "memory");
  if (w == 0) consume<true>(p, smem, 0);
  else consume<false>(p, smem, w);
}
#else
__global__ void squareK(const __grid_constant__ Params p) {}
#endif
} // namespace sq200
