// Four 192-by-208 rectangles and a separate center, for 128 independent
// P = BF16(alpha * X Y^T) products. Each operand is BF16 [128][400][400].
// Launch exactly 132 CTAs of 384 threads. P must not alias either input.
namespace sq192 {
struct Params {
  // Input boxes are 64 x named extent x 1, K contiguous, SW128.
  CUtensorMap x192, y208, y192, x208, x16, y16;
  // Output boxes are 200 x 64 x 1 plain, 64 x 200 x 1 SW128.
  CUtensorMap out, outT;
  uint16_t* dst;
  float alpha;
};
constexpr int N = 400, NW = 3, NST = 3, BN = 208, OUT = 200;
constexpr int A_BYTES = 192 * 128, STAGE = (192 + BN) * 128;
constexpr int STG = 64 * OUT * 2, OFF_C = NST * STAGE, OFF_BAR = OFF_C + NW * STG;
// Account for the compiler-reserved static 1 KiB separately.
constexpr int SMEM = OFF_BAR + 2 * NST * 8;
constexpr int CENTER_RING = 7, CENTER_A = 64 * 128, CENTER_STAGE = CENTER_A + 16 * 128;
constexpr int CENTER_COUNT = NW * CENTER_RING, CENTER_BAR = CENTER_COUNT * CENTER_STAGE;
static_assert(SMEM + 1024 <= 232448 && SMEM == 230448 && SMEM <= 232448);
static_assert(CENTER_BAR + 2 * CENTER_COUNT * 8 <= SMEM);
static_assert(STAGE % 1024 == 0 && STG % 1024 == 0 && CENTER_STAGE % 1024 == 0);
static_assert(NW == 3 && NST == 3 && CENTER_RING == 7);

#if LF_TC8
using namespace tc8;
CTR_DEVI uint32_t scaled(float v0, float v1, float a) {
  return (a == 1.f) ? packB(v0,v1) : packB(a*v0,a*v1);
}

// Same FP32 accumulation and K16 steps as the main path. Only the first
// 16 rows carry output. Rows 16..63 of the private A panel are zero.
CTR_DEVI void smallMma(bool first, float (&d)[8], uint64_t a, uint64_t b) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
      "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "l"(a), "l"(b), "r"(first ? 0 : 1));
}

// Each center WG reads and refills its own seven slots. Its WGMMA wait
// completes the previous read before the same WG leader reuses that slot.
CTR_DEVI void centerLoad(const Params& p, uint8_t* smem, uint64_t* full,
                         int base, int k, int c) {
  const uint32_t st = su(smem) + (base + k) * CENTER_STAGE;
  barExpect(full + k, 2 * 16 * 128);
  tma3(st, &p.x16, full + k, k*64, 192, c);
  tma3(st + CENTER_A, &p.y16, full + k, k*64, 192, c);
}

CTR_DEVI void centers(const Params& p, uint8_t* smem, int wg, int wiw, int lane) {
  const int base = wg * CENTER_RING;
  const int first = 4 * wg + (int(blockIdx.x) - 128);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + CENTER_BAR) + base;
  const bool lead = wiw == 0 && lane == 0;
  if (lead) {
#pragma unroll
    for (int k = 0; k < CENTER_RING; ++k) centerLoad(p,smem,full,base,k,first);
  }
  int pass = 0;
  for (int c = first; c < 128; c += 12, ++pass) {
    float d[8];
#pragma unroll
    for (int k = 0; k < CENTER_RING; ++k) {
      barWait(full + k, pass & 1);
      const uint32_t st = su(smem) + (base + k) * CENTER_STAGE;
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
      for (int s = 0; s < (k == 6 ? 1 : 4); ++s)
        smallMma(k == 0 && s == 0, d, desc128(st + s*32), desc128(st + CENTER_A + s*32));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      if (k >= 1) {
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (lead && c+12 < 128) centerLoad(p,smem,full,base,k-1,c+12);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (lead && c+12 < 128) centerLoad(p,smem,full,base,6,c+12);
#pragma unroll
    for (int i = 0; i < 8; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
    if (wiw == 0) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = 192 + (lane >> 2) + 8*h;
        auto row = reinterpret_cast<uint32_t*>(p.dst + (c*N + r)*N + 192);
#pragma unroll
        for (int j = 0; j < 2; ++j)
          row[4*j+(lane&3)] = scaled(d[4*j+2*h], d[4*j+2*h+1], p.alpha);
      }
    }
  }
}

// The launch order keeps all four roles of a plane on the same pass.
//   role   A       B       stored rows    stored columns
//    0     X0      Y0        0..191          0..207
//    1     Y208    X0        0..207        208..399
//    2     X208    Y192    208..399        192..399
//    3     Y0      X192    192..399          0..191
CTR_DEVI void rectLoad(const Params& p, uint8_t* smem, uint64_t* full,
                       int slot, int k, int c) {
  const int role = blockIdx.x & 3;
  const bool rev = role & 1;
  const int a = (role == 1 || role == 2) ? 208 : 0;
  const int b = (role & 2) ? 192 : 0;
  const uint32_t st = su(smem) + slot * STAGE;
  barExpect(full + slot, STAGE);
  tma3(st, rev ? &p.y192 : &p.x192, full + slot, k*64, a, c);
  tma3(st + A_BYTES, rev ? &p.x208 : &p.y208, full + slot, k*64, b, c);
}

// Only WG leaders arrive, after wait_group has retired this panel. Thread 0
// waits for all three arrivals in the old phase before refilling the slot.
// Releasing panels 4,5,6 prefetches the next plane's panels 0,1,2.
CTR_DEVI void recycle(const Params& p, uint8_t* smem, uint64_t* full,
                      int slot, int phase, int k, int c) {
  auto* empty = full + NST + slot;
  barArrive(empty);
  if (threadIdx.x == 0) {
    const int next = k + NST;
    const bool wrap = next >= 7;
    const int plane = c + (wrap ? 32 : 0);
    if (plane < 128) {
      barWait(empty,phase);
      rectLoad(p,smem,full,slot,wrap ? next-7 : next,plane);
    }
  }
}

CTR_DEVI void rectangles(const Params& p, uint8_t* smem, int wg) {
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + OFF_BAR);
  int slot = 0, phase = 0;
  const int first = blockIdx.x >> 2;
  if (threadIdx.x == 0) {
#pragma unroll
    for (int k = 0; k < NST; ++k) rectLoad(p,smem,full,k,k,first);
  }
  const bool lead = (threadIdx.x & 127) == 0;
#pragma unroll 1
  for (int pass = 0; pass < 4; ++pass) {
    const int plane = first + pass*32;
    float d[BN/2];
#pragma unroll 1
    for (int k = 0; k < 6; ++k) {
      barWait(full + slot, phase);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t st = su(smem) + slot * STAGE;
#pragma unroll
      for (int s = 0; s < 4; ++s)
        ctrSm::smmaN<BN>(k == 0 && s == 0,d,desc128(st + wg*8192 + s*32),desc128(st + A_BYTES + s*32));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      if (k) {
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        // If slot is zero, its predecessor belongs to the previous lap.
        if (lead) recycle(p,smem,full,slot ? slot-1 : NST-1,phase ^ (slot == 0),k-1,plane);
      }
      if (++slot == NST) { slot = 0; phase ^= 1; }
    }
    barWait(full + slot, phase);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    const uint32_t st = su(smem) + slot * STAGE;
    ctrSm::smmaN<BN>(false,d,desc128(st + wg*8192),desc128(st + A_BYTES));
    asm volatile("wgmma.commit_group.sync.aligned;\n"
                 "wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    if (lead) recycle(p,smem,full,slot ? slot-1 : NST-1,phase ^ (slot == 0),5,plane);
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (lead) recycle(p,smem,full,slot,phase,6,plane);
    if (++slot == NST) { slot = 0; phase ^= 1; }
#pragma unroll
    for (int i = 0; i < BN/2; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
    if (lead && pass) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    const int lane = threadIdx.x & 31, wiw = (threadIdx.x >> 5) & 3;
    const int role = blockIdx.x & 3, c = plane;
    const bool rev = role & 1;
    const int a0 = ((role == 1 || role == 2) ? 208 : 0) + 64 * wg;
    const int b = (role & 2) ? 192 : 0;
    const int g = lane >> 2, q = lane & 3;
    uint8_t* stg = smem + OFF_C + wg * STG;
    const float al = p.alpha;
    if (rev) {
      // Every 8x8 source fragment becomes eight rows of the 64-wide
      // transposed SW128 store. A row's low 3 bits select its 16B bank group.
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t sw = (32*wiw + 16*h) ^ ((lane & 7) << 4);
#pragma unroll
        for (int grp = 0; grp < 6; ++grp) {
          uint32_t v[4];
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            const int i = 4*(4*grp+t) + 2*h;
            v[t] = scaled(d[i], d[i+1], al);
          }
          const uint32_t adr = su(stg) + (32*grp+lane)*128 + sw;
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(adr), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory");
        }
        const uint32_t adr = su(stg) + (192+(lane&7))*128 + sw;
        const uint32_t val = scaled(d[96+2*h],d[97+2*h],al);
        asm volatile("stmatrix.sync.aligned.m8n8.x1.trans.shared.b16 [%0], {%1};\n"
                     :: "r"(adr), "r"(val) : "memory");
        const uint32_t edge = scaled(d[100+2*h],d[101+2*h],al);
        uint16_t* s = p.dst + (c*N+b+200+2*q)*N + a0 + 16*wiw + g + 8*h;
        s[0] = uint16_t(edge);
        s[N] = uint16_t(edge >> 16);
      }
    } else {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = 16*wiw + g + 8*h;
        auto row = reinterpret_cast<uint32_t*>(stg + r*OUT*2) + q;
#pragma unroll
        for (int j = 0; j < OUT/8; ++j)
          row[4*j] = scaled(d[4*j+2*h],d[4*j+2*h+1],al);
        auto tail = reinterpret_cast<uint32_t*>(p.dst + (c*N+a0+r)*N + b + 200);
        tail[q] = scaled(d[100+2*h],d[101+2*h],al);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    if (lead) {
      const CUtensorMap* out = rev ? &p.outT : &p.out;
      asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2,%3,%4}], [%1];\n"
                   :: "l"(out), "r"(su(stg)), "r"(rev ? a0 : b), "r"(rev ? b : a0), "r"(c) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (lead) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
}
#endif

__global__ void __launch_bounds__(384,1) squareK(const __grid_constant__ Params p) {
#if LF_TC8
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0);
  const int wiw = (tid >> 5) & 3, lane = tid & 31;
  const bool middle = blockIdx.x >= 128;
  if (middle) {
    for (int j = tid; j < CENTER_COUNT*(48*128/16); j += 384) {
      const int off = (j/384)*CENTER_STAGE + 16*128 + (j%384)*16;
      *reinterpret_cast<uint4*>(smem+off) = make_uint4(0,0,0,0);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (tid == 0) {
    const int count = middle ? CENTER_COUNT : NST;
    auto full = reinterpret_cast<uint64_t*>(smem + (middle ? CENTER_BAR : OFF_BAR));
    for (int i = 0; i < count; ++i) {
      barInit(full+i,1);
      if (!middle) barInit(full+NST+i,NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  if (middle) centers(p,smem,wg,wiw,lane);
  else rectangles(p,smem,wg);
#endif
}
} // namespace sq192
