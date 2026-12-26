  // Narrow fixture, all 200x200 rows are real. D occupies the low half of
  // each K/V stage. It survives between adjacent items from the same group.
  static_assert(PerHead == 30 || PerHead == 33);
  static_assert(QSLOTS == 2 && NST == 4 && KV_ROW == 8192 && K_B == 4096 && STG == 16384);
  static_assert(!fixed && !compactKV && !compactBias && L::ZERO_Y);
  static_assert(L::THREADS == 640 && !HACC_PV_T && EARLY_REL && PIPE && EXP_FMA == 24);
  constexpr int tiles = 4, rowCount = 2, stageBytes = 16384, tailOff = 0;
  constexpr int biasOffset = tiles * stageBytes, panelSize = 208 * 128;
  constexpr int OQ = biasOffset + tiles * panelSize, slotSize = (208 + 80) * 64;
  constexpr int OOnes = OQ + 2 * slotSize, OBars = OOnes + 2048;
  static_assert(OBars + 256 == ThreeBytes && OQ % 1024 == 0 && panelSize % 1024 == 0);
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + OBars);
  uint64_t* empty = full + 4;
  uint64_t* qFull = empty + 4;
  uint64_t* qEmpty = qFull + 2;
  uint64_t* bBar = qEmpty + 2;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31, n = p.n;
  const int Wd = p.heads * D;
  const int h = blockIdx.x / PerHead, part = blockIdx.x % PerHead;
  const unsigned start = PerHead == 33 ? threeStart(part) : 5 * part;
  const unsigned num = PerHead == 33 ? threeCount(part) : 5;
  auto primaryRow = [](unsigned j) {
    if constexpr (PerHead == 33) return threePrimary(j);
    const int i = j % 3, g = j / 3;
    // D+2 for every continuation at either i=1 or i=2.
    return 4*g + (i == 0 ? 1 : (g % 5 == 3 ? i + 1 : 4 - i));
  };
  if (tid == 0) {
#pragma unroll
    for (int t = 0; t < 4; ++t) { barInit(full + t, 1); barInit(empty + t, 18); }
#pragma unroll
    for (int q = 0; q < 2; ++q) { barInit(qFull + q, 1); barInit(qEmpty + q, 18); }
    barInit(bBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + OOnes)[tid] = 0x3c003c00u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
    barExpect(bBar, 4 * panelSize);
#pragma unroll
    for (int t = 0; t < 4; ++t)
      tma3(su(smem) + biasOffset + t * panelSize, &m.b208, bBar, t * 64, 0, h);
  }
  // One issuing warp, two helper warps, one idle warp. Only the 18
  // reading warps participate in the resident bias mask barrier below.
  const int pw = (tid >> 5) & 3;
  if (wg == 4 && (pw == 0 || pw == 3)) {
    if (tid != 512) return;
#pragma unroll 1
    for (unsigned k = 0; k < num; ++k) {
      const unsigned j = start + k;
      const int i = j % 3, d = 4 * (j / 3), row = primaryRow(j);
      const bool fresh = k == 0 || i == 0;
      const unsigned qs = k & 1;
      const uint32_t q = su(smem) + OQ + qs * slotSize;
      if (k >= 2) {
        barWait(qEmpty + qs, ((k >> 1) - 1u) & 1u);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      }
      barExpect(qFull + qs, i == 2 ? 18432 : 17408);
      tma3(q, &m.q208, qFull + qs, 32*h, 0, row);
      tma3(q + 13312, i == 2 ? &m.q80 : &m.q64, qFull + qs, 32*h, 64*i, d);
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const uint32_t st = su(smem) + t * stageBytes;
        if (k) {
          barWait(empty + t, (k - 1u) & 1u);
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        }
        barExpect(full + t, fresh ? 16384 : 8192);
        if (fresh) {
          const bool two = row - d == 2;
          tma4(st, two ? &m.kv2 : &m.kv1, full + t, 32*h, t*64, 1, two ? d / 2 : d);
        } else {
          tma4(st + 8192, &m.kvRow, full + t, 32*h, t*64, 1, row);
        }
      }
    }
    return;
  }
  barWait(bBar, 0);
  if (tid < 208) {
    const int sw = (1 ^ (tid & 7)) << 4;
    const uint32_t f = 0xfc00fc00u;
    *reinterpret_cast<uint4*>(smem + biasOffset + 3 * panelSize + tid * 128 + sw) = make_uint4(f,f,f,f);
  }
  asm volatile("barrier.cta.sync 3, 576;\n" ::: "memory");
  if (wg == 4) {
    const bool onD = pw == 2;
    auto release = [&](uint64_t* b) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArrive(b);
    };
#pragma unroll 1
    for (unsigned k = 0; k < num; ++k) {
      const unsigned j = start + k, qs = k & 1;
      const bool active = !onD || j % 3 == 2;
      ThreeTail helper;
      barWait(qFull + qs, (k >> 1) & 1u);
      if (active) helper.load(p, su(smem) + OQ + qs * slotSize + (onD ? 17408 : 12288), h);
      release(qEmpty + qs);
      auto nextStage = [&](auto tag) {
        constexpr int t = decltype(tag)::value;
        barWait(full + t, k & 1u);
        if (active) helper.step<t == 3 ? 16 : 64, t == 0>(
          su(smem) + t * stageBytes + (onD ? 0 : 8192),
          su(smem) + biasOffset + t * panelSize + 192 * 128);
        release(empty + t);
      };
      nextStage(std::integral_constant<int, 0>{});
      nextStage(std::integral_constant<int, 1>{});
      nextStage(std::integral_constant<int, 2>{});
      nextStage(std::integral_constant<int, 3>{});
      if (active) helper.store(p, onD ? int(4 * (j / 3)) : primaryRow(j), h);
    }
    return;
  }
