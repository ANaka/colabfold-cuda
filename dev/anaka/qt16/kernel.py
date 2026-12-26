"""Generate an isolated, fixed-layout QT16 FP16/B8 kernel inside tk90.

The caller provides the pinned header as text. Reuse the original score, tail
masking, PV and output arithmetic instead of maintaining a second copy.
"""


def candidate(text):
    """Return the definition to place immediately after tok90_5s2qK."""
    name = ' tok90_5s2qK(const __grid_constant__ Params p) {'
    if text.count(name) != 1:
        raise ValueError('expected one stock 5s2q kernel')
    start = text.index(name)
    stock = text[start:text.index('\n#endif\n}', start)]

    def section(first, end):
        i = stock.index(first)
        return stock[i:stock.index(end, i + len(first))]

    # Retrieve only the active paths for <false,48,true,2,true>.
    scale = section('  barWait(qFull, 0);\n  auto scaleQ128', '  scaleQ128(qp0);')
    bias = section('  auto loadBiasAddr =', '  auto loadBiasSlot =')
    qk = section('  auto runQKSlot =', '  auto loadBiasQK =')
    soft = section('  auto doSoftPVS192 =', '  auto doQ =')
    steps = section('  doStep(0, std::integral_constant<int, 64>', '  if constexpr (BS) asm volatile')
    write = section('  auto writeOut =', '  if constexpr (C468) {')
    if ('tokLoadBiasB8<keys>' not in bias or 'mmaS48_SS' not in qk or
            'fl90::ex2h2Fold192s' not in soft or 'tokCheckApproxOvf' not in write):
        raise ValueError('incompatible arithmetic in the stock header')
    return ''.join((_PRODUCER, _ROUTES, scale, _ACC, bias, qk, soft,
                    _STEP, steps, _RETIRE, write, _OUT))


_PRODUCER = r'''
struct LayQT16 {
  static constexpr int THREADS = 768;
  static constexpr int NB = 2, NKV = 3;
  static constexpr int PLANE128 = 8192;
  static constexpr int B_PANEL = 4096, B_SLOT = 4 * B_PANEL;
  static constexpr int KV_SLOT = 4 * PLANE128, KV_TX = 3 * KV_B;
  static constexpr int Q_SLOT = 5 * PLANE128, G_TX = 5 * KV_B;
  static constexpr int KV_OFF = NB * B_SLOT;
  static constexpr int Q_OFF = KV_OFF + NKV * KV_SLOT;
  static constexpr int BARS = Q_OFF + 2 * Q_SLOT;
  static constexpr int BYTES = BARS + (2 * NB + 2 * NKV + 3) * 8 + 1024;
};
static_assert(BQ == 64 && BK == 64 && D == 48 && KV_B == 6144, "QT16 dimensions");
static_assert(LayQT16::G_TX <= LayQT16::KV_SLOT && LayQT16::BYTES == 214120, "QT16 layout");

// Launch 128 CTAs of 768 threads. Host selects QT16, 5 samples, 16 heads,
// LAST_W=48. p.mq32/p.mq are SW128 depth 3/2, p.mg/g2 are dense depth 3/2,
// p.mb is the 64 x 256 x 1 SW64 uint8 box with a padded key axis.
__global__ void __launch_bounds__(LayQT16::THREADS, 1)
tok90_QT16K(const __grid_constant__ Params p, const __grid_constant__ CUtensorMap g2) {
#if LF_FL90
  using L = LayQT16;
  constexpr bool E8 = false, PV_HACC = true, APPROX = true, S192 = true;
  constexpr bool ONES = true, B8 = true, ONE_FENCE = false;
  constexpr int LAST_W = 48, NB = L::NB, NKV = L::NKV;
  extern __shared__ uint8_t smem_raw_qt16[];
  uint8_t* smem = smem_raw_qt16 + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw_qt16) & 1023u)) & 1023u);
  uint64_t* bFull   = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* bEmpty  = bFull + NB;
  uint64_t* kvFull  = bEmpty + NB;
  uint64_t* kvEmpty = kvFull + NKV;
  uint64_t* qFull   = kvEmpty + NKV;
  uint64_t* g0Full  = qFull + 1;
  uint64_t* g1Full  = g0Full + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31;
  const int n = p.n, tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  const int item = (int)blockIdx.x, h = item >> 3;
  const int side = item & 1, qBase = 2 * (item & 6);

  // The fourth plane is padding so a compact 30 KiB gate fits one dead slot.
  // Initialize 1/256 at logical chunk 6, which the 48-column SW128 TMA skips.
  for (int idx = tid; idx < NKV * 4 * 64 * 4; idx += L::THREADS) {
    const int u = idx & 3, r = (idx >> 2) & 63, sp = idx >> 8;
    const int chunk = 6 ^ (r & 7);
    reinterpret_cast<uint32_t*>(smem + L::KV_OFF + sp * L::PLANE128 + r * 128 + (chunk << 4))[u] = 0x1c001c00u;
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) {
    for (int s = 0; s < NB; ++s) { barInit(bFull + s, 1); barInit(bEmpty + s, 20); }
    for (int s = 0; s < NKV; ++s) { barInit(kvFull + s, 1); barInit(kvEmpty + s, 20); }
    barInit(qFull, 1); barInit(g0Full, 1); barInit(g1Full, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  const bool bPre0 = p.biasPre && item < p.items;
  if (bPre0 && tid == 640) {
    uint64_t polB = 0;
    const bool usePolB = p.rem != 0;
    if (usePolB) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(polB));
    barExpect(bFull, L::B_SLOT);
    tma3H(usePolB, polB, su(smem), &p.mb, bFull, 0, qBase * BQ, h);
  }
  PDL_WAIT(); PDL_TRIGGER();
  if (item >= p.items) return;

  if (wg == 5) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint64_t polB = 0;
      const bool usePolB = p.rem != 0;
      if (usePolB) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(polB));
      const int triple = 2 * side, pair = 3 * side;
      const int q3 = qBase + 2 * side, q2 = qBase + 2 * (1 - side);
      const uint32_t qg = su(smem) + L::Q_OFF;
      barExpect(qFull, 2 * L::G_TX);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint32_t dst = qg + (uint32_t)j * L::Q_SLOT;
        tma3(dst,                   &p.mq32, qFull, h * D, (q3 + j) * BQ, triple);
        tma3(dst + 3 * L::PLANE128, &p.mq,   qFull, h * D, (q2 + j) * BQ, pair);
      }
      uint32_t ku = 0, kph = 0;
      int ks = 0;
      auto advK = [&]() __attribute__((always_inline)) {
        ++ku;
        if (++ks == NKV) { ks = 0; kph ^= 1u; }
      };
      for (int t = 0; t < tiles; ++t) {
        if (ku >= NKV) barWait(kvEmpty + ks, kph ^ 1u);
        barExpect(kvFull + ks, L::KV_TX);
        tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mq32, kvFull + ks, Wd + h * D, t * BK, triple);
        advK();
        if (!(bPre0 && t == 0)) {
          const int bs = t & 1;
          const uint32_t bph = (uint32_t)((t >> 1) & 1);
          if (t >= 2) barWait(bEmpty + bs, bph ^ 1u);
          barExpect(bFull + bs, L::B_SLOT);
          tma3H(usePolB, polB, su(smem) + (uint32_t)bs * L::B_SLOT, &p.mb, bFull + bs, t * BK, qBase * BQ, h);
        }
        if (ku >= NKV) barWait(kvEmpty + ks, kph ^ 1u);
        barExpect(kvFull + ks, L::KV_TX);
        tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mq32, kvFull + ks, 2 * Wd + h * D, t * BK, triple);
        advK();
      }
      // At QT16 the next two reusable generations are V14 and K15.
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        uint64_t* gate = (j == 0) ? g0Full : g1Full;
        barWait(kvEmpty + ks, kph ^ 1u);
        barExpect(gate, L::G_TX);
        const uint32_t dst = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
        tma3(dst,            &p.mg, gate, 3 * Wd + h * D, (q3 + j) * BQ, triple);
        tma3(dst + 3 * KV_B, &g2,   gate, 3 * Wd + h * D, (q2 + j) * BQ, pair);
        advK();
      }
    }
    return;
  }
'''

_ROUTES = r'''
  asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D128_HI = ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
  constexpr uint32_t KV_D = (uint32_t)L::KV_SLOT >> 4;
  const uint32_t smBase = __shfl_sync(~0u, su(smem), 0);

  // WG0/2 take the outer pair from the triple, WG1/3 the separate pair.
  // WG4 takes C on both triple queries. Distinguish sample, local K/V plane
  // and the Q/G plane in a (triple,pair) slot.
  const bool sameQ = wg < 4;
  const int slotA = (wg >> 1) & 1, slotB = wg >= 2;
  const int first = 2 * (side ^ (wg & 1));
  const int panelA = first + slotA, panelB = first + slotB;
  const int qOffA = (qBase + panelA) * BQ, qOffB = (qBase + panelB) * BQ;
  const int kvA = sameQ ? side : (2 - 2 * side);
  const int kvB = sameQ ? side + 1 : kvA;
  const int planeA = (wg & 1) ? 3 : kvA, planeB = (wg & 1) ? 4 : kvB;
  const uint32_t kdA_0 = ((smBase + L::KV_OFF + kvA * L::PLANE128) >> 4) & 0x3fffu;
  const uint32_t kdB_0 = ((smBase + L::KV_OFF + kvB * L::PLANE128) >> 4) & 0x3fffu;
  const uint32_t qABaseU = smBase + L::Q_OFF + slotA * L::Q_SLOT + planeA * L::PLANE128;
  const uint32_t qBBaseU = smBase + L::Q_OFF + slotB * L::Q_SLOT + planeB * L::PLANE128;
  const uint64_t dqA_0 = D128_HI | (uint64_t)((qABaseU >> 4) & 0x3fffu);
  const uint64_t dqB_0 = D128_HI | (uint64_t)((qBBaseU >> 4) & 0x3fffu);
  const int ql = warp * 16 + g;
  const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
  uint8_t* qp0 = smem + L::Q_OFF + wg * L::PLANE128;
  uint8_t* qp1 = qp0 + L::Q_SLOT;
  half* Ys = reinterpret_cast<half*>(qp0 + warp * 1536);
'''

_ACC = r'''
  scaleQ128(qp0);
  scaleQ128(qp1);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync 1, 640;\n" ::: "memory");

  TokPvAcc<PV_HACC, ONES> acc0, acc1; acc0.zero(); acc1.zero();
  float l0a = 0.f, l1a = 0.f, l0b = 0.f, l1b = 0.f;
  __half2 peaks0 = __float2half2_rn(-INFINITY), peaks1 = __float2half2_rn(-INFINITY);
  uint32_t metaOwner = 0u, peaksOwner = asU32(__float2half2_rn(-INFINITY)), ovfPack = 0u;
  int cks = 0; uint32_t ckph = 0u;
  auto advCK = [&]() __attribute__((always_inline)) { if (++cks == NKV) { cks = 0; ckph ^= 1u; } };
'''

_STEP = r'''
  auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    const int kSlot = cks; const uint32_t kPh = ckph; advCK();
    const int vSlot = cks; const uint32_t vPh = ckph; advCK();
    const uint32_t kSD = (uint32_t)kSlot * KV_D, vSD = (uint32_t)vSlot * KV_D;
    const int bs = t & 1;
    const uint32_t bph = (uint32_t)((t >> 1) & 1);
    const uint32_t bA = (uint32_t)(bs * L::B_SLOT + panelA * L::B_PANEL);
    const uint32_t bB = (uint32_t)(bs * L::B_SLOT + panelB * L::B_PANEL);
    barWait(kvFull + kSlot, kPh);
    if constexpr (decltype(lastTag)::value == 0) {
      uint32_t S0[keys / 4], S1[keys / 4];
      // One empty arrival per consumer warp for all four panels. If both
      // jobs share a query, the second uses a copy of the decoded registers.
      if (sameQ) {
        loadBiasAddr(bA, bs, bph, t, S0, keysTag, lastTag, true);
#pragma unroll
        for (int i = 0; i < keys / 4; ++i)
          asm volatile("mov.b32 %0, %1;" : "=r"(S1[i]) : "r"(S0[i]));
        runQKSlot(dqA_0, kdA_0, kSD, S0, keysTag);
        runQKSlot(dqB_0, kdB_0, kSD, S1, keysTag);
      } else {
        loadBiasAddr(bA, bs, bph, t, S0, keysTag, lastTag, false);
        runQKSlot(dqA_0, kdA_0, kSD, S0, keysTag);
        loadBiasAddr(bB, bs, bph, t, S1, keysTag, lastTag, true);
        runQKSlot(dqB_0, kdB_0, kSD, S1, keysTag);
      }
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      fenceR(S0);
      doSoftPVS192(0, qOffA, kdA_0 + vSD, vSlot, vPh, S0, acc0, keysTag, firstTag);
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      fenceR(S1);
      if (lane == 0) barArrive(kvEmpty + kSlot);
      doSoftPVS192(1, qOffB, kdB_0 + vSD, -1, 0u, S1, acc1, keysTag, firstTag);
      wgWait0(); fenceR(S0); fenceR(S1); acc0.fence(); acc1.fence();
    } else {
      // The stock last step does two serial QK/PV jobs. Both read the
      // same barrier generation, even when their panel offsets differ.
      uint32_t S[keys / 4];
      loadBiasAddr(bA, bs, bph, t, S, keysTag, lastTag, false);
      runQKSlot(dqA_0, kdA_0, kSD, S, keysTag);
      wgWait0(); fenceR(S);
      doSoftPVS192(0, qOffA, kdA_0 + vSD, vSlot, vPh, S, acc0, keysTag, firstTag);
      wgWait0(); fenceR(S); acc0.fence();

      loadBiasAddr(bB, bs, bph, t, S, keysTag, lastTag, false);
      runQKSlot(dqB_0, kdB_0, kSD, S, keysTag);
      wgWait0(); fenceR(S);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) {
        barArrive(bEmpty + bs);
        barArrive(kvEmpty + kSlot);
      }
      doSoftPVS192(1, qOffB, kdB_0 + vSD, -1, 0u, S, acc1, keysTag, firstTag);
      wgWait0(); fenceR(S); acc1.fence();
    }
    if (lane == 0) barArrive(kvEmpty + vSlot);
  };
'''

_RETIRE = r'''
  // Ys may alias a different WG's last Q read.
  asm volatile("barrier.cta.sync 1, 640;\n" ::: "memory");
'''

_OUT = r'''
  const uint8_t* gBase = smem + L::KV_OFF;
  barWait(slotA ? g1Full : g0Full, 0);
  const int gateA = slotA ? gs1 : gs0;
  writeOut(2 * side + kvA, qOffA,
           reinterpret_cast<const half*>(gBase + gateA * L::KV_SLOT + planeA * KV_B),
           acc0, outP0, outO0, l0a, l1a);
  if (!sameQ) barWait(g1Full, 0);
  const int gateB = slotB ? gs1 : gs0;
  writeOut(2 * side + kvB, qOffB,
           reinterpret_cast<const half*>(gBase + gateB * L::KV_SLOT + planeB * KV_B),
           acc1, outP1, outO1, l0b, l1b);
#endif
}
'''
