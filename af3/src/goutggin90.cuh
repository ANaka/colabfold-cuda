// goutggin90.cuh - goutggin90's launchers and host state (the driver's side)
#pragma once
#include "goutggin90_decl.cuh"
#ifndef LF_GOUTGGIN90_TU_SPLIT
#include "goutggin90_kernels.cuh"
#endif
inline LF_TLS FuseGin FUSE_GIN;
// K shift (level 2): the attention's K channels of a folded q|k|v (rows 128..255) raised by c / 32 a weight, which raises every K
// by c (the folded input sums to 32). Each query's logits move by the one constant q.c, so the softmax is unchanged in exact
// arithmetic; the K operand of the flash's QK product is then positive and in a narrow range (|K| ~ 0.5-0.7 sd), which lowers its
// switching energy, and under the 700 W cap that energy is time. Measured (GH200, 1,400 tokens, R10): trunk -0.73% 8-bit, -0.32%
// 16-bit; top-ranked sample's mean CA pLDDT over seeds 11-14, 8-bit: 1,400 90.04 -> 90.02 (seed range 89.91-90.13), 600 90.56 ->
// 90.53 (90.47-90.71). K leans positive after the shift, it is not guaranteed positive. The mode is the process's precision
// (fp8TriHopper), c = AF3_KSHIFT8 / AF3_KSHIFT16 (0: off; outside 0..16 / 0..32 ignored), and a replay with the half-accumulator plans
// off (PV_HACC_OFF / HOLD) runs unshifted (its own folded rows: the shift is in the key).
// 16-bit K, 1,000-1,408 tokens with the half-accumulator plan: c = 22 (1,400 16a2 trunk: -0.41% GH200 / -0.24% vs K=11 on SXM;
// 12-seed 5-sample all-atom mean pLDDT 86.05 vs K4 86.00; 0 redos across 900..1,408; larger shifts >= 42.67 trigger flash90's
// integer peak range check at flash90.cuh:849-852, leaving ~1.9x headroom). AF3_KSHIFT16 = c everywhere (0..32, 0 honoured), or
// AF3_KSHIFT16_BIG (c, default 22) from AF3_KSHIFT16_BIGN tokens (default 577), per call.
inline float kshiftEnv(const char* name, float unset = 4.f, float cmax = 16.f) {
  const char* e = getenv(name);
  if (!e) return unset;
  const float c = (float)atof(e);
  return std::isfinite(c) && c >= 0.f && c <= cmax ? c : 0.f;
}
inline bool kShiftBigWindow(int n) {     // (#836: the 16-bit K shift is above its small value for this fold's n)
  static const bool set16 = getenv("AF3_KSHIFT16") != nullptr;
  static const int bigN = getenv("AF3_KSHIFT16_BIGN") ? atoi(getenv("AF3_KSHIFT16_BIGN")) : 577;
  return !set16 && lfmath::allowApprox2() && !fp8TriHopper() && n >= bigN && n <= 1408 && !fl90::KSHIFT_SMALL;
}
inline float qkvKShift(int n, bool haccPlan) {
  static const bool set16 = getenv("AF3_KSHIFT16") != nullptr;
  static const float c16 = kshiftEnv("AF3_KSHIFT16", 4.f, 32.f), c8 = kshiftEnv("AF3_KSHIFT8");
  static const bool setBig = getenv("AF3_KSHIFT16_BIG") != nullptr;
  static const float big = kshiftEnv("AF3_KSHIFT16_BIG", 22.f, 32.f);
  static const int bigN = getenv("AF3_KSHIFT16_BIGN") ? atoi(getenv("AF3_KSHIFT16_BIGN")) : 577;
  if (!lfmath::allowApprox2() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return 0.f;
  if (fp8TriHopper()) return c8 * (1.f / 32.f);
  // (the automatic larger shift only inside the measured window: the half-accumulator plan active and n <= 1,408)
  // (claude #836) ...and only for jobs of standard protein: c = 22 leaves the range guard ~1.9x of room and a ligand's logits use it up - all
  // five ligand complexes of 1,136..1,327 tokens tried ran their first pass AND then the whole trunk again (GH200 16a2, one seed, R10 S5,
  // total 8.7..17.5 s -> 6.0..8.6 s with c = 4, 0 redos; the shift itself is worth ~0.4% of the trunk). fl90::KSHIFT_SMALL, by the driver
  // (#1170, ChatGPT: with 1-AND K7 truncation, c=21 gives identical centered values up to a softmax-cancelling -2 offset with 27% fewer bit toggles)
  const float bigEff = setBig ? big : (kvRnd16On(n) ? 21.5f : 22.f);
  return (set16 ? c16 : (n >= bigN && n <= 1408 && haccPlan && !fl90::KSHIFT_SMALL ? bigEff : c16)) * (1.f / 32.f);
}
// V shift (level 2, fable): the V channels (rows 256..383) raised the same way, so the producers store (V + c) x vScale and the
// flash's larger product, P [V | 1], sees a positive narrow-range B operand too. The softmax weights sum to 1, so the output is
// O / l + c and flash90's half-accumulator write-outs subtract c (PVAcc::packOut, Params::vsub): exact algebra, the numeric
// change is the half accumulators' rounding (16-bit) or e4m3 V^T quantization (8-bit: V8T is stored at 1/16, so c = 3 maps to
// 0.1875 = E4M3 0x24, midpoint of [0.125, 0.25)). Measured (GH200 16a2 1,400): trunk -0.83% alone, -1.35% with K shift; SXM 8a2
// 600..1,400 V=3 vs V=0: -0.22/-0.44/-0.75/-0.50/-0.40% trunk, 0 redos. Returns c in V's own units (the fold takes c / 32);
// zero unless the caller's plan has the half-accumulator consumer (vScale != 1), and in 8-bit automatic c = 3 is further limited
// to the measured V8T window (v8tPlan && 577..1,408) so 16-bit V inside an 8-bit process or gaps stay unshifted.
// c = AF3_VSHIFT16 (default 4) / AF3_VSHIFT8 (explicit override 0..16, 0 honoured; unset defaults to AF3_VSHIFT8_BIG=3 in V8T window).
inline float qkvVShift(float vScalePlan, int n, bool v8tPlan) {
  static const bool set8 = getenv("AF3_VSHIFT8") != nullptr;
  static const float c16 = kshiftEnv("AF3_VSHIFT16", 5.375f), c8 = kshiftEnv("AF3_VSHIFT8", 0.f);
  static const float big8 = kshiftEnv("AF3_VSHIFT8_BIG", 3.f);
  static const int min8 = getenv("AF3_VSHIFT8_MINN") ? atoi(getenv("AF3_VSHIFT8_MINN")) : 577;
  if (!lfmath::allowApprox2() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || vScalePlan == 1.f) return 0.f;
  // (#857, claude) 16-bit: not above 1,408 tokens either (as the 8-bit c = 3 below). The shift adds c x vScale to every term of the half P x V sums, and on
  // longer rows the last pairformer block's column attention ran out of the half range: Inf in the pair, the trunk thrown away and run again in
  // FP32 (4 of 8 protein-only mixtures of 1,461..1,857 tokens, 2 seeds R10: trunk 72 s for ~20). AF3_VSHIFT16 set: at every length, as before
  static const bool set16 = getenv("AF3_VSHIFT16") != nullptr;
  if (!fp8TriHopper()) return set16 || n <= 1408 ? c16 : 0.f;
  if (set8) return c8;
  return (v8tPlan && n >= min8 && n <= 1408) ? big8 : 0.f;
}
inline const half* foldZeroSumRows(const half* src, int ldN, int n0, int N, const float* g, const float* b, float kshift = 0.f, float vshift = 0.f, bool capMissNull = false) {
  struct Key {
    const half* w; int ldN, n0, N; const float *g, *b; float ks, vs; int rnd;   // (the K and V shifts and the rounding are part of the key)
    bool operator<(const Key& o) const { return std::tie(w, ldN, n0, N, g, b, ks, vs, rnd) < std::tie(o.w, o.ldN, o.n0, o.N, o.g, o.b, o.ks, o.vs, o.rnd); }
  };
  static LF_TLS std::map<Key, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& e : made) CK(cudaFreeAsync(e.second, STREAM)); made.clear(); }); hooked = true; }
  const int rnd = wRound16(16);
  const Key key{ src, ldN, n0, N, g, b, kshift, vshift, rnd };
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (capMissNull && cap != cudaStreamCaptureStatusNone) return nullptr;
  half* d; CK(cudaMalloc(&d, (size_t)N * C * 2));
  packMark();
  if (cap == cudaStreamCaptureStatusNone) foldZeroSumRowsK<<<N, C, 0, STREAM>>>(src, ldN, n0, g, b, d, kshift, vshift, rnd);
  else {
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreate(&side));
    foldZeroSumRowsK<<<N, C, 0, side>>>(src, ldN, n0, g, b, d, kshift, vshift, rnd);
    CK(cudaStreamSynchronize(side));
  }
  return made[key] = d;
}

inline const half* gtGateFold(const half* Wq, const float* g, const float* b, bool capMissNull) { return foldZeroSumRows(Wq, gin90::NQ, 384, 128, g, b, 0.f, 0.f, capMissNull); }
inline bool willGath8Gin(const half* Wout) {
  static const bool on = !(getenv("AF3_FUSE_GOUT_GIN") && !atoi(getenv("AF3_FUSE_GOUT_GIN"))) &&
                         !(getenv("AF3_FUSE_GOUTG_GIN") && !atoi(getenv("AF3_FUSE_GOUTG_GIN")));   // (runGateGin's own switch: off = nobody reads the E4M3 tile)
  static const bool k8on = fp8TriHopper() && !(getenv("AF3_K8") && !atoi(getenv("AF3_K8")));
  static const bool q8on = !(getenv("AF3_Q8") && !atoi(getenv("AF3_Q8")));
  static const bool ggSm = !(getenv("AF3_GG_SMEM") && !atoi(getenv("AF3_GG_SMEM")));
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
  static const bool ggFoldEnv = !(getenv("AF3_GG_FOLD") && !atoi(getenv("AF3_GG_FOLD")));
#else
  constexpr bool ggFoldEnv = false;
#endif
  if (!(on && k8on && q8on && FUSE_GIN.qs > 0.f && ggSm && ggFoldEnv && goutE8On() && !fl90::GATE_OUT.qb)) return false;
  const fl90::GateOut& go = fl90::GATE_OUT;
  auto wo8 = packGoE8(ptc::kMajor(Wout, C, C, wRound16(16)));
  auto wg8 = packGoE8(foldZeroSumRows(go.Wq, gin90::NQ, 384, 128, go.gamma, go.beta));
  return wo8.first != nullptr && wg8.first != nullptr;
}
inline bool o8E4m3On() {
  static const bool on = !(getenv("AF3_O8_E4M3") && !atoi(getenv("AF3_O8_E4M3")));
  return on;
}
inline bool willGath8Gin16() {
  static const bool on = !(getenv("AF3_FUSE_GOUT_GIN") && !atoi(getenv("AF3_FUSE_GOUT_GIN"))) &&
                         !(getenv("AF3_FUSE_GOUTG_GIN") && !atoi(getenv("AF3_FUSE_GOUTG_GIN")));
  return on && !fp8TriHopper() && o8E4m3On() && !fl90::GATE_OUT.qb;
}
// (#1230: may goutgGin90K run with CF's literals? AF3_GG_CF=0 off)
inline int ggCf(const ParamsGG& p) {
  static const bool on = !(getenv("AF3_GG_CF") && !atoi(getenv("AF3_GG_CF")));
  if (!on || p.swap || !p.prePair || !p.evenDeal || p.tkTileSlot) return 0;
  if (!p.tt && !p.tto && !p.v8t && !p.v8only && !p.kv8p && !p.k8tOn && !p.blk32kOn && !p.blk32kOnly) return 1;
  return 0;
}
inline GgQkvS8W ggQkvS8Pack(const half* dQkv, const half* dB) {
  static LF_TLS std::map<std::pair<const half*, const half*>, GgQkvS8W> made;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& e : made) if (e.second.wQkv) CK(cudaFreeAsync(const_cast<int8_t*>(e.second.wQkv), STREAM));
      made.clear();
    });
    hooked = true;
  }
  const std::pair<const half*, const half*> key{ dQkv, dB };
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  static LF_TLS cudaStream_t side = nullptr;
  cudaStream_t strm = STREAM;
  if (cap != cudaStreamCaptureStatusNone) {
    if (!side) CK(cudaStreamCreate(&side));
    strm = side;
  } else {
    CK(cudaStreamSynchronize(STREAM));
  }
  std::vector<half> hQkv(384 * 128), hB(4 * 128);
  CK(cudaMemcpyAsync(hQkv.data(), dQkv, hQkv.size() * 2, cudaMemcpyDeviceToHost, strm));
  CK(cudaMemcpyAsync(hB.data(), dB, hB.size() * 2, cudaMemcpyDeviceToHost, strm));
  CK(cudaStreamSynchronize(strm));
  auto quantRowComp = [](const half* srcRow, double st, int8_t* dstPerm) {
    double v[128], dl[128], S = 0.0;
    int t[128];
    for (int k = 0; k < 128; ++k) {
      v[k] = (double)__half2float(srcRow[k]) / st;
      int qv = (int)std::nearbyint(v[k]);
      if (qv < -127) qv = -127;
      if (qv > 127) qv = 127;
      t[k] = qv;
      dl[k] = (double)qv - v[k];
      S += dl[k];
    }
    const double kD = 128.0 / 127.0, kS = 1.0 / 16.0 - 1.0 / 127.0;
    for (int iter = 0; iter < 512; ++iter) {
      const int dir = S > 0.0 ? -1 : 1;
      double best = 0.0;
      int bk = -1;
      for (int k = 0; k < 128; ++k) {
        const int u = t[k] + dir;
        if (u < -127 || u > 127) continue;
        const double d2 = (double)u - v[k];
        const double nS = S - dl[k] + d2;
        const double dJ = kD * (d2 * d2 - dl[k] * dl[k]) + kS * (nS * nS - S * S);
        if (dJ < best) { best = dJ; bk = k; }
      }
      if (bk < 0) break;
      t[bk] += dir;
      const double d2 = (double)t[bk] - v[bk];
      S += d2 - dl[bk];
      dl[bk] = d2;
    }
    for (int k = 0; k < 128; ++k) {
      const int ch = (k & ~15) + 8 * ((k & 3) >> 1) + 2 * ((k >> 2) & 3) + (k & 1);
      dstPerm[k] = (int8_t)t[ch];
    }
  };
  std::vector<uint8_t> packed(384 * 128 + 4 * 128 + 16 * 4, 0);
  int8_t* pQkv = reinterpret_cast<int8_t*>(packed.data());
  int8_t* pB   = pQkv + 384 * 128;
  float*  pSc  = reinterpret_cast<float*>(packed.data() + 384 * 128 + 4 * 128);
  for (int grp = 0; grp < 12; ++grp) {
    double gmx = 0.0;
    for (int r = 0; r < 32; ++r) {
      const half* row = hQkv.data() + (size_t)(grp * 32 + r) * 128;
      for (int k = 0; k < 128; ++k) {
        const double av = std::fabs((double)__half2float(row[k]));
        if (!std::isfinite(av)) return made[key] = GgQkvS8W{};
        if (av > gmx) gmx = av;
      }
    }
    const double st = (gmx > 0.0) ? (gmx / 127.0) : 1.0;
    pSc[grp] = (gmx > 0.0) ? (float)st : 0.f;
    for (int r = 0; r < 32; ++r) {
      const int n = grp * 32 + r;
      if (gmx > 0.0) quantRowComp(hQkv.data() + (size_t)n * 128, st, pQkv + (size_t)n * 128);
    }
  }
  for (int r = 0; r < 4; ++r) {
    double rmx = 0.0;
    const half* row = hB.data() + (size_t)r * 128;
    for (int k = 0; k < 128; ++k) {
      const double av = std::fabs((double)__half2float(row[k]));
      if (!std::isfinite(av)) return made[key] = GgQkvS8W{};
      if (av > rmx) rmx = av;
    }
    const double st = (rmx > 0.0) ? (rmx / 127.0) : 1.0;
    pSc[12 + r] = (rmx > 0.0) ? (float)st : 0.f;
    if (rmx > 0.0) quantRowComp(row, st, pB + (size_t)r * 128);
  }
  uint8_t* dev = nullptr;
  CK(cudaMalloc(&dev, packed.size()));
  CK(cudaMemcpyAsync(dev, packed.data(), packed.size(), cudaMemcpyHostToDevice, strm));
  CK(cudaStreamSynchronize(strm));
  GgQkvS8W out{ reinterpret_cast<const int8_t*>(dev),
                reinterpret_cast<const int8_t*>(dev + 384 * 128),
                reinterpret_cast<const float*>(dev + 384 * 128 + 4 * 128) };
  return made[key] = out;
}

inline bool runGinColOnly8(const float* pair, const float* gmQ, const float* btQ,
                           const half* WqCol, const half* WbCol, half* out, half* bias,
                           int n, int stride, bool swapBias, float qs, int colGrid = 0) {
  fl90::V8T_BUF = nullptr; fl90::V8T_L = 0; fl90::V8T_T = 0; fl90::V8T_ONLY = false; fl90::V8T_BIAST = false;
  fl90::BLK32K_BUF = nullptr; fl90::BLK32K_L = 0; fl90::BLK32K_T = 0; fl90::BLK32K_ONLY = false;
  fl90::LM64_KV_BUF = nullptr; fl90::LM64_KV_L = 0;
  fl90::LM64_BLK32K_BUF = nullptr; fl90::LM64_BLK32K_L = 0;
  fl90::TRI_KEY_FUSED_IRREG = nullptr; fl90::TRI_KEY_FUSED_NIRREG = 0;
  fl90::Q_COMPACT = false; fl90::Q_PACKED = false; fl90::Q8_16_ARMED = false; fl90::BIAST16 = false;
  if (!pair || !gmQ || !btQ || !WqCol || !WbCol || !out || !bias || qs <= 0.f || n < fl90::qkv8MinL()) return false;
  static const bool k8on = fp8TriHopper() && !(getenv("AF3_K8") && !atoi(getenv("AF3_K8")));
  static const bool q8on = !(getenv("AF3_Q8") && !atoi(getenv("AF3_Q8")));
  if (!k8on || !q8on) return false;
  static const int pv8 = getenv("AF3_PV8") ? atoi(getenv("AF3_PV8")) : 5;
  const float vs = fl90::pvHaccVScale(n, 4, 32, true, true);
  if (!(pv8 >= 4 && fl90::v8tWindow(n, pv8) && fl90::kv8pOn(n) && fl90::compactQEnv() > 0 &&
        fl90::v8onlyEnv() && fl90::v8onlySafe(vs) && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD)) return false;
  const float vShiftC = qkvVShift(vs, n, true);
  const half* wqF = foldZeroSumRows(WqCol, gin90::NQ, 0, 384, gmQ, btQ, qkvKShift(n, vs != 1.f), vShiftC * (1.f / 32.f));
  const half* wbF = foldZeroSumRows(WbCol, 16, 0, 4, gmQ, btQ);
  const GgQkvS8W qs8 = ggQkvS8Pack(wqF, wbF);
  if (!qs8.wQkv || !qs8.wB || !qs8.dSc) return false;
  const int T = (n + 63) / 64;
  const int n4 = fl90::kv8pRows(n);
  const uint64_t RT = (uint64_t)(n4 >> 2) * (uint64_t)T;
  if (fl90::compactQEnv() >= 2) fl90::kv8pRoom(n, T);
  uint8_t* buf = (fl90::compactQEnv() >= 2) ? reinterpret_cast<uint8_t*>(out) + (size_t)128 * n * n
               : fl90::v8tScratch(0, (size_t)2 * n4 * T * 8192u);
  if (!buf) return false;
  fl90::kv8pPadFill(buf, n, T);
  rowcol8_90::ParamsGC8 p{};
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair,
                    { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                    { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                    { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qs8.wQkv,
                       { (uint64_t)C, 384, 1 },
                       { (uint64_t)C, (uint64_t)384 * C },
                       { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mk8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, buf,
                      { 128, 32 * RT, 4 }, { 512, 16384 * RT },
                      { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mv8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, buf,
                      { 512, 8 * RT, 4 }, { 2048, 16384 * RT },
                      { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  const bool qPk = fl90::qPackedOn(n);
  if (qPk) {
    p.mo8 = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, out,
                       { 32, (uint64_t)n, (uint64_t)n, 4 },
                       { 32, (uint64_t)n * 32, (uint64_t)n * n * 32 },
                       { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_32B);
  } else {
    p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, out,
                       { 128, (uint64_t)n, (uint64_t)n },
                       { 128, (uint64_t)n * 128 },
                       { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  p.wbKm = qs8.wB; p.dSc = qs8.dSc; p.bias = bias;
  p.n = n; p.T = T; p.tiles = n * T; p.stride = stride;
  p.q8s = 0.25f * qs; p.qPk = qPk;
  p.kvrnd8 = kvRnd8Mode(n);
  if (p.kvrnd8) p.pvOvf = fl90::pvOvfPtr();
  p.qkvProp = goutL2Prop((goutL2Mask() & 8) ? 2 : 0);
  const bool biasT = fl90::biasTEnv() && !swapBias &&
      ((n >= 769 && (T == 13 || (n >= 961 && (T % 4) != 1))) ||
       fl90::s8New4(n) || fl90::s8Q4(n) || fl90::flS8_400(n) ||
       (fl90::flS8_4x4_600() && n >= 577 && n <= 640));
  p.swap = biasT ? false : !swapBias;
  if (p.swap) CK(cudaMemsetAsync(bias, 0, (size_t)4 * n * stride * 2, STREAM));
  if (fl90::SPARSE_PASS && !fl90::TRI_KEY_PASS && fl90::spLm64Env() > 0 && fl90::spLm64FuseEnv() > 0 &&
      (fl90::spModeEnv() == 1 || fl90::spModeEnv() == 9) && n >= fl90::spMinNEnv() && T >= 4 && T <= 32) {
    const int rg4Lm = n4 >> 2;
    uint8_t* lmBuf = fl90::lm64Scratch(0, (size_t)4 * (size_t)rg4Lm * 16384u);
    fl90::lm64PadZero(lmBuf, n);
    p.lmKvDst = lmBuf; p.lmRg4 = rg4Lm;
    fl90::LM64_KV_BUF = lmBuf; fl90::LM64_KV_L = n;
  }
  fl90::V8T_BUF = buf; fl90::V8T_L = n; fl90::V8T_T = T;
  fl90::V8T_ONLY = true; fl90::V8T_BIAST = biasT;
  fl90::Q_COMPACT = true; fl90::Q_PACKED = qPk;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const bool pdl = (trunkPdlMask(true, n) & (1 << 4)) && pdlNow();
#if defined(LF_ORBIT_V2) && (LF_ORBIT_V2 != 0) && (LF_ORBIT_V2 != 1)
#error "LF_ORBIT_V2 must be 0 or 1"
#endif
#if defined(LF_ORBIT_V2) && LF_ORBIT_V2
  if (!colGrid && !p.lmKvDst && (n4 == n || fl90::splist::orbit::anyLen()) && sms == 132) {
#else
  if (!colGrid && !p.lmKvDst && n4 == n && sms == 132) {
#endif
    p.orbitLive = fl90::splist::orbit::bind(n, true);
    if (p.orbitLive) {
      p.orbitK = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, buf,
          { 128, 32 * RT, 4 }, { 512, 16384 * RT }, { 128, 4, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
      p.orbitV = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, buf,
          { 512, 8 * RT, 4 }, { 2048, 16384 * RT }, { 128, 4, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    }
  }
  rowcol8_90::launch_ginColOnly90K8(p, p.lmKvDst != nullptr, colGrid ? colGrid : sms, STREAM, pdl);
  fl90::GATE_OUT.in = true;
  fl90::GATE_OUT.k8 = true;
  fl90::GATE_OUT.q8 = true;
  fl90::GATE_OUT.qh = false;
  fl90::GATE_OUT.vScale = vs;
  fl90::GATE_OUT.vShift = vShiftC;
  fl90::GATE_OUT.Wq = WqCol;
  fl90::GATE_OUT.gamma = gmQ;
  fl90::GATE_OUT.beta = btQ;
  fl90::GATE_OUT.qb = nullptr;
  return true;
}

inline bool runGateGin(const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr) {
  static const bool on = !(getenv("AF3_FUSE_GOUTG_GIN") && !atoi(getenv("AF3_FUSE_GOUTG_GIN")));
  const fl90::GateOut& go = fl90::GATE_OUT;
  fl90::V8T_BUF = nullptr;   // (PV8T: only this call's own V^T reaches the column flash)
  fl90::LM64_KV_BUF = nullptr; fl90::LM64_KV_L = 0;
  fl90::LM64_BLK32K_BUF = nullptr; fl90::LM64_BLK32K_L = 0;
  fl90::TRI_KEY_FUSED_IRREG = nullptr;
  fl90::TRI_KEY_FUSED_NIRREG = 0;
  fl90::Q_COMPACT = false;   // (#342: likewise its own dense Q)
  fl90::Q_PACKED = false;
  fl90::Q8_16_ARMED = false;
  fl90::V8T_ONLY = false;
  fl90::V8T_BIAST = false;
  fl90::BIAST16 = false;
  if (!on || tr || ob || go.qb || q0 != 0 || rows != (size_t)n * n || !FUSE_GIN.out || !FUSE_GIN.bias) return false;
  static const bool k8on = fp8TriHopper() && !(getenv("AF3_K8") && !atoi(getenv("AF3_K8")));
  static const bool q8on = !(getenv("AF3_Q8") && !atoi(getenv("AF3_Q8")));
  const bool k8 = k8on;
  const bool q8 = k8 && q8on && FUSE_GIN.qs > 0.f;
  const int tail = n & 63;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int wavesPlain = (n * ((n + 63) / 64) + LayGG::RW * sms - 1) / (LayGG::RW * sms);
  const int wavesEdge  = (n * (n / 64) + (n + 3) / 4 + LayGG::RW * sms - 1) / (LayGG::RW * sms);
  static const int pv8_e = getenv("AF3_PV8") ? atoi(getenv("AF3_PV8")) : 5;
  // (#721: whole tiles only where the attention behind takes the tiles they allow: the transposed-tile items on, a mode-3 plan)
  static const bool ttOff_e = getenv("AF3_GG_TT") && atoi(getenv("AF3_GG_TT")) == 0;
  const bool whole721 = !ttOff_e && ((k8 && q8 && pv8_e >= 4 && fl90::edgeV8T(n) && fl90::pvHaccPlan(n, 4, 32, true, true).mode == 3) ||
                                     (!k8 && !q8 && fl90::edgeB32(n) && fl90::pvHaccPlan(n, 4, 32, false, false).mode == 3));
  const bool useEdge = (tail >= 1 && tail <= 16 && n >= 64 && wavesEdge < wavesPlain) && !(pv8_e >= 4 && k8 && q8 && fl90::flS8_400(n)) && !whole721;
  static const bool ggSm = !(getenv("AF3_GG_SMEM") && !atoi(getenv("AF3_GG_SMEM")));
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
  static const bool ggFoldEnv = !(getenv("AF3_GG_FOLD") && !atoi(getenv("AF3_GG_FOLD")));
#else
  constexpr bool ggFoldEnv = false;
#endif
  const bool ggFold = ggFoldEnv && ggSm && (!k8 || q8);

  bool goE8 = false;
  const half* wqFoldPtr = nullptr;
  const half* wbFoldPtr = nullptr;
  static const int ggQkv8Env = getenv("AF3_GG_QKV8") ? atoi(getenv("AF3_GG_QKV8")) : 1;
  auto armGgQkv8 = [&](ParamsGG& p) -> bool {
    if (!wqFoldPtr || !wbFoldPtr) return false;
    if (!((ggQkv8Env == 1 && lfmath::allowApprox2() && n >= fl90::qkv8MinL()) || ggQkv8Env >= 2)) return false;
    const GgQkvS8W qs8 = ggQkvS8Pack(wqFoldPtr, wbFoldPtr);
    if (!qs8.wQkv || !qs8.wB || !qs8.dSc) return false;
    p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qs8.wQkv, { (uint64_t)C, 384, 1 },
                         { (uint64_t)C, (uint64_t)384 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.wbKm = reinterpret_cast<const half*>(qs8.wB);
    p.gmQ  = qs8.dSc;
    p.kvrnd8 = kvRnd8Mode(n);
    if (p.kvrnd8) p.pvOvf = fl90::pvOvfPtr();
    return true;
  };
  auto fillBase = [&](ParamsGG& p, int tilesRow, int tiles) {
    p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered,
                      { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair,
                      { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                      { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    const half* woutKm = ptc::kMajor(Wout, C, C, wRound16(16));
    p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, woutKm,
                      { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    float vShiftC = 0.f;
    if (ggFold) {
      const half* wgF = foldZeroSumRows(go.Wq, gin90::NQ, 384, 128, go.gamma, go.beta);
      static const int pv8V = getenv("AF3_PV8") ? atoi(getenv("AF3_PV8")) : 5;
      static const int ttEnvV = getenv("AF3_GG_TT") ? atoi(getenv("AF3_GG_TT")) : -1;
      const bool v8tPlan = !useEdge && ttEnvV != 0 && pv8V >= 4 && fl90::v8tWindow(n, pv8V) && k8 && q8;
      const float vScalePlan = fl90::pvHaccVScale(n, 4, 32, k8, q8);
      vShiftC = qkvVShift(vScalePlan, n, v8tPlan);   // (the folded 384-row path only)
      const half* wqF = foldZeroSumRows(FUSE_GIN.WqCol, gin90::NQ, 0, 384, FUSE_GIN.gmQ, FUSE_GIN.btQ, qkvKShift(n, vScalePlan != 1.f), vShiftC * (1.f / 32.f));
      if (k8 && q8 && goutE8On()) {
        auto wo8 = packGoE8(woutKm);
        auto wg8 = packGoE8(wgF);
        if (wo8.first && wg8.first) {
          p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wo8.first,
                            { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wg8.first,
                             { (uint64_t)C, 128, 1 }, { (uint64_t)C, (uint64_t)128 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          p.e8hg = 0.5f / wg8.second;
          p.e8io = 1.f / (2.f * wo8.second);
          goE8 = true;
        }
      }
      if (!goE8) {
        p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wgF,
                           { (uint64_t)C, 128, 1 }, { (uint64_t)C * 2, (uint64_t)128 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      }
      p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wqF,
                           { (uint64_t)C, 384, 1 }, { (uint64_t)C * 2, (uint64_t)384 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.wbKm = foldZeroSumRows(FUSE_GIN.WbCol, 16, 0, 4, FUSE_GIN.gmQ, FUSE_GIN.btQ);
      wqFoldPtr = wqF;
      wbFoldPtr = p.wbKm;
    } else {
      p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(go.Wq, C, gin90::NQ, wRound16(16)),
                         { (uint64_t)C, (uint64_t)gin90::NQ, 1 }, { (uint64_t)C * 2, (uint64_t)gin90::NQ * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(FUSE_GIN.WqCol, C, gin90::NQ, wRound16(16)),
                           { (uint64_t)C, (uint64_t)gin90::NQ, 1 }, { (uint64_t)C * 2, (uint64_t)gin90::NQ * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.wbKm = ptc::kMajor(FUSE_GIN.WbCol, C, 16);
    }
    p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out,
                      { (uint64_t)gin90::NQ, (uint64_t)n, (uint64_t)n },
                      { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 },
                      { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
    if (k8) {
      p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out,
                         { (uint64_t)gin90::NQ * 2, (uint64_t)n, (uint64_t)n },
                         { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 },
                         { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    p.gmG = go.gamma; p.btG = go.beta; p.gmQ = FUSE_GIN.gmQ; p.btQ = FUSE_GIN.btQ;
    p.bias = FUSE_GIN.bias;
    p.n = n; p.tilesRow = tilesRow; p.tiles = tiles; p.stride = FUSE_GIN.stride;
    p.swap = FUSE_GIN.swapBias; p.q8s = q8 ? (0.25f * FUSE_GIN.qs) : 0.f;
    FUSE_GIN.qh = false;
    if (fl90::qhOn() && !k8 && FUSE_GIN.qs > 0.f) { p.qhs = FUSE_GIN.qs; FUSE_GIN.qh = true; }   // (QH: the f16 queries at the caller's scale)
    p.vs = fl90::pvHaccVScale(n, 4, 32, k8, q8);
    FUSE_GIN.vScale = p.vs;
    FUSE_GIN.vShift = vShiftC;
    static const bool prePairOn = !(getenv("AF3_PRE_PAIR") && !atoi(getenv("AF3_PRE_PAIR")));
    p.prePair = prePairOn;
    p.xProp = goutL2Prop((goutL2Mask() & 1) ? 1 : 0);
    p.pOutProp = goutL2Prop(0);
    p.qkvProp = goutL2Prop((goutL2Mask() & 8) ? 2 : 0);
    p.pOutFrac = goutPairOutFrac();
    static const int pf = getenv("AF3_GG_PF") ? atoi(getenv("AF3_GG_PF")) : 1;
    p.pf = pf;
    static const bool ggEven = !getenv("AF3_GG_EVEN") || atoi(getenv("AF3_GG_EVEN"));
    p.evenDeal = ggEven;
    fl90::BLK32K_BUF = nullptr;
    fl90::BLK32K_ONLY = false;
  };

  if (useEdge) {
    ParamsGGE p{};
    const int bodyTilesRow = n / 64, bodyTiles = n * bodyTilesRow, edgeTiles = (n + 3) / 4;
    fillBase(p, bodyTilesRow, bodyTiles + edgeTiles);
    p.bodyTiles = edgeTiles;   // edge tiles run first (t < edgeTiles) so they never sit in the tail wave
    p.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered,
                          { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                          { 64, 16, 4 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mpEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair,
                          { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                          { 64, 16, 4 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.moEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out,
                          { (uint64_t)gin90::NQ, (uint64_t)n, (uint64_t)n },
                          { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 },
                          { 64, 1, 16 }, CU_TENSOR_MAP_SWIZZLE_128B);
    if (k8) {
      p.mo8Edge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out,
                             { (uint64_t)gin90::NQ * 2, (uint64_t)n, (uint64_t)n },
                             { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 },
                             { 128, 1, 16 }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    const unsigned grid = (unsigned)std::min((p.tiles + LayGG::RW - 1) / LayGG::RW, sms);
    const unsigned grid3 = (unsigned)std::min((p.tiles + LayGG_<3>::RW - 1) / LayGG_<3>::RW, sms);
    const int waves2E = (p.tiles + LayGG::RW * sms - 1) / (LayGG::RW * sms);
    const int waves3E = (p.tiles + LayGG_<3>::RW * sms - 1) / (LayGG_<3>::RW * sms);
    static const int gg3WgEdgeEnv = getenv("AF3_GG_3WG_EDGE") ? atoi(getenv("AF3_GG_3WG_EDGE")) : 1;
    const bool gg3WgEdge = (gg3WgEdgeEnv >= 2) || (gg3WgEdgeEnv == 1 && waves3E < waves2E);
    static const bool ggDyn522 = !(getenv("AF3_GG_DYN522") && !atoi(getenv("AF3_GG_DYN522")));
    static const bool ggK136Env = !(getenv("AF3_GG_K136") && !atoi(getenv("AF3_GG_K136")));
    const bool ggK136 = ggK136Env && ggFold && lfmath::allowApprox() && !fl90::PV_HACC_OFF;
    static const bool ggHaccEnv = !(getenv("AF3_GG_HACC") && !atoi(getenv("AF3_GG_HACC")));
    const bool ggHacc = ggHaccEnv && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !(k8 && p.v8t && !p.v8only);
    const bool useDyn = ggDyn522 && ggFold && (n >= 384) && (p.tiles >= 6 * sms);
    if (useDyn) {
      static LF_TLS uint32_t* ctrRing = nullptr;
      static LF_TLS uint32_t ctrIdx = 0;
      static LF_TLS bool hooked = false;
      if (!hooked) { FORGET_HOOKS.push_back([] { if (ctrRing) { CK(cudaFreeAsync(ctrRing, STREAM)); ctrRing = nullptr; } ctrIdx = 0; }); hooked = true; }
      if (!ctrRing) { CK(cudaMalloc(&ctrRing, 64 * sizeof(uint32_t))); CK(cudaMemsetAsync(ctrRing, 0, 64 * sizeof(uint32_t), STREAM)); }
      p.dynCtr = ctrRing + (ctrIdx++ & 63u);
    }
    if (k8 && q8) {
      if (goE8 && (useDyn || ggFold) && go.out8) {
        p.x8 = 1;
        p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered,
                          { (uint64_t)C, rows, 1 }, { (uint64_t)C, rows * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        p.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered,
                              { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C, (uint64_t)n * C },
                              { 128, 16, 4 }, CU_TENSOR_MAP_SWIZZLE_128B);
        fl90::GATE_OUT.out8 = false;
      }
      if (useDyn) {
        if (goE8 && ggK136 && ggHacc) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, true, true, true, 2, false, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<1,1,E,S,F,D,E8,K136,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGGE, true, true, true, true, true, 2, false, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else if (goE8 && ggK136) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, true, true, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<1,1,E,S,F,D,E8,K136>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGGE, true, true, true, true, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else if (goE8) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, true, true>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<1,1,E,S,F,D,E8>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGGE, true, true, true, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
        } else {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, true>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<1,1,E,S,F,D>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(true, n), goutgGin90K<true, true, ParamsGGE, true, true, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
        }
      } else if (ggFold) {
        if (goE8 && ggK136 && gg3WgEdge && ggHacc) {
          if (armGgQkv8(p)) {
            static LF_TLS bool attrQ = false;
            if (!attrQ) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 2, true, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<1,1,E,S,F,E8,K136,Q8,H>"); attrQ = true; }
            trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 2, true, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
          } else {
            bool cfDone = false;
            if (ggCf(p)) {   // (#1230)
              static LF_TLS bool attrCf = false;
              if (!attrCf) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 3, false, true, false, false, 1>), (size_t)LayGG_<3>::K136_SMEM, "gout90::goutgGin90K<1,1,E,S,F,E8,K136,3WG,H,CF>"); attrCf = true; }
              trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 3, false, true, false, false, 1>), dim3(grid3), dim3(LayGG_<3>::NTHR), (size_t)LayGG_<3>::K136_SMEM, p);
              cfDone = true;
            }
            if (!cfDone) {
              static LF_TLS bool attr = false;
              if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 3, false, true>), (size_t)LayGG_<3>::K136_SMEM, "gout90::goutgGin90K<1,1,E,S,F,E8,K136,3WG,H>"); attr = true; }
              trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 3, false, true>), dim3(grid3), dim3(LayGG_<3>::NTHR), (size_t)LayGG_<3>::K136_SMEM, p);
            }
          }
        } else if (goE8 && ggK136 && gg3WgEdge) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 3>), (size_t)LayGG_<3>::K136_SMEM, "gout90::goutgGin90K<1,1,E,S,F,E8,K136,3WG>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 3>), dim3(grid3), dim3(LayGG_<3>::NTHR), (size_t)LayGG_<3>::K136_SMEM, p);
        } else if (goE8 && ggK136 && ggHacc) {
          if (armGgQkv8(p)) {
            static LF_TLS bool attrQ = false;
            if (!attrQ) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 2, true, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<1,1,E,S,F,E8,K136,Q8,H>"); attrQ = true; }
            trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 2, true, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
          } else {
            static LF_TLS bool attr = false;
            if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 2, false, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<1,1,E,S,F,E8,K136,H>"); attr = true; }
            trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 2, false, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
          }
        } else if (goE8 && ggK136) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, false, true, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<1,1,E,S,F,E8,K136>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGGE, true, true, false, true, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else if (goE8) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, false, true>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<1,1,E,S,F,E8>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGGE, true, true, false, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
        } else {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<1,1,E,S,F>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(true, n), goutgGin90K<true, true, ParamsGGE, true, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
        }
      } else if (ggSm) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<1,1,E,S>"); attr = true; }
        trunkPdlLaunchMask<4>(trunkPdlMask(true, n), goutgGin90K<true, true, ParamsGGE, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
      } else {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, false>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<1,1,E>"); attr = true; }
        trunkPdlLaunchMask<4>(trunkPdlMask(true, n), goutgGin90K<true, true, ParamsGGE, false>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
      }
    } else if (k8) {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed((goutgGin90K<true, false, ParamsGGE, false>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<1,0,E>"); attr = true; }
      trunkPdlLaunchMask<4>(trunkPdlMask(true, n), goutgGin90K<true, false, ParamsGGE, false>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
    } else {
      if (go.out8) {
        p.x8 = 1;
        p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered,
                          { (uint64_t)C, rows, 1 }, { (uint64_t)C, rows * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        p.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered,
                              { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C, (uint64_t)n * C },
                              { 128, 16, 4 }, CU_TENSOR_MAP_SWIZZLE_128B);
        fl90::GATE_OUT.out8 = false;
      }
      const bool kvR = kvRnd16On(n);
      if (ggFold && ggK136 && ggHacc && p.qhs > 0.f && fl90::q8On16(n)) {
        p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out,
                           { (uint64_t)gin90::NQ * 2, (uint64_t)n, (uint64_t)n },
                           { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 },
                           { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
        p.mo8Edge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out,
                               { (uint64_t)gin90::NQ * 2, (uint64_t)n, (uint64_t)n },
                               { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 },
                               { 128, 1, 16 }, CU_TENSOR_MAP_SWIZZLE_128B);
        p.q8_16 = true;
        p.pvOvf = fl90::pvOvfPtr();
        fl90::Q8_16_ARMED = true;
      }
      static const int gg3Wg16EnvE = getenv("AF3_GG_3WG16") ? atoi(getenv("AF3_GG_3WG16")) : 1;
      const bool gg3Edge16 = (gg3Wg16EnvE >= 2) || (gg3Wg16EnvE == 1 && waves2E == 3 && waves3E == 2);
      if (ggFold && ggK136 && ggHacc && gg3Edge16) {
        if (kvR) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, false, false, true, 3, true, true>), (size_t)LayGG3F16::K136_SMEM, "gout90::goutgGin90K<0,0,E,S,F,K136,3WG,KV,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGGE, true, true, false, false, true, 3, true, true>), dim3(grid3), dim3(LayGG3F16::NTHR), (size_t)LayGG3F16::K136_SMEM, p);
        } else {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, false, false, true, 3, false, true>), (size_t)LayGG3F16::K136_SMEM, "gout90::goutgGin90K<0,0,E,S,F,K136,3WG,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGGE, true, true, false, false, true, 3, false, true>), dim3(grid3), dim3(LayGG3F16::NTHR), (size_t)LayGG3F16::K136_SMEM, p);
        }
      } else if (useDyn && ggK136) {
        if (kvR && ggHacc) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, true, false, true, 2, true, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,E,S,F,D,K136,KV,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGGE, true, true, true, false, true, 2, true, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else if (kvR) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, true, false, true, 2, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,E,S,F,D,K136,KV>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGGE, true, true, true, false, true, 2, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else if (ggHacc) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, true, false, true, 2, false, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,E,S,F,D,K136,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGGE, true, true, true, false, true, 2, false, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, true, false, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,E,S,F,D,K136>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGGE, true, true, true, false, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        }
      } else if (useDyn) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, true>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<0,0,E,S,F,D>"); attr = true; }
        trunkPdlLaunchMask<4>(trunkPdlMask(false, n), goutgGin90K<false, false, ParamsGGE, true, true, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
      } else if (ggFold && ggK136) {
        if (kvR && ggHacc) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, false, false, true, 2, true, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,E,S,F,K136,KV,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGGE, true, true, false, false, true, 2, true, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else if (kvR) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, false, false, true, 2, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,E,S,F,K136,KV>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGGE, true, true, false, false, true, 2, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else if (ggHacc) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, false, false, true, 2, false, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,E,S,F,K136,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGGE, true, true, false, false, true, 2, false, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, false, false, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,E,S,F,K136>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGGE, true, true, false, false, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        }
      } else if (ggFold) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<0,0,E,S,F>"); attr = true; }
        trunkPdlLaunchMask<4>(trunkPdlMask(false, n), goutgGin90K<false, false, ParamsGGE, true, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
      } else if (ggSm) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<0,0,E,S>"); attr = true; }
        trunkPdlLaunchMask<4>(trunkPdlMask(false, n), goutgGin90K<false, false, ParamsGGE, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
      } else {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, false>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<0,0,E>"); attr = true; }
        trunkPdlLaunchMask<4>(trunkPdlMask(false, n), goutgGin90K<false, false, ParamsGGE, false>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
      }
    }
    FUSE_GIN.k8 = k8; FUSE_GIN.q8 = q8; FUSE_GIN.done = true;
    return true;
  }

  ParamsGG p{};
  const int tilesRow = (n + 63) / 64;
  fillBase(p, tilesRow, n * tilesRow);
  {   // (claude, PV8T column: AF3_PV8=4 - transposed tiles + e4m3 V^T for the column flash; AF3_GG_TT=1/0 forces the tiles alone)
    static const int pv8 = getenv("AF3_PV8") ? atoi(getenv("AF3_PV8")) : 5;
    static const int ttEnv = getenv("AF3_GG_TT") ? atoi(getenv("AF3_GG_TT")) : -1;
    const bool want8t = pv8 >= 4 && fl90::v8tWindow(n, pv8) && k8 && q8 && lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
    const bool wantBlk32k = !k8 && !q8 && fl90::blk32kOn(n) && !fl90::PV_HACC_OFF;
    const bool tt = ttEnv >= 0 ? (ttEnv > 0) : (want8t || wantBlk32k);
    if (tt) {
      p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                        { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                        { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out, { (uint64_t)gin90::NQ, (uint64_t)n, (uint64_t)n },
                        { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      if (k8)
        p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { (uint64_t)gin90::NQ * 2, (uint64_t)n, (uint64_t)n },
                           { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      // (#333: with the column's 4x4 PV8T flash certain to read it - the runR guard redoes the group if not - the bias is kept in
      // the tile's own order, [h][key][query], coalesced; else the swap flips back to the stock [h][query][key])
      const int qt = (n + 63) / 64;
      const bool biasT = want8t && fl90::biasTEnv() && !FUSE_GIN.swapBias && ((n >= 769 && (qt == 13 || (n >= 961 && (qt % 4) != 1))) || fl90::s8New4(n) || fl90::s8Q4(n) || fl90::flS8_400(n) || (fl90::flS8_4x4_600() && n >= 577 && n <= 640)) && fl90::v8onlySafe(p.vs);
      p.tt = true;
      static const bool tto = !(getenv("AF3_GG_TTO") && !atoi(getenv("AF3_GG_TTO")));
      p.tto = tto;
      if (want8t) {
        const int T = (n + 63) / 64;
        const bool kv8p = fl90::kv8pOn(n);
        const bool k8t = kv8p || fl90::k8tOn(n);
        // (#342: only the e4m3 Q is left in the qkvg rows under KV8P + V^T-only - write it dense, 128 B a pair)
        const bool cq = fl90::compactQEnv() > 0 && kv8p && fl90::v8onlyEnv() && fl90::v8onlySafe(p.vs) && n >= 256;
        const int n4 = kv8p ? fl90::kv8pRows(n) : n;      // (#722: the packed boxes are counted over whole groups of four rows)
        if (kv8p && cq && fl90::compactQEnv() >= 2) fl90::kv8pRoom(n, T);
        uint8_t* buf = (cq && fl90::compactQEnv() >= 2) ? reinterpret_cast<uint8_t*>(FUSE_GIN.out) + (size_t)128 * n * n
                     : fl90::v8tScratch(0, (size_t)(1 + (int)k8t) * n4 * T * 8192u);   // (V^T, plus K8T when AF3_K8T=1 or AF3_KV8P=1)
        if (buf) {
          if (kv8p) {
            const uint64_t RT = (uint64_t)(n4 >> 2) * (uint64_t)T;
            fl90::kv8pPadFill(buf, n, T);
            p.mk8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, buf, { 128, 32 * RT, 4 }, { 512, 16384 * RT },
                                { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
            p.mv8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, buf, { 512, 8 * RT, 4 }, { 2048, 16384 * RT },
                                { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
            p.kv8p = true;
            if (!useEdge && fl90::SPARSE_PASS && !fl90::TRI_KEY_PASS && fl90::spLm64Env() > 0 && fl90::spLm64FuseEnv() > 0 &&
                (fl90::spModeEnv() == 1 || fl90::spModeEnv() == 9) && n >= fl90::spMinNEnv() && T >= 4 && T <= 32) {
              const int rg4Lm = n4 >> 2;
              uint8_t* lmBuf = fl90::lm64Scratch(0, (size_t)4 * (size_t)rg4Lm * 16384u);
              fl90::lm64PadZero(lmBuf, n);
              p.lmKvDst = lmBuf; p.lmRg4 = rg4Lm;
              fl90::LM64_KV_BUF = lmBuf; fl90::LM64_KV_L = n;
            }
          } else {
            p.mv8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, buf, { 64, (uint64_t)T * 128, (uint64_t)n }, { 64, (uint64_t)T * 8192 },
                                { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
            if (k8t)
              p.mk8t = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, buf + (size_t)n * T * 8192u, { 32, 64, (uint64_t)4 * T, (uint64_t)n }, { 32, 2048, (uint64_t)8192 * T },
                                  { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_32B);
          }
          const __half2 sc = __float2half2_rn(0.0625f / p.vs);
          p.v8sc = *reinterpret_cast<const uint32_t*>(&sc);
          p.v8t = true;
          p.k8tT = T; p.k8tOn = k8t;
          fl90::V8T_BUF = buf; fl90::V8T_L = n; fl90::V8T_T = T;
          p.v8only = fl90::v8onlyEnv() && fl90::v8onlySafe(p.vs);
          fl90::V8T_ONLY = p.v8only;
          if (cq && p.v8only) {
            p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 128, (uint64_t)n, (uint64_t)n },
                               { 128, (uint64_t)n * 128 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
            fl90::Q_COMPACT = true;
            if (fl90::qPackedOn(n) && !useEdge) {   // (fable #664b)
              p.mo8 = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 32, (uint64_t)n, (uint64_t)n, 4 },
                                 { 32, (uint64_t)n * 32, (uint64_t)n * n * 32 }, { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_32B);
              p.qPk = true; fl90::Q_PACKED = true;
            }
          }
        }
      } else if (wantBlk32k) {
        const int T = (n + 63) / 64;
        // (#342, 16-bit: only the f16 Q is left in the qkvg rows under Blk32K-only - write it dense, 256 B a pair)
        const bool cq = fl90::compactQEnv() >= 3 && fl90::blk32kOnlyEnv() && !fl90::PV_HACC_HOLD && n >= 256;
        uint8_t* buf = (cq && fl90::compactQEnv() >= 2) ? reinterpret_cast<uint8_t*>(FUSE_GIN.out) + (size_t)256 * n * n
                     : fl90::v8tScratch(0, (size_t)(fl90::blk32kPadOn(n) ? fl90::blk32kRows(n) : n) * (size_t)T * 32768u);
        if (buf) {
          fl90::blk32kPadPoison(buf, n, T);
          p.mk8t = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, buf,
                              { 32, 64, (uint64_t)8 * T, (uint64_t)(fl90::blk32kPadOn(n) ? fl90::blk32kRows(n) : n) },
                              { 64, 4096, (uint64_t)32768 * T },
                              { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_64B);
          p.blk32kOn = true;
          p.blk32kOnly = fl90::blk32kOnlyEnv() && !fl90::PV_HACC_HOLD;
          fl90::BLK32K_BUF = buf; fl90::BLK32K_L = n; fl90::BLK32K_T = T; fl90::BLK32K_ONLY = p.blk32kOnly;
          if (!useEdge && fl90::SPARSE_PASS && !fl90::TRI_KEY_PASS && fl90::spLm64Env() > 0 && fl90::spLm64FuseEnv() > 0 &&
              (fl90::spModeEnv() == 1 || fl90::spModeEnv() == 9) && n >= fl90::spMinNEnv() && T >= 4 && T <= 32) {
            const int n4b = (n + 3) & ~3;
            uint8_t* lmBuf = fl90::lm64Scratch(0, (size_t)n4b * 32768u);
            fl90::lm64Blk32kPadZero(lmBuf, n);
            p.lmKvDst = lmBuf; p.lmRg4 = T;
            fl90::LM64_BLK32K_BUF = lmBuf; fl90::LM64_BLK32K_L = n;
          }
          if (cq && p.blk32kOnly) {
            if (ggFold && fl90::q16PackedOn(n)) {
              p.mo = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out, { 32, (uint64_t)n, (uint64_t)n, 4 },
                                { 64, (uint64_t)n * 64, (uint64_t)n * n * 64 }, { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_64B);
              p.qPk = true; fl90::Q_PACKED = true;
            } else {
              p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out, { 128, (uint64_t)n, (uint64_t)n },
                                { 256, (uint64_t)n * 256 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
            }
            fl90::Q_COMPACT = true;
          }
        }
      }
      // (fable, #333 for 16-bit: the Blk32K column's transposed tiles scatter the stock bias 2 B at a time, 2.8 KB apart - 8% of
      // this kernel at 1,400; kept in the tile's own order when the 16-bit BT flash is certain to read it. ChatGPT: only when
      // the caller's swapBias is false - with true the stock flip below already is the tile's order)
      const bool biasT16 = !want8t && wantBlk32k && p.blk32kOn && ttEnv < 0 && !FUSE_GIN.swapBias && fl90::biasT16Takes(n, 4);
      if (!(biasT && p.v8t) && !biasT16) p.swap = !p.swap;   // (#333 only with the V^T armed; the stock TT flip otherwise)
      fl90::V8T_BIAST = biasT && p.v8t;
      fl90::BIAST16 = biasT16;
    }
  }
  const unsigned grid = (unsigned)std::min((p.tiles + LayGG::RW - 1) / LayGG::RW, sms);
  const unsigned grid3 = (unsigned)std::min((p.tiles + LayGG_<3>::RW - 1) / LayGG_<3>::RW, sms);
  static const int gg3WgEnv = getenv("AF3_GG_3WG") ? atoi(getenv("AF3_GG_3WG")) : 1;
  static const int gg3MinL = getenv("AF3_GG_3WG_MINL") ? atoi(getenv("AF3_GG_3WG_MINL")) : 193;
  static const bool ggK136Env = !(getenv("AF3_GG_K136") && !atoi(getenv("AF3_GG_K136")));
  const bool ggK136 = ggK136Env && ggFold && lfmath::allowApprox() && !fl90::PV_HACC_OFF;
  static const bool ggHaccEnv = !(getenv("AF3_GG_HACC") && !atoi(getenv("AF3_GG_HACC")));
  const bool ggHacc = ggHaccEnv && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !(k8 && p.v8t && !p.v8only);
  if (k8 && q8) {
    if (ggFold) {
      if (goE8 && go.out8) {
        p.x8 = 1;
        if (p.tt) {
          p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                            { (uint64_t)C, (uint64_t)n * C }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
        } else {
          p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered,
                            { (uint64_t)C, rows, 1 }, { (uint64_t)C, rows * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        }
        fl90::GATE_OUT.out8 = false;
      }
      if (goE8 && ggK136 && ggHacc && (gg3WgEnv >= 2 || (gg3WgEnv == 1 && n >= gg3MinL))) {      // (claude #938: 512 before, same bytes)
        if (armGgQkv8(p)) {
          if (p.tt && p.kv8p && p.v8t && p.v8only && fl90::TRI_KEY_PASS && fl90::TRI_KEY_PLAN.ready && fl90::TRI_KEY_PLAN.fusedReady && fl90::TRI_KEY_PLAN.n == n) {
            const auto& pl = fl90::TRI_KEY_PLAN;
            const int n4 = fl90::kv8pRows(n), rg4 = n4 >> 2;
            const uint64_t RT_dst = (uint64_t)rg4 * (uint64_t)pl.tM;
            const uint64_t RT_irr = (uint64_t)rg4 * (uint64_t)pl.nIrreg;
            uint8_t* bufDst = fl90::triKeyScratch(0, (size_t)4 * (size_t)RT_dst * 16384u);
            uint8_t* irrBuf = fl90::v8tScratch(0, (size_t)4 * (size_t)RT_irr * 16384u);
            if (bufDst && irrBuf) {
              fl90::kv8pPadFill(bufDst, n, pl.tM);
              p.mk8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, irrBuf, { 128, 32 * RT_irr, 4 }, { 512, 16384 * RT_irr },
                                  { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
              p.mv8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, irrBuf, { 512, 8 * RT_irr, 4 }, { 2048, 16384 * RT_irr },
                                  { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
              p.mtkK = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, bufDst, { 128, 32 * RT_dst, 4 }, { 512, 16384 * RT_dst },
                                  { 128, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
              p.k8tT = pl.nIrreg;
              p.tkTileSlot = pl.d_tileSlot; p.tkKvDst = bufDst; p.tkTilesM = pl.tM; p.tkRg4 = rg4; p.tkG = pl.kg;
              fl90::V8T_BUF = bufDst; fl90::V8T_L = n; fl90::V8T_T = pl.tM;
              fl90::TRI_KEY_FUSED_IRREG = irrBuf; fl90::TRI_KEY_FUSED_NIRREG = pl.nIrreg;
            }
          }
          if (p.tkTileSlot) {      // (#1229: level 3, the fused merged-key store)
            static LF_TLS bool attrTk = false;
            if (!attrTk) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 3, true, true, false, true>), (size_t)LayGG_<3>::K136_SMEM, "gout90::goutgGin90K<1,1,S,F,E8,K136,3WG,Q8,H,TK>"); attrTk = true; }
            trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 3, true, true, false, true>), dim3(grid3), dim3(LayGG_<3>::NTHR), (size_t)LayGG_<3>::K136_SMEM, p);
          } else {
            static LF_TLS bool attrQ = false;
            if (!attrQ) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 3, true, true>), (size_t)LayGG_<3>::K136_SMEM, "gout90::goutgGin90K<1,1,S,F,E8,K136,3WG,Q8,H>"); attrQ = true; }
            trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 3, true, true>), dim3(grid3), dim3(LayGG_<3>::NTHR), (size_t)LayGG_<3>::K136_SMEM, p);
          }
        } else {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 3, false, true>), (size_t)LayGG_<3>::K136_SMEM, "gout90::goutgGin90K<1,1,S,F,E8,K136,3WG,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 3, false, true>), dim3(grid3), dim3(LayGG_<3>::NTHR), (size_t)LayGG_<3>::K136_SMEM, p);
        }
      } else if (goE8 && ggK136 && (gg3WgEnv >= 2 || (gg3WgEnv == 1 && n >= 768))) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 3>), (size_t)LayGG_<3>::K136_SMEM, "gout90::goutgGin90K<1,1,S,F,E8,K136,3WG>"); attr = true; }
        trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 3>), dim3(grid3), dim3(LayGG_<3>::NTHR), (size_t)LayGG_<3>::K136_SMEM, p);
      } else if (goE8 && ggK136 && ggHacc) {
        if (armGgQkv8(p)) {
          static LF_TLS bool attrQ = false;
          if (!attrQ) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 2, true, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<1,1,S,F,E8,K136,Q8,H>"); attrQ = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 2, true, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 2, false, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<1,1,S,F,E8,K136,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 2, false, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        }
      } else if (goE8 && ggK136) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true, true, false, true, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<1,1,S,F,E8,K136>"); attr = true; }
        trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGG, true, true, false, true, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
      } else if (goE8) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true, true, false, true>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<1,1,S,F,E8>"); attr = true; }
        trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGG, true, true, false, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
      } else {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true, true>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<1,1,S,F>"); attr = true; }
        trunkPdlLaunchMask<4>(trunkPdlMask(true, n), goutgGin90K<true, true, ParamsGG, true, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
      }
    } else if (ggSm) {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<1,1,S>"); attr = true; }
      trunkPdlLaunchMask<4>(trunkPdlMask(true, n), goutgGin90K<true, true, ParamsGG, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
    } else {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, false>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<1,1>"); attr = true; }
      trunkPdlLaunchMask<4>(trunkPdlMask(true, n), goutgGin90K<true, true, ParamsGG, false>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
    }
  } else if (k8) {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed((goutgGin90K<true, false, ParamsGG, false>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<1,0>"); attr = true; }
    trunkPdlLaunchMask<4>(trunkPdlMask(true, n), goutgGin90K<true, false, ParamsGG, false>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
  } else {
    if (go.out8) {
      p.x8 = 1;
      if (p.tt) {
        p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                          { (uint64_t)C, (uint64_t)n * C }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
      } else {
        p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered,
                          { (uint64_t)C, rows, 1 }, { (uint64_t)C, rows * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      }
      fl90::GATE_OUT.out8 = false;
    }
    if (ggFold && ggK136) {
      if (p.tt && p.blk32kOn && p.blk32kOnly && fl90::TRI_KEY_PASS && fl90::TRI_KEY_PLAN.ready && fl90::TRI_KEY_PLAN.fusedReady && fl90::TRI_KEY_PLAN.n == n) {
        const auto& pl = fl90::TRI_KEY_PLAN;
        const int n4 = (n + 3) & ~3;
        uint8_t* bufDst = fl90::triKeyScratch(0, (size_t)n4 * (size_t)pl.tM * 32768u);
        uint8_t* irrBuf = fl90::v8tScratch(0, (size_t)n4 * (size_t)pl.nIrreg * 32768u);
        if (bufDst && irrBuf) {
          p.mk8t = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, irrBuf,
                              { 32, 64, (uint64_t)(8 * pl.nIrreg), (uint64_t)n },
                              { 64, 4096, (uint64_t)(32768 * pl.nIrreg) },
                              { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_64B);
          p.mtkK = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bufDst,
                              { 32, 64, (uint64_t)(8 * pl.tM), (uint64_t)n },
                              { 64, 4096, (uint64_t)(32768 * pl.tM) },
                              { 32, 16, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_64B);
          p.tkTileSlot = pl.d_tileSlot; p.tkKvDst = bufDst; p.tkTilesM = pl.tM; p.tkRg4 = n4 >> 2; p.tkG = pl.kg;
          fl90::BLK32K_BUF = bufDst; fl90::BLK32K_L = n; fl90::BLK32K_T = pl.tM;
          fl90::TRI_KEY_FUSED_IRREG = irrBuf; fl90::TRI_KEY_FUSED_NIRREG = pl.nIrreg;
        }
      }
      if (ggHacc && p.qhs > 0.f && fl90::q8On16(n)) {
        if (p.qPk) {
          p.mo8 = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 32, (uint64_t)n, (uint64_t)n, 4 },
                             { 32, (uint64_t)n * 32, (uint64_t)n * n * 32 }, { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_32B);
        } else if (fl90::Q_COMPACT) {
          p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 128, (uint64_t)n, (uint64_t)n },
                             { 128, (uint64_t)n * 128 }, { 128, p.tt ? 64u : 1u, p.tt ? 1u : 64u }, CU_TENSOR_MAP_SWIZZLE_128B);
        } else {
          p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { (uint64_t)gin90::NQ * 2, (uint64_t)n, (uint64_t)n },
                             { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 }, { 128, p.tt ? 64u : 1u, p.tt ? 1u : 64u }, CU_TENSOR_MAP_SWIZZLE_128B);
        }
        p.q8_16 = true;
        p.pvOvf = fl90::pvOvfPtr();
        fl90::Q8_16_ARMED = true;
      }
      static const int gg3Wg16Env = getenv("AF3_GG_3WG16") ? atoi(getenv("AF3_GG_3WG16")) : 0;   // (SXM 8-fold ABBA BAAB: 2-WG beats 3-WG at 1200 -8.0/-3.0 trk and 1400 -13.0/-11.9 trk; 200 edge gate at :2309 preserved)
      auto goGgK136 = [&](auto qpkTag, auto tkTag) {
        constexpr bool QPK = decltype(qpkTag)::value, TK = decltype(tkTag)::value;
        if (kvRnd16On(n) && ggHacc && (gg3Wg16Env >= 2 || (gg3Wg16Env == 1 && n >= 1152))) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGG, true, true, false, false, true, 3, true, true, QPK, TK>), (size_t)LayGG3F16::K136_SMEM, "gout90::goutgGin90K<0,0,S,F,K136,3WG,KV,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGG, true, true, false, false, true, 3, true, true, QPK, TK>), dim3(grid3), dim3(LayGG3F16::NTHR), (size_t)LayGG3F16::K136_SMEM, p);
        } else if (kvRnd16On(n) && ggHacc) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGG, true, true, false, false, true, 2, true, true, QPK, TK>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,S,F,K136,KV,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGG, true, true, false, false, true, 2, true, true, QPK, TK>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else if (kvRnd16On(n)) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGG, true, true, false, false, true, 2, true, false, QPK, TK>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,S,F,K136,KV>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGG, true, true, false, false, true, 2, true, false, QPK, TK>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else if (ggHacc) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGG, true, true, false, false, true, 2, false, true, QPK, TK>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,S,F,K136,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGG, true, true, false, false, true, 2, false, true, QPK, TK>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGG, true, true, false, false, true, 2, false, false, QPK, TK>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,S,F,K136>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGG, true, true, false, false, true, 2, false, false, QPK, TK>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        }
      };
      if (p.tkTileSlot) {      // (#1229: level 3, the fused merged-key store)
        if (p.qPk) goGgK136(std::true_type{}, std::true_type{});
        else       goGgK136(std::false_type{}, std::true_type{});
      } else if (p.qPk) goGgK136(std::true_type{}, std::false_type{});
      else       goGgK136(std::false_type{}, std::false_type{});
    } else if (ggFold) {
      auto goGgFold = [&](auto qpkTag) {
        constexpr bool QPK = decltype(qpkTag)::value;
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGG, true, true, false, false, false, 2, false, false, QPK>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<0,0,S,F>"); attr = true; }
        trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGG, true, true, false, false, false, 2, false, false, QPK>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
      };
      if (p.qPk) goGgFold(std::true_type{});
      else       goGgFold(std::false_type{});
    } else if (ggSm) {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGG, true>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<0,0,S>"); attr = true; }
      trunkPdlLaunchMask<4>(trunkPdlMask(false, n), goutgGin90K<false, false, ParamsGG, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
    } else {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGG, false>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<0,0>"); attr = true; }
      trunkPdlLaunchMask<4>(trunkPdlMask(false, n), goutgGin90K<false, false, ParamsGG, false>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
    }
  }
  FUSE_GIN.k8 = k8; FUSE_GIN.q8 = q8; FUSE_GIN.done = true;
  return true;
}
