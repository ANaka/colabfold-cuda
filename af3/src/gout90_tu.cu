// Separate translation unit for Hopper C=128 grid-out / goutTrans / goutgGin kernels (gout90.cuh + goutggin90.cuh).
#include "tu_common.cuh"
#include "tr90_ptx.cuh"
#define LF_GIN90 LF_TR90

namespace tr90 {
constexpr int C = 128, I = 512, BM = 128, BH = 64, NHC = I / BH, KS = C / 16;
}

namespace gin90 {
#if LF_GIN90
template <int OFFA, int OFFB, int SD = 1>
__device__ __forceinline__ void mmaSS(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}
#endif
}  // namespace gin90

#define LF_GOUT90_TU 1
#include "gout90.cuh"

namespace gout90 {

void tu_launchGout(const Params& p, int sms, cudaStream_t stream) {
  static LF_TLS bool a = false;
  lf_tu::setSmemOnce(gout90K, a, (size_t)SMEM, "gout90::gout90K");
  gout90K<<<(unsigned)std::min((p.tiles + R - 1) / R, sms), NTHR, SMEM, stream>>>(p);
}

void tu_launchGoutGate(const ParamsG& p, int sms, cudaStream_t stream) {
  using L = LayG<3, 5>;
  static LF_TLS bool a = false;
  lf_tu::setSmemOnce((goutg90K<3, 5>), a, (size_t)L::SMEM, "gout90::goutg90K<3,5>");
  goutg90K<3, 5><<<(unsigned)std::min(p.tiles, sms), L::NTHR, L::SMEM, stream>>>(p);
}

template <class PT>
static void launchGoutTransImpl(bool use3, bool ab3, bool w1h, int kind, const PT& p, int sms, cudaStream_t stream, bool usePdl) {
  if (use3) {
    if (ab3) {
      if (w1h) {
        static LF_TLS bool ah = false;
        lf_tu::setSmemOnce((goutTrans3K<PT, true, true>), ah, (size_t)LayT3::SMEM, "gout90::goutTrans3K<AB,W1H>");
        lf_tu::launchPdl((goutTrans3K<PT, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, stream, usePdl, p);
      } else {
        static LF_TLS bool a = false;
        lf_tu::setSmemOnce((goutTrans3K<PT, true>), a, (size_t)LayT3::SMEM, "gout90::goutTrans3K<AB>");
        lf_tu::launchPdl((goutTrans3K<PT, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, stream, usePdl, p);
      }
    } else {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((goutTrans3K<PT, false>), a, (size_t)LayT3::SMEM, "gout90::goutTrans3K");
      lf_tu::launchPdl((goutTrans3K<PT, false>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, stream, usePdl, p);
    }
    return;
  }
  auto go = [&](auto kern, bool& attr) {
    lf_tu::setSmemOnce(kern, attr, (size_t)LayT::SMEM, "gout90::goutTrans90K");
    lf_tu::launchPdl(kern, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT::NTHR), (size_t)LayT::SMEM, stream, usePdl, p);
  };
  static LF_TLS bool a0 = false, a1 = false, a1h = false, a2 = false, a3 = false, a3fh_pp = false, a4 = false, a5 = false, a6 = false;
  static const int gt3F16Env = getenv("AF3_GT3_F16") ? atoi(getenv("AF3_GT3_F16")) : -1;
  const bool useGt3F16 = (gt3F16Env > 0) || (gt3F16Env < 0 && (sms > 114 ? p.tiles >= 3000 : p.tiles >= 4500));
  if (kind == 3 && p.hacc && useGt3F16) {
    PT p3 = p;
    p3.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
    lf_tu::setSmemOnce((goutTrans3F16K<PT, true, true, false>), a3fh_pp, (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<H,PP>");
    lf_tu::launchPdl((goutTrans3F16K<PT, true, true, false>), dim3((unsigned)std::min(p3.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, stream, usePdl, p3);
    return;
  }
  switch (kind) {
    case 0: go(goutTrans90K<false, PT, true,  false, false, false>, a0); break;
    case 1: if (w1h) go(goutTrans90K<false, PT, true, true, false, false, true>, a1h); else go(goutTrans90K<false, PT, true, true, false, false>, a1); break;
    case 2: go(goutTrans90K<true,  PT, false, false, false, false>, a2); break;
    case 3: go(goutTrans90K<false, PT, false, true,  true,  true >, a3); break;
    case 4: go(goutTrans90K<false, PT, false, true,  true,  false>, a4); break;
    case 5: go(goutTrans90K<false, PT, false, true,  false, false>, a5); break;
    default: go(goutTrans90K<false, PT, false, false, false, false>, a6); break;
  }
}

void tu_launchGoutTrans(bool useEdge, bool use3, bool ab3, bool w1h, int kind, const ParamsT* pt, const ParamsTE* pte,
                        int sms, cudaStream_t stream, bool usePdl) {
  if (useEdge) launchGoutTransImpl(use3, ab3, w1h, kind, *pte, sms, stream, usePdl);
  else         launchGoutTransImpl(use3, ab3, w1h, kind, *pt,  sms, stream, usePdl);
}

void tu_launchGoutGin(bool useEdge, bool k8, bool q8, bool ggSm, bool ggFold, bool useDyn, bool ggHacc, bool ggK136,
                      const ParamsGG* pg, const ParamsGGE* pge, unsigned grid, cudaStream_t stream, bool usePdl) {
  auto go = [&](auto kern, bool& attr, size_t sm, const auto& pp) {
    lf_tu::setSmemOnce(kern, attr, sm, "gout90::goutgGin90K");
    lf_tu::launchPdl(kern, dim3(grid), dim3(LayGG::NTHR), sm, stream, usePdl, pp);
  };
  if (useEdge) {
    const ParamsGGE& p = *pge;
    if (k8 && q8) {
      if (useDyn && ggHacc) {
        if (ggK136) { static LF_TLS bool a=false; go(goutgGin90K<true, true, ParamsGGE, true, true, true, true, true>, a, LayGG136::SMEM, p); }
        else        { static LF_TLS bool a=false; go(goutgGin90K<true, true, ParamsGGE, true, true, true, true>, a, LayGG::AF_O, p); }
      } else if (useDyn) {
        if (ggK136) { static LF_TLS bool a=false; go(goutgGin90K<true, true, ParamsGGE, true, true, true, false, true>, a, LayGG136::SMEM, p); }
        else        { static LF_TLS bool a=false; go(goutgGin90K<true, true, ParamsGGE, true, true, true, false>, a, LayGG::AF_O, p); }
      } else if (ggFold && ggHacc) {
        if (ggK136) { static LF_TLS bool a=false; go(goutgGin90K<true, true, ParamsGGE, true, true, false, true, true>, a, LayGG136::SMEM, p); }
        else        { static LF_TLS bool a=false; go(goutgGin90K<true, true, ParamsGGE, true, true, false, true>, a, LayGG::AF_O, p); }
      } else if (ggFold) {
        if (ggK136) { static LF_TLS bool a=false; go(goutgGin90K<true, true, ParamsGGE, true, true, false, false, true>, a, LayGG136::SMEM, p); }
        else        { static LF_TLS bool a=false; go(goutgGin90K<true, true, ParamsGGE, true, true, false, false>, a, LayGG::AF_O, p); }
      } else if (ggSm) {
        static LF_TLS bool a=false; go(goutgGin90K<true, true, ParamsGGE, true, false, false, false>, a, LayGG::SMEM, p);
      } else {
        static LF_TLS bool a=false; go(goutgGin90K<true, true, ParamsGGE, false, false, false, false>, a, LayGG::AF_O, p);
      }
    } else if (k8) {
      static LF_TLS bool a=false; go(goutgGin90K<true, false, ParamsGGE, false, false, false, false>, a, LayGG::AF_O, p);
    } else {
      if (useDyn && ggHacc) {
        if (ggK136) { static LF_TLS bool a=false; go(goutgGin90K<false, false, ParamsGGE, true, true, true, true, true>, a, LayGG136::SMEM, p); }
        else        { static LF_TLS bool a=false; go(goutgGin90K<false, false, ParamsGGE, true, true, true, true>, a, LayGG::AF_O, p); }
      } else if (useDyn) {
        if (ggK136) { static LF_TLS bool a=false; go(goutgGin90K<false, false, ParamsGGE, true, true, true, false, true>, a, LayGG136::SMEM, p); }
        else        { static LF_TLS bool a=false; go(goutgGin90K<false, false, ParamsGGE, true, true, true, false>, a, LayGG::AF_O, p); }
      } else if (ggFold && ggHacc) {
        if (ggK136) { static LF_TLS bool a=false; go(goutgGin90K<false, false, ParamsGGE, true, true, false, true, true>, a, LayGG136::SMEM, p); }
        else        { static LF_TLS bool a=false; go(goutgGin90K<false, false, ParamsGGE, true, true, false, true>, a, LayGG::AF_O, p); }
      } else if (ggFold) {
        if (ggK136) { static LF_TLS bool a=false; go(goutgGin90K<false, false, ParamsGGE, true, true, false, false, true>, a, LayGG136::SMEM, p); }
        else        { static LF_TLS bool a=false; go(goutgGin90K<false, false, ParamsGGE, true, true, false, false>, a, LayGG::AF_O, p); }
      } else if (ggSm) {
        static LF_TLS bool a=false; go(goutgGin90K<false, false, ParamsGGE, true, false, false, false>, a, LayGG::SMEM, p);
      } else {
        static LF_TLS bool a=false; go(goutgGin90K<false, false, ParamsGGE, false, false, false, false>, a, LayGG::AF_O, p);
      }
    }
    return;
  }
  const ParamsGG& p = *pg;
  const bool pk = (p.kvPack != nullptr);
  if (k8 && q8) {
    if (ggFold && ggHacc) {
      if (ggK136) {
        if (pk) { static LF_TLS bool a=false; go(goutgGin90K<true, true, ParamsGG, true, true, false, true, true, true>, a, LayGG136::SMEM, p); }
        else    { static LF_TLS bool a=false; go(goutgGin90K<true, true, ParamsGG, true, true, false, true, true, false>, a, LayGG136::SMEM, p); }
      } else {
        if (pk) { static LF_TLS bool a=false; go(goutgGin90K<true, true, ParamsGG, true, true, false, true, false, true>, a, LayGG::SMEM, p); }
        else    { static LF_TLS bool a=false; go(goutgGin90K<true, true, ParamsGG, true, true, false, true, false, false>, a, LayGG::SMEM, p); }
      }
    } else if (ggFold) {
      if (ggK136) { static LF_TLS bool a=false; go(goutgGin90K<true, true, ParamsGG, true, true, false, false, true>, a, LayGG136::SMEM, p); }
      else        { static LF_TLS bool a=false; go(goutgGin90K<true, true, ParamsGG, true, true, false, false>, a, LayGG::SMEM, p); }
    } else if (ggSm) {
      static LF_TLS bool a=false; go(goutgGin90K<true, true, ParamsGG, true, false, false, false>, a, LayGG::SMEM, p);
    } else {
      static LF_TLS bool a=false; go(goutgGin90K<true, true, ParamsGG, false, false, false, false>, a, LayGG::SMEM, p);
    }
  } else if (k8) {
    static LF_TLS bool a=false; go(goutgGin90K<true, false, ParamsGG, false, false, false, false>, a, LayGG::SMEM, p);
  } else {
    if (ggFold && ggHacc) {
      if (ggK136) {
        if (pk) { static LF_TLS bool a=false; go(goutgGin90K<false, false, ParamsGG, true, true, false, true, true, true>, a, LayGG136::SMEM, p); }
        else    { static LF_TLS bool a=false; go(goutgGin90K<false, false, ParamsGG, true, true, false, true, true, false>, a, LayGG136::SMEM, p); }
      } else {
        if (pk) { static LF_TLS bool a=false; go(goutgGin90K<false, false, ParamsGG, true, true, false, true, false, true>, a, LayGG::SMEM, p); }
        else    { static LF_TLS bool a=false; go(goutgGin90K<false, false, ParamsGG, true, true, false, true, false, false>, a, LayGG::SMEM, p); }
      }
    } else if (ggFold) {
      if (ggK136) { static LF_TLS bool a=false; go(goutgGin90K<false, false, ParamsGG, true, true, false, false, true>, a, LayGG136::SMEM, p); }
      else        { static LF_TLS bool a=false; go(goutgGin90K<false, false, ParamsGG, true, true, false, false>, a, LayGG::SMEM, p); }
    } else if (ggSm) {
      static LF_TLS bool a=false; go(goutgGin90K<false, false, ParamsGG, true, false, false, false>, a, LayGG::SMEM, p);
    } else {
      static LF_TLS bool a=false; go(goutgGin90K<false, false, ParamsGG, false, false, false, false>, a, LayGG::SMEM, p);
    }
  }
}

}  // namespace gout90
