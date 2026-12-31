// flash90_stream16_16_tu.cu - compiles flash90's 16-bit streamRows kernels (the triangle attention) with a last tile of 16 keys, alone
// One line an instance the launchers (in af3.cu) use. A missing line is a link error that names the kernel.
#ifndef AF3_ONE_UNIT
// (the pair stream's format, the same line as in af3.cu and fp8pair.cu: the units share the pair)
#ifndef AF3_Z_F16
#define AF3_Z_F16 1
#endif
#include "flash90_stream16.cuh"
// (the list holds on every architecture, as the launchers' own instantiations did in one unit: below sm_90a the bodies are empty)
namespace fl90 {
template __global__ void streamRows16_4x2K<16, false, 0, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, false, 0, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, false, 0, true, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, false, 0, true, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, false, 14, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, false, 14, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, false, 14, true, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, false, 14, true, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, false, 16, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, false, 16, true, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, false, 2, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, false, 2, true, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, false, 24, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, false, 24, true, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, false, 28, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, false, 28, true, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, false, 6, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, false, 6, true, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, true, 0, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, true, 0, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, true, 0, true, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, true, 0, true, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, true, 14, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, true, 14, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, true, 14, true, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, true, 14, true, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, true, 16, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, true, 16, true, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, true, 2, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, true, 2, true, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, true, 24, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, true, 24, true, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, true, 28, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, true, 28, true, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, true, 6, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x2K<16, true, 6, true, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x3K<16, false, 0>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x3K<16, false, 124>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x3K<16, false, 128>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x3K<16, false, 14>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x3K<16, false, 16>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x3K<16, false, 2124>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x3K<16, false, 2128>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x3K<16, false, 24>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x3K<16, false, 28>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x3K<16, false, 4128>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x3K<16, true, 0>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x3K<16, true, 124>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x3K<16, true, 128>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x3K<16, true, 14>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x3K<16, true, 16>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x3K<16, true, 2124>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x3K<16, true, 2128>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x3K<16, true, 24>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x3K<16, true, 28>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x3K<16, true, 4128>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 0, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 0, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 0, false, true, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 0, false, true, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 124, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 124, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 124, false, true, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 124, false, true, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 128, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 128, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 128, false, true, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 128, false, true, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 14, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 16, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 2124, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 2124, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 2124, false, true, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 2124, false, true, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 2128, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 6128, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void itemTable16K<16, false, 2128, false, false>(const __grid_constant__ Params p, uint32_t* table);
template __global__ void itemPlan16K<16, 2128>(const __grid_constant__ Params pIn, const uint32_t* table, uint32_t* slots, const uint32_t* ids, int G);
template __global__ void streamRows16_4x4K<16, false, 2128, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 6128, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 2128, false, true, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 6128, false, true, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 2128, false, true, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 6128, false, true, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 24, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 24, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 24, false, true, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 24, false, true, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 28, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 28, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 28, false, true, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 28, false, true, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 4128, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 4128, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 4128, false, true, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 4128, false, true, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 0, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 0, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 124, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 124, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 124, false, false, true, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 128, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 128, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 128, false, false, true, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 14, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 16, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 2124, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 2124, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 2124, false, false, true, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 2128, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 6128, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void itemTable16K<16, true, 2128, false, false>(const __grid_constant__ Params p, uint32_t* table);
template __global__ void streamRows16_4x4K<16, true, 2128, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 6128, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 2128, false, false, true, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 6128, false, false, true, false>(const __grid_constant__ Params p);
template __global__ void itemTable16K<16, true, 2128, false, true>(const __grid_constant__ Params p, uint32_t* table);
template __global__ void streamRows16_4x4K<16, true, 24, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 24, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 24, false, false, true, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 28, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 28, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 28, false, false, true, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 4128, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 4128, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 4128, false, false, true, false>(const __grid_constant__ Params p);
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
// (16-bit ticket instances: 8xxx = 2xxx + 6000 for --approx=2 --spatt 4x3 and 4x4 forms)
template __global__ void streamRows16_4x3K<16, false, 8128>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x3K<16, true, 8128>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 8128, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 8128, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 8128, false, true, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, false, 8128, false, true, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 8128, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 8128, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void streamRows16_4x4K<16, true, 8128, false, false, true, false>(const __grid_constant__ Params p);
#endif
}
#endif  // AF3_ONE_UNIT
