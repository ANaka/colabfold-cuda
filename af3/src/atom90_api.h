// atom90_api.h - what af3.cu's unit and the atom kernels' unit (atom90_tu.cu) share: the kernels' Params structs, the
// selectors that hand a kernel instance to the driver, and the declarations of the weight packers. No kernel body and
// no host state: the driver is atom90_host.cuh, the bodies are atomffn90ln.cuh + atomffn90t.cuh (atom90_tu.cu only).
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>

namespace affn90 {

struct QkvLnParams {
  CUtensorMap tm_w;                 // [128 k][128 n][4] f16 (0=W_q, 1=W_g, 2=W_k, 3=W_v)
  float* act;                       // [A][128] f32 (updated in place when prevY != nullptr)
  const half* prevY;                // [A][128] f16 (nullable)
  const float* prevGate;            // [q1][128] f32 (nullable)
  const float* prevMask;            // [q1] f32 (nullable)
  const float *qScale, *qShift;     // [q1][128] f32
  const float *kScale, *kShift;     // [q1][128] f32
  const uint4 *qScSh16, *kScSh16;   // #306: [q1][32] packed (f16x4 scale, bf16x4 shift)
  const __nv_bfloat16* act16;       // #306: [A][128] bf16 internal state (ACT16_IN)
  const half *xqIn, *xkIn;          // [A][128] f16 (used when PRE_NORMED == true)
  half *qg, *kv;                    // [A][256] f16
  int A, q1; unsigned invQ; float eps;
  int lnI;                          // FULL T kernels: the LayerNorm rows' reductions interleaved (AF3_ATOM_LNI=0: a row at a time)
  // atomQkv90Ln2K<E8> (level 2): tm_w = the four weights e4m3 [128 k][128 n][4], at scale 1 as the normed rows are
  const float* qBias8;              // AF3_ATOM_E8 bit 1: non-null => write qg8/kv8 (256 B/atom) instead of f16 (512 B/atom)
  unsigned* pvOvf8;                 // &fl90::LF_FL_PVOVF for E4M3 saturation guard
  float qPreScale8;                 // (1/sqrt(32)) * log2(e)
};

struct LnParams {
  CUtensorMap tm_up, tm_dn;         // tm_up: [128 k][128 n][nChunks + (HAS_TR2 ? 1 : 0)], tm_dn: [64 k][128 n][nChunks]
  CUtensorMap tm_u;                 // UP: [128 k][64 n][nChunks] f16, box {64, 64, 1}
  float* act;                       // [A][128] f32, updated in place
  const half* y;                    // [A][128] f16: gathered (HAS_TR2) or attention (!HAS_TR2)
  const float *gate, *scale, *shift;// [q1][128] f32
  const uint4* scSh16;              // #306: [q1][32] packed (f16x4 scale, bf16x4 shift)
  const half *gate16, *tg16;        // #306: [q1][128] f16 post-sigmoid gates
  const __nv_bfloat16* actIn16;     // #306: [A][128] bf16 internal state input
  __nv_bfloat16* actOut16;          // #306: [A][128] bf16 internal state output
  half* out;                        // [A][128] f16 (non-null: deferAdd; null: apply tg/postMask in place to act)
  const float* tg;                  // [q1][128] f32 (used when out == nullptr)
  const float* postMask;            // [q1] f32 (optional, used when out == nullptr)
  int A, q1, nChunks; unsigned invQ; float eps;
  bool roundOut;                    // round FFN sum via f16 before adding to act (bit-identical to deferAdd)
  half* act16Out;                   // optional [A][128] f16 copy of updated act (AF3_FUSE_HALVE=1)
  int lnI;                          // FULL T kernels: the LayerNorm rows' reductions interleaved (AF3_ATOM_LNI=0: a row at a time)
  // atomFfn90Ln2K<E8> (level 2): tm_u = the up tiles e4m3 [128 k][128 n][nChunks], tm_dn = the down tiles e4m3 [64 k][128 n][nChunks]
  const float* e8sc;                // [2] on the device: 1 / up scale, 1 / (e8h * down scale)
  float e8h;                        // the scale the hidden tile is rounded at (the normed rows: as they are)
  float* orbitUpd;
  const float *orbitMask, *orbitScale, *orbitOffset, *orbitWp;
};

struct QkvStParams : QkvLnParams {  // (#545: atomQkvSt90LnK, the start kernel's operands)
  const float* stQ;                 // SRC 0: qStart [q1][128];              SRC 1: the encoder's skip rows [A][128]
  const half* stSkip16;             // #588: SRC 1 optional f16 encoder skip rows [A][128] (enc.aggr.x16)
  __nv_bfloat16* stActOut16;        // #588: optional bf16 block-0 act state output [A][128]
  const float* stX;                 // SRC 0: positions [NS][atoms][3];      SRC 1: the token projection [NS * tokens][128]
  const int* stIdx;                 // [q1] gather index (SRC 1: token = index / dense)
  const float *stGmask, *stQMask;   // [q1]
  const float* stWp;                // SRC 0: [3][128]
  size_t stN;                       // SRC 0: atoms a sample;                SRC 1: tokens
  int stDense;
};

// (fable #538) atomFfnQkv90LnK: the Ffn's parameters and the next block's Qkv's
struct LnQParams : LnParams {
  CUtensorMap tm_w;                 // the next Qkv's packed weights [128 k][128 n][4] f16, box {64, 128, 1}
  const uint4 *qScSh16, *kScSh16;   // its [q1][32] packed AdaLN rows
  half *qg, *kv;                    // its outputs [A][256] f16
  float qEps;
  const float* qBias8;              // AF3_ATOM_E8 bit 1: non-null => write qg8/kv8 (256 B/atom) instead of f16 (512 B/atom)
  unsigned* pvOvf8;                 // &fl90::LF_FL_PVOVF for E4M3 saturation guard
  float qPreScale8;                 // (1/sqrt(32)) * log2(e)
};

// A kernel instance as the driver launches it: its entry, its block size and its dynamic shared memory. The selector has
// set the instance's attributes (shared memory, and the carve-out preference of the two-blocks-an-SM kernels) before it
// returns it the first time. fn == nullptr: the unit holds no such instance; err: what setting the attributes returned.
// Both are the driver's to act on (atom90_host.cuh: CK and lfExit, the one error path of the process) - the unit never exits.
template <class P> struct Kern { void (*fn)(P) = nullptr; int threads = 0; int smem = 0; cudaError_t err = cudaSuccess; };

// One selector a kernel template, its arguments the template's in the template's order, with the template's defaults.
Kern<QkvLnParams> atomQkv90LnSel(bool preNormed, bool fast64 = false, bool s5 = false, bool g306b = false, bool cond16 = false, bool act16In = false);
Kern<QkvLnParams> atomQkv90LnTSel(bool preNormed, int na, bool qkvPre = false, bool full = false, bool s5 = false);
Kern<QkvLnParams> atomQkv90Ln2Sel(bool preNormed, bool cond16, bool act16In, bool e8 = false, bool out8 = false);
Kern<QkvStParams> atomQkvSt90LnSel(int src, bool cond16 = false, bool act16Out = false, bool skip16 = false, bool e8 = false);
Kern<QkvStParams> atomQkvSt90Ln2Sel(int src, bool cond16 = false, bool act16Out = false, bool skip16 = false, bool e8 = false, bool out8 = false);
Kern<LnParams> orbitDecoderSel(int stride, bool two, bool e8);
Kern<LnParams> atomFfn90LnSel(bool up, bool hasTr2, bool fast64 = false, bool s5 = false, bool g306b = false, bool cond16 = false, bool act16In = false, bool act16Out = false);
Kern<LnParams> atomFfn90LnTSel(bool hasTr2, int na, bool sact = false, bool full = false, bool regAct = false, bool s5 = false);
Kern<LnParams> atomFfn90Ln2Sel(bool g306b, bool cond16, bool act16In, bool act16Out, bool e8 = false);
Kern<LnParams> atomFfn90Ln2XSel(bool g306b);
Kern<LnQParams> atomFfnQkv90LnSel(bool act16In);
Kern<LnQParams> atomFfnQkv90Ln2Sel(bool act16In, bool e8, bool out8, bool qkvE8);
inline Kern<LnQParams> atomFfnQkv90Ln2Sel(bool act16In, bool e8, bool out8 = false) { return atomFfnQkv90Ln2Sel(act16In, e8, out8, e8); }

// The weight packers (plain kernels: the driver launches them by name)
__global__ void packAtomQkv4WK(const half* __restrict__ wq, const half* __restrict__ wg,
                               const half* __restrict__ wk, const half* __restrict__ wv, half* __restrict__ out);
__global__ void packAtomFfnWAttUp3K(const half* __restrict__ wao, const half* __restrict__ wup,
                                    half* __restrict__ outUp, half* __restrict__ outU, int H);
__global__ void packAtomFfnWUp3K(const half* __restrict__ w, half* __restrict__ outUp, half* __restrict__ outU, int H);
__global__ void packAtomFfnE8K(const half* __restrict__ up, const half* __restrict__ dn, uint8_t* __restrict__ up8,
                               uint8_t* __restrict__ dn8, const unsigned* __restrict__ mx, float* __restrict__ sc,
                               int nUp, int nDn, float xS, float hS);
__global__ void packAtomFfnWUpK(const half* __restrict__ w, half* __restrict__ out, int H);
__global__ void packAtomFfnWAttUpK(const half* __restrict__ wao, const half* __restrict__ wup, half* __restrict__ out, int H);
__global__ void packAtomFfnWDnK(const half* __restrict__ wdn, half* __restrict__ out, int H);

}  // namespace affn90
