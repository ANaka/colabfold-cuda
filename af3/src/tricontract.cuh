// The triangle multiplication's bf16 contraction (af3's pair track and ESMFold2's 256-channel one)
#pragma once
#include "common.cuh"
#include "tc8_90.cuh"

// Pin one cuBLASLt plan per (plane, C) for the channel-batched triangle contraction instead of timing
// at first use, so a cold process and a served one run the same algorithm and write the same bytes.
//   0  the previous behaviour: time 8 candidates at first use
//   1  pin the tile, zero workspace only (costs 0.56% at np=608, where the timed winner carries ws=4)
//   2  pin the tile with its workspace - a fixed scratch size is still a fixed choice
#ifndef LF_TRI_LT_PIN
#define LF_TRI_LT_PIN 2
#endif

// Print the plan each (plane, C) settles on, to measure a new width before giving it a table entry.
// Off in shipped builds and compiled out entirely, so it costs nothing and reads no environment.
#ifndef LF_TRI_LT_DUMP
#define LF_TRI_LT_DUMP 0
#endif

// The bf16 contraction, one np x np GEMM per channel. cuBLAS's default picks a 64x256 tile from
// np 152 to 392 (cuBLAS 12, A100), where a 128x128 tile is up to a quarter faster - 66.5 against
// 84.7 us at np 264 (261 tokens), 83 against 111 at 336, 31 against 39 at 200 - and level at 360
// and up, where the default takes it itself; below ~192 the default wins. So there, cuBLASLt with
// the heuristic list's first 128x128 candidate: a fixed rule, never a timing, so the choice (and
// the output) is the same every run.
// planAll (ESMFold2, whose single trunk pass has no CUDA graph to hide host time): a cached cuBLASLt plan
// at every np - cuBLASLt's own first candidate outside the 128x128 window - because cuBLAS's per-call
// choice for a bf16 batched GEMM cost ~60 us of host a call (ESMFold2 at 261 tokens: 11.5 ms of idle GPU)
// A bf16 batched GEMM (bf16 out, f32 accumulation), as cublasGemmStridedBatchedEx - but past 1e10 multiply-adds a
// channel with the algorithm cuBLASLt's heuristic picks for ONE channel's GEMM, run over the batch: there cuBLAS 12's
// batched heuristic (A100) turns to 64x64 tiles at 80-150 TFLOP/s, where the single-matrix pick (a 256x128 or 128x256
// tile, 15 stages) runs the whole batch at 260-277 - a 6,916-token fold's blocks (6928 x 872 x 6928, 128 channels) 135
// -> 39 ms, np 5000 whole 88 -> 29 ms per 32 channels, level at np 2976. A plan a shape, cached; the choice is
// cuBLASLt's own list, never a timing
// ...and where that one-channel plan starts, by card. The A10G (8.6) and the L40S (8.9) run cuBLAS's batched pick far below
// their peak from np ~1,200 and ~1,400, where the one-channel pick does not: an A10G at 128 channels np 1,200 8.50 -> 7.64 ms,
// 1,504 17.6 -> 13.2, 2,000 44.3 -> 31.5; an L40S np 1,408 4.87 -> 4.49 ms, 2,000 16.2 -> 11.6 (256 channels 33.7 -> 23.0),
// both arms the same at every np from 1,200 / 1,400 to 2,112, 128 and 256 channels (standalone, 2026-12-22). Below those it is
// mixed (an L40S's np 1,312 4.6% slower), and an A100 or H100 gains nothing at any np, so they keep 1e10.
// --define=LF_TC_ONE_CARD=0: 1e10 on every card
#ifndef LF_TC_ONE_CARD
#define LF_TC_ONE_CARD 1
#endif
inline double oneChannelFrom() {
  static const double from = [] {
    const int cc = ccOf();
    if (LF_TC_ONE_CARD && cc == 86) return 1.7e9;      // np 1,200 (1.73e9) on; 1,104 (1.35e9) off
    if (LF_TC_ONE_CARD && cc == 89) return 2.7e9;      // np 1,400 (2.74e9) on; 1,312 (2.26e9) off
    return 1e10;
  }();
  return from;
}
inline void bf16Gemms(cublasOperation_t ta, cublasOperation_t tb, int m, int nn, int k, float alpha,
                      const __nv_bfloat16* A, int lda, long long sA, const __nv_bfloat16* B, int ldb, long long sB,
                      __nv_bfloat16* Cm, int ldc, long long sC, int batch) {
  const float zero = 0.f;
  if ((double)m * nn * k >= oneChannelFrom()) {
    struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc; cublasLtMatmulAlgo_t algo; bool ok; };
    static LF_TLS cublasLtHandle_t lt = nullptr;
    static LF_TLS std::map<std::tuple<int, int, int, int, int, int, int, int, long long, long long, long long, int>, Plan> plans;
    if (!lt) CB(cublasLtCreate(&lt));
    auto key = std::make_tuple((int)ta, (int)tb, m, nn, k, lda, ldb, ldc, sA, sB, sC, batch);
    auto it = plans.find(key);
    if (it == plans.end()) {
      Plan pl{};
      CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
      auto layout = [&](int rows, int cols, int ld, long long stride, int count) {
        cublasLtMatrixLayout_t l; CB(cublasLtMatrixLayoutCreate(&l, CUDA_R_16BF, rows, cols, ld));
        if (count > 1) {
          CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count)));
          CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
        }
        return l;
      };
      const int ar = ta == CUBLAS_OP_N ? m : k, ac = ta == CUBLAS_OP_N ? k : m;
      const int br = tb == CUBLAS_OP_N ? k : nn, bc = tb == CUBLAS_OP_N ? nn : k;
      cublasLtMatrixLayout_t a1 = layout(ar, ac, lda, 0, 1), b1 = layout(br, bc, ldb, 0, 1), c1 = layout(m, nn, ldc, 0, 1);
      pl.la = layout(ar, ac, lda, sA, batch); pl.lb = layout(br, bc, ldb, sB, batch); pl.lc = layout(m, nn, ldc, sC, batch);
      cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
      size_t ws = 0;     // no workspace: captured in a CUDA graph as it is
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
      cublasLtMatmulHeuristicResult_t res[8]; int got = 0;
      CB(cublasLtMatmulAlgoGetHeuristic(lt, pl.op, a1, b1, c1, c1, pref, 8, res, &got));
      for (int i = 0; i < got && !pl.ok; ++i) {
        cublasLtMatmulHeuristicResult_t chk;
        if (res[i].state == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoCheck(lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, &res[i].algo, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.workspaceSize == 0) { pl.algo = res[i].algo; pl.ok = true; }
      }
      CB(cublasLtMatmulPreferenceDestroy(pref));
      cublasLtMatrixLayoutDestroy(a1); cublasLtMatrixLayoutDestroy(b1); cublasLtMatrixLayoutDestroy(c1);
      it = plans.emplace(key, pl).first;
    }
    if (it->second.ok) {          // (no candidate valid over the batch: cuBLAS's own pick, below)
      const Plan& pl = it->second;
      CB(cublasLtMatmul(lt, pl.op, &alpha, A, pl.la, B, pl.lb, &zero, Cm, pl.lc, Cm, pl.lc, &pl.algo, nullptr, 0, STREAM));
      return;
    }
  }
  CB(cublasGemmStridedBatchedEx(H, ta, tb, m, nn, k, &alpha, A, CUDA_R_16BF, lda, sA, B, CUDA_R_16BF, ldb, sB, &zero,
    Cm, CUDA_R_16BF, ldc, sC, batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
// The contraction in the OUTGOING layout for either direction (the incoming one's operands written transposed, RectMap's
// T): p[c][i][j] = sum_k a[c][i][k] b[c][j][k], the contracted index contiguous in both - the only layout an FP8 GEMM
// takes. fp8: a and b e4m3 (unscaled: the operands sit well inside its range - folds within 0.03 A of bf16's, emulated),
// through cuBLASLt into a bf16 product; else bf16 (bf16Gemms)
// C (m x n, bf16 or `ct`, column-major, ld ldc) = A^T B, A k x m (ld lda) and B k x n (ld ldb) e4m3 - the one layout
// (TN) an FP8 GEMM takes, batched over `batch` at the given strides; f32 accumulation. A plan a shape, cached
inline void fp8GemmTN(int m, int n, int k, float alpha, const void* A, int lda, long long sA, const void* B, int ldb,
                      long long sB, void* Cm, int ldc, long long sC, int batch, cudaDataType ct = CUDA_R_16BF, float beta = 0.f,
                      bool fastAccum = true, bool pickAlgo = true, float* amaxD = nullptr, const float* dScalePtr = nullptr) {
  struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc, ld; cublasLtMatmulAlgo_t algo; size_t ws; };
  static LF_TLS cublasLtHandle_t lt = nullptr;
  static LF_TLS float* dScale1 = nullptr;
  static LF_TLS std::map<std::tuple<int, int, int, int, long long, int, long long, int, long long, int, int, bool, bool>, Plan> plans;
  if (!lt) CB(cublasLtCreate(&lt));
  const bool fp8Out = (ct == CUDA_R_8F_E4M3 || ct == CUDA_R_8F_E5M2);
  const bool useAmax = (amaxD != nullptr) && fp8Out;
  auto key = std::make_tuple(m, n, k, lda, sA, ldb, sB, ldc, sC, batch, (int)ct, fastAccum, useAmax);
  auto it = plans.find(key);
  if (it == plans.end()) {
    static const bool faOn = true;
    static const bool pickOn = true;
    Plan pl{};
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    if (faOn && fastAccum) {
      int8_t fa = 1;
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa)));
    }
    if (fp8Out) {
      const float* sPtr = dScalePtr ? dScalePtr : dScale1;
      if (!sPtr) {
        CK(keptMalloc(&dScale1, sizeof(float)));
        float one = 1.f;
        CK(cudaMemcpy(dScale1, &one, sizeof(float), cudaMemcpyHostToDevice));
        sPtr = dScale1;
      }
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &sPtr, sizeof(sPtr)));
      if (useAmax) {
        CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, &amaxD, sizeof(amaxD)));
      }
    }
    auto layout = [&](cudaDataType t, int rows, int cols, int ld, long long stride) {
      cublasLtMatrixLayout_t l; CB(cublasLtMatrixLayoutCreate(&l, t, rows, cols, ld));
      CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
      CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
      return l;
    };
    pl.la = layout(CUDA_R_8F_E4M3, k, m, lda, sA); pl.lb = layout(CUDA_R_8F_E4M3, k, n, ldb, sB);
    pl.lc = layout(fp8Out ? CUDA_R_16BF : ct, m, n, ldc, sC);
    pl.ld = fp8Out ? layout(ct, m, n, ldc, sC) : pl.lc;
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(STREAM, &cap);
    cublasLtMatmulHeuristicResult_t res[16]; int got = 0;
    static const int tile8Env = -1;
    static const int tile8E4Env = -1;
    const bool contr8 = batch == 128 && m == n && n == k && lda == m && ldb == m && ldc == m &&
                        sA == (long long)m * m && sB == sA && sC == sA && ct == CUDA_R_16BF;
    const bool contr8E4 = batch == 128 && m == n && n == k && lda == ldb && lda == ldc &&
                          sA == (long long)lda * lda && sB == sA && sC == sA && ct == CUDA_R_8F_E4M3;
    const int wantTile8E4 = contr8E4 ? (tile8E4Env >= 0 ? tile8E4Env :
        (m == 1408 && lda == 1408 ? 201 : m == 1200 && lda == 1280 ? 201 : m == 1024 && lda == 1024 ? 201 :
         m == 800 && lda == 800 ? 30 : m == 608 && lda == 608 ? 30 : 0)) : 0;
    // The square triangle contraction is batched over channels, so batch == C and never 128: contr8 and
    // contr8E4 never match it, every plane took a timed pick, and two fresh processes were observed
    // choosing different algorithms for one shape (plane 1024 at C=448, plane 1280 at C=320).
    // Pin one plan per (plane, C), the way wantTile8 does. C: 256, 320 and 448 (Mol-1's pairformer and
    // PairMixer), 384 (OpenDDE). A shape with no table entry still never times: it takes the heuristic's
    // first candidate, which is a fixed choice. Tiles measured on H100 SXM 700W / CUDA 13.0,
    // --family=mol1 --fp8 --approx; hopper-gated, so other cards keep the previous path.
    static const int tile8MEnv = -1;
    // (and any other batch: a layer with idle planes contracts only its live ones, liveunits.cuh, a count of 64s that differs from
    // layer to layer)
    const bool contr8M = LF_TRI_LT_PIN && hopperKernels() && batch >= 64 && batch % 64 == 0 && batch != 128 &&
                         m == n && n == k && lda == m && ldb == m && ldc == m &&
                         sA == (long long)m * m && sB == sA && sC == sA && ct == CUDA_R_16BF;
    // Only 320 and 448 are measured, so only they may look up a tile. 256 and 384 are still inside
    // contr8M, so they never time; with no entry they take the heuristic's first candidate.
    const bool tbl8M = contr8M && (batch == 320 || batch == 448);
    const int wantTile8M = tbl8M ? (tile8MEnv >= 0 ? tile8MEnv :
        (m == 304 ? 243 : m == 320 ? 30 : m == 336 ? 251 : m == 352 ? 201 : m == 368 ? 32 :
         m == 384 ? 28 : m == 400 ? 266 : m == 416 ? 184 : m == 432 ? 184 : m == 496 ? 201 :
         m == 528 ? 460 : m == 608 ? 30 : m == 800 ? 465 : m == 1024 ? 20 :
         m == 1280 ? 29 : m == 1408 ? 201 : 0)) : 0;
    const int wantTile8 = contr8 ? (tile8Env >= 0 ? tile8Env :
        (m == 1200 ? 244 : m == 1008 ? 24 : m == 800 ? 421 : m == 528 ? 201 : m == 400 ? 220 : 0))
        : (wantTile8E4 ? wantTile8E4 : wantTile8M);
    const bool canTime = pickOn && pickAlgo && !wantTile8E4 && !contr8M && beta == 0.f && cap == cudaStreamCaptureStatusNone;
    if (canTime || !pickAlgo) {
      size_t wsLim = 32 << 20;
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsLim, sizeof(wsLim)));
      cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.ld, pref, canTime ? 8 : 1, res, &got);
    }
    if (!canTime && contr8M && LF_TRI_LT_PIN >= 2) {
      size_t wsLim2 = 32 << 20;
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsLim2, sizeof(wsLim2)));
      cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.ld, pref, 16, res, &got);
    }
    if (!got) {
      for (size_t ws : { (size_t)0, (size_t)32 << 20 }) {
        CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
        if (cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.ld, pref, wantTile8 ? 16 : 4, res, &got) == CUBLAS_STATUS_SUCCESS && got) break;
      }
    }
    CB(cublasLtMatmulPreferenceDestroy(pref));
    if (!got) { fprintf(stderr, "no cuBLASLt FP8 algorithm for %d x %d x %d\n", m, n, k); lfExit(1); }
    // Scan every candidate rather than stopping at the first match, so the log can report how many
    // candidates carried the wanted tile: one match is a unique choice, several is a first-of-many.
    int pick = 0, nMatch = 0;
    bool pinMatched = false;
    if (!canTime && wantTile8) {
      for (int i = 0; i < got; ++i) {
        // The timed winners all carry a small workspace, which pl.ws honours at call time via scratch().
        // For the channel-batched contraction we pin the tile with its workspace: a fixed scratch size
        // is still a fixed choice, and it is what the zero-workspace filter alone was costing at np=608.
        const bool allowWs = (LF_TRI_LT_PIN >= 2) && contr8M;
        if (res[i].state != CUBLAS_STATUS_SUCCESS || (!allowWs && res[i].workspaceSize != 0)) continue;
        uint32_t tile = 0, splitk = 1; size_t sz = 0;
        if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz) == CUBLAS_STATUS_SUCCESS &&
            tile == (uint32_t)wantTile8 &&
            cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz) == CUBLAS_STATUS_SUCCESS &&
            splitk <= 1) {
          if (!nMatch) { pick = i; pinMatched = true; }
          ++nMatch;
        }
      }
    }
    pl.algo = res[pick].algo; pl.ws = res[pick].workspaceSize;
    const bool timedRan = canTime && got > 1;
    if (timedRan) {
      size_t maxWs = 0;
      for (int i = 0; i < got; ++i) if (res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize > maxWs) maxWs = res[i].workspaceSize;
      void* tmpWs = maxWs ? scratch<unsigned char>("tri.fp8ws", maxWs) : nullptr;
      cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
      float bestMs = 1e9f;
      const void* cPtr = (beta == 0.f) ? nullptr : Cm;
      for (int i = 0; i < got; ++i) {
        if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
        void* w = res[i].workspaceSize ? tmpWs : nullptr;
        if (cublasLtMatmul(lt, pl.op, &alpha, A, pl.la, B, pl.lb, &beta, cPtr, pl.lc, Cm, pl.ld, &res[i].algo, w, res[i].workspaceSize, STREAM) != CUBLAS_STATUS_SUCCESS) continue;
        CK(cudaEventRecord(e0, STREAM));
        for (int r = 0; r < 3; ++r)
          CB(cublasLtMatmul(lt, pl.op, &alpha, A, pl.la, B, pl.lb, &beta, cPtr, pl.lc, Cm, pl.ld, &res[i].algo, w, res[i].workspaceSize, STREAM));
        CK(cudaEventRecord(e1, STREAM)); CK(cudaEventSynchronize(e1));
        float ms = 1e9f; CK(cudaEventElapsedTime(&ms, e0, e1));
        if (ms < bestMs) { bestMs = ms; pl.algo = res[i].algo; pl.ws = res[i].workspaceSize; pick = i; }
      }
      CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
      if (useAmax) CK(cudaMemsetAsync(amaxD, 0, sizeof(float), STREAM));
    }
#if LF_TRI_LT_DUMP
    {
      uint32_t tile = 0, splitk = 0, aid = 0; size_t sz = 0;
      cublasLtMatmulAlgoConfigGetAttribute(&pl.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz);
      cublasLtMatmulAlgoConfigGetAttribute(&pl.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz);
      cublasLtMatmulAlgoConfigGetAttribute(&pl.algo, CUBLASLT_ALGO_CONFIG_ID, &aid, sizeof(aid), &sz);
      fprintf(stderr, "LTPLAN m=%d n=%d k=%d batch=%d lda=%d ldb=%d ldc=%d ct=%d timed=%d want=%d matched=%d "
                      "tile=%u algo=%u splitk=%u ws=%zu got=%d pick=%d nmatch=%d ran=%d\n",
              m, n, k, batch, lda, ldb, ldc, (int)ct, (int)canTime, wantTile8, (int)pinMatched,
              tile, aid, splitk, pl.ws, got, pick, nMatch, (int)timedRan);
    }
#else
    (void)pinMatched; (void)nMatch; (void)timedRan;
#endif
    it = plans.emplace(key, pl).first;
  }
  const Plan& pl = it->second;
  if (fp8Out) {
    const float* sPtr = dScalePtr ? dScalePtr : dScale1;
    if (!sPtr) {
      CK(keptMalloc(&dScale1, sizeof(float)));
      float one = 1.f;
      CK(cudaMemcpy(dScale1, &one, sizeof(float), cudaMemcpyHostToDevice));
      sPtr = dScale1;
    }
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &sPtr, sizeof(sPtr)));
  }
  if (useAmax) CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, &amaxD, sizeof(amaxD)));
  void* ws = pl.ws ? scratch<unsigned char>("tri.fp8ws", pl.ws) : nullptr;
  const void* cPtr = (beta == 0.f) ? nullptr : Cm;
  CB(cublasLtMatmul(lt, pl.op, &alpha, A, pl.la, B, pl.lb, &beta, cPtr, pl.lc, Cm, pl.ld, &pl.algo, ws, pl.ws, STREAM));
}
// H100 PCIe (CUDA 12.8) C=128 BF16 cuBLASLt tile table for square triangle contractions where Lt beats cublasGemmStridedBatchedEx
// (keeps StridedEx for C>=256 wide models and np=1408 where StridedEx wins on real activations). Deterministic zero-workspace splitk=1 plans.
inline bool bf16ContractLt(int np, int ldA, size_t csA, int ldC, size_t csC, int C, float alpha,
                           const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* p) {
  static const bool on = true && hopperKernels();
  if (!on || C != 128 || np <= 272 || ldA < np || ldC != ldA || csA != (size_t)ldA * ldA || csC != csA || (double)np * np * np >= 1e10) return false;
  static const int tileEnv = -1;
  // Real-fold ABBA verified on H100 PCIe 350W (CUDA 12.8), gated on both (np, ldA):
  // (400,400)->330, (608,608)->29, (800,832)->29 (-15.7ms vs 421), (1008,1024)->197, (1200,1216)->201, (2048,2048)->29.
  const int wantTile = tileEnv >= 0 ? tileEnv :
      (np == 400 && ldA == 400 ? 330 :
       np == 608 && ldA == 608 ? 29 :
       np == 800 && ldA == 832 ? 29 :
       np == 1008 && ldA == 1024 ? 197 :
       np == 1200 && ldA == 1216 ? 201 :
       np == 2048 && ldA == 2048 ? 29 : 0);
  if (!wantTile) return false;
  struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t l; cublasLtMatmulAlgo_t algo; bool ok; };
  static LF_TLS cublasLtHandle_t lt = nullptr;
  static LF_TLS std::map<std::tuple<int, int, size_t, int, int>, Plan> plans;
  if (!lt) CB(cublasLtCreate(&lt));
  auto it = plans.find({np, ldA, csA, C, wantTile});
  if (it == plans.end()) {
    Plan pl{};
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    CB(cublasLtMatrixLayoutCreate(&pl.l, CUDA_R_16BF, np, np, ldA));
    int batch = C; long long stride = (long long)csA;
    CB(cublasLtMatrixLayoutSetAttribute(pl.l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
    CB(cublasLtMatrixLayoutSetAttribute(pl.l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    size_t ws = 0;
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    cublasLtMatmulHeuristicResult_t res[16]; int got = 0;
    const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.l, pl.l, pl.l, pl.l, pref, 16, res, &got);
    CB(cublasLtMatmulPreferenceDestroy(pref));
    if (hs == CUBLAS_STATUS_NOT_SUPPORTED) got = 0; else CB(hs);
    for (int i = 0; i < got && !pl.ok; ++i) {
      if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize != 0) continue;
      uint32_t tile = 0, splitk = 1; size_t sz = 0;
      if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz) == CUBLAS_STATUS_SUCCESS &&
          tile == (uint32_t)wantTile &&
          cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz) == CUBLAS_STATUS_SUCCESS &&
          splitk <= 1) { pl.algo = res[i].algo; pl.ok = true; }
    }
    it = plans.emplace(std::make_tuple(np, ldA, csA, C, wantTile), pl).first;
  }
  if (!it->second.ok) return false;
  const Plan& pl = it->second;
  const float zero = 0.f;
  CB(cublasLtMatmul(lt, pl.op, &alpha, b, pl.l, a, pl.l, &zero, p, pl.l, p, pl.l, &pl.algo, nullptr, 0, STREAM));
  return true;
}
inline void triContractTN(int np, int ldA, size_t csA, int ldC, size_t csC, int C, float alpha, const void* a, const void* b, __nv_bfloat16* p, bool fp8, int L = 0) {
  if (!fp8) {
    const auto* x = (const __nv_bfloat16*)a; const auto* y = (const __nv_bfloat16*)b;
    if (tc16::contract(np, ldA, csA, ldC, csC, C, alpha, x, y, p)) return;
    if (bf16ContractLt(np, ldA, csA, ldC, csC, C, alpha, x, y, p)) return;
    bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, np, np, np, alpha, y, ldA, csA, x, ldA, csA, p, ldC, csC, C);
    return;
  }
  if (tc8::contract(np, ldA, csA, ldC, csC, C, alpha, a, b, p, L)) return;
  fp8GemmTN(np, np, np, alpha, b, ldA, (long long)csA, a, ldA, (long long)csA, p, ldC, (long long)csC, C);
}
inline void triContractTN(int np, size_t cs, int C, float alpha, const void* a, const void* b, __nv_bfloat16* p, bool fp8, int L = 0) {
  triContractTN(np, np, cs, np, cs, C, alpha, a, b, p, fp8, L);
}
inline void triContractTN8(int np, int ld, size_t cs, int C, float alpha, const void* a, const void* b, uint8_t* p,
                           cudaDataType ct = CUDA_R_8F_E4M3, const float* dScalePtr = nullptr) {
  fp8GemmTN(np, np, np, alpha, b, ld, (long long)cs, a, ld, (long long)cs, p, ld, (long long)cs, C, ct, 0.f, true, true, nullptr, dScalePtr);
}
inline void triContractTN8(int np, size_t cs, int C, float alpha, const void* a, const void* b, uint8_t* p) {
  triContractTN8(np, np, cs, C, alpha, a, b, p);
}
inline void triContractBf16(bool outgoing, int np, size_t cs, int C, float alpha, const __nv_bfloat16* a,
                            const __nv_bfloat16* b, __nv_bfloat16* p, bool planAll = false) {
  const float zero = 0.f;
  const bool window = np >= 200 && np <= 352;
  if (window || (planAll && (double)np * np * np < oneChannelFrom())) {
    struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t l; cublasLtMatmulAlgo_t algo; bool ok; };
    static LF_TLS cublasLtHandle_t lt = nullptr;
    static LF_TLS std::map<std::tuple<int, bool, int, size_t>, Plan> plans;     // the plan holds the batch and its stride
    if (!lt) CB(cublasLtCreate(&lt));
    auto it = plans.find({np, outgoing, C, cs});
    if (it == plans.end()) {
      // (the key needs no planAll: inside the window both take the 128x128 candidate, outside only planAll plans)
      Plan pl{}; 
      CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
      cublasOperation_t ta = outgoing ? CUBLAS_OP_T : CUBLAS_OP_N, tb = outgoing ? CUBLAS_OP_N : CUBLAS_OP_T;
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
      CB(cublasLtMatrixLayoutCreate(&pl.l, CUDA_R_16BF, np, np, np));
      int batch = C; long long stride = (long long)cs;
      CB(cublasLtMatrixLayoutSetAttribute(pl.l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
      CB(cublasLtMatrixLayoutSetAttribute(pl.l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
      cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
      size_t ws = 0;     // no workspace: the plan is captured in the trunk's CUDA graph as it is
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
      cublasLtMatmulHeuristicResult_t res[32]; int got = 0;
      CB(cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.l, pl.l, pl.l, pl.l, pref, 32, res, &got));
      CB(cublasLtMatmulPreferenceDestroy(pref));
      for (int i = 0; i < got && !pl.ok; ++i) {
        int tile = 0, splitk = 1; size_t sz;
        cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz);
        cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz);
        if (res[i].state == CUBLAS_STATUS_SUCCESS && splitk <= 1 && (!window || tile == CUBLASLT_MATMUL_TILE_128x128)) {
          pl.algo = res[i].algo; pl.ok = true;
        }
      }
      it = plans.emplace(std::make_tuple(np, outgoing, C, cs), pl).first;
    }
    if (it->second.ok) {          // (a cuBLAS without that candidate keeps its own pick, below)
      const Plan& pl = it->second;
      CB(cublasLtMatmul(lt, pl.op, &alpha, outgoing ? b : a, pl.l, outgoing ? a : b, pl.l, &zero, p, pl.l, p, pl.l,
                        &pl.algo, nullptr, 0, STREAM));
      return;
    }
  }
  if (outgoing) bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, np, np, np, alpha, b, np, cs, a, np, cs, p, np, cs, C);
  else bf16Gemms(CUBLAS_OP_N, CUBLAS_OP_T, np, np, np, alpha, a, np, cs, b, np, cs, p, np, cs, C);
}


