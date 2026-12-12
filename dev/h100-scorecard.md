# H100 PCIe 80 GB Scorecard: `neon-opt-h100` vs `main`

- **Hardware**: NVIDIA H100 PCIe 80 GB (`sm_90a`, 114 SMs, 50 MB L2, 350 W TDP, CUDA 12.8)
- **Measured SOL (`dev/probes/sol.cu`)**: FP16 `725 TFLOPS`, FP8 e4m3 `1,423 TFLOPS`, HBM2e `1,940 / 1,960 GB/s`, L2→SM `80 GB/s`, launch floor `2.11 us`
- **Baseline**: `main` at `1063c96` (`/home/shadeform/colabfold-cuda-main`)
- **Optimized**: `neon-opt-h100` (`a34afb7` + GH200 `tinw90RK`/`lnPlaneK` e4m3 `6a6f0d2`+`fa62f7f`, `cf-ef2` at `b199d2f`)
- **Protocol**: Warm resident `--serve` (weights loaded, pre-featurized `5CAJ + 7,907 MSA`, `L=261`), median after 1 warmup.

## 1. Published Protocol (`--recycles=10 --samples=5` / ESMFold2 `--passes=21`, `5CAJ + 7,907 MSA`)

| Model | Setting | `main` trunk / diff / **fold** (ms) | `neon-opt-h100` trunk / diff / **fold** (ms) | Trunk speedup | Diff speedup | **Fold speedup** |
|---|---|---:|---:|---:|---:|---:|
| **AlphaFold 3** | 11p / 5s | 706.3 / 581.8 / **1341.9** | 460.6 / 476.4 / **977.5** | 1.53× | 1.22× | **1.37×** |
| **Boltz-2** | 11p / 5s | 1540.8 / 661.0 / **2279.2** | 843.2 / 519.3 / **1414.8** | 1.83× | 1.27× | **1.61×** |
| **Protenix-2** | 11p / 5s | 1787.5 / 598.5 / **2470.4** | 1100.2 / 473.5 / **1626.3** | 1.62× | 1.26× | **1.52×** |
| **Chai-1** | 10p / 5s | 2645.3 / 418.1 / **3148.2** | 1065.8 / 313.1 / **1434.3** | 2.48× | 1.34× | **2.19×** |
| **OpenDDE** | 11p / 5s | 2624.6 / 1038.8 / **3854.3** | 1909.7 / 780.6 / **2850.3** | 1.37× | 1.33× | **1.35×** |
| **OpenDDE-v2** | 11p / 5s | 3920.2 / 1046.0 / **5257.6** | 2761.9 / 790.6 / **3793.6** | 1.42× | 1.32× | **1.39×** |
| **IntelliFold-2** | 11p / 5s | 4077.7 / 588.2 / **4851.2** | 2923.1 / 485.7 / **3532.8** | 1.39× | 1.21× | **1.37×** |
| **ESMFold2.1 + MSA (fold w/o LM)** | 21p / 1s | 1610.6 / 187.8 / **1803.8** | 973.1 / 112.4 / **1088.6** | 1.66× | 1.67× | **1.66×** |
| **ESMFold2.1 + MSA (full w/ LM)** | 21p / 1s | 1610.6 / 187.8 / **1823.3** | 973.1 / 112.4 / **1109.0** | 1.66× | 1.67× | **1.64×** |
| **ESMFold2-Fast 261 (fold w/o LM)** | 21p / 1s | 492.1 / 189.2 / **686.5** | 331.6 / 114.5 / **450.7** | 1.48× | 1.65× | **1.52×** |
| **ESMFold2-Fast 261 (full w/ LM)** | 21p / 1s | 492.1 / 189.2 / **690.9** | 331.6 / 114.5 / **455.2** | 1.48× | 1.65× | **1.52×** |

### ESMFold2 Stage Breakdown (`--passes=21`, `5CAJ + 7,907 MSA`)

| Model / Length | Stage | `main` (ms) | `neon-opt-h100` (ms) | Speedup |
|---|---|---:|---:|---:|
| ESMFold2.1 + MSA (L=261) | ESM-C LM | 19.5 | 20.4 | **0.96×** |
| ESMFold2.1 + MSA (L=261) | MSA encoder | 25.3 | 13.0 | **1.95×** |
| ESMFold2.1 + MSA (L=261) | Trunk (21p) | 1585.3 | 960.1 | **1.65×** |
| ESMFold2.1 + MSA (L=261) | Sampler | 187.8 | 112.4 | **1.67×** |
| ESMFold2.1 + MSA (L=261) | **Total (w/ LM)** | 1823.3 | 1109.0 | **1.64×** |
| ESMFold2.1 + MSA (L=261) | **Fold (w/o LM)** | 1803.8 | 1088.6 | **1.66×** |
| ESMFold2-Fast (L=261) | ESM-C LM | 4.4 | 4.5 | **0.98×** |
| ESMFold2-Fast (L=261) | Trunk (21p) | 492.1 | 331.6 | **1.48×** |
| ESMFold2-Fast (L=261) | Sampler | 189.2 | 114.5 | **1.65×** |
| ESMFold2-Fast (L=261) | **Total (w/ LM)** | 690.9 | 455.2 | **1.52×** |
| ESMFold2-Fast (L=261) | **Fold (w/o LM)** | 686.5 | 450.7 | **1.52×** |
| ESMFold2-Fast (L=512) | ESM-C LM | 6.8 | 6.8 | **1.00×** |
| ESMFold2-Fast (L=512) | Trunk (21p) | 1602.3 | 1059.2 | **1.51×** |
| ESMFold2-Fast (L=512) | Sampler | 268.1 | 134.4 | **1.99×** |
| ESMFold2-Fast (L=512) | **Total (w/ LM)** | 1892.4 | 1212.2 | **1.56×** |
| ESMFold2-Fast (L=512) | **Fold (w/o LM)** | 1885.7 | 1205.5 | **1.56×** |
| ESMFold2-Fast (L=1024) | ESM-C LM | 15.1 | 15.4 | **0.99×** |
| ESMFold2-Fast (L=1024) | Trunk (21p) | 6827.5 | 4297.1 | **1.59×** |
| ESMFold2-Fast (L=1024) | Sampler | 469.9 | 238.7 | **1.97×** |
| ESMFold2-Fast (L=1024) | **Total (w/ LM)** | 7373.4 | 4594.5 | **1.60×** |
| ESMFold2-Fast (L=1024) | **Fold (w/o LM)** | 7358.2 | 4579.1 | **1.61×** |

## 2. 4-pass / 1-sample (`5CAJ + 7,907 MSA`, warm `--serve`)

| Model | Setting | `main` fold (ms) | `neon-opt-h100` fold (ms) | **Speedup** |
|---|---|---:|---:|---:|
| **AlphaFold 3** | 4p / 1s | 567.5 | 424.1 | **1.34×** |
| **Boltz-2** | 4p / 1s | 905.7 | 584.4 | **1.55×** |
| **Protenix-2** | 4p / 1s | 1023.4 | 694.8 | **1.47×** |
| **Chai-1** | 4p / 1s | 1016.7 | 486.6 | **2.09×** |
| **OpenDDE** | 4p / 1s | 1466.5 | 1072.8 | **1.37×** |
| **OpenDDE-v2** | 4p / 1s | 1985.3 | 1439.0 | **1.38×** |
| **IntelliFold-2** | 4p / 1s | 1819.6 | 1342.6 | **1.36×** |
| **ESMFold2.1 + MSA (w/o LM)** | 4p / 1s | 509.6 | 300.7 | **1.69×** |
| **ESMFold2.1 + MSA (w/ LM)** | 4p / 1s | 529.1 | 321.0 | **1.65×** |
| **ESMFold2-Fast 261 (w/o LM)** | 4p / 1s | 293.1 | 178.0 | **1.65×** |
| **ESMFold2-Fast 261 (w/ LM)** | 4p / 1s | 297.5 | 182.5 | **1.63×** |
