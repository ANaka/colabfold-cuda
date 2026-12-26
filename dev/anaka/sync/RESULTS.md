## NVIDIA H100 80GB HBM3 (H100 SXM empty barriers only)
132 SMs. CUDA runtime 13000, driver API 13050.
0 of 1024 launches lacked a common window.

| Unit | C12 | C16 | C16/C12 | D | p95 abs A/A of D | 5 vs 2 group change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cycles | 36.00000 | 44.00000 | 1.22222 | 8.00000 | 0.00000 | 148.00000 |
| ns | 18.03125 | 22.04762 | 1.22274 | 4.03274 | 1.75595 | 74.16964 |

The timing rule gives a **positive** width contrast. Check SASS separately.
- D in cycles, four batches 8.00000, 8.00000, 8.00000, 8.00000
- D in cycles, 12 first / 16 first 8.00000, 8.00000
- D in cycles, forward / reverse 8.00000, 8.00000
- D in ns, four batches 4.00000, 4.05208, 4.05357, 4.02232
- D in ns, 12 first / 16 first 4.02381, 4.03423
- D in ns, forward / reverse 4.01190, 4.02381

## Tesla T4 (T4 preflight only)
40 SMs. CUDA runtime 13000, driver API 13000.
0 of 1024 launches lacked a common window.

| Unit | C12 | C16 | C16/C12 | D | p95 abs A/A of D | 5 vs 2 group change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cycles | 45.33333 | 53.16671 | 1.17280 | 7.83338 | 0.00130 | 176.00000 |
| ns | 28.77679 | 33.76488 | 1.17334 | 5.05357 | 2.38095 | 111.61607 |

The timing rule gives a **positive** width contrast. Check SASS separately.
- D in cycles, four batches 7.83333, 7.83338, 7.83324, 7.83352
- D in cycles, 12 first / 16 first 7.83343, 7.83329
- D in cycles, forward / reverse 7.83333, 7.83333
- D in ns, four batches 7.75893, 4.98065, 4.84821, 4.99405
- D in ns, 12 first / 16 first 5.12500, 4.99405
- D in ns, forward / reverse 5.08036, 5.20536
