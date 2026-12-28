# Small source reads on generated directory trees

Both primary layouts passed in the two stage27 guests. Neither stage27 nor the separate edges27 checks triggered any of the three control vetoes. Both compared the same scripts. The candidate requests one byte more than the recorded length for files smaller than 128 KiB and retains the original request for all larger files, including the cutoff.

The tables give paired median savings, with positive values indicating less time. The A/A column is the largest absolute same-build change on that layout. Each row has eight timed A/B quartets. Allocation peaks are separate pilot observations.

## stage27

| Layout | Files | Elapsed saved | Child CPU saved | Wins | A/A | Traced peak A → B, MiB |
|---|---:|---:|---:|---:|---:|---:|
| Mixed | 256 | 10.56% | 10.26% | 8 | 1.79% | 78.20 → 14.20 |
| Wide | 1,024 | 14.69% | 14.36% | 8 | 1.86% | 72.60 → 8.60 |
| Tiny | 24 | 3.73% | 3.59% | 8 | 2.07% | 66.68 → 2.70 |
| Medium | 96 | 7.30% | 7.11% | 8 | 1.48% | 67.11 → 3.11 |
| Large | 20 | 2.05% | 1.97% | 6 | 9.30% | 114.64 → 110.64 |

The lowest guest-by-order medians on mixed and wide were 9.81% and 14.08%. The large layout had opposite signs across order medians (+4.22%, −0.12%) and high same-build variation. Its measured difference is inconclusive.

## edges27

| Layout | Files | Elapsed saved | Child CPU saved | Wins | A/A | Traced peak A → B, MiB |
|---|---:|---:|---:|---:|---:|---:|
| Below | 128 | 4.98% | 4.77% | 8 | 3.71% | 111.37 → 47.50 |
| At or above | 128 | 0.44% | 0.46% | 5 | 1.74% | 113.68 → 113.68 |
| Page sizes | 256 | 9.50% | 9.24% | 8 | 4.45% | 88.09 → 24.10 |
| Medium | 80 | 5.72% | 5.57% | 8 | 1.61% | 87.49 → 86.80 |
| Largest | 20 | 2.00% | 1.92% | 8 | 2.04% | 162.66 → 130.63 |

At or above the cutoff and on the largest layout, median savings were smaller than the worst A/A result. All second-study layouts are regression checks. They are excluded from the primary comparison.

All ten generated layouts matched the expected input, report and destination hashes. The four refusal diagnostics matched in both arms in all six guests. Each study had 320 uninstrumented timed commands. These results cover source staging on generated files only.
