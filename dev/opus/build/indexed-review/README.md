# Optional parallel readers for main-pin review

[Patch against #928](https://github.com/ANaka/colabfold-cuda/commit/808104aced943a544d689f7ce581f860149c03eb) · [Scoring plan](PLAN.md) · [Replay instructions](REPLAY.md) · [All numbers](results.txt) · [Boot A](run04a/results.jsonl) · [Boot B](run04b/results.jsonl)

This test times an entire advisory command on completed synthetic compiler slots, including Python startup, final audit, hashing, copying, extraction, a complete symbol and instruction walk and cleanup. It uses freshly generated integer kernels with 128 specializations, 96 main owners, 40 of them referencing a global counter. Both modes were checked against the expected names.

```sh
python3 warp-pins.py "$slot" --review-main report --review-jobs 4
```

| Input | #928 default → 4 requested | Paired time saved | Range over 16 quartets | Largest absolute A/A | CPU cost | Sampled peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| 96 steps, small fallback | 0.410 → 0.412 s | −0.45% | −1.75 to +0.37% | 1.20% | +0.44% | ~119 → 120 MiB |
| 512 steps | 1.232 → 0.619 s | **49.84%** | 48.61 to 50.46% | 2.49% | +62.72% | 201 → 451 MiB |
| 256–1,024 steps | 1.475 → 0.718 s | **51.32%** | 49.86 to 53.27% | 2.60% | +56.06% | 226 → 480 MiB |

Each large case won 16 of 16 quartets. Each order, mode and guest median passed the prespecified floor. The small case stayed within noise. Times shown are medians of arm means. Percentages are medians of paired changes. CPU includes all child processes of the harness for that command. RSS is the approximate peak sum across a process tree sampled at 10 ms intervals in separate report invocations. It can overcount shared memory and miss short peaks.

Across both four-vCPU Linux guests, 288 timed commands, 72 additional checks and 12 RSS checks matched the expected stdout for their respective mode. Each completed slot's inputs, modification times, executable and reports were unchanged by review. Normalized stderr matched within each slot. On the two large cases the stderr digests differed between boots in both arms. These logs only record digests of diagnostics, which include the linked executable checksum. The main-object hashes, per-function instruction and resource signatures, owner lists and stdout agreed across boots. Both compiler regression suites passed.

Two follow-up boots [A](diagnostics-a.jsonl) and [B](diagnostics-b.jsonl) captured the diagnostic text. Only the linked executable checksum changed between the new builds. The original timing logs lack the text, so this explains how the difference can occur and does not identify the specific hashes in those earlier runs.

[Failure checks](fallback.jsonl) used additional, separately compiled arithmetic inputs. The one-image sm_90a path matched the direct markers for a subset of owners. An sm_80 image and a two-image sm_80 + sm_90a object fell back. Test-only wrappers forced early failure, empty output, extra diagnostics on either stream and nonzero exit following valid output. Each fallible case took one direct retry. If both methods failed, the command exited 1 with empty stdout. Scratch was clean and the completed slot stayed unchanged.

Use four readers only with spare CPU and memory. This is an optional review of a trusted complete slot. The single-reader default, build scans, retries and the final audit remain in force. These results concern the review command alone.
