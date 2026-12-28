# Inspect completed objects during the last compiler jobs

[Patch](https://github.com/ANaka/colabfold-cuda/commit/3c9cc869608bd05853feec02771843c5b69f29fa) · [Plan](PLAN.md) · [All results](results.txt) · [Boot A](run01a/results.jsonl) · [Boot B](run01b/results.jsonl) · [Replay](REPLAY.md)

The parent waits for every compiler to finish before checking any side object. Here the same executor schedules all compiles first. Spare workers can inspect finished sides while the slowest compiler runs. A retry still checks every side, including reused objects. The final audit stays in place. No work starts on an unfinished object. Failed builds may leave completed diagnostics on disk. The first compiler error in part order takes priority, followed by the first read error. Pending jobs are cancelled and the caller joins running tasks before cleanup.

The timed command builds a fresh integer arithmetic program with 128 CUDA specializations, 32 accessing a device counter. Compilation includes staging, host build, all side scans, symbol localization, final link and audit. The generated executable is never launched. There is a separate untimed replay and comparison of assignments, instruction words, resource reports and side checks for every output.

| Main owners and sides | Parent → candidate | Median paired saving | Worst absolute A/A | Faster of 8 | Child CPU change |
|---|---:|---:|---:|---:|---:|
| 96 and 3 | 3.686 → 3.462 s | **5.99%** | 0.54% | 8 | +0.04% |
| 96 and 7 | 3.873 → 3.473 s | **10.18%** | 0.53% | 8 | +0.01% |
| 32 and 3, balanced | 2.990 → 2.981 s | 0.17% | 1.16% | 5 | −0.24% |

Each guest had 96 timed builds, equally split by layout and A/A or A/B quartet. All timed output signatures matched. For the primary inputs, every median within a guest and order exceeded the 5% floor. Balanced work remained noisy. One quartet lost 1.90%, and the worst balanced guest-by-order median lost 0.61%. A separate [earlier experiment](earlier/results.txt) had one balanced group 2.64% slower. That did not recur during its [128-build follow-up](earlier/balance/results.txt). The versions are scored separately.

All four incomplete seeds recovered with one retry and six total compilations apiece. Both runs of the full synthetic compiler test suite passed. A four-vCPU guest gives no estimate of improvement on a 24-part build with a different distribution of compiles. This change offers the most scope for improvement when the main compile runs longer than some side builds.

## Overlap and costs

In the [untimed traces](tests/traces.jsonl) all three and all seven side reads respectively overlapped other compiles. The one-worker case stayed serial. In the retry, compiling just two more objects still required a fresh read of each of the three sides. Discovery and the already-compiled front-end path passed as well. The event tests cover queued cancellation and live worker shutdown. Checks started before a later compiler error may leave diagnostic files.

[Separate memory sampling](tests/memory.txt) covered one guest and four builds per arm per input. The medians of the sampled whole-command peak summed proportional set size (PSS) were 719 → 739 MiB on three sides, 735 → 740 MiB on seven and 735 → 733 MiB on balanced. Inspecting finished objects while compilers were active used more memory during inspection itself. The largest sampled PSS while cuobjdump was present increased from 211 to 303 MiB and from 269 to 385 MiB on the primary inputs. These are observations on the synthetic workload. Sampling can miss brief peaks.
