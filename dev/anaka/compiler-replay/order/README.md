# Four workers and five compile tasks

The main-last order reduced builder time by **1.562% forward and 1.496% in reverse** in one ABBA comparison. Run `python3 replay.py` with the adjacent `evidence.json` to check both decisions. Python standard library only.

| Trial | Arm | Submitted | Completion log | External seconds |
|---|---|---|---|---:|
| q1 | A | 01234 | 01234 | 839.372432 |
| q2 | B | 12340 | 12340 | 826.260957 |
| q3 | B | 12340 | 12340 | 819.239154 |
| q4 | A | 01234 | 01234 | 831.677294 |

## What the four-worker trial measured

The trial used C297 at `76203e3e7ea29f9975c11a2e0e76a9654e5e5b49`, with the `cpp` submodule at `e846f87bd27301402c6a243a04115c3fa46eabd1`. Each build started in a fresh Linux Arm guest with six vCPUs, 54 GiB of RAM and an empty build slot. CUDA 13.0.88 targeted `sm_90a`. The x86-64 cross-toolchain used Debian G++ 12.2.0-14 and binutils 2.40. No target executable ran.

**Both drivers included local changes.** After copying and checking the input snapshot, each submitted the standalone host compile alongside the front end and auxiliary compile, then waited for all three before assigning parts. Both selected a cross-compiler wrapper via `-ccbin` and linked with cross G++ and the static CUDA runtime. The recorded driver hashes include these edits. The separate wrapper isolated a host-only header during CUDA preprocessing and restored it for G++.

The builder invocation had this form, with the same paths inside each guest.

```sh
python3 -IBu "$src/dev/opus/build/warp-split.py" --src "$src" --slot "$slot" \
    --parts 4 --jobs 4 --nvcc-threads 1 --split-compile 1 --pin-hints "$hints"
```

The exact-name hints came from a checked split at `60f1620623186b4bc2305e86590135b15a9ca87a` with the same compilation sources. The export contained 562 names, of which 552 were active. Every front and final check reported 4,043 front-end names and 3,753 template assignments. All four builds finished on the first pass.

**The only A-to-B edit** was the two added lines immediately before submitting ordinary part compiles in `dev/opus/build/warp-split.py`.

```diff
+                if workers == n == 4 and rebuild == list(ids):
+                    rebuild = rebuild[1:] + [0]
                 list(pool.map(compile_part, rebuild))
```

This moved main part 0 behind parts 1–4 in the submission list. Assignments, scans, localization and link order stayed fixed. The guard would also match a retry rebuilding every part. The trial provides no retry measurements.

The external monotonic timer surrounded the builder subprocess, including source preparation, compilation, linking and the builder's final check. Guest startup, launcher extraction, post-build replay, image extraction and two diagnostic links were outside the timer. The first A–B pair had to save at least 1% to continue to the B–A pair. B reduced elapsed time by 1.562% and 1.496% respectively. Both savings exceeded the larger within-arm range. Two observations per arm give a descriptive spread only.

Summing the eight reported compiler phases across all five parts gives an **increase** of 53.010 s and 51.072 s in the two pairs. Those intervals overlap. They measure neither CPU consumption nor start times. The result concerns elapsed build time on this four-side layout. Five workers can already admit all five tasks. Different layouts, memory pressure, error latency and newer driver revisions need separate tests.

The standalone host object and linked CUDA payload matched across runs. All four complete host executables had different hashes. Run `python3 replay.py` beside `evidence.json` to check the recorded arithmetic and digest consistency. Repeating the original cross-build also requires the common driver edits, wrapper, toolchain and exact pin export, which this evidence bundle omits.

The submission order is assigned by the recorded driver digest. The completion order comes from compiler completion lines. Neither gives actual start times. Each `part_ns` array lists the sums of eight compiler phase durations in numeric part order, converted from decimal milliseconds. Jobs overlap and their durations vary with order. No fixed-duration simulation enters the result. Two pairs on this layout give no estimate for different worker counts, part counts or memory limits.

## Verification fields

The optional `extract.py` takes four previously audited receipt directories in order and emits the reduced JSON on stdout. Replay checks consistency of the recorded digests and recomputes the timing decisions. It cannot authenticate the original receipts or verify files absent from the bundle.

The common SHA256 fields cover the staged input manifest without the driver, the pin seed, active pin file, assignment set, standalone host object, linked device image and six-image ELF checksum list. The assignment digest covers the concatenated binary SHA256s of include and owner files in that order for parts 0 through 4. Manifest and common-check dictionaries are hashed using Python's sorted-key JSON encoding with default separators. The driver digest differs by arm. No full host executable identity is claimed.
