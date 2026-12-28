# Did the checks finish before the last compiler?

The [scheduler in #946](https://github.com/sokrypton/colabfold-cuda/pull/946) can use spare compiler workers for mandatory scans. In both examples with a long main compile, every scan finished by the last observed compiler return. Balanced work retained nearly its entire tail.

Medians in milliseconds over 8 fresh commands per cell, 48 total. Two fresh Linux guests ran generated integer arithmetic with four vCPUs and four workers. A is the original barrier. B is #946. Both have equivalent opt-in diagnostic stamps. [Measurement plan](PLAN.md) · [Records, fields and replay](REPLAY.md) · [Results](results.txt)

| Main entries and sides | Command A → B | Elapsed tail A → B | Active scan union A → B | Zero tails on B |
|---|---:|---:|---:|---:|
| 96 and 3 | 3658 → 3448 | 214.35 → 0 | 213.55 → 0 | 8/8 |
| 96 and 7 | 3875 → 3488 | 395.75 → 0 | 394.83 → 0 | 8/8 |
| 32 and 3 | 2982 → 2970 | 265.90 → 263.20 | 265.82 → 263.20 | 0/8 |

The anchor is the last successful split compiler return as observed by the Python parent. The endpoint is the final side report completion, excluding pool shutdown, object editing, linking and later validation. Each tail is clipped at zero. The union counts each nanosecond with a scan in progress once, even when several overlap. Whole-command performance must be measured separately. See the [independent uninstrumented timings](https://github.com/ANaka/colabfold-cuda/tree/5c1390f1104ab85d66e11ef1bbdc1202da634eea/dev/opus/build/ready-evidence).

Separate profile runs checked 144 callback spans across 14 builds. On a retry, only parts 0 and 2 recompiled while 1, 2 and 3 were all scanned again. Device-only discovery events and rejected provisional compiles did not supply ordinary timing stamps. In one profile with accepted provisional producers, B showed **593.41 ms** elapsed but only **283.25 ms** of active scans. The other 310.16 ms includes waiting for the adoption path. That gap illustrates why the full elapsed tail cannot be treated as removable scan work.

All timed builds passed replay and matched instruction and resource signatures plus main ownership. No program ran. Durations are illustrative for the synthetic input and worker count only.
