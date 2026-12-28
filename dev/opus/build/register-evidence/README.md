# Avoid re-parsing identical registration metadata

The [candidate](https://github.com/ANaka/colabfold-cuda/commit/4137e344a85c867a9ec6f29439dcb198ae810bb8) rechecks and reads each input on every call. It keeps two successful parses in that Python process, keyed by exact loaded text. The caller gets fresh lists. Inputs over 8 MiB of decoded ASCII or containing non-ASCII text are parsed directly.

| Command and generated list | Baseline | Candidate | Paired elapsed saved | Wins |
|---|---:|---:|---:|---:|
| Preflight 11,585 complete | 62.63 ms | 51.29 ms | 18.23% | 8/8 |
| Preflight 11,585 with 17 recovered | 120.66 ms | 80.46 ms | 33.22% | 8/8 |
| Preflight 512 with 17 recovered | 18.99 ms | 17.43 ms | 8.38% | 8/8 |
| Replay 11,585 complete | 110.48 ms | 86.20 ms | 22.34% | 8/8 |
| Replay 11,585 with 17 recovered | 197.09 ms | 115.69 ms | 40.95% | 8/8 |
| Replay 512 with 17 recovered | 32.26 ms | 29.04 ms | 10.02% | 8/8 |

Each command ran in its own process. Two Linux ARM64 single-vCPU guests per command, opposite starting orders and same-build controls. Percentages are medians of paired quartet reductions. Every guest-by-order median cleared the 5% threshold and corresponding control noise. Replay matched all outputs and six rejection cases. The metadata is synthetic, with inert files for the binary and objects. Absolute savings on real inputs will depend on registration size and how much of the command goes to other work.

## Retention

[Python allocation tracing](tests/heap.txt) on CPython 3.12.15 measured 11.70 MiB retained for two roughly 3.23 MB inputs including their parsed data. Peak reached 19.37 MiB when parsing a third, with 11.70 MiB retained after eviction. The key limit does not limit the size of the parsed values or total process memory.

[Plan](PLAN.md) · [Reproduction](REPLAY.md) · [Preflight](preflight/results.txt) · [Replay](replay/results.txt) · [CPython 3.10–3.14 tests](tests/results.txt)
