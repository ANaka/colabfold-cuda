# Grouped B8 attention at 800, 1,000, 1,200 and 1,400 tokens

These four candidate schedules trade extra byte-bias reads for fewer FP16 K/V reads. The baseline is the B8 path in [colabfold-cuda PR #494](https://github.com/sokrypton/colabfold-cuda/pull/494) at [11f4dd28](https://github.com/sokrypton/colabfold-cuda/blob/11f4dd28c4acd47340196c8af613dce50aeb6bca/af3/src/tok90.cuh#L11824-L12005), using the 132-SM routes where available.

Run `python3 check.py` with Python 3.9+ and the standard library. The script checks each (head, sample, query tile) exactly once for both schedules, constructs a possible consumer warpgroup assignment for each new regular CTA and checks the two byte estimates at every length in each 64-token bin.

## Estimated K/V and bias reads

Counts and bytes are per head for one launch. Peak is the largest single CTA's expected payload in one 64-key round, including any spill CTA.

| Tokens | KV slices | Bias panels | Requested bytes | In-map bytes | Peak KiB |
|---:|---:|---:|---:|---:|---:|
| 800 | 41 → 23 | 20 → 27 | 7,614,464 → 5,111,808 | 7,309,312 → 4,890,624 | 72 → 64 |
| 1,000 | 40 → 24 | 16 → 32 | 8,912,896 → 6,815,744 | 8,704,000 → 6,656,000 | 68 → 52 |
| 1,200 | 41 → 21 | 25 → 40 | 11,517,952 → 8,015,872 | 11,333,632 → 7,912,448 | 72 → 56 |
| 1,400 | 40 → 21 | 22 → 44 | 12,795,904 → 9,641,984 | 12,723,200 → 9,587,200 | 72 → 56 |

Each CTA loads K and V once per distinct (head, sample) and one bias panel per distinct (head, query tile) each round. With 48 half channels, K and V together need 192 bytes per key. A full byte-bias panel needs 64 bytes per key. For T = ceil(n/64), S sample slices, B bias panels and L CTAs per head loading the last query tile, use these formulas.

- Requested bytes including zero fill = 4096 T (3S + B).
- In-map bytes = 192 n S + 64 T (64 B − (64 T − n) L).

The B8 key dimension is at least 64 T. Its query dimension ends at n, as does the K/V key dimension. These are logical transfer estimates. They exclude Q, gates, outputs, transaction granularity, cache effects and the cost of issuing transfers. They give no measured speedup.

## Proposed ownership

Each head has eight regular CTAs. A–E denote samples, query tiles start at zero and ranges include both ends. Each table cell lists all jobs for that CTA. For example, `AB:6-10 C:9-10` assigns five queries each to A and B and two to C.

| CTA | 800 | 1,000 | 1,200 | 1,400 |
|---:|---|---|---|---|
| 0 | ABC:0-1 AB:10 | ABC:0-1 AB:2-3 | AB:0-5 | AB:0-6 |
| 1 | ABC:2-3 AB:11 | DE:0-1 CDE:2-3 | AB:6-10 C:9-10 | AB:7-13 |
| 2 | ABC:4-5 AB:12 | ABC:4-5 AB:6-7 | ABC:11-14 | ABC:14-17 |
| 3 | CDE:6-7 DE:4 | DE:4-5 CDE:6-7 | ABC:15-18 | ABC:18-21 |
| 4 | CDE:8-9 DE:5 | ABC:8-9 AB:10-11 | CDE:0-3 | CDE:0-4 |
| 5 | CDE:10-11 CD:12 | DE:8-9 CDE:10-11 | DE:4-6 C:4-8 | CDE:5-9 |
| 6 | DE:0-3 | ABC:12-13 AB:14-15 | DE:7-12 | DE:10-14 C:10-13 |
| 7 | AB:6-9 | DE:12-13 CDE:14-15 | DE:13-18 | DE:15-21 |

- At 800, preserve the four spill CTAs covering E:12 for four heads each. Each regular CTA uses three same-query doubles and two singles.
- At 1,000, four warpgroups each handle a same-query sample pair. The fifth handles C on two queries.
- At 1,200, six warpgroups each handle up to two jobs. The regular CTAs absorb the original E:18 spill, reducing the grid from 132 to 128 CTAs.
- At 1,400, five warpgroups each handle up to three jobs. Some groups now span samples or queries. The existing same-sample loop would need changing.

The baseline assignments are transcribed from [5s2q and #468](https://github.com/sokrypton/colabfold-cuda/blob/11f4dd28c4acd47340196c8af613dce50aeb6bca/af3/src/tok90.cuh#L8676-L8726), [6wg2q](https://github.com/sokrypton/colabfold-cuda/blob/11f4dd28c4acd47340196c8af613dce50aeb6bca/af3/src/tok90.cuh#L10674-L10681) and [5s3q](https://github.com/sokrypton/colabfold-cuda/blob/11f4dd28c4acd47340196c8af613dce50aeb6bca/af3/src/tok90.cuh#L10228-L10271). The checker assumes the corresponding B8 route throughout each bin for comparison.

These are ownership proposals. Real kernels need revised transfer shapes, sample-plane indices, bias buffers, barrier arrival counts and Q/gate addressing. The CPU checks do not establish shared-memory feasibility, register use, synchronization, numerical parity or latency.
