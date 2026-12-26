# Matched empty CTA synchronization on one SM per block

Frozen before first hardware timings. GENIE asked in [issue 5, comment 8101034542](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8101034542) how much CTA synchronization costs at 12 vs 16 warps with one resident CTA per SM. This experiment measures the steady-state cost of additional back-to-back barriers when all warps execute identical code. Uneven work, memory ordering in workloads, TMA, warp-group drains and load/store traffic between barriers are outside its scope. Do not extrapolate to a workload gain, or equate synchronized throughput with individual-warp wait latency.

## Scope and prerequisites

Use one idle NVIDIA H100 SXM 80 GB HBM3 with 132 visible SMs, one process, one nonblocking stream and no profiler. A 40-SM Tesla T4 preflight checks the apparatus separately. Do not pool devices or use T4 data for any Hopper claim. Retain each attempt with toolchain version, command, source/binary hashes, stdout and compiler audit. Do not choose the fastest attempt. On timeout, resource or coverage failure, report the failure and keep the partial capture. A changed design requires a fresh protocol and a new label.

For Hopper run these commands with a 45-second external deadline on execution. For a separate T4 preflight substitute sm_75 and T4 for sm_90a and H100. The executable also checks elapsed time between launches and stops after 38 seconds. It prints only relative times, normalized SM ranks and non-identifying configuration.

~~~sh
nvcc -std=c++17 -O3 -lineinfo -Xptxas=-v -arch=sm_90a barrier.cu -o barrier
cuobjdump -sass barrier > barrier.sass
./barrier > raw.txt
python3 -IB replay.py --device H100 raw.txt
~~~

Before using timings require native cubin execution, no stack/local/spills or unexpected kernel, and a manual SASS audit of bar2 and bar5. Both thread counts use exactly the same image for each barrier count. Expect one CTA sync before the timed loop and respectively two or five CTA syncs per single unrolled group, i.e. 3 and 6 static BAR.SYNC instructions. Check loop bound, back edge, timer order, absence of extra branches or payload between consecutive syncs, and that no CTA sync was merged or elided. Require two clock64 reads inside the two globaltimer samples, all stores after them and no global/shared data traffic in the loop. Confirm the two loops have comparable control flow. A host replay cannot establish any of these compiler properties.

## Capture

Use 384 or 512 threads, one CTA per reported SM, dynamic shared reservation 128 KiB on Hopper or 48 KiB on T4. Check that twice the reservation exceeds SM capacity and CUDA occupancy is exactly one for each combination. Warm up all eight cells 32 times each, outside events. Time 4 batches of 16 cycles. Each cycle has 8 cells then exactly the same 8 in reverse. Cell number is 4·[16 warps] + 2·[5 barriers] + [2048 trips]. The other trip count is 256. Within batch j and round r (zero based), visit cells ((x+r)·(2j+1)+j) mod 8 in the sequence x = 0,1,7,2,6,3,5,4. This balances each position and all ordered adjacent pairs within each half over eight rounds. Reverse repetitions serve as A/A noise controls on the same image. Batches are temporal strata within one process.

Each warp leader saves hardware SM identifiers bracketing the test and clock64 endpoints bracketing the loop. For each CTA take the last clock end minus the first clock start across its warps. Subtract clocks only within a CTA. Also save each CTA's latest globaltimer entry and earliest globaltimer exit, relative to the launch's earliest entry. Check for a common window across all warps as a concurrency diagnostic. CUDA events around each kernel measure whole-grid device elapsed time including scheduling, prologue, tail and timestamp stores. Zeroing and result copies are outside the events. Neither clock includes host submission latency as a separately measured quantity.

The header identifies device class and resources. Each RUN row carries schedule, CUDA event nanoseconds, number of unique SMs, off-reference CTA count, mismatching SM warp count, invalid stamp count and common window in ns. Tuples give rank, clock span, relative latest entry and relative earliest exit. The first measured launch sets the rank mapping. Reject any incomplete, reordered or mixed capture, any mismatch between the SM set and the initial complete launch, repeated SM, migrating warp, missing stamp, invalid duration or impossible event coverage (allow 2048 ns for timer granularity). Report no-overlap counts for each cell. Require positive common windows in at least 95% of the 128 rows of **each** cell. Retain every observation including non-overlap rows in the estimators. No trimming or outcome-dependent retries.

## Analysis

Compute each half-cycle independently. For every (W, B) the sustained cost T(W,B) is the median across matched SM ranks of (clock_span_2048 − clock_span_256) / 1792 in cycles per loop trip. Repeat the analysis independently on single whole-grid event differences in nanoseconds per trip. Differencing removes fixed overhead, including timer reads and kernel setup to first order. The additional synchronized barrier estimate is C(W) = (T(W,5) − T(W,2)) / 3. This second difference removes common loop work, assuming similar compiled schedules.

The primary signed contrast D = C(16) − C(12) is in cycles per additional barrier. Use the event contrast in ns per additional barrier as an independent timing method with the same input, no assumed SM clock conversion. Report the ratio C(16)/C(12) and the descriptive group contrast T(16,5) − T(12,2) separately. The group contrast changes both width and barrier count.

Average corresponding first/reverse half estimates to form 64 cycle estimates, then use their median. Report batch medians, both first-width strata, nearest-rank p95 absolute half-to-half differences and raw half medians. To resolve a direction require all four batch medians and both order strata and both half medians in that direction and the absolute overall median strictly greater than twice p95 A/A. Require positive resolved C(12) and C(16) and the same resolved D direction in clock and event methods. Otherwise report inconclusive width contrast with estimates and noise. No significance or independent-device claim. Device timing is interpretable only after the separate SASS review.
