# Unsigned graph timing comparison

Frozen independently before seeing any timings. This compares one declared device and run configuration at a time. F is a flat graph and W is a WHILE graph. Both execute 256 steps in the same shape. Analyze an untraced and a per-node-traced capture separately. If the text does not identify tracing, require the caller to identify it from the capture receipt. Timing text alone cannot verify the profiler configuration.

## Primary statistic

Define g(k) = start[k] − end[k−1] for k = 1 through 255, with zero-based step indices. This is time between device timestamp sites. It does not directly measure hardware inactivity or a conditional setter. Within one run use all 63 complete interior quartet boundaries k = 4, 8, …, 252. Match each with the immediately preceding and following gaps. The run score in nominal device nanoseconds is

    c = median over k of g(k) − (g(k−1) + g(k+1)) / 2

The three gaps in each match are disjoint from every other primary match. There is no wraparound, final phantom gap or comparison between graph launches. Subtraction first controls local level. Using a flat graph with the same step phases controls recurring effects unrelated to changing graph type.

The fixed run format has four warm launches FWWF. Check them and exclude them from inference. The 16 subsequent four-run groups alternate FWWF, WFFW. For each group q take D(q) = mean(c for W) − mean(c for F). Pair successive even and odd groups without overlap. For each mirrored pair m take d(m) = (D(2m) + D(2m+1)) / 2. The primary estimate is the median of eight d values. Report all 16 D and all eight d values, the median D by order and the d interquartile range. Use ordinary medians including midpoint of two central values for even n. Define quartiles as medians of lower and upper halves, respectively.

A descriptive positive result requires both opposite-order D values strictly positive in at least 7/8 mirrored pairs, equivalent to the original 87.5% requirement after clarifying the trace counts four-run groups. Use the symmetric rule for a negative result. Zero is a tie and fails both. Otherwise report no consistent sign. Keep all samples. No independence, confidence level, transferability, 1% speed improvement or specific causal mechanism follows.

## Secondary readouts

For each arm retain mean raw boundary and mean interior gaps using all 63 and 192 gaps per launch, median local matched difference, nearest-rank 10th percentile of run scores, event duration, and phase-3 pre-to-end interval. Repeat the local calculation using pre in place of end, which includes the setter bracket in both arms. Report the separate W−F contrast of the median pre-to-end bracket over phases preceding the same 63 boundaries. Do not add medians to infer the inclusive change. For outer event duration report pooled W/F and each order's W/F for context. Do not use event duration to censor runs. Keep warmups and every data-quality failure separate from the scoring set.

Any traced minus untraced difference is descriptive. The states use distinct captures, not matched instances of the same execution. Report both complete sets first.

## Validation

Require exact ASCII framing, positive device versions, selected card class, ordered run and step identifiers, declared schedule, complete coverage including warmups, positive event times, first start zero in every launch, monotone device timestamps with ties allowed, equality of pre and end away from phase 3, exact uint32 state transitions on both values for all 17,408 steps and exact terminal counts. Reject duplicate IDs, truncation, overlaps, extra rows and invalid status. Verify process success and tracing provenance separately if absent from the raw stream.
