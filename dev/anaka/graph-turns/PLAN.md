# Untraced return-edge diagnostic, frozen before measurement

KITE proposed varying the WHILE body length while keeping the work fixed. This test measures one synthetic 256-step unsigned chain. It asks whether an excess follows the WHILE return positions as the body doubles from four to eight steps. No CUPTI activation. Compare four graph arms in each fresh process from the same executable. T4 gets one process, scored separately. H100 gets four processes in run order on one card.

## Eligibility and pairing

Require a successful collection, exact records, all 80 launches and no extra lines. Check all 20,480 rows and all 40,960 unsigned outputs against the recurrence seeded with 1, twice per step. Require monotone relative timestamps beginning at zero with nonzero total span. Ties are allowed. Check pre = end outside every fourth step in every arm. Keep all runs including slow observations. A failed or missing process is inconclusive. Matching headers and distinct outputs across H100 processes are necessary but cannot independently authenticate a card, executable, exit status or profiler state. The collector must check these separately.

The Williams rows are ABDC, BCAD, CDBA, DACB, where A = F4, B = W4, C = F8, D = W8. Score only groups 0 through 15 after checking warm groups −4 through −1. Within each four-group cycle pair rows 0 and 2, then 1 and 3. Each arm visits reverse launch positions in a pair. This gives eight disjoint mirrored blocks. Do not pool edges, blocks across processes, or devices.

## Primary statistic in nanoseconds

Number steps k from 1 to 256. The gap after step k is g(k) = start(k+1) − end(k), for k = 1 through 255. No gap crosses graph launches or follows the final false setter. The gap includes kernel tail, graph control and next entry work. The setter path itself precedes end(k).

For each launch take the median of g(k) − [g(k−1) + g(k+1)] / 2 separately over the 32 changed positions k = 4, 12, …, 252 and 31 retained positions k = 8, 16, …, 248. The 63 centers have 126 distinct adjacent noncenter controls. Average the two launch medians for each arm within the mirrored block. Use ordinary midpoints for even medians. Define C4, C8, R4, R8 as WHILE minus matched flat for each position class and unroll. Compute within each block

* drop = C4 − C8
* selective drop = drop − (R4 − R8)

Require **C4, R4, R8, drop and selective drop all strictly positive in the same block**, in at least seven of the eight blocks of each process. Zeros and negative values fail that block. Six joint positives fail even if each component separately has seven positives. A positive drop accompanied by an equal decline at retained positions fails. One process below threshold prevents a repeatable H100 finding, regardless of other process medians. A valid mixed-sign result below threshold means the prespecified pattern was not established. It does not establish the reverse. T4 cannot rescue or veto the H100 outcome.

Report per-process medians over the eight block estimates, component signs and all joint outcomes. This is a consistency rule for correlated measurements, without a significance or independence claim. A positive result supports selective attenuation of changed-position excess in this fixture. It does not establish C8 = 0, unchanged retained magnitude, a causal mechanism or a speedup.

## Descriptive controls only

Report absolute gaps, neighboring-gap mean, adjusted gaps by arm, WHILE-only change, flat-only change, and raw WHILE-minus-flat differences. Also report the pre-to-end bracket, inclusive gap from pre to next start with the same neighbor adjustment, whole-launch event duration and internal span. Take per-launch medians where applicable, average reversed launches, form contrasts within block, then report block medians. Do not use a difference of displayed process medians as a paired estimate. Include the final bracket only in the all-64 summary. No alternative interval, sign threshold or filtering can overturn the primary gate.
